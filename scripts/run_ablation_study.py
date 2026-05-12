#!/usr/bin/env python
"""Run an ablation study over multiple pipeline configurations.

For each YAML configuration passed via ``--configs``, runs the pipeline on
every document in the SROIE split, scores it against the dataset's ground
truth, and writes:

* one ``<run_id>.json`` per configuration with the aggregate metrics, the
  per-field precision/recall/F1 and a compact per-document breakdown;
* a consolidated ``ablation_results.csv`` (one row per configuration), ready
  for import into an analysis notebook.

Metrics
-------
* **Ingestion**: parse success rate (successful / total documents).
* **OCR**:
    - ``cer`` / ``wer``         — naive full-page CER/WER: the SROIE box
      transcripts joined by newline vs. the OCR stage's ``full_text``.
    - ``cer_aligned`` / ``wer_aligned`` — region-aligned CER/WER closer to the
      SROIE Task-1 protocol: each box ground-truth region is matched to the OCR
      words whose centre falls inside it, and the error is aggregated over
      ground-truth regions. This factors out full-page reading-order
      mismatches and is the headline OCR-quality number.
* **Normalization**: ``cer_norm`` / ``wer_norm`` — same naive metric computed
  on the *normalized* text, plus the deltas ``cer_norm - cer`` and
  ``wer_norm - wer`` (negative = the normalization step reduced the error).
* **Semantic**: precision / recall / F1 per SROIE field (company, address,
  date, total) and the macro-average, against ``<split>/key/<id>.json``.
  Matching is field-appropriate: fuzzy (Levenshtein) for company/address,
  calendar-value for date, numeric for total.

If a split has no ``box/`` or ``key/`` directory the corresponding metrics are
simply skipped (left empty), so the script still runs on partial data.

Usage::

    python scripts/run_ablation_study.py \\
        --configs configs/baseline.yaml configs/ablation/*.yaml \\
        --data-root data/sroie \\
        --split test \\
        --output-dir results/runs/ablation_2026_04_21/
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import structlog

from ribermod.config.pipeline_config import PipelineConfig
from ribermod.contracts import NormalizedText, OcrOutput
from ribermod.metrics.ocr_metrics import cer, corpus_cer, corpus_wer, wer
from ribermod.metrics.semantic_metrics import (
    date_match,
    evaluate_field,
    fuzzy_match,
    macro_f1,
    numeric_match,
)
from ribermod.orchestrator import PipelineOrchestrator


logger = structlog.get_logger(__name__)


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SROIE_FIELDS: tuple[str, ...] = ("company", "address", "date", "total")
BBox4 = tuple[float, float, float, float]  # (x0, y0, x1, y1)


def _clean_total(value: Any) -> Any:
    """Strip currency tokens/symbols from a ``total`` ground-truth string."""
    if value is None:
        return None
    return re.sub(r"[^\d.,]", "", str(value))


# Field-appropriate matchers for the semantic comparison.
FIELD_MATCHERS: dict[str, Callable[[Any, Any], bool]] = {
    "company": lambda p, g: fuzzy_match(p, g, tolerance=0.15),
    "address": lambda p, g: fuzzy_match(p, g, tolerance=0.20),
    "date": date_match,
    "total": lambda p, g: numeric_match(p, _clean_total(g)),
}


def iter_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTENSIONS)


def load_box_regions(box_dir: Path, doc_id: str) -> list[tuple[str, BBox4]] | None:
    """Load the SROIE OCR ground truth for a document as ``(text, bbox)`` regions.

    Accepts the ``.csv`` layout produced by ``hf_to_sroie_layout.py`` and the
    classic ``.txt`` SROIE box files; both are ``x1,y1,...,x4,y4,text`` rows.
    The transcript is taken as everything after the 8 coordinates (re-joined
    with commas, so transcripts that themselves contain commas survive whether
    they were quoted or not).
    """
    for ext in (".csv", ".txt"):
        path = box_dir / f"{doc_id}{ext}"
        if not path.exists():
            continue
        regions: list[tuple[str, BBox4]] = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 9:
                    continue
                try:
                    coords = [float(c) for c in row[:8]]
                except ValueError:
                    continue
                text = ",".join(row[8:]).strip()
                if not text:
                    continue
                xs, ys = coords[0::2], coords[1::2]
                regions.append((text, (min(xs), min(ys), max(xs), max(ys))))
        return regions or None
    return None


def reference_text(regions: list[tuple[str, BBox4]]) -> str:
    return "\n".join(t for t, _ in regions)


def _intersection_area(a: BBox4, b: BBox4) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def aligned_region_pairs(
    regions: list[tuple[str, BBox4]], ocr_output: OcrOutput
) -> list[tuple[str, str]]:
    """Assign each OCR word to the GT region it overlaps most, then pair texts.

    Returns ``(gt_text, ocr_text)`` pairs (one per GT region) suitable for
    feeding to :func:`corpus_cer` / :func:`corpus_wer`. OCR words overlapping no
    GT region are dropped (the SROIE Task-1 convention scores recall of the
    ground-truth text, not spurious detections).
    """
    region_boxes = [bb for _, bb in regions]
    buckets: list[list[tuple[float, str]]] = [[] for _ in regions]  # (x0, text)
    for page in ocr_output.pages:
        for w in page.words:
            wb: BBox4 = (w.bbox.x0, w.bbox.y0, w.bbox.x1, w.bbox.y1)
            best_i, best_area = -1, 0.0
            for i, gb in enumerate(region_boxes):
                area = _intersection_area(wb, gb)
                if area > best_area:
                    best_i, best_area = i, area
            if best_i >= 0:
                buckets[best_i].append((w.bbox.x0, w.text))

    pairs: list[tuple[str, str]] = []
    for (gt_text, _), bucket in zip(regions, buckets):
        bucket.sort()
        pairs.append((gt_text, " ".join(t for _, t in bucket)))
    return pairs


def load_field_ground_truth(key_dir: Path, doc_id: str) -> dict[str, Any] | None:
    path = key_dir / f"{doc_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_corpus_cer(pairs: list[tuple[str, str]]) -> float | None:
    return corpus_cer(pairs) if pairs else None


def _safe_corpus_wer(pairs: list[tuple[str, str]]) -> float | None:
    return corpus_wer(pairs) if pairs else None


def run_single_config(
    config_path: Path,
    image_paths: list[Path],
    output_dir: Path,
    box_dir: Path,
    key_dir: Path,
) -> dict[str, Any]:
    """Execute the pipeline for all images under one configuration and score it."""
    run_id = f"{config_path.stem}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    logger.info("config_start", config=str(config_path), run_id=run_id)

    cfg = PipelineConfig.from_yaml(config_path)
    intermediate_dir = output_dir / "intermediate"
    orch = PipelineOrchestrator(config=cfg, intermediate_dir=intermediate_dir, run_id=run_id)

    failures: list[dict[str, str]] = []
    successful = 0

    naive_ocr_pairs: list[tuple[str, str]] = []   # (box_ref_text, ocr_full_text)
    naive_norm_pairs: list[tuple[str, str]] = []  # (box_ref_text, normalized_text)
    aligned_pairs: list[tuple[str, str]] = []     # (gt_region_text, ocr_region_text)
    predictions: dict[str, list[Any]] = {f: [] for f in SROIE_FIELDS}
    golds: dict[str, list[Any]] = {f: [] for f in SROIE_FIELDS}
    per_document: list[dict[str, Any]] = []

    for img in image_paths:
        doc_id = img.stem
        try:
            result = orch.run(img)
        except Exception as exc:  # noqa: BLE001
            logger.warning("document_failed", image=str(img), error=str(exc))
            failures.append({"image": str(img), "error": str(exc)})
            continue
        successful += 1
        doc_entry: dict[str, Any] = {"document_id": doc_id}

        # --- OCR / normalization metrics ---
        regions = load_box_regions(box_dir, doc_id)
        ocr_json = intermediate_dir / run_id / "ocr" / f"{doc_id}.json"
        norm_json = intermediate_dir / run_id / "normalized" / f"{doc_id}.json"
        if regions and ocr_json.exists():
            ref_text = reference_text(regions)
            ocr_output = OcrOutput.model_validate_json(ocr_json.read_text(encoding="utf-8"))
            ocr_text = "\n".join(p.full_text for p in ocr_output.pages)
            naive_ocr_pairs.append((ref_text, ocr_text))
            doc_entry["cer"] = cer(ref_text, ocr_text)
            doc_entry["wer"] = wer(ref_text, ocr_text)

            region_pairs = aligned_region_pairs(regions, ocr_output)
            aligned_pairs.extend(region_pairs)
            doc_entry["cer_aligned"] = _safe_corpus_cer(region_pairs)
            doc_entry["wer_aligned"] = _safe_corpus_wer(region_pairs)

            if norm_json.exists():
                norm = NormalizedText.model_validate_json(norm_json.read_text(encoding="utf-8"))
                norm_text = "\n".join(p.normalized_text for p in norm.pages)
                naive_norm_pairs.append((ref_text, norm_text))
                doc_entry["cer_norm"] = cer(ref_text, norm_text)
                doc_entry["wer_norm"] = wer(ref_text, norm_text)

        # --- Semantic metrics ---
        gt = load_field_ground_truth(key_dir, doc_id)
        if gt is not None:
            field_correct: dict[str, bool] = {}
            for field in SROIE_FIELDS:
                extracted = result.extracted_fields.get(field)
                pred = extracted.value if extracted is not None else None
                gold = gt.get(field)
                predictions[field].append(pred)
                golds[field].append(gold)
                field_correct[field] = FIELD_MATCHERS[field](pred, gold)
            doc_entry["field_correct"] = field_correct
            doc_entry["predicted"] = {
                f: (result.extracted_fields[f].value if f in result.extracted_fields else None)
                for f in SROIE_FIELDS
            }
        per_document.append(doc_entry)

    # --- Aggregate ---
    ocr_metrics: dict[str, Any] | None = None
    if naive_ocr_pairs:
        cer_naive = corpus_cer(naive_ocr_pairs)
        wer_naive = corpus_wer(naive_ocr_pairs)
        ocr_metrics = {
            "cer": cer_naive,
            "wer": wer_naive,
            "cer_aligned": _safe_corpus_cer(aligned_pairs),
            "wer_aligned": _safe_corpus_wer(aligned_pairs),
            "documents_scored": len(naive_ocr_pairs),
            "regions_scored": len(aligned_pairs),
        }
        if naive_norm_pairs:
            cer_norm = corpus_cer(naive_norm_pairs)
            wer_norm = corpus_wer(naive_norm_pairs)
            ocr_metrics["cer_norm"] = cer_norm
            ocr_metrics["wer_norm"] = wer_norm
            ocr_metrics["cer_norm_delta"] = cer_norm - cer_naive
            ocr_metrics["wer_norm_delta"] = wer_norm - wer_naive

    field_scores: list[dict[str, Any]] = []
    macro: float | None = None
    if any(predictions[f] for f in SROIE_FIELDS):
        scores = [
            evaluate_field(field, predictions[field], golds[field], FIELD_MATCHERS[field])
            for field in SROIE_FIELDS
        ]
        field_scores = [s.as_dict() for s in scores]
        macro = macro_f1(scores)

    total_docs = len(image_paths)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "config": str(config_path),
        "config_name": config_path.stem,
        "split_root": str(box_dir.parent),
        "total_documents": total_docs,
        "successful": successful,
        "failed": len(failures),
        "ingestion_success_rate": (successful / total_docs) if total_docs else None,
        "failures": failures,
        "ocr_metrics": ocr_metrics,
        "field_scores": field_scores,
        "macro_f1": macro,
        "per_document": per_document,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    summary_path = output_dir / f"{run_id}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "config_done",
        config=str(config_path),
        summary=str(summary_path),
        cer_aligned=None if not ocr_metrics else _r(ocr_metrics["cer_aligned"]),
        macro_f1=_r(macro),
    )
    return summary


def _r(x: float | None, ndigits: int = 4) -> float | str:
    return round(x, ndigits) if isinstance(x, (int, float)) else ""


def _f1_for(field_scores: list[dict[str, Any]], field: str) -> float | str:
    for s in field_scores:
        if s["field"] == field:
            return _r(float(s["f1"]))
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--configs", nargs="+", type=Path, required=True,
        help="One or more pipeline YAML configurations to evaluate.",
    )
    parser.add_argument(
        "--data-root", type=Path, default=Path("data/sroie"), help="Root of the SROIE dataset.",
    )
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument(
        "--output-dir", type=Path, required=True,
        help="Where to write intermediate JSONs, per-config summaries and the CSV.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Optional cap on number of documents (useful for smoke tests).",
    )
    args = parser.parse_args()

    split_root = args.data_root / args.split
    img_dir = split_root / "img"
    if not img_dir.exists():
        img_dir = split_root  # SROIE may also be laid out without the img/ subdir
    if not img_dir.exists():
        print(f"error: {img_dir} does not exist", file=sys.stderr)
        return 2

    box_dir = split_root / "box"
    key_dir = split_root / "key"
    if not box_dir.exists():
        logger.warning("no_box_dir", path=str(box_dir), note="OCR CER/WER will be skipped")
    if not key_dir.exists():
        logger.warning("no_key_dir", path=str(key_dir), note="field metrics will be skipped")

    images = iter_images(img_dir)
    if args.limit:
        images = images[: args.limit]
    if not images:
        print(f"error: no images found under {img_dir}", file=sys.stderr)
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = [
        run_single_config(cp, images, args.output_dir, box_dir, key_dir) for cp in args.configs
    ]

    csv_path = args.output_dir / "ablation_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "config_name", "run_id", "total_documents", "successful", "failed",
                "ocr_cer", "ocr_wer", "ocr_cer_aligned", "ocr_wer_aligned",
                "norm_cer", "norm_cer_delta",
                "company_f1", "address_f1", "date_f1", "total_f1", "macro_f1",
            ],
        )
        writer.writeheader()
        for s in all_summaries:
            m = s["ocr_metrics"] or {}
            writer.writerow(
                {
                    "config_name": s["config_name"],
                    "run_id": s["run_id"],
                    "total_documents": s["total_documents"],
                    "successful": s["successful"],
                    "failed": s["failed"],
                    "ocr_cer": _r(m.get("cer")),
                    "ocr_wer": _r(m.get("wer")),
                    "ocr_cer_aligned": _r(m.get("cer_aligned")),
                    "ocr_wer_aligned": _r(m.get("wer_aligned")),
                    "norm_cer": _r(m.get("cer_norm")),
                    "norm_cer_delta": _r(m.get("cer_norm_delta")),
                    "company_f1": _f1_for(s["field_scores"], "company"),
                    "address_f1": _f1_for(s["field_scores"], "address"),
                    "date_f1": _f1_for(s["field_scores"], "date"),
                    "total_f1": _f1_for(s["field_scores"], "total"),
                    "macro_f1": _r(s["macro_f1"]),
                }
            )

    print(f"summary CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
