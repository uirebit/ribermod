#!/usr/bin/env python
"""Run an ablation study over multiple pipeline configurations.

For each YAML configuration passed via ``--configs``, runs the pipeline on
every document in the SROIE split, scores it against the dataset's ground
truth, and writes:

* one ``<run_id>.json`` per configuration with the aggregate metrics, the
  per-field precision/recall/F1 and a compact per-document breakdown;
* a consolidated ``ablation_results.csv`` (one row per configuration) with
  OCR CER/WER and per-field F1, ready for import into an analysis notebook.

Metrics
-------
* **OCR**: corpus-level CER and WER, comparing the OCR stage's ``full_text``
  against the SROIE box ground truth (``<split>/box/<id>.{csv,txt}``).
* **Semantic**: precision / recall / F1 per SROIE field (company, address,
  date, total) and their macro-average, comparing the extracted fields
  against ``<split>/key/<id>.json``. Matching is field-appropriate: fuzzy
  (Levenshtein) for company/address, calendar-value for date, numeric for
  total.

If a split has no ``box/`` or ``key/`` directory the corresponding metrics
are simply skipped (left empty), so the script still runs on partial data.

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
from ribermod.contracts import OcrOutput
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


def load_box_reference(box_dir: Path, doc_id: str) -> str | None:
    """Load the SROIE OCR ground truth for a document as a newline-joined string.

    Accepts both the ``.csv`` layout produced by ``hf_to_sroie_layout.py`` and
    the classic ``.txt`` SROIE box files; both are ``x1,y1,...,x4,y4,text`` rows
    with the transcript as the last (possibly quoted) column.
    """
    for ext in (".csv", ".txt"):
        path = box_dir / f"{doc_id}{ext}"
        if not path.exists():
            continue
        lines: list[str] = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                text = row[-1].strip()
                if text:
                    lines.append(text)
        return "\n".join(lines) if lines else None
    return None


def load_field_ground_truth(key_dir: Path, doc_id: str) -> dict[str, Any] | None:
    path = key_dir / f"{doc_id}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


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
    orch = PipelineOrchestrator(
        config=cfg,
        intermediate_dir=intermediate_dir,
        run_id=run_id,
    )

    failures: list[dict[str, str]] = []
    successful = 0

    # OCR scoring: (reference_text, hypothesis_text) pairs.
    ocr_pairs: list[tuple[str, str]] = []
    # Semantic scoring: per-field aligned prediction / ground-truth lists.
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

        # --- OCR metrics: re-read the persisted OCR intermediate ---
        ocr_json = intermediate_dir / run_id / "ocr" / f"{doc_id}.json"
        reference = load_box_reference(box_dir, doc_id)
        if ocr_json.exists() and reference is not None:
            ocr_output = OcrOutput.model_validate_json(
                ocr_json.read_text(encoding="utf-8")
            )
            hypothesis = "\n".join(p.full_text for p in ocr_output.pages)
            ocr_pairs.append((reference, hypothesis))
            doc_entry["cer"] = cer(reference, hypothesis)
            doc_entry["wer"] = wer(reference, hypothesis)

        # --- Semantic metrics: compare extracted fields to key/<id>.json ---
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
    ocr_metrics: dict[str, float] | None = None
    if ocr_pairs:
        ocr_metrics = {
            "cer": corpus_cer(ocr_pairs),
            "wer": corpus_wer(ocr_pairs),
            "documents_scored": len(ocr_pairs),
        }

    field_scores: list[dict[str, Any]] = []
    macro: float | None = None
    if any(predictions[f] for f in SROIE_FIELDS):
        scores = [
            evaluate_field(field, predictions[field], golds[field], FIELD_MATCHERS[field])
            for field in SROIE_FIELDS
        ]
        field_scores = [s.as_dict() for s in scores]
        macro = macro_f1(scores)

    summary: dict[str, Any] = {
        "run_id": run_id,
        "config": str(config_path),
        "config_name": config_path.stem,
        "split_root": str(box_dir.parent),
        "total_documents": len(image_paths),
        "successful": successful,
        "failed": len(failures),
        "failures": failures,
        "ocr_metrics": ocr_metrics,
        "field_scores": field_scores,
        "macro_f1": macro,
        "per_document": per_document,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }

    summary_path = output_dir / f"{run_id}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(
        "config_done",
        config=str(config_path),
        summary=str(summary_path),
        cer=None if ocr_metrics is None else round(ocr_metrics["cer"], 4),
        macro_f1=None if macro is None else round(macro, 4),
    )
    return summary


def _f1_for(field_scores: list[dict[str, Any]], field: str) -> float | str:
    for s in field_scores:
        if s["field"] == field:
            return round(float(s["f1"]), 4)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        required=True,
        help="One or more pipeline YAML configurations to evaluate.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/sroie"),
        help="Root of the SROIE dataset.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Where to write intermediate JSONs, per-config summaries and the CSV.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of documents (useful for smoke tests).",
    )
    args = parser.parse_args()

    split_root = args.data_root / args.split
    img_dir = split_root / "img"
    if not img_dir.exists():
        # SROIE may also be laid out without the img/ subdir
        img_dir = split_root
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
        run_single_config(config_path, images, args.output_dir, box_dir, key_dir)
        for config_path in args.configs
    ]

    csv_path = args.output_dir / "ablation_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "config_name",
                "run_id",
                "total_documents",
                "successful",
                "failed",
                "ocr_cer",
                "ocr_wer",
                "company_f1",
                "address_f1",
                "date_f1",
                "total_f1",
                "macro_f1",
            ],
        )
        writer.writeheader()
        for s in all_summaries:
            ocr_m = s["ocr_metrics"] or {}
            writer.writerow(
                {
                    "config_name": s["config_name"],
                    "run_id": s["run_id"],
                    "total_documents": s["total_documents"],
                    "successful": s["successful"],
                    "failed": s["failed"],
                    "ocr_cer": round(ocr_m["cer"], 4) if "cer" in ocr_m else "",
                    "ocr_wer": round(ocr_m["wer"], 4) if "wer" in ocr_m else "",
                    "company_f1": _f1_for(s["field_scores"], "company"),
                    "address_f1": _f1_for(s["field_scores"], "address"),
                    "date_f1": _f1_for(s["field_scores"], "date"),
                    "total_f1": _f1_for(s["field_scores"], "total"),
                    "macro_f1": round(s["macro_f1"], 4) if s["macro_f1"] is not None else "",
                }
            )

    print(f"summary CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
