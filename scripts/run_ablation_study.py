#!/usr/bin/env python
"""Run an ablation study over multiple pipeline configurations.

For each YAML configuration under ``--configs``, runs the pipeline on every
document in the SROIE split and writes a JSON summary with per-field metrics
and CER/WER. Produces a consolidated ``ablation_results.csv`` suitable for
direct import into analysis notebooks.

Usage::

    python scripts/run_ablation_study.py \\
        --configs configs/baseline.yaml configs/ablation/*.yaml \\
        --data-root data/sroie \\
        --split test \\
        --output-dir results/runs/ablation_2026_04_21/

This is the scaffold. Full ground-truth loading and aggregation against
SROIE's annotation format will be wired in during the experimental phase
of the TFM (Chapter 4).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import structlog

from ribermod.config.pipeline_config import PipelineConfig
from ribermod.orchestrator import PipelineOrchestrator


logger = structlog.get_logger(__name__)


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def iter_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTENSIONS)


def run_single_config(
    config_path: Path,
    image_paths: list[Path],
    output_dir: Path,
) -> dict[str, object]:
    """Execute the pipeline for all images under one configuration."""
    run_id = f"{config_path.stem}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}"
    logger.info("config_start", config=str(config_path), run_id=run_id)

    cfg = PipelineConfig.from_yaml(config_path)
    orch = PipelineOrchestrator(
        config=cfg,
        intermediate_dir=output_dir / "intermediate",
        run_id=run_id,
    )

    per_doc_results = []
    failures = []
    for img in image_paths:
        try:
            result = orch.run(img)
            per_doc_results.append(result.model_dump(mode="json"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("document_failed", image=str(img), error=str(exc))
            failures.append({"image": str(img), "error": str(exc)})

    summary = {
        "run_id": run_id,
        "config": str(config_path),
        "config_name": config_path.stem,
        "total_documents": len(image_paths),
        "successful": len(per_doc_results),
        "failed": len(failures),
        "failures": failures,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    summary_path = output_dir / f"{run_id}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("config_done", config=str(config_path), summary=str(summary_path))

    return summary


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
        help="Where to write intermediate JSONs and the summary CSV.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of documents (useful for smoke tests).",
    )
    args = parser.parse_args()

    split_dir = args.data_root / args.split / "img"
    if not split_dir.exists():
        # SROIE may also be laid out without the img/ subdir
        split_dir = args.data_root / args.split
    if not split_dir.exists():
        print(f"error: {split_dir} does not exist", file=sys.stderr)
        return 2

    images = iter_images(split_dir)
    if args.limit:
        images = images[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    for config_path in args.configs:
        summary = run_single_config(config_path, images, args.output_dir)
        all_summaries.append(summary)

    # Consolidated CSV -- one row per (config, metric) eventually, for now
    # a basic overview with run counts.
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
            ],
        )
        writer.writeheader()
        for s in all_summaries:
            writer.writerow(
                {
                    "config_name": s["config_name"],
                    "run_id": s["run_id"],
                    "total_documents": s["total_documents"],
                    "successful": s["successful"],
                    "failed": s["failed"],
                }
            )

    print(f"summary CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
