#!/usr/bin/env python
"""Quick batch evaluation: run baseline on first N docs and compare to ground truth.

Usage:
    python3 scripts/quick_eval.py                        # first 10 docs of test
    python3 scripts/quick_eval.py --limit 20
    python3 scripts/quick_eval.py --split test --limit 50
    python3 scripts/quick_eval.py --show-mismatches      # print full diffs after table

Uses tolerant matching per field:
* date: exact (1 digit wrong = fail)
* total: numeric tolerance 0.01
* company: fuzzy Levenshtein tolerance 0.15 (~15% chars)
* address: fuzzy Levenshtein tolerance 0.20 (~20% chars)

Produces:
* per-document comparison (with truncation for readability)
* per-document *detailed* diff for mismatches (full strings, no truncation)
* aggregate precision/recall/F1 per field
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Silence structlog noise
logging.disable(logging.CRITICAL)

from ribermod.config.pipeline_config import PipelineConfig
from ribermod.metrics.semantic_metrics import fuzzy_match, normalized_match, numeric_match
from ribermod.orchestrator import PipelineOrchestrator


# Per-field matcher policy for SROIE
def _company_match(p, g):
    return fuzzy_match(p, g, tolerance=0.15)


def _address_match(p, g):
    return fuzzy_match(p, g, tolerance=0.20)


MATCHERS = {
    "company": _company_match,
    "address": _address_match,
    "date": normalized_match,
    "total": numeric_match,
}


def _trunc(s, n=40):
    s = str(s) if s is not None else "(none)"
    return s[:n] + ("…" if len(s) > n else "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/sroie"))
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument(
        "--show-mismatches",
        action="store_true",
        help="After the table, print full-length diff for all mismatches.",
    )
    args = parser.parse_args()

    img_dir = args.data_root / args.split / "img"
    key_dir = args.data_root / args.split / "key"

    images = sorted(img_dir.glob("*.jpg"))[: args.limit]
    if not images:
        print(f"no images found in {img_dir}")
        return 1

    cfg = PipelineConfig.from_yaml(args.config)
    orch = PipelineOrchestrator(config=cfg, intermediate_dir=None)

    counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in ["company", "address", "date", "total"]}
    mismatches = []  # list of (doc, field, pred, gold)

    print(f"\n{'doc':<6} | {'field':<8} | {'extracted':<42} | {'ground truth':<42} | {'':2}")
    print("-" * 112)

    for img_path in images:
        doc_id = img_path.stem
        try:
            result = orch.run(img_path)
        except Exception as e:
            print(f"{doc_id}: PIPELINE ERROR: {e}")
            continue

        key_path = key_dir / f"{doc_id}.json"
        if not key_path.exists():
            print(f"{doc_id}: no ground truth at {key_path}")
            continue
        gt = json.loads(key_path.read_text(encoding="utf-8"))

        for field in ["company", "address", "date", "total"]:
            pred = result.extracted_fields[field].value
            gold = gt.get(field)
            match_fn = MATCHERS[field]

            if gold is None and pred is None:
                mark = "—"
            elif gold is None and pred is not None:
                mark = "FP"
                counts[field]["fp"] += 1
                mismatches.append((doc_id, field, pred, gold))
            elif gold is not None and pred is None:
                mark = "FN"
                counts[field]["fn"] += 1
                mismatches.append((doc_id, field, pred, gold))
            elif match_fn(pred, gold):
                mark = "✓"
                counts[field]["tp"] += 1
            else:
                mark = "✗"
                counts[field]["fp"] += 1
                counts[field]["fn"] += 1
                mismatches.append((doc_id, field, pred, gold))

            print(
                f"{doc_id:<6} | {field:<8} | {_trunc(pred):<42} "
                f"| {_trunc(gold):<42} | {mark}"
            )
        print()

    # Aggregate
    print("\n=== Aggregate metrics ===")
    print(f"{'field':<10} | {'TP':>4} {'FP':>4} {'FN':>4} | {'P':>6} {'R':>6} {'F1':>6}")
    print("-" * 60)
    f1_list = []
    for field in ["company", "address", "date", "total"]:
        c = counts[field]
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        f1_list.append(f1)
        print(f"{field:<10} | {tp:>4} {fp:>4} {fn:>4} | {p:>6.3f} {r:>6.3f} {f1:>6.3f}")
    print(f"\nMacro F1: {sum(f1_list) / len(f1_list):.3f}")

    # Detailed mismatches
    if args.show_mismatches and mismatches:
        print("\n\n=== Mismatches in full (no truncation) ===")
        for doc, field, pred, gold in mismatches:
            print(f"\n{doc} / {field}")
            print(f"  predicted: {pred!r}")
            print(f"  gold:      {gold!r}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
