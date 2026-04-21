#!/usr/bin/env python
"""Quick batch evaluation: run baseline on first N docs and compare to ground truth.

Usage:
    python scripts/quick_eval.py                        # first 10 docs of test
    python scripts/quick_eval.py --limit 20
    python scripts/quick_eval.py --split test --limit 50

Produces a compact per-document comparison and aggregate precision/recall/F1
per field. Intended for fast feedback during development, not for final
reporting -- the full ablation script will eventually live in
scripts/run_ablation_study.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Silence structlog noise in this script
logging.disable(logging.CRITICAL)

from ribermod.config.pipeline_config import PipelineConfig
from ribermod.orchestrator import PipelineOrchestrator


def numeric_match(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(str(a).replace(",", ".")) - float(str(b).replace(",", "."))) <= 0.01
    except (ValueError, TypeError):
        return False


def normalized_match(a, b) -> bool:
    import re
    if a is None or b is None:
        return a is None and b is None
    p = re.sub(r"\s+", " ", str(a)).strip().lower()
    g = re.sub(r"\s+", " ", str(b)).strip().lower()
    return p == g


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--data-root", type=Path, default=Path("data/sroie"))
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    img_dir = args.data_root / args.split / "img"
    key_dir = args.data_root / args.split / "key"

    images = sorted(img_dir.glob("*.jpg"))[: args.limit]
    if not images:
        print(f"no images found in {img_dir}")
        return 1

    cfg = PipelineConfig.from_yaml(args.config)
    orch = PipelineOrchestrator(config=cfg, intermediate_dir=None)

    counts = {f: {"tp": 0, "fp": 0, "fn": 0, "match_type": None}
              for f in ["company", "address", "date", "total"]}

    print(f"\n{'doc':<6} | {'field':<8} | {'extracted':<40} | {'ground truth':<40} | {'':1}")
    print("-" * 110)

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

            if field == "total":
                match = numeric_match(pred, gold)
            else:
                match = normalized_match(pred, gold)

            if gold is None and pred is None:
                mark = "—"
            elif gold is None and pred is not None:
                mark = "FP"; counts[field]["fp"] += 1
            elif gold is not None and pred is None:
                mark = "FN"; counts[field]["fn"] += 1
            elif match:
                mark = "✓"; counts[field]["tp"] += 1
            else:
                mark = "✗"; counts[field]["fp"] += 1; counts[field]["fn"] += 1

            p_str = str(pred) if pred is not None else "(none)"
            g_str = str(gold) if gold is not None else "(none)"
            print(f"{doc_id:<6} | {field:<8} | {p_str[:40]:<40} | {g_str[:40]:<40} | {mark}")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
