#!/usr/bin/env python
"""Run a single pipeline stage in isolation, reading its input from a JSON file.

This script is one of the practical demonstrations of the modular design:
each stage can be executed independently, without re-running the earlier
stages, because every stage reads and writes a well-specified JSON contract.

Usage::

    python scripts/run_single_module.py \\
        --module normalization \\
        --config configs/baseline.yaml \\
        --input  data/intermediate/run_001/ocr/X00016469612.json \\
        --output data/intermediate/run_001/normalized/X00016469612.json

This is the practical answer to the thesis committee's question
"how do I execute only the normalization module?" (see defense preparation
notes in docs/architecture.md).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ribermod.config.pipeline_config import PipelineConfig
from ribermod.contracts import (
    IngestedDocument,
    NormalizedText,
    OcrOutput,
)


# Each stage defines: input contract, output builder method, output contract
STAGE_SPECS: dict[str, dict[str, Any]] = {
    "ingestion": {
        "description": (
            "Takes a raw file path (not a JSON input) and produces "
            "IngestedDocument. Use --input-path instead of --input."
        ),
    },
    "ocr": {
        "input_model": IngestedDocument,
        "builder": "build_ocr",
        "method": "process",
    },
    "normalization": {
        "input_model": OcrOutput,
        "builder": "build_normalizer",
        "method": "normalize",
    },
    "semantic": {
        "input_model": NormalizedText,
        "builder": "build_analyzer",
        "method": "analyze",
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--module",
        choices=sorted(STAGE_SPECS.keys()),
        required=True,
        help="Pipeline stage to run in isolation.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Pipeline YAML configuration (only the corresponding stage is used).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Path to a JSON file with the stage's input contract.",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        help="For --module=ingestion: path to the raw document.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Path to write the JSON output. If omitted, prints to stdout.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional run identifier for traceability.",
    )
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config)

    # Special case: ingestion receives a path, not a JSON
    if args.module == "ingestion":
        if not args.input_path:
            print("error: --input-path is required for ingestion", file=sys.stderr)
            return 2
        ingester = cfg.build_ingester()
        result = ingester.ingest(args.input_path, run_id=args.run_id)
    else:
        if not args.input:
            print(
                f"error: --input (JSON) is required for {args.module}",
                file=sys.stderr,
            )
            return 2

        spec = STAGE_SPECS[args.module]
        input_model = spec["input_model"]
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        input_obj = input_model.model_validate(payload)

        component = getattr(cfg, spec["builder"])()
        method = getattr(component, spec["method"])
        result = method(input_obj, run_id=args.run_id)

    output_json = json.dumps(
        result.model_dump(mode="json"), indent=2, ensure_ascii=False
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_json, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(output_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
