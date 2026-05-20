#!/usr/bin/env python
"""Smoke test for the LlmExtractor against the live provider API.

Validates that ``LlmExtractor.analyze`` returns the four SROIE fields for a
realistic, hard-coded receipt text. No OCR or dataset is required, so it
runs in any environment with httpx and the API key configured.

Usage::

    export RIBERMOD_LLM_API_KEY=sk-...
    python scripts/smoke_test_llm.py
    python scripts/smoke_test_llm.py --provider anthropic
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ribermod.contracts import (  # noqa: E402
    NormalizationMetadata,
    NormalizedPage,
    NormalizedText,
)
from ribermod.semantic.llm_extractor import LlmExtractor  # noqa: E402


# Real text extracted by Tesseract from SROIE document X51005365187. The
# expected fields (ground truth) are at the bottom of the file for reference.
SAMPLE_TEXT = """\
SANYU STATIONERY SHOP
NO. 31G&33G, JALAN SETIA INDAH X ,U13/X
40170 SETIA ALAM
TEL : 03-33419811 FAX : 03-33419455
GST ID : 000381399040

TAX INVOICE

Doc No.       : CS00012504
Date          : 25/12/2017  1:04:00 PM
Cashier       : USER
Salesperson   : SA

Qty    Item                                Amount(RM)
1      9556939040116 KIJO BLACK BALL PEN     2.55 SR
1      9556068000165 KKK A4 PAPER 70G         9.50 SR
                                          -------
Total Sales (Inclusive of GST)              12.05
Discount                                     0.00
                                          -------
Total                                       12.05
Rounding                                     0.00
Final Total                                 12.05
Cash                                        20.00
Change                                       7.95
                                          -------
GST Summary
SR @ 6%       Amt              Tax
              11.37            0.68

Goods Sold are not returnable.
Thank You.
Please Come Again.
"""


GROUND_TRUTH = {
    "company": "SANYU STATIONERY SHOP",
    "address": "NO. 31G&33G, JALAN SETIA INDAH X ,U13/X 40170 SETIA ALAM",
    "date": "25/12/2017",
    "total": 12.05,
}


def _normalized(text: str) -> NormalizedText:
    page = NormalizedPage(page_number=1, normalized_text=text, segments=[])
    return NormalizedText(
        document_id="smoke_test",
        pages=[page],
        metadata=NormalizationMetadata(
            normalizer_name="manual",
            normalizer_version="0.0.0",
            processed_at=datetime.now(timezone.utc),
        ),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Live smoke test for LlmExtractor.")
    ap.add_argument(
        "--provider",
        choices=["openai", "anthropic", "mistral"],
        default="openai",
    )
    ap.add_argument("--model", default=None)
    args = ap.parse_args()

    config: dict = {"provider": args.provider}
    if args.model:
        config["model"] = args.model

    print(f"Calling provider={args.provider} ...")
    extractor = LlmExtractor(config=config)
    out = extractor.analyze(_normalized(SAMPLE_TEXT))

    extracted = {k: f.value for k, f in out.extracted_fields.items()}
    print("\nGround truth:")
    print(json.dumps(GROUND_TRUTH, indent=2, ensure_ascii=False))
    print("\nLLM extraction:")
    print(json.dumps(extracted, indent=2, ensure_ascii=False))

    # Pseudo-scoring (this is just a smoke test, not a metric)
    print("\nField-by-field comparison:")
    ok = 0
    for k, gt in GROUND_TRUTH.items():
        pred = extracted.get(k)
        if k == "total":
            match = pred is not None and abs(float(pred) - float(gt)) < 0.01
        else:
            match = pred is not None and str(gt).lower().strip() in str(pred).lower()
        print(f"  {k:10s}  expected={gt!r}")
        print(f"  {'':10s}  got     ={pred!r}  {'OK' if match else 'mismatch'}")
        ok += int(match)
    print(f"\nResult: {ok}/4 fields match the ground truth.")

    err = out.metadata.analyzer_config.get("_error")
    if err:
        print(f"\n[!] API error recorded: {err}")
        return 2
    return 0 if ok == 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
