"""Regex-based semantic field extractor.

Baseline extractor for SROIE's four fields: ``company``, ``address``,
``date``, ``total``. Uses deterministic patterns and simple heuristics,
so that results are reproducible and serve as a lower bound for the NER
and LLM-based extractors.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.semantic import (
    ExtractedField,
    SemanticMetadata,
    SemanticOutput,
)
from ribermod.semantic.base import SemanticAnalyzer


# Regex patterns. These are a first pass; production-quality patterns will be
# refined during the experimental phase.
_DATE_PATTERNS = [
    re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b"),
    re.compile(r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"),
    re.compile(
        r"\b(\d{1,2}\s+"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
        r"\s+\d{2,4})\b",
        re.IGNORECASE,
    ),
]

_TOTAL_KEYWORDS = ("TOTAL", "GRAND TOTAL", "AMOUNT DUE", "TOTAL AMOUNT", "SUBTOTAL")
_MONEY_PATTERN = re.compile(r"\d+[.,]\d{2}")


class RegexExtractor(SemanticAnalyzer):
    """Deterministic, regex-based field extractor.

    Returns a :class:`SemanticOutput` with up to four fields. Missing fields
    are included with ``value=None`` and ``confidence=0.0`` so that downstream
    metrics can distinguish "not extracted" from "extracted incorrectly".
    """

    name = "regex_extractor"
    version = "0.1.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config=config)

    def _extract_date(self, text: str) -> ExtractedField:
        for pattern in _DATE_PATTERNS:
            match = pattern.search(text)
            if match:
                return ExtractedField(
                    value=match.group(1),
                    confidence=0.80,  # regex match -- reasonable but not certain
                    extraction_method="regex",
                )
        return ExtractedField(value=None, confidence=0.0, extraction_method="regex")

    def _extract_total(self, text: str) -> ExtractedField:
        """Heuristic: find lines containing TOTAL-ish keywords and return the
        rightmost monetary value on those lines."""
        best_value: str | None = None
        for line in text.splitlines():
            upper = line.upper()
            if any(kw in upper for kw in _TOTAL_KEYWORDS):
                matches = _MONEY_PATTERN.findall(line)
                if matches:
                    best_value = matches[-1]
        if best_value is not None:
            # Try to parse as float for the value field
            normalized = best_value.replace(",", ".")
            try:
                return ExtractedField(
                    value=float(normalized),
                    confidence=0.70,
                    extraction_method="heuristic",
                )
            except ValueError:  # pragma: no cover
                return ExtractedField(
                    value=best_value, confidence=0.50, extraction_method="heuristic"
                )
        return ExtractedField(
            value=None, confidence=0.0, extraction_method="heuristic"
        )

    def _extract_company(self, text: str) -> ExtractedField:
        """Heuristic: the company name is usually on the first non-empty line."""
        for line in text.splitlines():
            line = line.strip()
            if line:
                return ExtractedField(
                    value=line, confidence=0.50, extraction_method="heuristic"
                )
        return ExtractedField(
            value=None, confidence=0.0, extraction_method="heuristic"
        )

    def _extract_address(self, text: str) -> ExtractedField:
        """Heuristic: address is typically on lines 2-4. This is a weak baseline
        and is meant to be clearly improvable by the NER extractor."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) >= 3:
            return ExtractedField(
                value=" ".join(lines[1:3]),
                confidence=0.30,
                extraction_method="heuristic",
            )
        return ExtractedField(
            value=None, confidence=0.0, extraction_method="heuristic"
        )

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        # Concatenate text from all pages. SROIE documents are single-page so
        # this is typically just one page.
        full_text = "\n".join(p.normalized_text for p in normalized_text.pages)

        fields = {
            "company": self._extract_company(full_text),
            "address": self._extract_address(full_text),
            "date": self._extract_date(full_text),
            "total": self._extract_total(full_text),
        }

        metadata = SemanticMetadata(
            analyzer_name=self.name,
            analyzer_version=self.version,
            analyzer_config=self.config,
            processed_at=datetime.now(timezone.utc),
            run_id=run_id,
        )

        return SemanticOutput(
            document_id=normalized_text.document_id,
            extracted_fields=fields,
            entities=[],
            metadata=metadata,
        )
