"""Regex-based semantic field extractor (v0.2.1, anchor-based with skip list).

Changes over v0.1.0:
* Company name is found by pattern signature (SDN BHD, ENTERPRISE, TRADING,
  etc.) rather than "first line", robust to pre-headers.
* Address extraction anchors on the company line and accumulates lines until
  a genuine terminator (Tel, Email, TAX INVOICE...).
* Known ancillary lines between company and address (ROC NO, GST NO, CO.REG)
  are *skipped*, not treated as terminators.
* Total extraction prefers GRAND TOTAL / TOTAL AMOUNT over plain TOTAL, and
  explicitly skips SUB-TOTAL lines.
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

_MONEY_PATTERN = re.compile(r"\d+[.,]\d{2}")

_COMPANY_SIGNATURES = re.compile(
    r"\b("
    r"SDN\.?\s*BHD\.?|"
    r"ENTERPRISE|"
    r"TRADING(?:\s+CO)?|"
    r"CORPORATION|CORP\.?|INC\.?|LTD\.?|LLC|"
    r"RESTAURANTS?|CAFE|CAF[EÉ]|"
    r"MACHINERY|HARDWARE|MOTOR|"
    r"\(\s*[MS]\s*\)|"
    r"\(JOHOR\)|\(SELANGOR\)"
    r")\b",
    re.IGNORECASE,
)

# Lines that signal the address block has ended.
_ADDRESS_TERMINATORS = re.compile(
    r"^\s*("
    r"TEL\.?[:\s]|"
    r"FAX\.?[:\s]|"
    r"PHONE[:\s]|"
    r"EMAIL[:\s]|"
    r"E-MAIL[:\s]|"
    r"TAX\s+INVOICE|"
    r"SIMPLIFIED\s+TAX|"
    r"CASH\s+BILL|"
    r"RECEIPT\b|"
    r"INVOICE\b|"
    r"DATE\b|"
    r"CASHIER"
    r")",
    re.IGNORECASE,
)

# Lines to *skip* (not include in address, but not a terminator either):
# registration numbers, GST IDs, company subtitles.
_ADDRESS_SKIPS = re.compile(
    r"^\s*("
    r"ROC\s*NO|"
    r"GST\s*(?:ID|NO)?|"
    r"CO\.?\s*REG|"
    r"REG\.?\s*NO|"
    r"\(\s*CO\.?\s*REG"
    r")",
    re.IGNORECASE,
)

# Lines that look like pure noise from the OCR of a logo/stamp.
_LIKELY_OCR_NOISE = re.compile(r"^[\s\W]{3,}$|^[a-zA-Z\s]{0,4}\s*Copy\s*[\W]*$", re.IGNORECASE)

_HEADER_SEARCH_LINES = 10


class RegexExtractor(SemanticAnalyzer):
    """Anchor-based regex extractor. Robust to receipt pre-headers."""

    name = "regex_extractor"
    version = "0.2.1"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config=config)

    def _extract_date(self, text: str) -> ExtractedField:
        for pattern in _DATE_PATTERNS:
            match = pattern.search(text)
            if match:
                return ExtractedField(
                    value=match.group(1),
                    confidence=0.80,
                    extraction_method="regex",
                )
        return ExtractedField(value=None, confidence=0.0, extraction_method="regex")

    def _extract_total(self, text: str) -> ExtractedField:
        best_value: str | None = None
        best_priority = -1
        priorities = {"GRAND TOTAL": 3, "TOTAL AMOUNT": 3, "AMOUNT DUE": 2, "TOTAL": 1}
        for line in text.splitlines():
            upper = line.upper()
            if "SUB" in upper and "TOTAL" in upper:
                continue
            for kw, prio in priorities.items():
                if kw in upper:
                    matches = _MONEY_PATTERN.findall(line)
                    if matches and prio > best_priority:
                        best_value = matches[-1]
                        best_priority = prio
                    break
        if best_value is not None:
            normalized = best_value.replace(",", ".")
            try:
                return ExtractedField(
                    value=float(normalized),
                    confidence=0.75,
                    extraction_method="heuristic",
                )
            except ValueError:  # pragma: no cover
                return ExtractedField(
                    value=best_value, confidence=0.50, extraction_method="heuristic"
                )
        return ExtractedField(value=None, confidence=0.0, extraction_method="heuristic")

    def _find_company_line_index(self, lines: list[str]) -> int | None:
        scanned = 0
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            if scanned >= _HEADER_SEARCH_LINES:
                break
            scanned += 1
            if _COMPANY_SIGNATURES.search(line):
                return idx
        for idx, line in enumerate(lines[:_HEADER_SEARCH_LINES]):
            stripped = line.strip()
            if not stripped or _LIKELY_OCR_NOISE.match(stripped):
                continue
            if len(re.sub(r"\W", "", stripped)) >= 5:
                return idx
        return None

    def _extract_company_and_address(
        self, lines: list[str]
    ) -> tuple[ExtractedField, ExtractedField]:
        anchor = self._find_company_line_index(lines)
        if anchor is None:
            empty = ExtractedField(
                value=None, confidence=0.0, extraction_method="heuristic"
            )
            return empty, empty

        company_value = lines[anchor].strip()
        had_signature = bool(_COMPANY_SIGNATURES.search(company_value))
        company = ExtractedField(
            value=company_value,
            confidence=0.85 if had_signature else 0.55,
            extraction_method="heuristic",
        )

        address_lines: list[str] = []
        for line in lines[anchor + 1:]:
            stripped = line.strip()
            if not stripped:
                if address_lines:
                    break
                continue
            if _ADDRESS_SKIPS.match(stripped):
                continue
            if _ADDRESS_TERMINATORS.match(stripped):
                break
            if _LIKELY_OCR_NOISE.match(stripped):
                continue
            address_lines.append(stripped)
            if len(address_lines) >= 6:
                break

        if address_lines:
            # strip trailing commas from each line before joining to avoid
            # duplicate commas ("BAYU 4," + ", " + "BANDAR" -> "BAYU 4,, BANDAR")
            cleaned = [ln.rstrip(",").strip() for ln in address_lines]
            address = ExtractedField(
                value=", ".join(cleaned),
                confidence=0.60,
                extraction_method="heuristic",
            )
        else:
            address = ExtractedField(
                value=None, confidence=0.0, extraction_method="heuristic"
            )

        return company, address

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        full_text = "\n".join(p.normalized_text for p in normalized_text.pages)
        lines = full_text.splitlines()

        company, address = self._extract_company_and_address(lines)
        fields = {
            "company": company,
            "address": address,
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
