"""Regex-based semantic field extractor (v0.3.1).

Changes over v0.2.1:
* Bug A: total extraction now prefers the *last* matching line among those
  with equal priority (the real total is always near the bottom of a
  receipt), and ignores non-positive totals.
* Bug B: company/address anchor search stops at customer-header lines
  ("Bill To:", "Invoice To:", "Received From:", "Ship To:"); fallback to
  the first substantial line when no signature is found in that window.
* Bug C: company line is truncated at the first inline terminator
  (Tel:, Fax:, Email:, ROC NO, GST), which happens when OCR merges
  header lines.

Changes in v0.3.1:
* Bug D: expanded list of lines whose "TOTAL" keyword does NOT refer to the
  final ticket total (GST totals, item counts, discounts, "total includes
  6% GST", etc.). Fixes regression on McDonald's-style receipts.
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

_INLINE_TERMINATOR = re.compile(
    r"\s+(TEL\.?[:\s]|FAX\.?[:\s]|PHONE[:\s]|EMAIL[:\s]|E-MAIL[:\s]|"
    r"ROC\s*NO|GST\s*(?:ID|NO)|CO\.?\s*REG|REG\.?\s*NO)",
    re.IGNORECASE,
)

_CUSTOMER_HEADER = re.compile(
    r"^\s*("
    r"BILL\s+TO|"
    r"INVOICE\s+TO|"
    r"RECEIVED\s+FROM|"
    r"SHIP\s+TO|"
    r"SOLD\s+TO|"
    r"DELIVER\s+TO"
    r")\b",
    re.IGNORECASE,
)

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

_LIKELY_OCR_NOISE = re.compile(r"^[\s\W]{3,}$|^[a-zA-Z\s]{0,4}\s*Copy\s*[\W]*$", re.IGNORECASE)

_HEADER_SEARCH_LINES = 10


class RegexExtractor(SemanticAnalyzer):
    """Anchor-based regex extractor with bugfixes A+B+C+D."""

    name = "regex_extractor"
    version = "0.3.1"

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

    # Lines whose "TOTAL" keyword refers to something other than the final
    # ticket total: subtotals, GST/tax totals, item counts, discounts, etc.
    # Order by specificity; checked as substring match against the uppercased line.
    _TOTAL_EXCLUSIONS = (
        "SUB TOTAL", "SUBTOTAL", "SUB-TOTAL",
        "TOTAL INCLUD", "INCLUDED IN TOTAL",  # "total includes X% GST" = IVA, no total
        "TOTAL GST", "TOTAL TAX",             # IVA/impuesto
        "TOTAL EXCL", "TOTAL EXCLUSIVE",      # total excluyendo GST (no es el pagado)
        "TOTAL DISC",                         # descuento total
        "TOTAL QTY", "TOTAL QUANTITY",        # número de items
        "TOTAL ITEM",                         # idem
    )

    def _extract_total(self, text: str) -> ExtractedField:
        """BUG A FIX: prefer later lines within equal priority, ignore zero totals.
        BUG D FIX: skip lines whose TOTAL keyword refers to GST/subtotal/qty/etc."""
        priorities = {"GRAND TOTAL": 3, "TOTAL AMOUNT": 3, "AMOUNT DUE": 2, "TOTAL": 1}
        best_value: str | None = None
        best_priority = -1
        for line in reversed(text.splitlines()):
            upper = line.upper()
            if any(excl in upper for excl in self._TOTAL_EXCLUSIONS):
                continue
            for kw, prio in priorities.items():
                if kw in upper:
                    matches = _MONEY_PATTERN.findall(line)
                    if not matches:
                        break
                    candidate = None
                    for m in reversed(matches):
                        try:
                            if float(m.replace(",", ".")) > 0:
                                candidate = m
                                break
                        except ValueError:
                            continue
                    if candidate is not None and prio > best_priority:
                        best_value = candidate
                        best_priority = prio
                    break
        if best_value is not None:
            try:
                return ExtractedField(
                    value=float(best_value.replace(",", ".")),
                    confidence=0.75,
                    extraction_method="heuristic",
                )
            except ValueError:  # pragma: no cover
                return ExtractedField(
                    value=best_value, confidence=0.50, extraction_method="heuristic"
                )
        return ExtractedField(value=None, confidence=0.0, extraction_method="heuristic")

    def _find_company_line_index(self, lines: list[str]) -> int | None:
        """BUG B FIX: stop anchor search at customer-header line."""
        boundary = _HEADER_SEARCH_LINES
        for idx, line in enumerate(lines[:_HEADER_SEARCH_LINES]):
            if _CUSTOMER_HEADER.match(line.strip()):
                boundary = idx
                break

        scanned = 0
        for idx, line in enumerate(lines[:boundary]):
            if not line.strip():
                continue
            scanned += 1
            if scanned > _HEADER_SEARCH_LINES:
                break
            if _COMPANY_SIGNATURES.search(line):
                return idx

        for idx, line in enumerate(lines[:boundary]):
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

        raw_company_line = lines[anchor].strip()

        # BUG C fix: truncate at first inline terminator
        inline_match = _INLINE_TERMINATOR.search(raw_company_line)
        if inline_match:
            company_value = raw_company_line[: inline_match.start()].strip()
        else:
            company_value = raw_company_line
        company_value = company_value.rstrip(" ;:,.-_")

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
            if _CUSTOMER_HEADER.match(stripped):
                break
            if _ADDRESS_SKIPS.match(stripped):
                continue
            if _ADDRESS_TERMINATORS.match(stripped):
                break
            if _LIKELY_OCR_NOISE.match(stripped):
                continue
            inline = _INLINE_TERMINATOR.search(stripped)
            if inline:
                stripped = stripped[: inline.start()].strip()
                if stripped:
                    address_lines.append(stripped)
                break
            address_lines.append(stripped)
            if len(address_lines) >= 6:
                break

        if address_lines:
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
