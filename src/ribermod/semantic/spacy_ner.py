"""spaCy-based NER extractor for SROIE fields.

Uses a pre-trained spaCy pipeline to recognize entities and maps them to the
four SROIE fields via simple heuristics:

* ``date``  : first DATE entity that looks like a numeric date pattern
* ``total`` : last MONEY entity in the document (totals appear near the end)
* ``company``: first ORG entity in the document header, with fallback to the
  first substantial line when no ORG is detected in the header window
* ``address``: concatenation of GPE/LOC/FAC entities occurring between the
  company line and the first contact-info line (Tel/Fax/Email/Invoice)

Requires the ``[spacy]`` extra and a downloaded model::

    pip install "ribermod[spacy]"
    python -m spacy download en_core_web_sm
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.semantic import (
    Entity,
    ExtractedField,
    SemanticMetadata,
    SemanticOutput,
)
from ribermod.semantic.base import SemanticAnalyzer


DEFAULT_CONFIG: dict[str, Any] = {
    "model": "en_core_web_sm",
    # Line count for "header" window where company/address live
    "header_lines": 10,
}


# Patterns to validate spaCy's DATE entities (filter out "last week" etc.)
_NUMERIC_DATE = re.compile(
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|"
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b|"
    r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)",
    re.IGNORECASE,
)

# Keywords that mark the end of the address block
_CONTACT_MARKERS = re.compile(
    r"\b(TEL|FAX|PHONE|EMAIL|E-MAIL|TAX\s+INVOICE|INVOICE|RECEIPT|CASH\s+BILL)\b",
    re.IGNORECASE,
)

# Value extraction from MONEY strings (spaCy MONEY includes currency symbols)
_MONEY_NUMBER = re.compile(r"\d+[.,]\d{2}|\d+")


class SpacyNerExtractor(SemanticAnalyzer):
    """Extract SROIE fields by mapping spaCy NER output via simple heuristics."""

    name = "spacy_ner_extractor"
    version = "0.1.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})
        self._nlp: Any = None

    def _get_nlp(self) -> Any:
        if self._nlp is None:
            try:
                import spacy
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "SpacyNerExtractor requires spacy. Install with: "
                    'pip install "ribermod[spacy]" '
                    f"and then: python -m spacy download {self.config['model']}"
                ) from e
            try:
                self._nlp = spacy.load(self.config["model"])
            except OSError as e:  # pragma: no cover
                raise RuntimeError(
                    f"spaCy model {self.config['model']!r} not found. "
                    f"Run: python -m spacy download {self.config['model']}"
                ) from e
        return self._nlp

    # --- Field extraction heuristics -----------------------------------

    def _extract_date(self, ents: list) -> ExtractedField:
        """First DATE entity whose text matches a numeric date pattern."""
        for ent in ents:
            if ent.label_ != "DATE":
                continue
            m = _NUMERIC_DATE.search(ent.text)
            if m:
                return ExtractedField(
                    value=m.group(0),
                    confidence=0.75,
                    extraction_method="ner",
                )
        return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

    def _extract_total(self, ents: list) -> ExtractedField:
        """Last MONEY entity in the document (totals are near the end)."""
        money_ents = [e for e in ents if e.label_ == "MONEY"]
        if not money_ents:
            return ExtractedField(
                value=None, confidence=0.0, extraction_method="ner"
            )
        # Try from last to first, taking the first parseable value
        for ent in reversed(money_ents):
            m = _MONEY_NUMBER.search(ent.text)
            if m:
                try:
                    value = float(m.group(0).replace(",", "."))
                    if value > 0:
                        return ExtractedField(
                            value=value,
                            confidence=0.65,
                            extraction_method="ner",
                        )
                except ValueError:
                    continue
        return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

    def _extract_company(
        self, ents: list, full_text: str, header_lines: int
    ) -> tuple[ExtractedField, int | None]:
        """First ORG entity in the header window. Returns (field, line_idx)
        so the address extractor can use the company line as anchor."""
        lines = full_text.splitlines()
        # Build char-index -> line-index lookup
        line_starts = []
        pos = 0
        for line in lines:
            line_starts.append(pos)
            pos += len(line) + 1  # +1 for \n

        def char_to_line(ch: int) -> int:
            lo, hi = 0, len(line_starts) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if line_starts[mid] <= ch:
                    lo = mid
                else:
                    hi = mid - 1
            return lo

        for ent in ents:
            if ent.label_ != "ORG":
                continue
            line_idx = char_to_line(ent.start_char)
            if line_idx < header_lines:
                return (
                    ExtractedField(
                        value=ent.text.strip(),
                        confidence=0.75,
                        extraction_method="ner",
                    ),
                    line_idx,
                )

        # Fallback: first substantial line in the header window
        for idx, line in enumerate(lines[:header_lines]):
            stripped = line.strip()
            if stripped and len(re.sub(r"\W", "", stripped)) >= 5:
                return (
                    ExtractedField(
                        value=stripped,
                        confidence=0.45,
                        extraction_method="heuristic",
                    ),
                    idx,
                )

        return (
            ExtractedField(value=None, confidence=0.0, extraction_method="ner"),
            None,
        )

    def _extract_address(
        self, ents: list, full_text: str, company_line: int | None
    ) -> ExtractedField:
        """Concatenate GPE/LOC/FAC entities between company and first contact line."""
        if company_line is None:
            return ExtractedField(
                value=None, confidence=0.0, extraction_method="ner"
            )

        lines = full_text.splitlines()

        # Find contact/invoice line after company
        end_line = len(lines)
        for i, line in enumerate(lines[company_line + 1 :], start=company_line + 1):
            if _CONTACT_MARKERS.search(line):
                end_line = i
                break

        # Build char ranges of the address window
        line_starts = []
        pos = 0
        for line in lines:
            line_starts.append(pos)
            pos += len(line) + 1

        window_start = line_starts[company_line + 1] if company_line + 1 < len(line_starts) else None
        window_end = line_starts[end_line] if end_line < len(line_starts) else pos

        if window_start is None or window_start >= window_end:
            return ExtractedField(
                value=None, confidence=0.0, extraction_method="ner"
            )

        # Collect location-like entities inside the address window
        relevant_labels = {"GPE", "LOC", "FAC"}
        address_parts: list[str] = []
        for ent in ents:
            if ent.label_ not in relevant_labels:
                continue
            if ent.start_char < window_start or ent.end_char > window_end:
                continue
            address_parts.append(ent.text.strip())

        # If spaCy didn't detect anything useful, fall back to joining the
        # raw lines between company and contact — this is essentially what
        # a rule-based approach would do.
        if not address_parts:
            raw_lines = [
                lines[i].strip()
                for i in range(company_line + 1, end_line)
                if lines[i].strip()
            ]
            if not raw_lines:
                return ExtractedField(
                    value=None, confidence=0.0, extraction_method="ner"
                )
            return ExtractedField(
                value=", ".join(ln.rstrip(",").strip() for ln in raw_lines[:5]),
                confidence=0.35,
                extraction_method="heuristic",
            )

        return ExtractedField(
            value=", ".join(address_parts),
            confidence=0.55,
            extraction_method="ner",
        )

    # --- Main entrypoint -----------------------------------------------

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        nlp = self._get_nlp()
        full_text = "\n".join(p.normalized_text for p in normalized_text.pages)
        doc = nlp(full_text)
        ents = list(doc.ents)

        # Export all detected entities for downstream inspection/audit
        entities = [
            Entity(
                text=e.text,
                label=e.label_,
                start_char=e.start_char,
                end_char=e.end_char,
            )
            for e in ents
        ]

        company_field, company_line = self._extract_company(
            ents, full_text, self.config["header_lines"]
        )
        address_field = self._extract_address(ents, full_text, company_line)
        date_field = self._extract_date(ents)
        total_field = self._extract_total(ents)

        fields = {
            "company": company_field,
            "address": address_field,
            "date": date_field,
            "total": total_field,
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
            entities=entities,
            metadata=metadata,
        )
