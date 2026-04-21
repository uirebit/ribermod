"""spaCy-based NER extractor for SROIE fields (v0.2.0).

Maps spaCy entities to SROIE fields via heuristics adapted to the labels
that ``en_core_web_sm`` actually produces on OCR'd receipt text (which
often differ from the ideal DATE/MONEY/ORG mapping):

* ``date``  : numeric date pattern inside any entity; if none, pattern
  search in the full text (this is the only regex fallback we allow;
  without it, date F1 would be near zero because spaCy often tags dates
  as LAW/TIME rather than DATE on receipts)
* ``total`` : last MONEY or last CARDINAL with money-format value
  (two decimals), without fallback to non-entity text
* ``company``: first ORG entity in the header window; **no** fallback to
  "first substantial line" so that failures reflect spaCy's real NER
  behaviour, not a rule-based shim
* ``address``: GPE/LOC/FAC entities between company line and first
  contact-info line; no fallback for the same reason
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
    "header_lines": 10,
}


_NUMERIC_DATE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b|"
    r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b|"
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{2,4})\b",
    re.IGNORECASE,
)

_MONEY_FORMAT = re.compile(r"\b(\d+[.,]\d{2})\b")

_CONTACT_MARKERS = re.compile(
    r"\b(TEL|FAX|PHONE|EMAIL|E-MAIL|TAX\s+INVOICE|INVOICE|RECEIPT|CASH\s+BILL)\b",
    re.IGNORECASE,
)


class SpacyNerExtractor(SemanticAnalyzer):
    """Extract SROIE fields using spaCy NER with honest label handling."""

    name = "spacy_ner_extractor"
    version = "0.2.0"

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

    def _extract_date(self, ents: list, full_text: str) -> ExtractedField:
        for ent in ents:
            m = _NUMERIC_DATE.search(ent.text)
            if m:
                return ExtractedField(
                    value=next(g for g in m.groups() if g),
                    confidence=0.70,
                    extraction_method="ner",
                )
        m = _NUMERIC_DATE.search(full_text)
        if m:
            return ExtractedField(
                value=next(g for g in m.groups() if g),
                confidence=0.50,
                extraction_method="ner",
            )
        return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

    def _extract_total(self, ents: list) -> ExtractedField:
        candidates: list[str] = []
        for ent in ents:
            if ent.label_ == "MONEY":
                m = _MONEY_FORMAT.search(ent.text)
                if m:
                    candidates.append(m.group(1))
            elif ent.label_ == "CARDINAL":
                m = _MONEY_FORMAT.fullmatch(ent.text.strip())
                if m:
                    candidates.append(m.group(1))

        if not candidates:
            return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

        for raw in reversed(candidates):
            try:
                value = float(raw.replace(",", "."))
                if value > 0:
                    return ExtractedField(
                        value=value,
                        confidence=0.60,
                        extraction_method="ner",
                    )
            except ValueError:
                continue
        return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

    def _extract_company(
        self, ents: list, full_text: str, header_lines: int
    ) -> tuple[ExtractedField, int | None]:
        lines = full_text.splitlines()
        line_starts: list[int] = []
        pos = 0
        for line in lines:
            line_starts.append(pos)
            pos += len(line) + 1

        def char_to_line(ch: int) -> int:
            line_idx = 0
            for i, start in enumerate(line_starts):
                if start <= ch:
                    line_idx = i
                else:
                    break
            return line_idx

        for ent in ents:
            if ent.label_ != "ORG":
                continue
            line_idx = char_to_line(ent.start_char)
            if line_idx < header_lines:
                return (
                    ExtractedField(
                        value=ent.text.strip(),
                        confidence=0.70,
                        extraction_method="ner",
                    ),
                    line_idx,
                )
        return (
            ExtractedField(value=None, confidence=0.0, extraction_method="ner"),
            None,
        )

    def _extract_address(
        self, ents: list, full_text: str, company_line: int | None
    ) -> ExtractedField:
        if company_line is None:
            return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

        lines = full_text.splitlines()
        end_line = len(lines)
        for i in range(company_line + 1, len(lines)):
            if _CONTACT_MARKERS.search(lines[i]):
                end_line = i
                break

        line_starts: list[int] = []
        pos = 0
        for line in lines:
            line_starts.append(pos)
            pos += len(line) + 1
        total_len = pos

        window_start = (
            line_starts[company_line + 1]
            if company_line + 1 < len(line_starts)
            else total_len
        )
        window_end = (
            line_starts[end_line] if end_line < len(line_starts) else total_len
        )
        if window_start >= window_end:
            return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

        relevant_labels = {"GPE", "LOC", "FAC"}
        parts: list[str] = []
        for ent in ents:
            if ent.label_ not in relevant_labels:
                continue
            if ent.start_char < window_start or ent.end_char > window_end:
                continue
            parts.append(ent.text.strip())

        if not parts:
            return ExtractedField(value=None, confidence=0.0, extraction_method="ner")

        return ExtractedField(
            value=", ".join(parts),
            confidence=0.55,
            extraction_method="ner",
        )

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        nlp = self._get_nlp()
        full_text = "\n".join(p.normalized_text for p in normalized_text.pages)
        doc = nlp(full_text)
        ents = list(doc.ents)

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
        fields = {
            "company": company_field,
            "address": self._extract_address(ents, full_text, company_line),
            "date": self._extract_date(ents, full_text),
            "total": self._extract_total(ents),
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
