"""Hugging Face Transformers NER extractor for SROIE fields (v0.1.0).

Uses a pretrained transformer token-classification model via
``transformers.pipeline`` (by default ``dslim/bert-base-NER``, a BERT model
fine-tuned on CoNLL-2003) **without any task-specific fine-tuning** — in line
with the thesis decision to prioritize off-the-shelf pretrained models.

The CoNLL label set (``PER``, ``ORG``, ``LOC``, ``MISC``) does not include
``DATE`` or ``MONEY``, and the model is trained on news text rather than on
receipts. Consequently:

* ``company``  : first ``ORG`` entity inside the header window;
* ``address``  : ``LOC`` (and ``ORG``) entities between the company line and
  the first contact-info line;
* ``date`` and ``total``: there is nothing in the model's output to anchor
  these, so they fall back to the same deterministic patterns used by the
  rule-based baseline. This is recorded honestly via ``extraction_method``
  (``ner`` for company/address, ``heuristic`` for date/total).

A low F1 here relative to the regex baseline is an expected — and reportable —
result: it quantifies how poorly a domain-mismatched pretrained NER model
transfers to receipt text, motivating fine-tuning as future work.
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
    "model": "dslim/bert-base-NER",
    "aggregation_strategy": "simple",
    "header_lines": 10,
    "device": -1,  # -1 = CPU; set to a CUDA index to use a GPU
}


_NUMERIC_DATE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b|"
    r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b|"
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{2,4})\b",
    re.IGNORECASE,
)
_MONEY = re.compile(r"\d+[.,]\d{2}")
_TOTAL_EXCLUSIONS = (
    "SUB TOTAL", "SUBTOTAL", "SUB-TOTAL",
    "TOTAL INCLUD", "TOTAL GST", "TOTAL TAX",
    "TOTAL EXCL", "TOTAL QTY", "TOTAL ITEM",
)
_CONTACT_MARKERS = re.compile(
    r"\b(TEL|FAX|PHONE|EMAIL|E-MAIL|TAX\s+INVOICE|INVOICE|RECEIPT|CASH\s+BILL)\b",
    re.IGNORECASE,
)


class TransformersNerExtractor(SemanticAnalyzer):
    """Extract SROIE fields with an off-the-shelf HF Transformers NER model."""

    name = "transformers_ner_extractor"
    version = "0.1.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})
        self._pipe: Any = None

    def _get_pipe(self) -> Any:
        if self._pipe is None:
            try:
                from transformers import pipeline
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "TransformersNerExtractor requires transformers + torch. "
                    'Install with: pip install "ribermod[transformers]"'
                ) from e
            self._pipe = pipeline(
                "token-classification",
                model=self.config["model"],
                aggregation_strategy=self.config["aggregation_strategy"],
                device=self.config["device"],
            )
        return self._pipe

    # ------------------------------------------------------------------ #
    # Deterministic fallbacks for the fields the model cannot anchor
    # ------------------------------------------------------------------ #
    def _extract_date(self, text: str) -> ExtractedField:
        m = _NUMERIC_DATE.search(text)
        if m:
            return ExtractedField(
                value=next(g for g in m.groups() if g),
                confidence=0.70,
                extraction_method="heuristic",
            )
        return ExtractedField(value=None, confidence=0.0, extraction_method="heuristic")

    def _extract_total(self, text: str) -> ExtractedField:
        best: float | None = None
        for line in reversed(text.splitlines()):
            upper = line.upper()
            if "TOTAL" not in upper and "AMOUNT DUE" not in upper:
                continue
            if any(excl in upper for excl in _TOTAL_EXCLUSIONS):
                continue
            for raw in reversed(_MONEY.findall(line)):
                try:
                    val = float(raw.replace(",", "."))
                except ValueError:
                    continue
                if val > 0:
                    best = val
                    break
            if best is not None:
                break
        if best is not None:
            return ExtractedField(value=best, confidence=0.65, extraction_method="heuristic")
        return ExtractedField(value=None, confidence=0.0, extraction_method="heuristic")

    # ------------------------------------------------------------------ #
    # Model-driven fields
    # ------------------------------------------------------------------ #
    @staticmethod
    def _line_starts(lines: list[str]) -> list[int]:
        starts, pos = [], 0
        for line in lines:
            starts.append(pos)
            pos += len(line) + 1
        return starts

    @staticmethod
    def _char_to_line(starts: list[int], ch: int) -> int:
        idx = 0
        for i, s in enumerate(starts):
            if s <= ch:
                idx = i
            else:
                break
        return idx

    def _extract_company(
        self, ents: list[dict], lines: list[str], header_lines: int
    ) -> tuple[ExtractedField, int | None]:
        starts = self._line_starts(lines)
        for ent in ents:
            if ent["entity_group"] != "ORG":
                continue
            line_idx = self._char_to_line(starts, int(ent["start"]))
            if line_idx < header_lines:
                return (
                    ExtractedField(
                        value=str(ent["word"]).strip(),
                        confidence=float(round(min(max(ent["score"], 0.0), 1.0), 4)),
                        extraction_method="ner",
                    ),
                    line_idx,
                )
        return ExtractedField(value=None, confidence=0.0, extraction_method="ner"), None

    def _extract_address(
        self, ents: list[dict], lines: list[str], company_line: int | None
    ) -> ExtractedField:
        if company_line is None:
            return ExtractedField(value=None, confidence=0.0, extraction_method="ner")
        starts = self._line_starts(lines)
        end_line = len(lines)
        for i in range(company_line + 1, len(lines)):
            if _CONTACT_MARKERS.search(lines[i]):
                end_line = i
                break
        total_len = starts[-1] + len(lines[-1]) + 1 if lines else 0
        window_start = starts[company_line + 1] if company_line + 1 < len(starts) else total_len
        window_end = starts[end_line] if end_line < len(starts) else total_len
        if window_start >= window_end:
            return ExtractedField(value=None, confidence=0.0, extraction_method="ner")
        parts: list[str] = []
        for ent in ents:
            if ent["entity_group"] not in {"LOC", "ORG"}:
                continue
            if int(ent["start"]) < window_start or int(ent["end"]) > window_end:
                continue
            w = str(ent["word"]).strip()
            if w:
                parts.append(w)
        if not parts:
            return ExtractedField(value=None, confidence=0.0, extraction_method="ner")
        return ExtractedField(value=", ".join(parts), confidence=0.50, extraction_method="ner")

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        pipe = self._get_pipe()
        full_text = "\n".join(p.normalized_text for p in normalized_text.pages)
        lines = full_text.splitlines()

        raw_ents: list[dict] = list(pipe(full_text)) if full_text.strip() else []
        entities = [
            Entity(
                text=str(e["word"]),
                label=str(e["entity_group"]),
                start_char=int(e["start"]),
                end_char=int(e["end"]),
            )
            for e in raw_ents
        ]

        company, company_line = self._extract_company(
            raw_ents, lines, self.config["header_lines"]
        )
        fields = {
            "company": company,
            "address": self._extract_address(raw_ents, lines, company_line),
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
            entities=entities,
            metadata=metadata,
        )
