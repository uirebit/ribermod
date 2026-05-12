"""Rule-based text normalizer.

Applies deterministic cleanup rules to OCR text. Each rule is independently
toggleable via the configuration, and the rules actually applied to a segment
are recorded in ``corrections_applied`` so the ablation study can isolate the
effect of each one:

* ``whitespace_fix``   — collapse runs of whitespace and trim.
* ``ocr_artifact_fix`` — fix common letter↔digit confusions (``O→0``, ``l→1``,
  ``S→5``, ``B→8``, ``Z→2``) inside tokens that are clearly numeric (a digit
  is present and every character is a digit, one of those confusable letters,
  or a separator). Conservative by construction so it never mangles
  alphanumeric identifiers such as ROC/GST numbers.
* ``currency_normalize`` — homogenize monetary amounts to a canonical
  ``<integer>.<2 decimals>`` form: drop the currency token/symbol (``RM``,
  ``MYR``, ``$`` …), treat the last ``.``/``,`` as the decimal separator and
  remove the thousands separators.

This is the baseline normalizer for the ablation study (``configs/`` toggle
these flags). An LLM-based normalizer is provided as a separate, optional
implementation (``LlmBasedNormalizer``).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from ribermod.contracts.normalized import (
    NormalizationMetadata,
    NormalizedPage,
    NormalizedText,
    Segment,
)
from ribermod.contracts.ocr import OcrOutput, OcrPage
from ribermod.normalization.base import Normalizer


DEFAULT_CONFIG: dict[str, Any] = {
    "whitespace_fix": True,
    "ocr_artifact_fix": False,
    "currency_normalize": False,
    "low_confidence_threshold": 0.50,  # warn but do not drop words below this
}

_MULTIPLE_WS = re.compile(r"\s+")

# A monetary amount: an optional currency token/symbol, an integer part
# (optionally with thousands separators), then a 2-digit decimal tail. We only
# touch tokens with that 2-decimal tail, which in receipt text is unambiguously
# a price — never a comma-separated list or a thousands-grouped integer.
_MONEY_TOKEN = re.compile(
    r"(?<![.,\d])(?:(?:RM|MYR|USD|EUR|GBP|SGD|[$€£])\s?)?"
    r"(\d{1,3}(?:[.,]\d{3})+|\d+)[.,](\d{2})(?![.,]\d)",
    re.IGNORECASE,
)

# Letter → digit confusions common in OCR of printed receipts.
_DIGIT_CONFUSIONS = str.maketrans(
    {"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "B": "8", "Z": "2"}
)
# Token that looks like it *should* be digits + separators: contains a digit
# and is composed only of digits, the confusable letters above and .,:/- .
_NUMERICISH_TOKEN = re.compile(r"^(?=[^\d]*\d)[\dOoIlSBZ.,:/\-]{2,}$")


def _canonical_money(match: re.Match[str]) -> str:
    integer_part = match.group(1).replace(".", "").replace(",", "")
    return f"{integer_part}.{match.group(2)}"


class RuleBasedNormalizer(Normalizer):
    """Deterministic, rule-based OCR text normalizer.

    Toggling its configuration flags on/off lets the ablation study measure the
    impact of each transformation on downstream quality in isolation.
    """

    name = "rule_based_normalizer"
    version = "0.2.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})

    def _normalize_text(self, text: str) -> tuple[str, list[str]]:
        corrections: list[str] = []
        result = text

        if self.config.get("whitespace_fix", True):
            collapsed = _MULTIPLE_WS.sub(" ", result).strip()
            if collapsed != result:
                corrections.append("whitespace_fix")
            result = collapsed

        if self.config.get("ocr_artifact_fix", False):
            tokens = result.split(" ")
            fixed_tokens = [
                t.translate(_DIGIT_CONFUSIONS) if _NUMERICISH_TOKEN.match(t) else t
                for t in tokens
            ]
            fixed = " ".join(fixed_tokens)
            if fixed != result:
                corrections.append("ocr_artifact_fix")
            result = fixed

        if self.config.get("currency_normalize", False):
            normalized = _MONEY_TOKEN.sub(_canonical_money, result)
            if normalized != result:
                corrections.append("currency_normalize")
            result = normalized

        return result, corrections

    def _build_segments(self, ocr_page: OcrPage) -> list[Segment]:
        """Group OCR words into line-level segments using ``line_id``."""
        if not ocr_page.words:
            return []

        lines: dict[int, list] = {}
        for w in ocr_page.words:
            key = w.line_id if w.line_id is not None else -1
            lines.setdefault(key, []).append(w)

        segments: list[Segment] = []
        for _, words in sorted(lines.items()):
            joined_text = " ".join(w.text for w in words)
            normalized_text, corrections = self._normalize_text(joined_text)
            avg_conf = sum(w.confidence for w in words) / len(words)
            # bounding box that encloses all words in the line
            x0 = min(w.bbox.x0 for w in words)
            y0 = min(w.bbox.y0 for w in words)
            x1 = max(w.bbox.x1 for w in words)
            y1 = max(w.bbox.y1 for w in words)
            # Import BBox lazily to avoid circular import at module load
            from ribermod.contracts.ocr import BBox

            segments.append(
                Segment(
                    text=normalized_text,
                    segment_type="line",
                    original_bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
                    avg_confidence=avg_conf,
                    corrections_applied=corrections,
                )
            )
        return segments

    def normalize(
        self, ocr_output: OcrOutput, run_id: str | None = None
    ) -> NormalizedText:
        pages: list[NormalizedPage] = []
        for ocr_page in ocr_output.pages:
            segments = self._build_segments(ocr_page)
            if segments:
                normalized_text = "\n".join(s.text for s in segments)
            else:
                # Fallback: if OCR only gave us full_text (no word-level data)
                normalized_text, _ = self._normalize_text(ocr_page.full_text)

            pages.append(
                NormalizedPage(
                    page_number=ocr_page.page_number,
                    normalized_text=normalized_text,
                    segments=segments,
                )
            )

        metadata = NormalizationMetadata(
            normalizer_name=self.name,
            normalizer_version=self.version,
            normalizer_config=self.config,
            processed_at=datetime.now(timezone.utc),
            run_id=run_id,
        )

        return NormalizedText(
            document_id=ocr_output.document_id,
            pages=pages,
            metadata=metadata,
        )
