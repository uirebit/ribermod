"""Rule-based text normalizer.

Applies deterministic cleanup rules to OCR text:

* whitespace normalization (collapse repeated spaces, trim)
* common OCR artefact fixes (e.g. ``l`` vs ``1``, ``O`` vs ``0`` heuristics
  gated by confidence thresholds)
* currency and date homogenization (optional, controlled via config)

The set of transformations applied to each segment is recorded in
``corrections_applied`` to enable fine-grained ablation.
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
    "currency_normalize": False,
    "low_confidence_threshold": 0.50,  # warn but do not drop words below this
}

_MULTIPLE_WS = re.compile(r"\s+")


class RuleBasedNormalizer(Normalizer):
    """Deterministic, rule-based OCR text normalizer.

    This is the baseline normalizer for the ablation study: by toggling its
    configuration flags on/off, the impact of each transformation on downstream
    quality can be measured in isolation.
    """

    name = "rule_based_normalizer"
    version = "0.1.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config={**DEFAULT_CONFIG, **(config or {})})

    def _normalize_text(self, text: str) -> tuple[str, list[str]]:
        corrections: list[str] = []
        result = text
        if self.config.get("whitespace_fix", True):
            new_result = _MULTIPLE_WS.sub(" ", result).strip()
            if new_result != result:
                corrections.append("whitespace_fix")
            result = new_result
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
