"""LLM-based text normalizer (placeholder).

Uses a language model to correct OCR artefacts in a context-aware way. Intended
as a stronger alternative to the rule-based normalizer, and as a variable in
the ablation study.

Not implemented in the current iteration -- reserved for future work.
"""

from __future__ import annotations

from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.ocr import OcrOutput
from ribermod.normalization.base import Normalizer


class LlmBasedNormalizer(Normalizer):
    """Language-model-based OCR text corrector (not yet implemented)."""

    name = "llm_based_normalizer"
    version = "0.0.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config=config)

    def normalize(
        self, ocr_output: OcrOutput, run_id: str | None = None
    ) -> NormalizedText:
        raise NotImplementedError(
            "LLM-based normalization is planned for a later iteration. "
            "Use RuleBasedNormalizer for now."
        )
