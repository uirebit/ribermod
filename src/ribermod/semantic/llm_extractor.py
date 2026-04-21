"""LLM-based semantic field extractor (placeholder).

Uses a language model (local via transformers, or remote via API) to extract
structured fields from normalized text via prompt engineering. Intended as
an upper-bound alternative to the regex and spaCy NER extractors.

Not implemented in the current iteration -- reserved for future work.
"""

from __future__ import annotations

from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.semantic import SemanticOutput
from ribermod.semantic.base import SemanticAnalyzer


class LlmExtractor(SemanticAnalyzer):
    """Language-model-based field extractor (not yet implemented)."""

    name = "llm_extractor"
    version = "0.0.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config=config)

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        raise NotImplementedError(
            "LLM-based extraction is planned for a later iteration."
        )
