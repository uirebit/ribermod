"""Abstract base class for semantic analysis implementations.

A semantic analyzer takes a ``NormalizedText`` and produces a ``SemanticOutput``:
structured fields (for SROIE: company, address, date, total) and optionally
a list of generic named entities.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.semantic import SemanticOutput


class SemanticAnalyzer(ABC):
    """Abstract base class for all semantic analysis strategies."""

    name: str = "abstract_semantic_analyzer"
    version: str = "0.0.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}

    @abstractmethod
    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        """Extract structured fields (and optionally entities) from normalized text.

        Each extracted field must include a confidence in [0, 1] and an
        ``extraction_method`` indicating whether it came from a regex, NER,
        LLM or heuristic rule. Different fields of the same document MAY use
        different extraction methods.
        """
