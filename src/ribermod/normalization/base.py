"""Abstract base class for text normalization implementations.

A normalizer takes an ``OcrOutput`` and produces a ``NormalizedText``: the
raw OCR output is cleaned, corrected and homogenized, and grouped into
segments (lines, paragraphs) that are easier to consume by the semantic
analysis stage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.ocr import OcrOutput


class Normalizer(ABC):
    """Abstract base class for all normalization strategies."""

    name: str = "abstract_normalizer"
    version: str = "0.0.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}

    @abstractmethod
    def normalize(
        self, ocr_output: OcrOutput, run_id: str | None = None
    ) -> NormalizedText:
        """Clean and homogenize OCR text.

        Implementations should record in each segment's ``corrections_applied``
        the list of transformations performed (e.g. ``['spellcheck',
        'whitespace_fix']``) so the ablation study can isolate their effect.
        """
