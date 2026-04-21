"""Abstract base class for OCR engine implementations.

An OCR engine takes an ``IngestedDocument`` and produces an ``OcrOutput``:
for each page, the full text and a list of recognized words with bounding
boxes and confidence scores normalized to [0, 1].
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ribermod.contracts.ingested import IngestedDocument
from ribermod.contracts.ocr import OcrOutput


class OcrEngine(ABC):
    """Abstract base class for all OCR engine adapters."""

    # Subclasses must override with their engine identifier and version.
    name: str = "abstract_ocr_engine"
    version: str = "0.0.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}

    @abstractmethod
    def process(
        self, document: IngestedDocument, run_id: str | None = None
    ) -> OcrOutput:
        """Run OCR on all pages of the document.

        Implementations must normalize engine-specific confidence scales to
        the [0, 1] range so that downstream stages remain engine-agnostic.
        """
