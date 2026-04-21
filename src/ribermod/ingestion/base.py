"""Abstract base class for ingestion implementations.

An ingester takes a path to a raw document and produces an ``IngestedDocument``:
the file is identified, its pages are rendered to images ready for OCR, and
relevant preprocessing (deskew, binarize, resize) is optionally applied.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ribermod.contracts.ingested import IngestedDocument


class Ingester(ABC):
    """Abstract base class for all ingestion strategies."""

    # Subclasses must override both of these with their own values.
    name: str = "abstract_ingester"
    version: str = "0.0.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}

    @abstractmethod
    def supports(self, source_path: Path) -> bool:
        """Return True if this ingester can handle the given file."""

    @abstractmethod
    def ingest(self, source_path: Path, run_id: str | None = None) -> IngestedDocument:
        """Load and prepare a document for the OCR stage.

        Parameters
        ----------
        source_path
            Path to the raw document.
        run_id
            Optional pipeline run identifier for traceability.

        Returns
        -------
        IngestedDocument
            Document ready to be consumed by the OCR stage.
        """
