"""Ingester for single-image documents (JPG, PNG, TIFF).

This is the baseline ingester for datasets like SROIE, where each document
is a single scanned image without PDF wrapping. It simply reads the image,
records its dimensions, and wraps it in an :class:`IngestedDocument`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from ribermod.contracts.ingested import IngestedDocument, IngestionMetadata, Page
from ribermod.ingestion.base import Ingester


SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
)


class ImageIngester(Ingester):
    """Load single-image documents. The image is used as-is (no preprocessing)."""

    name = "image_ingester"
    version = "0.1.0"

    def supports(self, source_path: Path) -> bool:
        return source_path.suffix.lower() in SUPPORTED_EXTENSIONS

    def ingest(self, source_path: Path, run_id: str | None = None) -> IngestedDocument:
        if not self.supports(source_path):
            raise ValueError(
                f"{self.name} does not support format {source_path.suffix!r}"
            )

        with Image.open(source_path) as img:
            width, height = img.size

        # source_format normalization: jpeg -> jpg, tiff -> tif
        ext = source_path.suffix.lower().lstrip(".")
        source_format: Any = {"jpeg": "jpg", "tiff": "tif"}.get(ext, ext)

        page = Page(
            page_number=1,
            image_path=str(source_path.resolve()),
            width=width,
            height=height,
            has_text_layer=False,
            extracted_text_native=None,
        )

        metadata = IngestionMetadata(
            ingester_name=self.name,
            ingester_version=self.version,
            ingested_at=datetime.now(timezone.utc),
            preprocessing_applied=[],
            run_id=run_id,
        )

        return IngestedDocument(
            document_id=source_path.stem,
            source_path=str(source_path.resolve()),
            source_format=source_format,
            pages=[page],
            metadata=metadata,
        )
