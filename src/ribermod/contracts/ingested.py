"""Pydantic models for the ingestion stage contract."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


SourceFormat = Literal["jpg", "jpeg", "png", "pdf", "tiff", "tif"]


class Page(BaseModel):
    """A single page ready for OCR."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(..., ge=1)
    image_path: str = Field(
        ...,
        description="Path to the image ready for OCR (possibly preprocessed)",
    )
    width: int = Field(..., ge=1, description="Width in pixels")
    height: int = Field(..., ge=1, description="Height in pixels")
    has_text_layer: bool = Field(
        default=False,
        description="True if the PDF had an extractable text layer (OCR bypass routing)",
    )
    extracted_text_native: str | None = Field(
        default=None,
        description="Text extracted directly when has_text_layer is True",
    )


class IngestionMetadata(BaseModel):
    """Metadata describing how ingestion was performed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ingester_name: str
    ingester_version: str
    ingested_at: datetime
    preprocessing_applied: list[str] = Field(default_factory=list)
    run_id: str | None = None


class IngestedDocument(BaseModel):
    """Output of the ingestion stage.

    The document has been loaded, format-detected, and each page has been
    rendered to an image ready for OCR. For PDFs with a native text layer,
    the text is preserved for OCR-bypass routing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str = Field(
        ..., description="Unique identifier, e.g. SROIE's X00016469612"
    )
    source_path: str
    source_format: SourceFormat
    pages: list[Page] = Field(..., min_length=1)
    metadata: IngestionMetadata
