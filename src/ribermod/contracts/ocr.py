"""Pydantic models for the OCR stage contract."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict


OcrEngineName = Literal["tesseract", "easyocr", "paddleocr"]


class BBox(BaseModel):
    """Axis-aligned bounding box in pixels, origin top-left."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    x0: float = Field(..., ge=0)
    y0: float = Field(..., ge=0)
    x1: float = Field(..., ge=0)
    y1: float = Field(..., ge=0)

    def width(self) -> float:
        return self.x1 - self.x0

    def height(self) -> float:
        return self.y1 - self.y0


class Word(BaseModel):
    """A single word recognized by the OCR engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    bbox: BBox
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Engine confidence normalized to [0,1] for cross-engine comparability",
    )
    line_id: int | None = Field(
        default=None, description="Line grouping identifier within the page"
    )


class OcrPage(BaseModel):
    """OCR output for a single page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(..., ge=1)
    full_text: str = Field(..., description="Full page text in reading order")
    words: list[Word] = Field(default_factory=list)


class OcrMetadata(BaseModel):
    """Metadata describing the OCR run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine_name: OcrEngineName
    engine_version: str
    engine_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Exact engine configuration, e.g. {'oem': 3, 'psm': 6} for Tesseract",
    )
    processed_at: datetime
    processing_time_seconds: float | None = Field(default=None, ge=0.0)
    run_id: str | None = None


class OcrOutput(BaseModel):
    """Output of the OCR stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str
    pages: list[OcrPage] = Field(..., min_length=1)
    metadata: OcrMetadata
