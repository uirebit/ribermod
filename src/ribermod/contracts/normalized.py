"""Pydantic models for the normalization stage contract."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict

from ribermod.contracts.ocr import BBox


SegmentType = Literal["line", "paragraph", "header", "footer", "table_row"]


class Segment(BaseModel):
    """A text unit larger than a word, useful for downstream semantic analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    segment_type: SegmentType
    original_bbox: BBox | None = Field(
        default=None, description="Bounding box inherited from OCR, if available"
    )
    avg_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Average OCR confidence for the words composing this segment",
    )
    corrections_applied: list[str] = Field(
        default_factory=list,
        description="Transformations applied, e.g. ['spellcheck', 'whitespace_fix']",
    )


class NormalizedPage(BaseModel):
    """Normalized text output for a single page."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_number: int = Field(..., ge=1)
    normalized_text: str
    segments: list[Segment] = Field(default_factory=list)


class NormalizationMetadata(BaseModel):
    """Metadata describing the normalization run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    normalizer_name: str
    normalizer_version: str
    normalizer_config: dict[str, Any] = Field(default_factory=dict)
    processed_at: datetime
    run_id: str | None = None


class NormalizedText(BaseModel):
    """Output of the normalization stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str
    pages: list[NormalizedPage] = Field(..., min_length=1)
    metadata: NormalizationMetadata
