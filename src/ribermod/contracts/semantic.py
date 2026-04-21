"""Pydantic models for the semantic analysis stage contract."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict


ExtractionMethod = Literal["regex", "ner", "llm", "heuristic"]


class ExtractedField(BaseModel):
    """A single structured field extracted from the document.

    For SROIE the expected fields are ``company``, ``address``, ``date``, ``total``.
    ``source_segments`` references the ``NormalizedText`` segment indices that
    support the extracted value, providing end-to-end traceability.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str | float | None = Field(
        default=None, description="Null if the field could not be extracted"
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    source_segments: list[int] = Field(default_factory=list)
    extraction_method: ExtractionMethod


class Entity(BaseModel):
    """A generic named entity (optional, complementary to structured fields)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    label: str = Field(..., description="Entity type: PERSON, ORG, DATE, MONEY, LOC, ...")
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)


class SemanticMetadata(BaseModel):
    """Metadata describing the semantic analysis run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    analyzer_name: str
    analyzer_version: str
    analyzer_config: dict[str, Any] = Field(default_factory=dict)
    processed_at: datetime
    run_id: str | None = None


class SemanticOutput(BaseModel):
    """Output of the semantic analysis stage -- final pipeline output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: str
    extracted_fields: dict[str, ExtractedField] = Field(default_factory=dict)
    entities: list[Entity] = Field(default_factory=list)
    metadata: SemanticMetadata
