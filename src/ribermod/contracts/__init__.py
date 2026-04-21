"""Pydantic models for inter-module contracts.

Each model corresponds to a JSON schema in ``docs/schemas/`` and represents
the output of one pipeline stage. Models are immutable (frozen) to prevent
accidental mutation between stages.
"""

from ribermod.contracts.ingested import (
    IngestedDocument,
    IngestionMetadata,
    Page,
)
from ribermod.contracts.normalized import (
    NormalizationMetadata,
    NormalizedPage,
    NormalizedText,
    Segment,
    SegmentType,
)
from ribermod.contracts.ocr import (
    BBox,
    OcrEngineName,
    OcrMetadata,
    OcrOutput,
    OcrPage,
    Word,
)
from ribermod.contracts.semantic import (
    Entity,
    ExtractedField,
    ExtractionMethod,
    SemanticMetadata,
    SemanticOutput,
)

__all__ = [
    # Ingestion
    "IngestedDocument",
    "IngestionMetadata",
    "Page",
    # OCR
    "BBox",
    "OcrEngineName",
    "OcrMetadata",
    "OcrOutput",
    "OcrPage",
    "Word",
    # Normalization
    "NormalizationMetadata",
    "NormalizedPage",
    "NormalizedText",
    "Segment",
    "SegmentType",
    # Semantic
    "Entity",
    "ExtractedField",
    "ExtractionMethod",
    "SemanticMetadata",
    "SemanticOutput",
]
