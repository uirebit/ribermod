"""Tests for the Pydantic contract models."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from ribermod.contracts import (
    BBox,
    ExtractedField,
    IngestedDocument,
    IngestionMetadata,
    NormalizationMetadata,
    NormalizedPage,
    NormalizedText,
    OcrMetadata,
    OcrOutput,
    OcrPage,
    Page,
    Segment,
    SemanticMetadata,
    SemanticOutput,
    Word,
)


NOW = datetime.now(timezone.utc)


def test_bbox_width_and_height() -> None:
    bbox = BBox(x0=10, y0=20, x1=110, y1=70)
    assert bbox.width() == 100
    assert bbox.height() == 50


def test_word_confidence_must_be_in_unit_interval() -> None:
    bbox = BBox(x0=0, y0=0, x1=1, y1=1)
    with pytest.raises(ValidationError):
        Word(text="hi", bbox=bbox, confidence=1.5)
    with pytest.raises(ValidationError):
        Word(text="hi", bbox=bbox, confidence=-0.1)


def test_ingested_document_requires_at_least_one_page() -> None:
    metadata = IngestionMetadata(
        ingester_name="image_ingester",
        ingester_version="0.1.0",
        ingested_at=NOW,
    )
    with pytest.raises(ValidationError):
        IngestedDocument(
            document_id="doc1",
            source_path="/tmp/doc1.png",
            source_format="png",
            pages=[],
            metadata=metadata,
        )


def test_ingested_document_minimal() -> None:
    page = Page(page_number=1, image_path="/tmp/doc1.png", width=800, height=1200)
    metadata = IngestionMetadata(
        ingester_name="image_ingester",
        ingester_version="0.1.0",
        ingested_at=NOW,
    )
    doc = IngestedDocument(
        document_id="doc1",
        source_path="/tmp/doc1.png",
        source_format="png",
        pages=[page],
        metadata=metadata,
    )
    assert doc.document_id == "doc1"
    assert doc.pages[0].width == 800


def test_contracts_are_immutable() -> None:
    bbox = BBox(x0=0, y0=0, x1=1, y1=1)
    with pytest.raises(ValidationError):
        bbox.x0 = 5  # type: ignore[misc]


def test_segment_type_enum_is_enforced() -> None:
    with pytest.raises(ValidationError):
        Segment(text="foo", segment_type="title")  # type: ignore[arg-type]


def test_extracted_field_allows_none_value() -> None:
    field = ExtractedField(value=None, confidence=0.0, extraction_method="regex")
    assert field.value is None


def test_ocr_output_roundtrip_to_json() -> None:
    bbox = BBox(x0=0, y0=0, x1=10, y1=20)
    word = Word(text="hello", bbox=bbox, confidence=0.9)
    page = OcrPage(page_number=1, full_text="hello", words=[word])
    metadata = OcrMetadata(
        engine_name="tesseract",
        engine_version="5.3.0",
        processed_at=NOW,
    )
    ocr = OcrOutput(document_id="doc1", pages=[page], metadata=metadata)

    as_json = ocr.model_dump_json()
    restored = OcrOutput.model_validate_json(as_json)
    assert restored == ocr


def test_normalized_text_roundtrip() -> None:
    segment = Segment(text="line one", segment_type="line", avg_confidence=0.85)
    page = NormalizedPage(
        page_number=1, normalized_text="line one", segments=[segment]
    )
    metadata = NormalizationMetadata(
        normalizer_name="rule_based_normalizer",
        normalizer_version="0.1.0",
        processed_at=NOW,
    )
    normalized = NormalizedText(document_id="doc1", pages=[page], metadata=metadata)
    restored = NormalizedText.model_validate_json(normalized.model_dump_json())
    assert restored == normalized


def test_semantic_output_roundtrip() -> None:
    field = ExtractedField(
        value="Acme Corp", confidence=0.8, extraction_method="heuristic"
    )
    metadata = SemanticMetadata(
        analyzer_name="regex_extractor",
        analyzer_version="0.1.0",
        processed_at=NOW,
    )
    semantic = SemanticOutput(
        document_id="doc1",
        extracted_fields={"company": field},
        metadata=metadata,
    )
    restored = SemanticOutput.model_validate_json(semantic.model_dump_json())
    assert restored == semantic
