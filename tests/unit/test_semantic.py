"""Tests for the regex-based semantic extractor."""

from __future__ import annotations

from datetime import datetime, timezone

from ribermod.contracts import (
    NormalizationMetadata,
    NormalizedPage,
    NormalizedText,
    Segment,
)
from ribermod.semantic.regex_extractor import RegexExtractor


NOW = datetime.now(timezone.utc)


def _normalized(text: str) -> NormalizedText:
    segments = [
        Segment(text=line, segment_type="line")
        for line in text.splitlines()
        if line.strip()
    ]
    page = NormalizedPage(
        page_number=1, normalized_text=text, segments=segments
    )
    return NormalizedText(
        document_id="doc1",
        pages=[page],
        metadata=NormalizationMetadata(
            normalizer_name="rule_based_normalizer",
            normalizer_version="0.1.0",
            processed_at=NOW,
        ),
    )


def test_extracts_company_from_first_line() -> None:
    text = "ACME CORP SDN BHD\n123 Main Street\nKuala Lumpur\nTOTAL 45.90"
    result = RegexExtractor().analyze(_normalized(text))
    assert result.extracted_fields["company"].value == "ACME CORP SDN BHD"
    assert result.extracted_fields["company"].extraction_method == "heuristic"


def test_extracts_date_in_dmy() -> None:
    text = "Receipt\n01-04-2019\nSome content"
    result = RegexExtractor().analyze(_normalized(text))
    assert result.extracted_fields["date"].value == "01-04-2019"


def test_extracts_date_with_month_name() -> None:
    text = "Receipt\n01 Apr 2019\nSome content"
    result = RegexExtractor().analyze(_normalized(text))
    assert result.extracted_fields["date"].value is not None
    assert "Apr" in str(result.extracted_fields["date"].value)


def test_extracts_total_from_line_with_keyword() -> None:
    text = "Item A 10.00\nItem B 35.90\nTOTAL 45.90"
    result = RegexExtractor().analyze(_normalized(text))
    total = result.extracted_fields["total"]
    assert total.value == 45.90
    assert total.extraction_method == "heuristic"


def test_returns_none_when_total_not_present() -> None:
    text = "Just some\nRandom text\nNo money here"
    result = RegexExtractor().analyze(_normalized(text))
    assert result.extracted_fields["total"].value is None
    assert result.extracted_fields["total"].confidence == 0.0


def test_metadata_is_populated() -> None:
    result = RegexExtractor().analyze(_normalized("X"))
    assert result.metadata.analyzer_name == RegexExtractor.name
    assert result.metadata.analyzer_version == RegexExtractor.version


def test_all_four_sroie_fields_are_always_present() -> None:
    result = RegexExtractor().analyze(_normalized("Sparse\ncontent"))
    assert set(result.extracted_fields.keys()) == {"company", "address", "date", "total"}
