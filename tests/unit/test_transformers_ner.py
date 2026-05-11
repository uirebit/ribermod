"""Tests for the HF Transformers NER extractor.

The transformer model itself is never downloaded here: the deterministic
fallbacks (date, total) need no model, and the model-driven path is exercised
with a fake pipeline so the test stays fast and offline.
"""

from __future__ import annotations

from datetime import datetime, timezone

from ribermod.contracts import (
    NormalizationMetadata,
    NormalizedPage,
    NormalizedText,
    Segment,
)
from ribermod.semantic.transformers_ner import TransformersNerExtractor


NOW = datetime.now(timezone.utc)


def _normalized(text: str) -> NormalizedText:
    segments = [
        Segment(text=line, segment_type="line")
        for line in text.splitlines()
        if line.strip()
    ]
    page = NormalizedPage(page_number=1, normalized_text=text, segments=segments)
    return NormalizedText(
        document_id="doc1",
        pages=[page],
        metadata=NormalizationMetadata(
            normalizer_name="rule_based_normalizer",
            normalizer_version="0.1.0",
            processed_at=NOW,
        ),
    )


def test_metadata_identity() -> None:
    ex = TransformersNerExtractor()
    assert ex.name == "transformers_ner_extractor"
    assert ex.config["model"] == "dslim/bert-base-NER"


def test_deterministic_date_and_total() -> None:
    ex = TransformersNerExtractor()
    assert ex._extract_date("Receipt 01-04-2019").value == "01-04-2019"
    assert ex._extract_date("no date here").value is None
    # subtotal must not win; the real TOTAL line (last) does
    text = "SUB TOTAL 10.00\nTOTAL 45.90"
    assert ex._extract_total(text).value == 45.90
    assert ex._extract_total(text).extraction_method == "heuristic"
    assert ex._extract_total("nothing relevant").value is None


def test_analyze_with_fake_pipeline(monkeypatch) -> None:
    text = "ACME CORP\n12 Market Street\nKuala Lumpur\nTEL 03-1234\nTOTAL 45.90\n01-04-2019"

    class FakePipe:
        def __call__(self, s: str) -> list[dict]:
            org_at = s.index("ACME CORP")
            loc_at = s.index("Kuala Lumpur")
            return [
                {"entity_group": "ORG", "word": "ACME CORP", "score": 0.99,
                 "start": org_at, "end": org_at + len("ACME CORP")},
                {"entity_group": "LOC", "word": "Kuala Lumpur", "score": 0.97,
                 "start": loc_at, "end": loc_at + len("Kuala Lumpur")},
            ]

    ex = TransformersNerExtractor()
    monkeypatch.setattr(ex, "_get_pipe", lambda: FakePipe())

    result = ex.analyze(_normalized(text), run_id="r1")
    assert result.extracted_fields["company"].value == "ACME CORP"
    assert result.extracted_fields["company"].extraction_method == "ner"
    assert result.extracted_fields["company"].confidence > 0.9
    assert "Kuala Lumpur" in str(result.extracted_fields["address"].value)
    assert result.extracted_fields["date"].value == "01-04-2019"
    assert result.extracted_fields["total"].value == 45.90
    assert result.metadata.analyzer_name == "transformers_ner_extractor"
    assert len(result.entities) == 2
