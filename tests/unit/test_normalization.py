"""Tests for the rule-based normalizer."""

from __future__ import annotations

from datetime import datetime, timezone

from ribermod.contracts import BBox, OcrMetadata, OcrOutput, OcrPage, Word
from ribermod.normalization.rule_based import RuleBasedNormalizer


NOW = datetime.now(timezone.utc)


def _make_ocr_output(words: list[Word]) -> OcrOutput:
    page = OcrPage(
        page_number=1,
        full_text=" ".join(w.text for w in words),
        words=words,
    )
    return OcrOutput(
        document_id="doc1",
        pages=[page],
        metadata=OcrMetadata(
            engine_name="tesseract",
            engine_version="5.3.0",
            processed_at=NOW,
        ),
    )


def test_groups_words_by_line_id() -> None:
    words = [
        Word(text="Hello", bbox=BBox(x0=0, y0=0, x1=50, y1=20), confidence=0.9, line_id=1),
        Word(text="world", bbox=BBox(x0=55, y0=0, x1=110, y1=20), confidence=0.85, line_id=1),
        Word(text="Foo", bbox=BBox(x0=0, y0=30, x1=30, y1=50), confidence=0.7, line_id=2),
    ]
    normalized = RuleBasedNormalizer().normalize(_make_ocr_output(words))

    assert len(normalized.pages) == 1
    segments = normalized.pages[0].segments
    assert len(segments) == 2
    assert segments[0].text == "Hello world"
    assert segments[1].text == "Foo"


def test_whitespace_fix_is_recorded_when_applied() -> None:
    words = [
        Word(
            text="Hello",
            bbox=BBox(x0=0, y0=0, x1=50, y1=20),
            confidence=0.9,
            line_id=1,
        ),
        Word(
            text="   world",  # extra leading whitespace triggers the fix
            bbox=BBox(x0=55, y0=0, x1=110, y1=20),
            confidence=0.9,
            line_id=1,
        ),
    ]
    normalized = RuleBasedNormalizer().normalize(_make_ocr_output(words))
    seg = normalized.pages[0].segments[0]
    assert seg.text == "Hello world"
    assert "whitespace_fix" in seg.corrections_applied


def test_whitespace_fix_can_be_disabled() -> None:
    words = [
        Word(
            text="Hello   world",
            bbox=BBox(x0=0, y0=0, x1=100, y1=20),
            confidence=0.9,
            line_id=1,
        )
    ]
    normalized = RuleBasedNormalizer(config={"whitespace_fix": False}).normalize(
        _make_ocr_output(words)
    )
    seg = normalized.pages[0].segments[0]
    assert "whitespace_fix" not in seg.corrections_applied


def test_avg_confidence_is_computed() -> None:
    words = [
        Word(
            text="A",
            bbox=BBox(x0=0, y0=0, x1=10, y1=10),
            confidence=1.0,
            line_id=1,
        ),
        Word(
            text="B",
            bbox=BBox(x0=20, y0=0, x1=30, y1=10),
            confidence=0.5,
            line_id=1,
        ),
    ]
    normalized = RuleBasedNormalizer().normalize(_make_ocr_output(words))
    seg = normalized.pages[0].segments[0]
    assert seg.avg_confidence == 0.75


def test_metadata_records_normalizer_identity() -> None:
    normalized = RuleBasedNormalizer().normalize(_make_ocr_output([]))
    assert normalized.metadata.normalizer_name == RuleBasedNormalizer.name
    assert normalized.metadata.normalizer_version == RuleBasedNormalizer.version


def test_currency_normalize_canonicalizes_money() -> None:
    n = RuleBasedNormalizer(config={"currency_normalize": True})
    out, corr = n._normalize_text("TOTAL RM 1,234.50")
    assert out == "TOTAL 1234.50"
    assert "currency_normalize" in corr
    out2, corr2 = n._normalize_text("Item 12,50")
    assert out2 == "Item 12.50"
    assert "currency_normalize" in corr2


def test_currency_normalize_off_by_default() -> None:
    n = RuleBasedNormalizer()
    out, corr = n._normalize_text("TOTAL RM 1,234.50")
    assert out == "TOTAL RM 1,234.50"
    assert "currency_normalize" not in corr


def test_currency_normalize_leaves_comma_dates_alone() -> None:
    n = RuleBasedNormalizer(config={"currency_normalize": True})
    out, corr = n._normalize_text("DATE 01,04,2019")
    assert out == "DATE 01,04,2019"
    assert "currency_normalize" not in corr


def test_ocr_artifact_fix_only_touches_numeric_tokens() -> None:
    n = RuleBasedNormalizer(config={"ocr_artifact_fix": True})
    out, corr = n._normalize_text("DATE O3-l2-2Ol9 *** COPY *** ROC 538358-H")
    assert "03-12-2019" in out  # O->0, l->1 inside the numeric token
    assert "COPY" in out  # no digit -> untouched
    assert "538358-H" in out  # 'H' not confusable -> token left as is
    assert "ocr_artifact_fix" in corr


def test_ocr_artifact_fix_off_by_default() -> None:
    n = RuleBasedNormalizer()
    out, corr = n._normalize_text("O3-l2-2Ol9")
    assert out == "O3-l2-2Ol9"
    assert "ocr_artifact_fix" not in corr
