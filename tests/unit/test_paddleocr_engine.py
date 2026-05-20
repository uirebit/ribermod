"""Tests for the PaddleOCR engine adapter.

PaddleOCR itself is mocked so the tests run without paddlepaddle installed.
Verified properties:

* PaddleOCR output is correctly mapped to the ``OcrOutput`` contract;
* the polygon-to-axis-aligned-bbox conversion is correct;
* vertical line clustering produces the expected ``line_id`` grouping and
  reading order;
* engine config and metadata are propagated;
* an empty PaddleOCR result yields an empty (but valid) page rather than
  crashing the orchestrator.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from ribermod.contracts import (
    IngestedDocument,
    IngestionMetadata,
    Page,
)
from ribermod.ocr.paddleocr_engine import PaddleOcrEngine, _quad_to_bbox


NOW = datetime.now(timezone.utc)


def _document(image_path: str) -> IngestedDocument:
    page = Page(
        page_number=1, image_path=image_path, width=800, height=1200
    )
    return IngestedDocument(
        document_id="X00016469612",
        source_path=image_path,
        source_format="png",
        pages=[page],
        metadata=IngestionMetadata(
            ingester_name="image_ingester",
            ingester_version="0.1.0",
            ingested_at=NOW,
        ),
    )


def _paddleocr_detection(
    corners: list[list[float]], text: str, conf: float
) -> list[Any]:
    """Build a single PaddleOCR detection in its native list-of-lists shape."""
    return [corners, (text, conf)]


# ---------------------------------------------------------------------- #
# Quadrilateral to BBox helper
# ---------------------------------------------------------------------- #


def test_quad_to_bbox_axis_aligned_rectangle() -> None:
    bbox = _quad_to_bbox([[10.0, 20.0], [110.0, 20.0], [110.0, 60.0], [10.0, 60.0]])
    assert bbox.x0 == 10.0
    assert bbox.y0 == 20.0
    assert bbox.x1 == 110.0
    assert bbox.y1 == 60.0


def test_quad_to_bbox_rotated_quadrilateral_uses_extrema() -> None:
    # Skewed quadrilateral: top-left=(10,20), top-right=(108,25), etc.
    bbox = _quad_to_bbox([[10.0, 20.0], [108.0, 25.0], [110.0, 60.0], [12.0, 58.0]])
    assert bbox.x0 == 10.0
    assert bbox.y0 == 20.0
    assert bbox.x1 == 110.0
    assert bbox.y1 == 60.0


# ---------------------------------------------------------------------- #
# Full process()
# ---------------------------------------------------------------------- #


def _patched_paddle(
    monkeypatch: pytest.MonkeyPatch, detections: list[Any]
) -> MagicMock:
    """Patch PaddleOCR so the adapter receives a deterministic detection set."""
    fake_ocr_instance = MagicMock()
    # PaddleOCR.ocr returns [[ [corners, (text, conf)], ... ]] for a single image
    fake_ocr_instance.ocr.return_value = [detections]

    fake_class = MagicMock(return_value=fake_ocr_instance)
    monkeypatch.setattr(
        "ribermod.ocr.paddleocr_engine.PaddleOcrEngine._get_ocr",
        lambda self: fake_ocr_instance,
    )
    return fake_ocr_instance


def test_process_maps_detections_to_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two words on the same horizontal line, one below them
    detections = [
        _paddleocr_detection(
            [[10.0, 20.0], [110.0, 20.0], [110.0, 50.0], [10.0, 50.0]],
            "ACME",
            0.99,
        ),
        _paddleocr_detection(
            [[120.0, 22.0], [200.0, 22.0], [200.0, 48.0], [120.0, 48.0]],
            "CORP",
            0.97,
        ),
        _paddleocr_detection(
            [[10.0, 80.0], [200.0, 80.0], [200.0, 110.0], [10.0, 110.0]],
            "Receipt",
            0.95,
        ),
    ]
    _patched_paddle(monkeypatch, detections)

    image_path = tmp_path / "fake.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")  # minimal placeholder
    engine = PaddleOcrEngine()
    result = engine.process(_document(str(image_path)))

    assert result.document_id == "X00016469612"
    assert len(result.pages) == 1

    page = result.pages[0]
    assert page.page_number == 1
    assert len(page.words) == 3

    # Confidence range
    for w in page.words:
        assert 0.0 <= w.confidence <= 1.0

    # Reading order: ACME, CORP on line 1; Receipt on line 2
    line_ids = [w.line_id for w in page.words]
    assert line_ids == [1, 1, 2]
    texts = [w.text for w in page.words]
    assert texts == ["ACME", "CORP", "Receipt"]
    assert page.full_text == "ACME CORP\nReceipt"


def test_process_handles_empty_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_ocr_instance = MagicMock()
    fake_ocr_instance.ocr.return_value = [None]  # PaddleOCR returns [None] for blank pages
    monkeypatch.setattr(
        "ribermod.ocr.paddleocr_engine.PaddleOcrEngine._get_ocr",
        lambda self: fake_ocr_instance,
    )

    image_path = tmp_path / "blank.png"
    image_path.write_bytes(b"")
    engine = PaddleOcrEngine()
    result = engine.process(_document(str(image_path)))

    page = result.pages[0]
    assert page.words == []
    assert page.full_text == ""


def test_engine_metadata_is_populated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patched_paddle(monkeypatch, [])

    image_path = tmp_path / "fake.png"
    image_path.write_bytes(b"")
    engine = PaddleOcrEngine(config={"lang": "en", "use_gpu": False})
    result = engine.process(_document(str(image_path)))

    assert result.metadata.engine_name == "paddleocr"
    assert "lang" in result.metadata.engine_config
    assert result.metadata.engine_config["lang"] == "en"


def test_skips_empty_text_detections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detections = [
        _paddleocr_detection(
            [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], "", 0.5
        ),
        _paddleocr_detection(
            [[20.0, 0.0], [40.0, 0.0], [40.0, 10.0], [20.0, 10.0]], "OK", 0.9
        ),
    ]
    _patched_paddle(monkeypatch, detections)

    image_path = tmp_path / "fake.png"
    image_path.write_bytes(b"")
    engine = PaddleOcrEngine()
    result = engine.process(_document(str(image_path)))

    assert [w.text for w in result.pages[0].words] == ["OK"]
