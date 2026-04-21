"""Tests for the image ingester."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from ribermod.ingestion.image_ingester import ImageIngester


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    img_path = tmp_path / "X00000001.png"
    Image.new("RGB", (640, 480), color="white").save(img_path)
    return img_path


def test_supports_common_image_formats(tmp_path: Path) -> None:
    ingester = ImageIngester()
    assert ingester.supports(tmp_path / "a.jpg")
    assert ingester.supports(tmp_path / "a.JPEG")
    assert ingester.supports(tmp_path / "a.png")
    assert ingester.supports(tmp_path / "a.tiff")
    assert not ingester.supports(tmp_path / "a.pdf")
    assert not ingester.supports(tmp_path / "a.docx")


def test_ingest_produces_valid_contract(sample_image: Path) -> None:
    ingester = ImageIngester()
    doc = ingester.ingest(sample_image, run_id="run-test-001")

    assert doc.document_id == "X00000001"
    assert doc.source_format == "png"
    assert len(doc.pages) == 1
    page = doc.pages[0]
    assert page.width == 640
    assert page.height == 480
    assert page.has_text_layer is False
    assert doc.metadata.ingester_name == "image_ingester"
    assert doc.metadata.run_id == "run-test-001"


def test_ingest_rejects_unsupported_format(tmp_path: Path) -> None:
    ingester = ImageIngester()
    bogus = tmp_path / "f.pdf"
    bogus.write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="does not support"):
        ingester.ingest(bogus)


def test_normalizes_jpeg_extension(tmp_path: Path) -> None:
    img_path = tmp_path / "doc.jpeg"
    Image.new("RGB", (100, 100)).save(img_path)
    doc = ImageIngester().ingest(img_path)
    assert doc.source_format == "jpg"
