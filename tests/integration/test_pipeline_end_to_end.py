"""End-to-end pipeline integration test using stub implementations.

This test skips stages that require external binaries (Tesseract, EasyOCR models)
by monkey-patching the OCR stage with a fake engine. The goal is to verify
that the orchestrator correctly wires the four stages together and persists
all intermediate outputs.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from ribermod.config.pipeline_config import PipelineConfig, StageSpec
from ribermod.contracts import (
    BBox,
    IngestedDocument,
    OcrMetadata,
    OcrOutput,
    OcrPage,
    Word,
)
from ribermod.ocr.base import OcrEngine
from ribermod.orchestrator import PipelineOrchestrator


class FakeOcrEngine(OcrEngine):
    """Returns a deterministic fixed OCR output, for integration testing."""

    name = "fake_ocr"
    version = "0.0.0"

    def process(
        self, document: IngestedDocument, run_id: str | None = None
    ) -> OcrOutput:
        words = [
            Word(
                text="ACME",
                bbox=BBox(x0=0, y0=0, x1=50, y1=20),
                confidence=0.95,
                line_id=1,
            ),
            Word(
                text="CORP",
                bbox=BBox(x0=55, y0=0, x1=100, y1=20),
                confidence=0.93,
                line_id=1,
            ),
            Word(
                text="TOTAL",
                bbox=BBox(x0=0, y0=30, x1=50, y1=50),
                confidence=0.9,
                line_id=2,
            ),
            Word(
                text="45.90",
                bbox=BBox(x0=55, y0=30, x1=110, y1=50),
                confidence=0.88,
                line_id=2,
            ),
        ]
        return OcrOutput(
            document_id=document.document_id,
            pages=[
                OcrPage(
                    page_number=1,
                    full_text="ACME CORP\nTOTAL 45.90",
                    words=words,
                )
            ],
            metadata=OcrMetadata(
                engine_name="tesseract",  # pretend to be tesseract for schema
                engine_version="fake-0.0.0",
                processed_at=datetime.now(timezone.utc),
                run_id=run_id,
            ),
        )


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    p = tmp_path / "X00000001.png"
    Image.new("RGB", (400, 300), color="white").save(p)
    return p


@pytest.fixture
def baseline_config() -> PipelineConfig:
    return PipelineConfig(
        ingestion=StageSpec(type="image_ingester", config={}),
        ocr=StageSpec(type="tesseract", config={}),
        normalization=StageSpec(type="rule_based", config={"whitespace_fix": True}),
        semantic=StageSpec(type="regex_extractor", config={}),
    )


def test_pipeline_end_to_end_writes_all_intermediates(
    sample_image: Path,
    baseline_config: PipelineConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Replace build_ocr so we don't need a real Tesseract binary
    monkeypatch.setattr(baseline_config, "__class__", type(baseline_config))

    orch = PipelineOrchestrator(
        config=baseline_config,
        intermediate_dir=tmp_path / "intermediate",
        run_id="run-int-001",
    )
    # Swap the OCR engine for the fake one
    orch.ocr_engine = FakeOcrEngine()

    result = orch.run(sample_image)

    assert result.document_id == "X00000001"
    assert "company" in result.extracted_fields
    assert result.extracted_fields["total"].value == 45.90

    # All four intermediate files must exist
    base = tmp_path / "intermediate" / "run-int-001"
    for stage in ("ingested", "ocr", "normalized", "semantic"):
        p = base / stage / "X00000001.json"
        assert p.exists(), f"missing intermediate for stage {stage}"
        payload = json.loads(p.read_text(encoding="utf-8"))
        assert payload["document_id"] == "X00000001"


def test_orchestrator_works_without_intermediate_dir(
    sample_image: Path, baseline_config: PipelineConfig
) -> None:
    """If no intermediate_dir is given, the pipeline still works in memory."""
    orch = PipelineOrchestrator(config=baseline_config, intermediate_dir=None)
    orch.ocr_engine = FakeOcrEngine()

    result: Any = orch.run(sample_image)
    assert result.document_id == "X00000001"
