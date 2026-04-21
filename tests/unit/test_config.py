"""Tests for the YAML pipeline configuration loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from ribermod.config.pipeline_config import PipelineConfig, REGISTRY
from ribermod.ingestion.image_ingester import ImageIngester
from ribermod.normalization.rule_based import RuleBasedNormalizer
from ribermod.semantic.regex_extractor import RegexExtractor


BASELINE_YAML = """
pipeline:
  ingestion:
    type: image_ingester
  ocr:
    type: tesseract
    config:
      lang: eng
      oem: 3
      psm: 6
  normalization:
    type: rule_based
    config:
      whitespace_fix: true
  semantic:
    type: regex_extractor
"""


def test_registry_contains_expected_keys() -> None:
    assert "image_ingester" in REGISTRY["ingestion"]
    assert "tesseract" in REGISTRY["ocr"]
    assert "easyocr" in REGISTRY["ocr"]
    assert "rule_based" in REGISTRY["normalization"]
    assert "regex_extractor" in REGISTRY["semantic"]
    assert "spacy_ner" in REGISTRY["semantic"]


def test_from_yaml_parses_baseline(tmp_path: Path) -> None:
    yaml_path = tmp_path / "baseline.yaml"
    yaml_path.write_text(BASELINE_YAML, encoding="utf-8")

    cfg = PipelineConfig.from_yaml(yaml_path)

    assert cfg.ingestion.type == "image_ingester"
    assert cfg.ocr.type == "tesseract"
    assert cfg.ocr.config == {"lang": "eng", "oem": 3, "psm": 6}
    assert cfg.normalization.type == "rule_based"
    assert cfg.semantic.type == "regex_extractor"


def test_build_instantiates_correct_classes(tmp_path: Path) -> None:
    yaml_path = tmp_path / "baseline.yaml"
    yaml_path.write_text(BASELINE_YAML, encoding="utf-8")
    cfg = PipelineConfig.from_yaml(yaml_path)

    assert isinstance(cfg.build_ingester(), ImageIngester)
    assert isinstance(cfg.build_normalizer(), RuleBasedNormalizer)
    assert isinstance(cfg.build_analyzer(), RegexExtractor)
    # OCR engine construction does not require pytesseract at __init__ time
    ocr = cfg.build_ocr()
    assert ocr.name == "tesseract"


def test_unknown_type_raises(tmp_path: Path) -> None:
    bad = """
pipeline:
  ingestion:
    type: image_ingester
  ocr:
    type: nonexistent_engine
  normalization:
    type: rule_based
  semantic:
    type: regex_extractor
"""
    yaml_path = tmp_path / "bad.yaml"
    yaml_path.write_text(bad, encoding="utf-8")
    cfg = PipelineConfig.from_yaml(yaml_path)
    with pytest.raises(ValueError, match="Unknown ocr type"):
        cfg.build_ocr()


def test_missing_pipeline_key_raises(tmp_path: Path) -> None:
    yaml_path = tmp_path / "missing.yaml"
    yaml_path.write_text("other: value\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pipeline"):
        PipelineConfig.from_yaml(yaml_path)
