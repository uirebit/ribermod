"""Pipeline configuration loaded from YAML.

A ``PipelineConfig`` specifies, for each of the four pipeline stages, which
implementation to instantiate and what configuration to pass to it.
Implementations are identified by a string key registered in the central
``REGISTRY`` below.

Example YAML::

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

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ribermod.ingestion.base import Ingester
from ribermod.ingestion.image_ingester import ImageIngester
from ribermod.ingestion.pdf_ingester import PdfIngester
from ribermod.normalization.base import Normalizer
from ribermod.normalization.llm_based import LlmBasedNormalizer
from ribermod.normalization.rule_based import RuleBasedNormalizer
from ribermod.ocr.base import OcrEngine
from ribermod.ocr.easyocr_engine import EasyOcrEngine
from ribermod.ocr.paddleocr_engine import PaddleOcrEngine
from ribermod.ocr.tesseract_engine import TesseractEngine
from ribermod.semantic.base import SemanticAnalyzer
from ribermod.semantic.llm_extractor import LlmExtractor
from ribermod.semantic.regex_extractor import RegexExtractor
from ribermod.semantic.spacy_ner import SpacyNerExtractor
from ribermod.semantic.transformers_ner import TransformersNerExtractor


# Central registry of available implementations per stage. Adding a new
# module = one new entry here and one import above.
REGISTRY: dict[str, dict[str, type]] = {
    "ingestion": {
        "image_ingester": ImageIngester,
        "pdf_ingester": PdfIngester,
    },
    "ocr": {
        "tesseract": TesseractEngine,
        "easyocr": EasyOcrEngine,
        "paddleocr": PaddleOcrEngine,
    },
    "normalization": {
        "rule_based": RuleBasedNormalizer,
        "llm_based": LlmBasedNormalizer,
    },
    "semantic": {
        "regex_extractor": RegexExtractor,
        "spacy_ner": SpacyNerExtractor,
        "transformers_ner": TransformersNerExtractor,
        "llm_extractor": LlmExtractor,
    },
}


@dataclass(frozen=True)
class StageSpec:
    """Specification of which implementation runs at a given stage."""

    type: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineConfig:
    """Specification of a full pipeline run."""

    ingestion: StageSpec
    ocr: StageSpec
    normalization: StageSpec
    semantic: StageSpec

    @classmethod
    def from_yaml(cls, path: Path) -> PipelineConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if "pipeline" not in raw:
            raise ValueError(f"YAML {path} must contain a top-level 'pipeline' key")
        p = raw["pipeline"]
        return cls(
            ingestion=StageSpec(**p["ingestion"]),
            ocr=StageSpec(**p["ocr"]),
            normalization=StageSpec(**p["normalization"]),
            semantic=StageSpec(**p["semantic"]),
        )

    def build_ingester(self) -> Ingester:
        return _instantiate("ingestion", self.ingestion, Ingester)

    def build_ocr(self) -> OcrEngine:
        return _instantiate("ocr", self.ocr, OcrEngine)

    def build_normalizer(self) -> Normalizer:
        return _instantiate("normalization", self.normalization, Normalizer)

    def build_analyzer(self) -> SemanticAnalyzer:
        return _instantiate("semantic", self.semantic, SemanticAnalyzer)


def _instantiate(stage: str, spec: StageSpec, expected_base: type) -> Any:
    stage_registry = REGISTRY[stage]
    if spec.type not in stage_registry:
        available = ", ".join(sorted(stage_registry))
        raise ValueError(
            f"Unknown {stage} type {spec.type!r}. Available: {available}"
        )
    cls = stage_registry[spec.type]
    if not issubclass(cls, expected_base):
        raise TypeError(  # pragma: no cover
            f"{cls.__name__} is not a subclass of {expected_base.__name__}"
        )
    return cls(config=spec.config)
