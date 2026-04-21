"""End-to-end pipeline orchestrator.

The orchestrator wires the four stages together and persists the
intermediate output of each stage to disk as JSON. This makes the pipeline:

* **Auditable**: each stage's exact output is inspectable after the run.
* **Resumable**: any stage can be re-run on its previously persisted input
  without re-executing the earlier stages.
* **Modular**: each stage consumes the previous stage's output only through
  the Pydantic contract, never through in-memory Python objects of
  implementation-specific types.

This is the practical materialization of the "pipes and filters" pattern
(Hohpe & Woolf, 2003) adopted in the thesis.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import structlog

from ribermod.config.pipeline_config import PipelineConfig
from ribermod.contracts import (
    IngestedDocument,
    NormalizedText,
    OcrOutput,
    SemanticOutput,
)


logger = structlog.get_logger(__name__)


class PipelineOrchestrator:
    """Runs the full pipeline for a single document, persisting intermediates."""

    def __init__(
        self,
        config: PipelineConfig,
        intermediate_dir: Path | None = None,
        run_id: str | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.intermediate_dir = intermediate_dir
        if self.intermediate_dir:
            for stage in ("ingested", "ocr", "normalized", "semantic"):
                (self.intermediate_dir / self.run_id / stage).mkdir(
                    parents=True, exist_ok=True
                )

        # Instantiate implementations up front so config errors fail fast
        self.ingester = config.build_ingester()
        self.ocr_engine = config.build_ocr()
        self.normalizer = config.build_normalizer()
        self.analyzer = config.build_analyzer()

    def _dump(self, stage_dir: str, doc_id: str, model: Any) -> None:
        if not self.intermediate_dir:
            return
        out_path = (
            self.intermediate_dir / self.run_id / stage_dir / f"{doc_id}.json"
        )
        payload = model.model_dump(mode="json")
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def run(self, source_path: Path) -> SemanticOutput:
        """Execute all four stages end-to-end for one document."""
        log = logger.bind(run_id=self.run_id, source=str(source_path))
        log.info("pipeline_start")

        log.info("stage_start", stage="ingestion")
        ingested: IngestedDocument = self.ingester.ingest(
            source_path, run_id=self.run_id
        )
        self._dump("ingested", ingested.document_id, ingested)
        log.info("stage_done", stage="ingestion", document_id=ingested.document_id)

        log.info("stage_start", stage="ocr")
        ocr_output: OcrOutput = self.ocr_engine.process(
            ingested, run_id=self.run_id
        )
        self._dump("ocr", ocr_output.document_id, ocr_output)
        log.info(
            "stage_done",
            stage="ocr",
            engine=ocr_output.metadata.engine_name,
            words=sum(len(p.words) for p in ocr_output.pages),
        )

        log.info("stage_start", stage="normalization")
        normalized: NormalizedText = self.normalizer.normalize(
            ocr_output, run_id=self.run_id
        )
        self._dump("normalized", normalized.document_id, normalized)
        log.info("stage_done", stage="normalization")

        log.info("stage_start", stage="semantic")
        semantic: SemanticOutput = self.analyzer.analyze(
            normalized, run_id=self.run_id
        )
        self._dump("semantic", semantic.document_id, semantic)
        log.info(
            "stage_done",
            stage="semantic",
            fields=list(semantic.extracted_fields.keys()),
        )

        log.info("pipeline_done")
        return semantic
