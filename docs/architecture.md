# Architecture

This document describes the internal architecture of `ribermod`, the module boundaries, the inter-module contracts, and the rationale behind the main design decisions. It is the technical companion to the thesis and should be the first stop for anyone extending or evaluating the system.

## 1. Overview

The system is a four-stage pipeline for processing unstructured documentation:

```
[Ingestion] ─► [OCR] ─► [Normalization] ─► [Semantic Analysis]
```

Each stage is a Python subpackage under `src/ribermod/` and exposes an **abstract base class** (`base.py`) that defines the stage's interface. Concrete implementations subclass the base and are registered in `src/ribermod/config/pipeline_config.py` so they can be selected by name from a YAML configuration.

Between stages, data flows as **Pydantic-validated JSON documents** that match a JSON Schema published in `docs/schemas/`. Every stage reads exactly one contract and writes exactly one contract.

## 2. Why modular

Three classical principles of software engineering motivate the design and are each invoked at a specific place in the codebase:

| Principle | Source | Materialized in |
|---|---|---|
| Information hiding | Parnas (1972) | Abstract base classes + `config` dict hide engine-specific details |
| Pipes and filters | Hohpe & Woolf (2003) | Orchestrator + JSON intermediate files |
| ML technical debt mitigation | Sculley et al. (2015) | Versioned contracts + per-stage metrics + explicit configuration |

## 3. Inter-module contracts

Each contract has two artifacts kept in sync:

- `docs/schemas/<name>.schema.json` — JSON Schema (Draft-07) for on-disk validation
- `src/ribermod/contracts/<name>.py` — Pydantic model for in-memory validation

Pydantic models are marked **frozen** so that once an intermediate document leaves its producing stage, downstream stages cannot accidentally mutate it.

### 3.1 `IngestedDocument` (Ingestion → OCR)

Describes a document that has been loaded and split into pages, each page being available as an image ready for OCR. For PDFs with a native text layer, the text is preserved under `extracted_text_native` so the OCR stage can bypass OCR entirely.

### 3.2 `OcrOutput` (OCR → Normalization)

Per-page text with word-level bounding boxes and **confidence scores normalized to [0, 1]**. The normalization is the single point where engine-specific confidence scales (Tesseract's 0–100, EasyOCR's 0–1) are reconciled, so downstream stages stay engine-agnostic.

### 3.3 `NormalizedText` (Normalization → Semantic)

Cleaned text grouped into **segments** (lines, paragraphs, headers). Each segment records:

- `original_bbox`: preserved from OCR for positional heuristics
- `avg_confidence`: aggregated OCR confidence for the words in the segment
- `corrections_applied`: auditable list of transformations (e.g. `['whitespace_fix', 'spellcheck']`) — this field is the lever used by the ablation study to turn individual corrections on and off.

### 3.4 `SemanticOutput` (Semantic → end)

A dictionary of `extracted_fields`, each with a `value`, a `confidence` in [0, 1], the list of `source_segments` that supported it, and the `extraction_method` (`regex`, `ner`, `llm`, `heuristic`). Different fields in the same document may use different extraction methods — the method is recorded per field, not per analyzer run.

## 4. Orchestration

`PipelineOrchestrator` in `src/ribermod/orchestrator.py` runs the four stages sequentially and writes every intermediate output to `data/intermediate/<run_id>/<stage>/<document_id>.json`. This enables three practical properties:

1. **Auditability** — any intermediate artifact is directly inspectable
2. **Stage isolation** — `scripts/run_single_module.py` can re-execute any stage using a previously persisted input
3. **Partial re-runs** — during development, only the changed stages need re-execution

## 5. Configuration

A run is fully specified by a YAML under `configs/`. Example:

```yaml
pipeline:
  ingestion:
    type: image_ingester
  ocr:
    type: tesseract
    config:
      oem: 3
      psm: 6
  normalization:
    type: rule_based
    config:
      whitespace_fix: true
  semantic:
    type: regex_extractor
```

Adding a new implementation to the registry is the only change needed to make it available from YAML. See `pipeline_config.py` for the central `REGISTRY` dict.

## 6. Evaluation

Two metric families live under `src/ribermod/metrics/`:

- **OCR metrics** (`ocr_metrics.py`): CER and WER, computed via Levenshtein distance; per-document and per-corpus.
- **Semantic metrics** (`semantic_metrics.py`): precision / recall / F1 per field, with configurable matching (`exact_match`, `normalized_match`, `numeric_match`, `fuzzy_match` for noisy long strings, `date_match` for format-tolerant date comparison). `macro_f1` aggregates across fields without weighting.

The ablation study (`scripts/run_ablation_study.py`) runs every passed configuration over the SROIE split, scores each one (corpus CER/WER against `box/` ground truth; per-field precision/recall/F1 against `key/` ground truth), and writes a per-config JSON summary plus a consolidated `ablation_results.csv`.

## 7. Extending the pipeline

To add, for example, a new OCR engine:

1. Create `src/ribermod/ocr/my_engine.py` with a class inheriting from `OcrEngine` and implementing `.process()`.
2. Register it in `REGISTRY["ocr"]` inside `pipeline_config.py`.
3. Reference it from a YAML under `type: my_engine`.

The rest of the pipeline does not need to change. This is the property the modularity is designed to buy.

## 8. Testing strategy

- **Unit tests** (`tests/unit/`) validate each module in isolation with synthetic inputs that respect the contracts. They do not require external binaries (Tesseract, spaCy models, etc.).
- **Integration test** (`tests/integration/test_pipeline_end_to_end.py`) exercises the full orchestrator with a `FakeOcrEngine` that returns a fixed output, verifying the wiring and the JSON persistence.
- **Acceptance tests** (future): full SROIE runs with real engines under CI, reported in the TFM's Chapter 4.
