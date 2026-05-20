# ribermod

**Modular pipeline for extraction and analysis of unstructured documentation using OCR and NLP.**

Reference implementation accompanying the Master's Thesis *"Arquitectura modular para extracción y análisis de documentación mediante OCR y PLN"* (Universidad Internacional de La Rioja, 2026).

## Overview

`ribermod` implements a modular, decoupled pipeline of four independent stages for processing unstructured documentation (scanned receipts, invoices, administrative documents):

```
[Ingestion] → [OCR] → [Normalization] → [Semantic Analysis]
```

Each stage exposes a stable JSON interface (Pydantic-validated), allowing any implementation to be swapped without touching the rest of the pipeline. The design is grounded in three classical principles of software engineering:

- **Information hiding** (Parnas, 1972): each module encapsulates a design decision likely to change (OCR engine, normalization rules, extraction technique).
- **Pipes and filters** (Hohpe & Woolf, 2003): stages communicate through standardized intermediate representations on disk.
- **ML-specific technical debt mitigation** (Sculley et al., 2015): versioned interface contracts, per-stage metrics, explicit configuration.

## Installation

```bash
# Core (no OCR engines, no NLP models)
pip install -e .

# With a specific OCR engine
pip install -e ".[tesseract]"
pip install -e ".[easyocr]"
pip install -e ".[paddleocr]"

# With an NLP-based semantic extractor
pip install -e ".[spacy]"        && python -m spacy download en_core_web_sm
pip install -e ".[transformers]" # model downloaded on first run

# With the LLM-based semantic extractor (OpenAI / Anthropic / Mistral)
pip install -e ".[llm]"
export RIBERMOD_LLM_API_KEY="sk-..."   # provider-specific key

# With everything for development
pip install -e ".[all]"
```

Tesseract binary must be installed at system level:

```bash
# Debian/Ubuntu
sudo apt install tesseract-ocr tesseract-ocr-eng

# macOS
brew install tesseract
```

## Quick start

```bash
# Get the SROIE dataset into the expected layout (data/sroie/{train,test}/{img,key,box})
python scripts/hf_to_sroie_layout.py --dest data/sroie --download
# (or: python scripts/download_sroie.py --source /path/to/local/sroie)

# Run the baseline pipeline on a single document
ribermod run --config configs/baseline.yaml --input data/sroie/test/img/0000.jpg

# Quick batch evaluation on the first N documents (per-field table + macro F1)
python scripts/quick_eval.py --config configs/baseline.yaml --limit 50

# Full ablation study: CER/WER + per-field precision/recall/F1, per config, into a CSV
python scripts/run_ablation_study.py \
    --configs configs/baseline.yaml configs/ablation/*.yaml \
    --split test \
    --output-dir results/runs/ablation_2026_04_21/

# Extended ablation including PaddleOCR and LLM-based extractor:
export RIBERMOD_LLM_API_KEY="sk-..."   # only needed for *_llm configs
python scripts/run_ablation_study.py \
    --configs \
        configs/baseline.yaml \
        configs/paddleocr_baseline.yaml \
        configs/easyocr_baseline.yaml \
        configs/tesseract_spacy.yaml \
        configs/tesseract_transformers.yaml \
        configs/tesseract_llm.yaml \
        configs/easyocr_spacy.yaml \
        configs/easyocr_transformers.yaml \
        configs/easyocr_llm.yaml \
        configs/paddleocr_spacy.yaml \
        configs/paddleocr_transformers.yaml \
        configs/paddleocr_llm.yaml \
        configs/ablation/*.yaml \
        configs/strong.yaml \
    --split test \
    --output-dir results/runs/ablation_extended/
```

## Repository structure

```
src/ribermod/            -- package source
  contracts/             -- Pydantic models for inter-module JSON contracts
  ingestion/             -- stage 1: document loading and preprocessing
  ocr/                   -- stage 2: text extraction engines (Tesseract, EasyOCR, ...)
  normalization/         -- stage 3: text cleaning and homogenization
  semantic/              -- stage 4: field extraction (regex, spaCy NER, Transformers NER; LLM reserved)
  metrics/               -- CER, WER, precision, recall, F1 per field
  config/                -- YAML configuration loading
  orchestrator.py        -- end-to-end pipeline execution
  cli.py                 -- command line interface

docs/
  architecture.md        -- detailed architecture and interface specs
  adr/                   -- Architecture Decision Records
  schemas/               -- JSON Schemas (one per inter-module contract)

configs/                 -- YAML configs per experiment
tests/                   -- unit and integration tests
scripts/                 -- standalone utilities (download, evaluation, ablation)
notebooks/               -- exploratory analysis only
```

## Module contracts

Each stage reads and writes a single JSON document type, validated against a schema:

| Stage           | Input                  | Output                 |
|-----------------|------------------------|------------------------|
| Ingestion       | raw file (JPG/PNG/PDF) | `IngestedDocument`     |
| OCR             | `IngestedDocument`     | `OcrOutput`            |
| Normalization   | `OcrOutput`            | `NormalizedText`       |
| Semantic        | `NormalizedText`       | `SemanticOutput`       |

See `docs/schemas/*.schema.json` for the full specifications and `docs/architecture.md` for rationale.

## Running isolated modules

Because each module reads and writes JSON files, any stage can be executed in isolation for debugging or re-running part of the pipeline:

```bash
python scripts/run_single_module.py \
    --module normalization \
    --input data/intermediate/run_001/ocr/X00016469612.json \
    --output data/intermediate/run_001/normalized/X00016469612.json
```

## Testing

```bash
pytest                       # all tests
pytest tests/unit            # only unit tests
pytest tests/integration     # only integration tests (slower, may need real OCR engines)
pytest --cov                 # with coverage report
```

## Development

Set up pre-commit hooks:

```bash
pre-commit install
```

Lint and type-check:

```bash
ruff check src/ tests/
ruff format src/ tests/
mypy src/
```

## Dataset

This project uses **SROIE** (Scanned Receipts OCR and Information Extraction), introduced in the ICDAR 2019 competition (Huang et al., 2019). The dataset is publicly available and licensed for academic use. SROIE contains 1000 scanned receipts with ground-truth annotations for both OCR text and four structured fields (company, address, date, total).

## License

MIT License -- see [LICENSE](LICENSE).

## Citation

If you use `ribermod`, please cite:

```bibtex
@mastersthesis{david2026ribermod,
  title  = {Arquitectura modular para extracci{\'o}n y an{\'a}lisis de documentaci{\'o}n mediante OCR y PLN},
  author = {David, Tiberiu Andrei},
  school = {Universidad Internacional de La Rioja (UNIR)},
  year   = {2026}
}
```
