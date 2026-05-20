# Rerun the ablation study with PaddleOCR + LLM configurations

## What changed since the original ablation

The first iteration of the ablation (results under `results/runs/ablation_347/`
and `results/runs/ablation_100/`) covered 10 configurations using two OCR
engines (Tesseract, EasyOCR) and three extractors (regex, spaCy NER,
Transformers NER).

Two new components have been wired in:

- `paddleocr` — third OCR engine (Du et al., 2020), see ADR-002.
- `llm_extractor` — zero-shot LLM-based semantic extractor (OE5 of the
  original TFM proposal), see ADR-003. Supports three providers (OpenAI,
  Anthropic, Mistral) sharing a common interface.

This document explains how to extend the ablation to cover them and
regenerate Tables 13 and 14 of the thesis (Chapter 4.3).

## Step 1 — Install the new extras

```bash
# Paddle backend (~700 MB download on first run for model weights)
pip install -e ".[paddleocr]"

# httpx for the LLM HTTP client
pip install -e ".[llm]"
```

PaddleOCR on Windows occasionally fails on the `paddlepaddle` wheel; if so,
use the pre-built CPU wheel from the PaddlePaddle website
(`pip install paddlepaddle==2.6.1 -f https://www.paddlepaddle.org.cn/whl/...`).

## Step 2 — Provision the LLM API key

The `*_llm.yaml` configs are set to the **Anthropic** provider with
`claude-haiku-4-5-20251001`. The full SROIE test split (347 documents) costs
approximately USD 0.40–0.70 at May-2026 prices (one call per document). The
key is read from an environment variable and never persisted to disk:

```bash
# Windows PowerShell
$env:RIBERMOD_LLM_API_KEY = "sk-ant-..."

# bash
export RIBERMOD_LLM_API_KEY="sk-ant-..."
```

To use a different provider, edit `configs/*_llm.yaml` and set
`provider: openai` (model `gpt-4o-mini`) or `provider: mistral`
(model `mistral-small-latest`), and put the corresponding key in the same
env var.

## Step 3 — Run the extended ablation

```bash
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
        configs/ablation/no_normalization.yaml \
        configs/ablation/normalization_full.yaml \
        configs/ablation/tesseract_psm3.yaml \
        configs/strong.yaml \
    --split test \
    --data-root data/sroie \
    --output-dir results/runs/ablation_extended/
```

Notes:

- 16 configurations total. Tesseract-only runs are fast (≈ 5 min each);
  EasyOCR runs may OOM on the full 347-doc split — pass `--limit 100` to
  cap at the EasyOCR-feasible sample size if needed.
- LLM runs incur API costs but are network-bound, not CPU-bound; they
  complete in ~10 minutes per configuration on the full split.
- The consolidated `ablation_extended/ablation_results.csv` mirrors the
  format of the original ablation, so the analysis notebook keeps working.

## Step 4 — Update Tables 13 and 14 of the thesis

Tables 13 and 14 of `documentos/Entrega-2-TFM_TiberiuDavid_caps1-5.docx`
were generated from the original ablation. With the new run:

1. Open `results/runs/ablation_extended/ablation_results.csv` in Excel /
   pandas.
2. Group rows by `(ocr_engine, extractor)` and copy the CER/WER/F1
   columns into the corresponding cells of Tables 13 and 14.
3. Add three new rows (one per PaddleOCR-extractor combination) to
   Table 14 and the corresponding PaddleOCR CER/WER row to Table 13.
4. Add the four LLM-extractor rows (one per OCR engine, plus the
   "strong" config) to Table 14.
5. Update the body prose in §4.3.4 to discuss the new findings:
   - LLM-extractor delta vs. regex baseline (expected: positive on
     company/address, neutral or slightly negative on date/total).
   - PaddleOCR vs. Tesseract / EasyOCR head-to-head (expected: close to
     EasyOCR on company/address, with no resource exhaustion).
6. Update §4.3.5 ("Síntesis") with the best-config row from the new CSV.

## Reproducibility

The new run will be tagged automatically by `run_ablation_study.py` with
a timestamp under `results/runs/ablation_extended/<config>_<TIMESTAMP>.json`,
and each per-document intermediate JSON (ingestion, OCR, normalization,
semantic) is persisted under `data/intermediate/<run_id>/`, so the
extended run is reproducible bit-for-bit modulo the LLM API non-determinism
(temperature is fixed at 0; the residual non-determinism is what OpenAI /
Anthropic / Mistral allow internally even at T=0).
