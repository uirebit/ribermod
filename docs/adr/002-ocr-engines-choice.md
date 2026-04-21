# ADR-002: Initial OCR engines: Tesseract + EasyOCR

**Status:** Accepted
**Date:** 2026-04-21

## Context

The thesis requires **at least two intercambiable OCR engines** to make the modular architecture's claim of substitutability meaningful and to enable a comparative ablation. A quick survey of the OCR ecosystem in April 2026 yields multiple candidates across three generations (see thesis §2.2.1): Tesseract, EasyOCR, PaddleOCR, TrOCR, LayoutLMv3, Donut, Nougat, Mistral OCR, VLM-based OCR (GPT-4 derivatives).

Selecting two (with a third as a reserved extension point) involves trade-offs along five axes: license, local execution, language support, engine-specific output (confidence scores, bounding boxes), and dependency weight.

## Decision

The **initial two engines** wired into the pipeline are:

1. **Tesseract** (via `pytesseract`) — classical baseline
2. **EasyOCR** — modern deep-learning alternative

**PaddleOCR** remains a reserved slot in the registry (`src/ribermod/ocr/paddleocr_engine.py`, to be implemented) and will be added if time allows a third comparison point.

VLM-based OCR (Mistral OCR, GPT-4-based) is **deliberately out of scope** for the initial implementation. They are excellent engines but introduce three issues that conflict with the TFM's constraints:

- Cloud-only execution, which conflicts with the "local execution" requirement.
- Per-request cost, which makes systematic ablation prohibitive on 1000-document SROIE runs.
- Privacy: sending scanned receipts to third-party APIs is not appropriate even for public datasets, as a default.

## Consequences

### Tesseract

- **Pros.** Widely cited (Smith, 2007); pure open-source (Apache 2.0); no network dependency; the system binary is already available on virtually any Linux distribution; gives word-level bounding boxes and per-word confidence scores natively; fast on CPU.
- **Cons.** Accuracy visibly below modern deep-learning engines on receipts with degradation (blur, skew, low contrast). This is precisely the gap we want to measure in the ablation.
- **Configuration frozen by default.** `--oem 3 --psm 6` (LSTM + legacy, single uniform block of text). Alternatives (`psm 3`, `psm 11`) are tested as ablation configs.

### EasyOCR

- **Pros.** End-to-end deep model (JaidedAI, 2020); notably more robust than Tesseract on degraded images; Apache 2.0; supports 80+ languages; confidence scores already in [0, 1].
- **Cons.** Pulls in PyTorch, significantly increasing install size; first run downloads ~64 MB of model weights; somewhat slower on pure CPU than Tesseract.

### Confidence normalization

A non-obvious detail that motivated a small but important contract decision: Tesseract returns confidence as `[0, 100]`, EasyOCR as `[0.0, 1.0]`. The OCR contract (`OcrOutput.words[*].confidence`) is defined as `[0, 1]` so that **downstream stages stay engine-agnostic**. Each adapter is responsible for normalizing at its boundary.

## Alternatives considered

- **PaddleOCR**. Strong engine, competitive with EasyOCR on many benchmarks. Deferred only because wiring three engines adds proportionally more validation work for proportionally less insight than the first two.
- **TrOCR**. Transformer-based, very accurate, but requires GPU to be practical; would shift the evaluation's runtime envelope outside what a local laptop can sustain for an ablation.
- **Donut / Nougat**. Document-AI models that conflate OCR with downstream understanding — interesting for the thesis narrative (modular vs. end-to-end) but belong in a later extension, as they would break the four-stage pipeline decomposition.

## Implementation notes

- Both adapters share a common base class (`OcrEngine` in `src/ribermod/ocr/base.py`).
- Both are optional extras (`pip install "ribermod[tesseract]"` / `[easyocr]`) so the core package stays lightweight.
- Both record their exact configuration under `metadata.engine_config` in the `OcrOutput`, preserving replicability.
