# ADR-002: OCR engines (Tesseract + EasyOCR + PaddleOCR)

**Status:** Accepted (superseded sections of v1 of this ADR, dated 2026-04-21)
**Date:** 2026-05-19
**Revision:** PaddleOCR promoted from "reserved" to "implemented"; comparison grid extended to three engines.

## Context

The thesis requires **at least two intercambiable OCR engines** to make the modular architecture's claim of substitutability meaningful and to enable a comparative ablation. A quick survey of the OCR ecosystem in April 2026 yields multiple candidates across three generations (see thesis §2.2.1): Tesseract, EasyOCR, PaddleOCR, TrOCR, LayoutLMv3, Donut, Nougat, Mistral OCR, VLM-based OCR (GPT-4 derivatives).

The original proposal of this TFM (`MiPropuestaTFM2`) explicitly committed to *"PaddleOCR (or EasyOCR) as the primary backend with Tesseract as a comparative point"* — see Section 2.2.1, "Selección tecnológica para este trabajo". An earlier version of this ADR deferred PaddleOCR to keep dependency weight under control during the first iteration; in the May-2026 revision PaddleOCR has been wired in, restoring the original three-engine scope of the proposal.

Selecting the engines involves trade-offs along five axes: license, local execution, language support, engine-specific output (confidence scores, bounding boxes), and dependency weight.

## Decision

The **three engines** currently wired into the pipeline are:

1. **Tesseract** (via `pytesseract`) — classical baseline (Smith, 2007).
2. **EasyOCR** — modern deep-learning alternative (JaidedAI, 2020).
3. **PaddleOCR** — second-generation deep alternative with explicit detection / recognition decomposition (Du et al., 2020).

All three are selectable from YAML by their registered name (`tesseract`, `easyocr`, `paddleocr`) and produce the same `OcrOutput` contract, so any downstream stage is fully agnostic to the engine.

VLM-based OCR (Mistral OCR, GPT-4-based) is **deliberately out of scope** for OCR specifically. They are excellent engines but introduce three issues that conflict with the TFM's constraints:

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
- **Cons.** Pulls in PyTorch, significantly increasing install size; first run downloads ~64 MB of model weights; somewhat slower on pure CPU than Tesseract. In our environment EasyOCR exhausted available RAM (~7.7 GB) at ~150–180 documents, which limited the ablation's EasyOCR coverage to the first 100 SROIE test documents (see thesis §4.3.3).

### PaddleOCR

- **Pros.** Two-stage architecture (detection with DB + recognition with CRNN/SVTR) gives competitive accuracy on receipts. Apache 2.0; native confidence scores in [0, 1]; built-in angle classifier handles 90/180/270 deg rotations common in scanned headers; CPU-friendly inference comparable to EasyOCR.
- **Cons.** Brings in the `paddlepaddle` runtime; first run downloads ~10 MB of model weights per language; the Python wrapper's CLI semantics have shifted across 2.x → 3.x releases, so the adapter targets the 2.x API surface (the most-deployed line as of May 2026).

### Confidence normalization

A non-obvious detail that motivated a small but important contract decision: Tesseract returns confidence as `[0, 100]`, EasyOCR and PaddleOCR as `[0.0, 1.0]`. The OCR contract (`OcrOutput.words[*].confidence`) is defined as `[0, 1]` so that **downstream stages stay engine-agnostic**. Each adapter is responsible for normalizing at its boundary.

### Line reconstruction parity

EasyOCR and PaddleOCR return word/line detections without a stable `line_id`. To keep the downstream normalization stage (which groups words by `line_id`) and the anchor-based regex extractor (which depends on line order) working identically across engines, both adapters share a single `_assign_line_ids` helper that clusters detections by their vertical bbox centers and orders them left-to-right within each line. This is a deliberate consequence of [ADR-001](001-modularity-via-json.md): pushing engine quirks down to the adapter keeps the rest of the pipeline engine-agnostic.

## Alternatives considered

- **TrOCR**. Transformer-based, very accurate, but requires GPU to be practical; would shift the evaluation's runtime envelope outside what a local laptop can sustain for an ablation.
- **Donut / Nougat**. Document-AI models that conflate OCR with downstream understanding — interesting for the thesis narrative (modular vs. end-to-end) but belong in a later extension, as they would break the four-stage pipeline decomposition.

## Implementation notes

- All three adapters share a common base class (`OcrEngine` in `src/ribermod/ocr/base.py`).
- All three are optional extras (`pip install "ribermod[tesseract]"` / `[easyocr]` / `[paddleocr]`) so the core package stays lightweight (RNF3).
- All three record their exact configuration under `metadata.engine_config` in the `OcrOutput`, preserving replicability.
