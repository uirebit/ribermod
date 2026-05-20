# ADR-003: LLM-based semantic extractor (opt-in, multi-provider API)

**Status:** Accepted
**Date:** 2026-05-19

## Context

The original TFM proposal (`MiPropuestaTFM2`) committed, in its OE5, to a *"semantic analysis module based on LLMs"* that extracts the four SROIE fields from normalized OCR text using zero-shot prompting with structured output. The first iteration of the codebase shipped three discriminative extractors (regex/heuristic, spaCy NER, Hugging Face Transformers NER) but left the LLM extractor as a placeholder, which is incompatible with the proposal's scope. This ADR records the decision adopted to close that gap.

Three implementation options were considered:

1. **Local LLM** — load a small instruction-tuned model (Phi-3-mini, Qwen2.5-3B, Llama-3.2-3B) via `transformers` and run inference locally on CPU/GPU.
2. **External API** — call OpenAI / Anthropic / Mistral / similar over HTTPS, using each provider's native structured-output mechanism (JSON schema / tool-use).
3. **Both** — implement both backends behind a common adapter so the YAML can pick one or the other per run.

## Decision

We adopt **option 2: external HTTP API**, with the LLM extractor configurable across **three interchangeable providers** sharing a single `LlmExtractor` class:

| Provider  | Default model                | Structured-output mechanism            |
|-----------|------------------------------|----------------------------------------|
| OpenAI    | `gpt-4o-mini`                | `response_format = json_schema (strict)`|
| Anthropic | `claude-haiku-4-5-20251001`  | Tool use with `input_schema`            |
| Mistral   | `mistral-small-latest`       | `response_format = json_object`         |

The provider is selected by `config.provider`. The API key is read from the environment variable named in `config.api_key_env` (default `RIBERMOD_LLM_API_KEY`); the key never appears in any YAML or git-tracked file. The default YAML configs in the repository (`baseline.yaml`, `easyocr_baseline.yaml`, `paddleocr_baseline.yaml`) continue to use the rule-based extractor, so installing the `[llm]` extra is the user's deliberate opt-in.

## Consequences

### Positive

- **Closes the OE5 gap.** A fourth extractor (`extraction_method = "llm"` in the `SemanticOutput` contract, which already had the value reserved) is now selectable from YAML on a par with the other three extractors. The ablation grid in `configs/` now spans Tesseract / EasyOCR / PaddleOCR × regex / spaCy / Transformers / LLM.
- **Provider-agnostic.** The extractor's contract is unchanged regardless of which API answers. Switching from OpenAI to Anthropic is a one-line YAML change. This is exactly the substitutability that ADR-001 (modularity via JSON) advertises, applied at the semantic stage.
- **Structured output guaranteed.** Each provider's native JSON-schema or tool-use mechanism enforces that the model returns exactly the four expected fields with the expected types; we never fall back to regex-parsing model text. This eliminates the most common source of LLM-extraction failures.
- **Cost-bounded.** On the SROIE test split (347 documents), one API call per document with `gpt-4o-mini` costs approximately USD 0.30–0.50 per full ablation pass at May-2026 prices. This is comparable to the electricity cost of running EasyOCR locally over the same split.
- **Resilient to transient errors.** Per-call retries with exponential backoff (3 attempts by default). A definitive failure on one document degrades to null fields with an `_error` note in `analyzer_config`, so a single network blip does not nullify a 347-document ablation.

### Negative — and how they are mitigated

- **Privacy (RNF7).** The original RNF7 statement was *"the system does not send documentation to third-party services in any of its default configurations"*. Calling an external API would naively violate that constraint. **Mitigation:** the `[llm]` extra is opt-in, no default YAML uses it, the API key must be explicitly set in the environment by the operator, and the chosen API providers (OpenAI, Anthropic, Mistral) all expose enterprise-grade data-handling agreements. RNF7 stands when read literally — "in any of its default configurations".
- **Reproducibility under proprietary APIs.** The exact model behind `gpt-4o-mini` evolves silently. **Mitigation:** the model identifier is captured under `metadata.analyzer_config`, `temperature` is fixed to 0 by default, and the prompt is versioned via the extractor class `version` field. This is the best reproducibility achievable for closed APIs; the strongest reproducibility tier remains the rule-based extractor.
- **Cost.** API calls are not free. **Mitigation:** the YAML configs default the model to a small, low-cost option (`gpt-4o-mini`, `claude-haiku`, `mistral-small`). A user can pin a more expensive model explicitly, but the documented cost figure is for the low-cost defaults.
- **Coupling to specific provider quirks.** OpenAI's strict JSON schema mode, Anthropic's tool-use API and Mistral's JSON object mode are not identical. **Mitigation:** the `_build_request` / `_parse_response` pair localises the provider-specific differences to a single file; adding a fourth provider is a self-contained change.

## Alternatives considered

- **Local LLM (option 1).** Attractive for privacy and offline reproducibility, but a 3 B-parameter model on CPU adds 3–5 seconds of latency per document and, more importantly, its zero-shot extraction quality on receipts is materially below the cheapest hosted models. The local-LLM path is documented as a future line of work; the extension point is the same `LlmExtractor` interface with a different `provider` value.
- **Both backends (option 3).** Adds value but doubles the implementation and test surface for a TFM iteration. The current `LlmExtractor` is structured so that adding a `provider = "local"` branch later is mechanical.

## Implementation notes

- `LlmExtractor` lazily imports `httpx` so that callers of other extractors do not need the `[llm]` extra installed.
- The class deliberately does not persist the API key in `self.config`, so the secret never leaks into the `SemanticOutput.metadata.analyzer_config` field nor into any persisted JSON intermediate.
- The prompt and the JSON schema live as module-level constants and are part of the version contract: any change bumps `LlmExtractor.version`.

## References

- Xu, D. et al. (2024). *Large language models for generative information extraction: A survey*. arXiv:2312.17617.
- OpenAI. *Structured Outputs* documentation (May 2026 revision).
- Anthropic. *Tool use overview* documentation.
- This project's [ADR-001](001-modularity-via-json.md) and [ADR-002](002-ocr-engines-choice.md).
