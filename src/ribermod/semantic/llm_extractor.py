"""LLM-based semantic field extractor (v0.1.0).

Implements the OE5 commitment from the original TFM proposal: extract the four
SROIE fields (company, address, date, total) from normalized OCR text using a
Large Language Model in zero-shot mode, with structured output (JSON) enforced
by the provider's native mechanism.

Supported providers (selected by ``config['provider']``):

* ``openai``    -- Chat Completions API with JSON schema response format
* ``anthropic`` -- Messages API with tool-use for structured output
* ``mistral``   -- Chat Completions API with JSON object response format

The API key is read from the environment variable named in
``config['api_key_env']`` (default ``RIBERMOD_LLM_API_KEY``), so no secret ever
appears in YAML or repository files. If a configuration key ``api_key`` is set
explicitly, it takes precedence (useful for tests). When no key is found, the
extractor surfaces a clear ``RuntimeError`` at construction time so misconfigured
runs fail fast.

Privacy note (cf. RNF7, ADR-003): this extractor is opt-in only -- the default
configurations in ``configs/baseline.yaml`` and the default catalogue use the
rule-based extractor. Calling an external API is a per-run, explicit decision
recorded in the YAML and traceable via ``analyzer_config`` in the output
metadata.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

from ribermod.contracts.normalized import NormalizedText
from ribermod.contracts.semantic import (
    ExtractedField,
    SemanticMetadata,
    SemanticOutput,
)
from ribermod.semantic.base import SemanticAnalyzer


DEFAULT_CONFIG: dict[str, Any] = {
    # Provider selection: 'openai' | 'anthropic' | 'mistral'
    "provider": "openai",
    # Default models per provider -- can be overridden in YAML
    "model": None,  # resolved per provider if None
    # Environment variable that holds the API key
    "api_key_env": "RIBERMOD_LLM_API_KEY",
    # Explicit key (precedence over env). Tests use this; YAML should not.
    "api_key": None,
    # API base URL (override for self-hosted compatible endpoints)
    "base_url": None,  # resolved per provider if None
    # Generation parameters
    "temperature": 0.0,
    "max_tokens": 512,
    # HTTP behaviour
    "timeout_s": 60.0,
    "max_retries": 3,
    "retry_backoff_s": 2.0,
    # Truncate the prompt input to this many characters (receipts are short;
    # keeps cost bounded if a page is unusually noisy).
    "max_input_chars": 6000,
}


_PROVIDER_DEFAULTS = {
    "openai": {
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
    },
    "anthropic": {
        "model": "claude-haiku-4-5-20251001",
        "base_url": "https://api.anthropic.com/v1",
    },
    "mistral": {
        "model": "mistral-small-latest",
        "base_url": "https://api.mistral.ai/v1",
    },
}


_SYSTEM_PROMPT = (
    "You are an information-extraction assistant for scanned receipts. "
    "Given the raw text extracted by OCR from a single receipt, return the "
    "four canonical fields in strict JSON. Do not invent values: if a field "
    "is not present or you are not confident, return null for that field. "
    "Return company and address verbatim from the receipt (preserve casing "
    "and punctuation). Return date as the calendar date only -- the day, "
    "month and year exactly as printed, with no time-of-day component -- "
    "and do not otherwise normalize the format. Return total as a decimal "
    "number, without currency symbols or thousands separators."
)


_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "company": {"type": ["string", "null"]},
        "address": {"type": ["string", "null"]},
        "date": {"type": ["string", "null"]},
        "total": {"type": ["number", "null"]},
    },
    "required": ["company", "address", "date", "total"],
}


class LlmExtractor(SemanticAnalyzer):
    """Zero-shot LLM-based extractor for the four SROIE fields.

    The HTTP client is lazily constructed on first ``analyze`` call so that
    importing this module is cheap and does not require ``httpx`` to be
    installed for users of other extractors.
    """

    name = "llm_extractor"
    version = "0.1.0"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        merged: dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}

        provider = merged["provider"]
        if provider not in _PROVIDER_DEFAULTS:
            raise ValueError(
                f"Unknown LLM provider: {provider!r}. "
                f"Supported: {sorted(_PROVIDER_DEFAULTS)}"
            )
        provider_defaults = _PROVIDER_DEFAULTS[provider]
        if merged.get("model") is None:
            merged["model"] = provider_defaults["model"]
        if merged.get("base_url") is None:
            merged["base_url"] = provider_defaults["base_url"]

        # Resolve API key: explicit > env var > error. Do not persist the
        # secret in self.config to avoid leaking via analyzer_config metadata.
        explicit_key = merged.pop("api_key", None)
        env_var = merged["api_key_env"]
        api_key = explicit_key or os.environ.get(env_var)
        if not api_key:
            raise RuntimeError(
                f"LlmExtractor: no API key found. Set the {env_var} environment "
                f"variable or pass api_key explicitly in the config."
            )

        super().__init__(config=merged)
        # Stored on the instance, not in self.config (so it doesn't leak via
        # metadata.analyzer_config in the JSON output).
        self._api_key: str = api_key
        self._client: Any = None

    # ------------------------------------------------------------------ #
    # HTTP client
    # ------------------------------------------------------------------ #

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import httpx
            except ImportError as e:  # pragma: no cover
                raise ImportError(
                    "LlmExtractor requires httpx. "
                    'Install with: pip install "ribermod[llm]"'
                ) from e
            self._client = httpx.Client(timeout=float(self.config["timeout_s"]))
        return self._client

    # ------------------------------------------------------------------ #
    # Provider-specific request builders + response parsers
    # ------------------------------------------------------------------ #

    def _build_request(self, user_text: str) -> tuple[str, dict[str, str], dict[str, Any]]:
        provider = self.config["provider"]
        model = self.config["model"]
        base_url = str(self.config["base_url"]).rstrip("/")
        temperature = float(self.config["temperature"])
        max_tokens = int(self.config["max_tokens"])

        if provider == "openai":
            url = f"{base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "sroie_fields",
                        "strict": True,
                        "schema": _JSON_SCHEMA,
                    },
                },
            }
            return url, headers, payload

        if provider == "anthropic":
            url = f"{base_url}/messages"
            headers = {
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
            # Anthropic uses tool-use for guaranteed structured output.
            payload = {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": _SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_text}],
                "tools": [
                    {
                        "name": "report_sroie_fields",
                        "description": "Report the four canonical SROIE fields.",
                        "input_schema": _JSON_SCHEMA,
                    }
                ],
                "tool_choice": {"type": "tool", "name": "report_sroie_fields"},
            }
            return url, headers, payload

        # mistral
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        return url, headers, payload

    def _parse_response(self, provider: str, body: dict[str, Any]) -> dict[str, Any]:
        if provider == "openai":
            content = body["choices"][0]["message"]["content"]
            return json.loads(content)
        if provider == "anthropic":
            for block in body.get("content", []):
                if block.get("type") == "tool_use" and block.get("name") == "report_sroie_fields":
                    inp = block.get("input")
                    if isinstance(inp, dict):
                        return inp
            raise ValueError(
                "Anthropic response did not contain the expected tool_use block."
            )
        # mistral
        content = body["choices"][0]["message"]["content"]
        return json.loads(content)

    # ------------------------------------------------------------------ #
    # Call with retry on transient errors
    # ------------------------------------------------------------------ #

    def _call_llm(self, user_text: str) -> dict[str, Any]:
        client = self._get_client()
        provider = self.config["provider"]
        url, headers, payload = self._build_request(user_text)

        max_retries = int(self.config["max_retries"])
        backoff = float(self.config["retry_backoff_s"])
        last_error: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                response = client.post(url, headers=headers, json=payload)
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    raise RuntimeError(
                        f"LLM HTTP {response.status_code}: {response.text[:200]}"
                    )
                response.raise_for_status()
                return self._parse_response(provider, response.json())
            except Exception as e:  # noqa: BLE001 -- explicit retry surface
                last_error = e
                if attempt >= max_retries:
                    break
                time.sleep(backoff * (2 ** attempt))

        raise RuntimeError(
            f"LLM call to {provider!r} failed after {max_retries + 1} attempts: "
            f"{last_error}"
        ) from last_error

    # ------------------------------------------------------------------ #
    # Output mapping
    # ------------------------------------------------------------------ #

    @staticmethod
    def _normalize_total(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        s = str(value).strip()
        if not s:
            return None
        # Defensive: some models return "12.34" or "12,34" or "RM 12.34"
        m = re.search(r"-?\d+(?:[.,]\d+)?", s)
        if m is None:
            return None
        try:
            return float(m.group(0).replace(",", "."))
        except ValueError:
            return None

    def _to_field(
        self, raw: Any, expected: str
    ) -> ExtractedField:
        if expected == "total":
            value = self._normalize_total(raw)
        else:
            if raw is None:
                value = None
            else:
                s = str(raw).strip()
                value = s if s else None
        confidence = 0.70 if value is not None else 0.0
        return ExtractedField(
            value=value,
            confidence=confidence,
            extraction_method="llm",
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def analyze(
        self, normalized_text: NormalizedText, run_id: str | None = None
    ) -> SemanticOutput:
        full_text = "\n".join(p.normalized_text for p in normalized_text.pages)
        max_chars = int(self.config["max_input_chars"])
        if len(full_text) > max_chars:
            full_text = full_text[:max_chars]

        if full_text.strip():
            try:
                parsed = self._call_llm(full_text)
            except Exception as e:
                # Surface as empty fields with method='llm' rather than crash
                # the whole ablation run on a single network blip; the run
                # remains traceable via the exception in the logs.
                # The caller can re-run the affected documents.
                parsed = {"company": None, "address": None, "date": None, "total": None}
                # Record the error in metadata via analyzer_config (read-only side channel).
                # We do NOT mutate self.config (frozen-by-convention); we attach
                # the error to the SemanticMetadata config instead.
                error_note = f"LLM call failed: {type(e).__name__}: {e}"
            else:
                error_note = None
        else:
            parsed = {"company": None, "address": None, "date": None, "total": None}
            error_note = "empty input"

        fields = {
            "company": self._to_field(parsed.get("company"), "company"),
            "address": self._to_field(parsed.get("address"), "address"),
            "date": self._to_field(parsed.get("date"), "date"),
            "total": self._to_field(parsed.get("total"), "total"),
        }

        analyzer_config = {
            k: v
            for k, v in self.config.items()
            if k not in {"api_key", "api_key_env"}
        }
        if error_note is not None:
            analyzer_config = {**analyzer_config, "_error": error_note}

        metadata = SemanticMetadata(
            analyzer_name=self.name,
            analyzer_version=self.version,
            analyzer_config=analyzer_config,
            processed_at=datetime.now(timezone.utc),
            run_id=run_id,
        )
        return SemanticOutput(
            document_id=normalized_text.document_id,
            extracted_fields=fields,
            entities=[],
            metadata=metadata,
        )
