"""Tests for the LLM-based semantic extractor.

The LLM HTTP call is mocked at the ``httpx.Client.post`` level so the tests
run offline and do not require an API key. The tests verify:

* the request shape is correct for each supported provider,
* successful responses are mapped to the ``SemanticOutput`` contract,
* the ``total`` field is normalized to a float (handling currency-prefixed
  strings and comma decimals),
* missing API keys raise ``RuntimeError`` at construction time (fail fast),
* network/HTTP errors degrade gracefully -- the extractor returns null
  fields with an ``_error`` note in ``analyzer_config`` rather than
  crashing the whole pipeline run.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import pytest

from ribermod.contracts import (
    NormalizationMetadata,
    NormalizedPage,
    NormalizedText,
)
from ribermod.semantic.llm_extractor import LlmExtractor


NOW = datetime.now(timezone.utc)


def _normalized(text: str) -> NormalizedText:
    page = NormalizedPage(page_number=1, normalized_text=text, segments=[])
    return NormalizedText(
        document_id="doc1",
        pages=[page],
        metadata=NormalizationMetadata(
            normalizer_name="rule_based_normalizer",
            normalizer_version="0.1.0",
            processed_at=NOW,
        ),
    )


class _MockResponse:
    """Minimal httpx.Response stand-in for tests."""

    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if not 200 <= self.status_code < 300:
            raise RuntimeError(f"HTTP {self.status_code}")


def _openai_response(fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "choices": [
            {"message": {"content": json.dumps(fields)}}
        ]
    }


def _anthropic_response(fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "content": [
            {"type": "tool_use", "name": "report_sroie_fields", "input": fields}
        ]
    }


def _mistral_response(fields: dict[str, Any]) -> dict[str, Any]:
    return {"choices": [{"message": {"content": json.dumps(fields)}}]}


# ---------------------------------------------------------------------- #
# Construction
# ---------------------------------------------------------------------- #


def test_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RIBERMOD_LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no API key"):
        LlmExtractor(config={"provider": "openai"})


def test_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        LlmExtractor(config={"provider": "made-up", "api_key": "x"})


def test_api_key_not_leaked_into_analyzer_config() -> None:
    extractor = LlmExtractor(
        config={"provider": "openai", "api_key": "sk-secret"}
    )
    # api_key must not be in self.config (which gets serialized into metadata)
    assert "api_key" not in extractor.config


# ---------------------------------------------------------------------- #
# Successful calls -- one per provider
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "provider,response_builder",
    [
        ("openai", _openai_response),
        ("anthropic", _anthropic_response),
        ("mistral", _mistral_response),
    ],
)
def test_extracts_all_four_fields(
    provider: str,
    response_builder: Any,
) -> None:
    extractor = LlmExtractor(
        config={"provider": provider, "api_key": "test-key"}
    )
    payload = {
        "company": "ACME CORP SDN BHD",
        "address": "123 Main St, Kuala Lumpur",
        "date": "01-04-2019",
        "total": 45.90,
    }
    fake_response = _MockResponse(200, response_builder(payload))

    with patch("httpx.Client.post", return_value=fake_response):
        out = extractor.analyze(_normalized("ACME CORP SDN BHD\n01-04-2019\nTOTAL 45.90"))

    assert out.extracted_fields["company"].value == "ACME CORP SDN BHD"
    assert out.extracted_fields["address"].value == "123 Main St, Kuala Lumpur"
    assert out.extracted_fields["date"].value == "01-04-2019"
    assert out.extracted_fields["total"].value == 45.90
    for f in out.extracted_fields.values():
        assert f.extraction_method == "llm"
        assert f.confidence > 0.0


# ---------------------------------------------------------------------- #
# Total normalization (currency symbols, comma decimals)
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "raw,expected",
    [
        (45.90, 45.90),
        ("45.90", 45.90),
        ("45,90", 45.90),
        ("RM 45.90", 45.90),
        (None, None),
        ("", None),
        ("not a number", None),
    ],
)
def test_total_normalization(raw: Any, expected: float | None) -> None:
    # Receipts in the target domain (SROIE) report totals as XX.YY without
    # thousand separators, so the helper is intentionally naive about them.
    assert LlmExtractor._normalize_total(raw) == expected


# ---------------------------------------------------------------------- #
# Graceful degradation on transport errors
# ---------------------------------------------------------------------- #


def test_network_error_does_not_crash_pipeline() -> None:
    extractor = LlmExtractor(
        config={
            "provider": "openai",
            "api_key": "test-key",
            "max_retries": 0,  # fail fast in tests
        }
    )

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("simulated network failure")

    with patch("httpx.Client.post", side_effect=_boom):
        out = extractor.analyze(_normalized("ACME CORP"))

    # All fields null but the output is valid -- the pipeline survives.
    for f in out.extracted_fields.values():
        assert f.value is None
        assert f.confidence == 0.0
    assert "_error" in out.metadata.analyzer_config


def test_retries_on_rate_limit_then_succeeds() -> None:
    extractor = LlmExtractor(
        config={
            "provider": "openai",
            "api_key": "test-key",
            "max_retries": 2,
            "retry_backoff_s": 0.0,  # no sleep in tests
        }
    )
    rate_limited = _MockResponse(429, {})
    ok = _MockResponse(
        200,
        _openai_response(
            {"company": "X", "address": None, "date": None, "total": None}
        ),
    )
    with patch("httpx.Client.post", side_effect=[rate_limited, ok]):
        out = extractor.analyze(_normalized("X"))
    assert out.extracted_fields["company"].value == "X"


# ---------------------------------------------------------------------- #
# Request shape verification (provider-specific)
# ---------------------------------------------------------------------- #


def test_openai_request_uses_json_schema_response_format() -> None:
    extractor = LlmExtractor(
        config={"provider": "openai", "api_key": "test-key", "model": "gpt-4o-mini"}
    )
    captured: dict[str, Any] = {}

    def _capture(url: str, headers: dict[str, str], json: dict[str, Any]) -> _MockResponse:
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = json
        return _MockResponse(
            200,
            _openai_response(
                {"company": None, "address": None, "date": None, "total": None}
            ),
        )

    with patch("httpx.Client.post", side_effect=_capture):
        extractor.analyze(_normalized("any"))

    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["payload"]["response_format"]["type"] == "json_schema"
    assert captured["payload"]["model"] == "gpt-4o-mini"


def test_anthropic_request_uses_tool_use() -> None:
    extractor = LlmExtractor(
        config={"provider": "anthropic", "api_key": "ant-key"}
    )

    def _capture(url: str, headers: dict[str, str], json: dict[str, Any]) -> _MockResponse:
        assert url.endswith("/messages")
        assert headers["x-api-key"] == "ant-key"
        assert "anthropic-version" in headers
        assert json["tool_choice"]["name"] == "report_sroie_fields"
        return _MockResponse(
            200,
            _anthropic_response(
                {"company": None, "address": None, "date": None, "total": None}
            ),
        )

    with patch("httpx.Client.post", side_effect=_capture):
        extractor.analyze(_normalized("any"))


def test_empty_input_skips_llm_call() -> None:
    extractor = LlmExtractor(
        config={"provider": "openai", "api_key": "test-key"}
    )
    with patch("httpx.Client.post") as mock_post:
        out = extractor.analyze(_normalized(""))
    mock_post.assert_not_called()
    for f in out.extracted_fields.values():
        assert f.value is None
