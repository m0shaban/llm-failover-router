"""Comprehensive tests for LLMRouter failover, HTTP retry policy, Circuit Breaker, and adapters."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from llm_failover_router import (
    AllProvidersFailedError,
    CircuitBreaker,
    LLMRouter,
    ProviderConfig,
)


def _mock_response(status_code: int = 200, json_data: dict[str, Any] | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


def test_router_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        LLMRouter(providers=[])
    with pytest.raises(ValueError, match="timeout_seconds"):
        LLMRouter(providers=[ProviderConfig(name="openai")], timeout_seconds=0)


@patch("requests.post")
def test_primary_success_with_usage_and_system_prompt(mock_post: MagicMock) -> None:
    mock_post.return_value = _mock_response(
        200,
        {
            "choices": [{"message": {"content": "Hello from DeepSeek"}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        },
    )

    p1 = ProviderConfig(name="deepseek", api_key="key1", model="deepseek-chat")
    router = LLMRouter(providers=[p1], max_retries=0)
    resp = router.generate("Hi", system_prompt="Be concise.", temperature=0.2, max_tokens=50)

    assert resp.content == "Hello from DeepSeek"
    assert resp.provider_used == "deepseek"
    assert resp.model_used == "deepseek-chat"
    assert resp.usage["total_tokens"] == 17
    assert len(resp.attempts) == 1
    assert resp.attempts[0].success is True

    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["messages"][0]["role"] == "system"
    assert sent_payload["temperature"] == 0.2
    assert sent_payload["max_tokens"] == 50


@patch("requests.post")
def test_automatic_failover_from_503_to_local_ollama(mock_post: MagicMock) -> None:
    mock_post.side_effect = [
        _mock_response(503, text="Service Unavailable"),
        _mock_response(503, text="Service Unavailable"),
        _mock_response(200, {"message": {"content": "Fallback answer from local Ollama"}, "eval_count": 9}),
    ]
    sleeps: list[float] = []

    p1 = ProviderConfig(name="deepseek", api_key="key1", model="deepseek-chat")
    p2 = ProviderConfig(name="ollama-local", provider_type="ollama", model="qwen2.5:7b")
    router = LLMRouter(providers=[p1, p2], max_retries=1, backoff_base_seconds=0.1, sleep_fn=sleeps.append)

    resp = router.generate("Explain RAG")
    assert resp.provider_used == "ollama-local"
    assert resp.content == "Fallback answer from local Ollama"
    assert resp.usage["completion_tokens"] == 9
    assert len(resp.errors) == 2
    assert len(resp.attempts) == 3
    assert sleeps == [0.1]


@patch("requests.post")
def test_non_retryable_401_fails_over_immediately_without_retries(mock_post: MagicMock) -> None:
    mock_post.side_effect = [
        _mock_response(401, text="Invalid API key"),
        _mock_response(200, {"choices": [{"message": {"content": "OpenAI backup OK"}}]}),
    ]
    sleeps: list[float] = []

    p1 = ProviderConfig(name="deepseek", api_key="bad-key")
    p2 = ProviderConfig(name="openai", api_key="good-key")
    router = LLMRouter(providers=[p1, p2], max_retries=3, sleep_fn=sleeps.append)

    resp = router.generate("Hello")
    assert resp.provider_used == "openai"
    assert resp.content == "OpenAI backup OK"
    # 401 must NOT trigger retries or sleeps on provider 1
    assert mock_post.call_count == 2
    assert sleeps == []


@patch("requests.post")
def test_circuit_breaker_opens_skips_dead_provider_and_recovers_after_cooldown(
    mock_post: MagicMock,
) -> None:
    now = [100.0]
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=lambda: now[0])

    p1 = ProviderConfig(name="cloud-primary", provider_type="openai", api_key="k1")
    p2 = ProviderConfig(name="local-ollama", provider_type="ollama", model="llama3")
    router = LLMRouter(providers=[p1, p2], max_retries=0, circuit_breaker=cb)

    # First 2 requests: primary times out -> circuit opens after 2nd failure
    mock_post.side_effect = [
        requests.Timeout("connect timed out"),
        _mock_response(200, {"message": {"content": "ollama-1"}}),
        requests.Timeout("connect timed out"),
        _mock_response(200, {"message": {"content": "ollama-2"}}),
    ]
    assert router.generate("q1").content == "ollama-1"
    assert router.generate("q2").content == "ollama-2"
    assert cb.state("cloud-primary") == "open"

    # 3rd request during cooldown: primary is SKIPPED without any HTTP call!
    mock_post.side_effect = [_mock_response(200, {"message": {"content": "ollama-3"}})]
    r3 = router.generate("q3")
    assert r3.content == "ollama-3"
    assert r3.attempts[0].skipped_circuit_open is True
    assert mock_post.call_count == 5  # only 1 call made for r3 (to local-ollama)

    # Advance clock past cooldown -> HALF-OPEN probe succeeds -> circuit closes
    now[0] += 35.0
    assert cb.state("cloud-primary") == "half_open"
    mock_post.side_effect = [_mock_response(200, {"choices": [{"message": {"content": "cloud-recovered"}}]})]
    r4 = router.generate("q4")
    assert r4.provider_used == "cloud-primary"
    assert r4.content == "cloud-recovered"
    assert cb.state("cloud-primary") == "closed"


@patch("requests.post")
def test_anthropic_and_gemini_adapters_and_all_failed_error(mock_post: MagicMock) -> None:
    mock_post.return_value = _mock_response(
        200,
        {
            "content": [{"type": "text", "text": "Anthropic OK"}],
            "usage": {"input_tokens": 10, "output_tokens": 4},
        },
    )
    router_ant = LLMRouter(
        providers=[ProviderConfig(name="anthropic", api_key="ant-key", model="claude-3-5-sonnet-latest")],
        max_retries=0,
    )
    r_ant = router_ant.generate("Hi", system_prompt="System")
    assert r_ant.content == "Anthropic OK"
    assert r_ant.usage["input_tokens"] == 10

    mock_post.return_value = _mock_response(
        200,
        {
            "candidates": [{"content": {"parts": [{"text": "Gemini OK"}]}}],
            "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 3, "totalTokenCount": 11},
        },
    )
    router_gem = LLMRouter(
        providers=[ProviderConfig(name="gemini", api_key="gem-key", model="gemini-2.0-flash")],
        max_retries=0,
    )
    r_gem = router_gem.generate("Hi", system_prompt="System")
    assert r_gem.content == "Gemini OK"
    assert r_gem.usage["total_tokens"] == 11
    # Ensure API key is sent in header (never leaked in URL query string)
    assert "gem-key" not in mock_post.call_args.args[0]
    assert mock_post.call_args.kwargs["headers"]["x-goog-api-key"] == "gem-key"

    # All providers fail -> AllProvidersFailedError (subclass of RuntimeError)
    mock_post.side_effect = requests.ConnectionError("offline")
    router_fail = LLMRouter(providers=[ProviderConfig(name="openai", api_key="k")], max_retries=0)
    with pytest.raises(AllProvidersFailedError) as exc_info:
        router_fail.generate("Hello")
    assert isinstance(exc_info.value, RuntimeError)
    assert len(exc_info.value.attempts) == 1
