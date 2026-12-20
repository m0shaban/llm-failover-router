# Changelog

All notable changes to `llm-failover-router` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-20

### Added
- Zero-dependency MCP (`stdio` JSON-RPC 2.0) server (`llm_failover_router.mcp_server`) and `llm-failover-router-mcp` CLI entry point exposing `llm_generate`, `llm_chat`, and `router_health`.
- End-to-end subprocess stdio MCP server test suite (`tests/test_mcp_server.py`).

## [0.2.0] - 2026-12-18

### Added
- Built-in per-provider `CircuitBreaker` (`closed` -> `open` -> `half_open`) with configurable `failure_threshold`, `cooldown_seconds`, and `get_health()` telemetry.
- Smart HTTP retry policy: exponential backoff on transient failures (`429`, `5xx`, timeouts) and immediate failover (zero wasted retries) on permanent auth/client errors (`400`, `401`, `403`, `404`, `422`).
- Multi-provider adapters (`providers.py`): `openai`, `deepseek`, `ollama` (`/api/chat` & `/api/generate`), `anthropic`, `gemini` (via `x-goog-api-key` header), and `openai_compatible` (vLLM, Groq, OpenRouter, LM Studio).
- Full `chat(messages=...)` and enhanced `generate(..., system_prompt, temperature, max_tokens, json_mode)` APIs returning rich `RouterResponse` (`model_used`, `latency_ms`, `usage`, `attempts`).
- `AllProvidersFailedError` (subclass of `RuntimeError` for backwards compatibility).
- Comprehensive failover/retry/circuit-breaker test suite, runnable local demo (`examples/quickstart_router.py`), outage benchmark (`benchmarks/run_benchmark.py`), and strict CI.

### Changed
- Removed unused `pydantic` runtime dependency (depends only on `requests`).
- Removed redundant `setup.py` in favor of PEP 621/639 `pyproject.toml`.

## [0.1.0] - 2026-08-10

### Added
- Initial package scaffold with basic sequential DeepSeek/OpenAI/Ollama loop.
