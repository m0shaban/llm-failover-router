# `llm-failover-router`

<div align="center">

[![CI](https://github.com/m0shaban/llm-failover-router/actions/workflows/ci.yml/badge.svg)](https://github.com/m0shaban/llm-failover-router/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/llm-failover-router.svg?style=flat-square&color=blue)](https://pypi.org/project/llm-failover-router/)
[![Python Versions](https://img.shields.io/pypi/pyversions/llm-failover-router.svg?style=flat-square)](https://pypi.org/project/llm-failover-router/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](https://opensource.org/licenses/MIT)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json&style=flat-square)](https://github.com/astral-sh/ruff)
[![Typed](https://img.shields.io/badge/typing-mypy%20strict-blue.svg?style=flat-square)](https://mypy-lang.org/)
[![m0shaban/llm-failover-router MCP server](https://glama.ai/mcp/servers/m0shaban/llm-failover-router/badges/score.svg)](https://glama.ai/mcp/servers/m0shaban/llm-failover-router)

**Resilient Multi-Provider LLM Failover Router with Built-In Circuit Breaker & Smart HTTP Retries.**

Single-dependency (`requests`-only) router supporting OpenAI, DeepSeek, Ollama (local/air-gapped), Anthropic, Gemini, and OpenAI-compatible servers (`vLLM`, `Groq`, `OpenRouter`, `LM Studio`).

</div>

---

## Key Capabilities

- **Automatic Failover Chain:** Define ordered cloud + local providers (`DeepSeek -> OpenAI -> Ollama Local`). If a primary API times out or returns `503`/`429`, traffic fails over seamlessly.
- **Per-Provider Circuit Breaker:** Opens after `failure_threshold` consecutive outages and bypasses the dead endpoint during `cooldown_seconds`, then automatically probes `half_open` to recover.
- **Smart HTTP Retry Policy:** Retries transient errors (`429`, `5xx`, timeouts) with exponential backoff while **failing over immediately** (zero wasted retries) on permanent client/auth errors (`400`, `401`, `403`, `404`).
- **Multi-Provider Adapters:** Unified `generate()` and `chat(messages=...)` interface across `openai`, `deepseek`, `ollama` (`/api/chat` & `/api/generate`), `anthropic`, `gemini` (via `x-goog-api-key` header — never in URL query strings), and `openai_compatible`.
- **Actionable Telemetry:** Every `RouterResponse` includes `provider_used`, `model_used`, `latency_ms`, `usage`, `attempts`, and `router.get_health()`.

---

## Installation

```bash
pip install llm-failover-router

# Or with uv
uv add llm-failover-router
```

---

## Quickstart

```python
import os
from llm_failover_router import LLMRouter, ProviderConfig

router = LLMRouter(
    providers=[
        ProviderConfig(
            name="deepseek",
            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
            model="deepseek-chat",
        ),
        ProviderConfig(
            name="openai",
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            model="gpt-4o-mini",
        ),
        ProviderConfig(
            name="ollama-local",
            provider_type="ollama",
            endpoint="http://localhost:11434",
            model="qwen2.5:7b",
        ),
    ],
    timeout_seconds=10.0,
    max_retries=1,
    failure_threshold=3,
    cooldown_seconds=30.0,
)

resp = router.generate(
    "Summarize the payment terms in bullet points.",
    system_prompt="You are a concise procurement analyst.",
    temperature=0.2,
    max_tokens=256,
)
print(f"[{resp.provider_used}/{resp.model_used}] ({resp.latency_ms} ms): {resp.content}")
print("Health:", router.get_health())
```

### Run the Offline Failover Demo (No API Keys Needed)

```bash
python examples/quickstart_router.py
```

---

## Reproducible Outage Benchmark

Measured locally on Python 3.12.10, Windows 11 across 60 requests during a simulated 25 ms primary provider outage with a 1 ms healthy fallback (`python benchmarks/run_benchmark.py`):

| Strategy | Total Time (60 reqs) | Avg Latency/Req | Wasted Calls to Dead Primary | Skipped via Circuit Breaker |
|---|---:|---:|---:|---:|
| Sequential Failover (no CB) | 1,933.2 ms | 32.22 ms | 60 | 0 |
| `LLMRouter` (Circuit Breaker = 3) | **174.6 ms** | **2.91 ms** | **3** | **57** |

Measured end-to-end speedup during primary outage: **11.1x faster** (real-world savings scale linearly with your actual upstream timeout, e.g. 5–15 seconds per wasted call).

---

## MCP Server (Claude Desktop / Cursor / Antigravity)

`llm-failover-router` ships a zero-dependency **Model Context Protocol (MCP)** stdio server exposing `llm_generate`, `llm_chat`, and `router_health`:

```json
{
  "mcpServers": {
    "llm-failover-router": {
      "command": "llm-failover-router-mcp",
      "env": {
        "DEEPSEEK_API_KEY": "...",
        "OPENAI_API_KEY": "...",
        "LLM_ROUTER_ENABLE_OLLAMA": "1"
      }
    }
  }
}
```

Or invoke directly: `python -m llm_failover_router.mcp_server`.

---

## Development & Verification

```bash
git clone https://github.com/m0shaban/llm-failover-router.git
cd llm-failover-router
pip install -e ".[dev]"

pytest -v
ruff check src tests examples benchmarks
mypy src
```

---

## License & Author

Distributed under the **MIT License**. See [LICENSE](LICENSE).

- **Author:** [Mohamed Shaban](https://github.com/m0shaban) — Forward Deployed Engineer (FDE) / AI Solutions Engineer · [Nisronix](https://nisronix.com) (`m.shaban@nisronix.com` · `info@nisronix.com`)
