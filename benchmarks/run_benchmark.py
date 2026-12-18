"""Reproducible failover & Circuit Breaker latency benchmark for llm-failover-router.

Simulates a realistic 50ms primary provider outage across 100 requests and measures:
1. Naive sequential failover (no Circuit Breaker — pays 50ms timeout penalty every request).
2. `LLMRouter` with Circuit Breaker (`failure_threshold=3`) — opens after 3 outages and
   routes the remaining 97 requests straight to the healthy fallback with sub-ms overhead.

Usage:
    python benchmarks/run_benchmark.py
"""

from __future__ import annotations

import logging
import platform
import time
from typing import Any
from unittest.mock import MagicMock, patch

import requests

from llm_failover_router import LLMRouter, ProviderConfig

logging.getLogger("llm_failover_router").setLevel(logging.CRITICAL)

OUTAGE_LATENCY_SEC = 0.025  # 25 ms simulated primary connection timeout
BACKUP_LATENCY_SEC = 0.001  # 1 ms simulated fast local fallback
NUM_REQUESTS = 60


def _simulated_post(url: str, **kwargs: Any) -> MagicMock:
    if "deepseek" in url:
        time.sleep(OUTAGE_LATENCY_SEC)
        raise requests.Timeout("Simulated primary timeout")

    time.sleep(BACKUP_LATENCY_SEC)
    resp = MagicMock()
    resp.status_code = 200
    resp.text = ""
    resp.json.return_value = {"message": {"content": "OK"}, "eval_count": 5}
    return resp


def _run_scenario(failure_threshold: int) -> tuple[float, int, int]:
    router = LLMRouter(
        providers=[
            ProviderConfig(name="deepseek", api_key="k"),
            ProviderConfig(name="ollama-local", provider_type="ollama", model="qwen2.5:7b"),
        ],
        max_retries=0,
        failure_threshold=failure_threshold,
        cooldown_seconds=60.0,
    )
    primary_calls = 0
    skipped_calls = 0

    with patch("requests.post", side_effect=_simulated_post):
        t0 = time.perf_counter()
        for i in range(NUM_REQUESTS):
            resp = router.generate(f"Query {i}")
            for att in resp.attempts:
                if att.provider == "deepseek":
                    if att.skipped_circuit_open:
                        skipped_calls += 1
                    else:
                        primary_calls += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return elapsed_ms, primary_calls, skipped_calls


def main() -> None:
    print(
        f"Environment: Python {platform.python_version()} | "
        f"OS: {platform.system()} {platform.release()} | "
        f"Requests: {NUM_REQUESTS} (Primary outage={OUTAGE_LATENCY_SEC * 1000:.0f}ms, "
        f"Fallback={BACKUP_LATENCY_SEC * 1000:.0f}ms)\n"
    )

    naive_ms, naive_primary, naive_skipped = _run_scenario(failure_threshold=10_000)
    cb_ms, cb_primary, cb_skipped = _run_scenario(failure_threshold=3)
    speedup = naive_ms / max(cb_ms, 0.01)

    print("| Strategy | Total Time (60 reqs) | Avg Latency/Req | Wasted Calls to Dead Primary | Skipped via Circuit Breaker |")
    print("|---|---:|---:|---:|---:|")
    print(
        f"| Sequential Failover (no CB) | {naive_ms:.1f} ms | {naive_ms / NUM_REQUESTS:.2f} ms | "
        f"{naive_primary} | {naive_skipped} |"
    )
    print(
        f"| `LLMRouter` (Circuit Breaker=3) | **{cb_ms:.1f} ms** | **{cb_ms / NUM_REQUESTS:.2f} ms** | "
        f"**{cb_primary}** | **{cb_skipped}** |"
    )
    print(f"\nMeasured end-to-end speedup during primary outage: **{speedup:.1f}x faster**")


if __name__ == "__main__":
    main()
