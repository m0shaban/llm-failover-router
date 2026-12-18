"""Quickstart example: Automatic cloud -> local LLM failover with Circuit Breaker.

Runs 100% locally with zero API keys by simulating a cloud 503 outage and
demonstrating automatic failover to a backup/local provider + Circuit Breaker skipping.

Usage:
    python examples/quickstart_router.py
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from llm_failover_router import LLMRouter, ProviderConfig


def _fake_http(status: int, payload: dict[str, object] | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    resp.json.return_value = payload or {}
    return resp


def main() -> None:
    router = LLMRouter(
        providers=[
            ProviderConfig(name="deepseek-cloud", provider_type="deepseek", api_key="demo-key"),
            ProviderConfig(name="ollama-local", provider_type="ollama", model="qwen2.5:7b"),
        ],
        max_retries=0,
        failure_threshold=2,
        cooldown_seconds=30.0,
    )

    # Simulate deepseek-cloud returning 503 twice (opening the circuit) while ollama-local succeeds
    simulated_responses = [
        _fake_http(503, text="Upstream overloaded"),
        _fake_http(200, {"message": {"content": "Answer #1 served by local Ollama"}, "eval_count": 14}),
        _fake_http(503, text="Upstream overloaded"),
        _fake_http(200, {"message": {"content": "Answer #2 served by local Ollama"}, "eval_count": 16}),
        # Request #3: deepseek-cloud is skipped automatically (circuit OPEN), so only Ollama is called!
        _fake_http(200, {"message": {"content": "Answer #3 served directly (circuit skipped cloud!)"}, "eval_count": 18}),
    ]

    with patch("requests.post", side_effect=simulated_responses):
        for idx in range(1, 4):
            resp = router.generate(f"Summarize RFQ clause #{idx}", system_prompt="Be concise.")
            skipped = any(a.skipped_circuit_open for a in resp.attempts)
            print(
                f"Req #{idx}: provider={resp.provider_used:13s} | "
                f"attempts={len(resp.attempts)} | skipped_open_circuit={skipped} | "
                f"reply={resp.content}"
            )

    print("\nProvider Health Snapshot:")
    for name, stats in router.get_health().items():
        print(f"  - {name}: {stats}")


if __name__ == "__main__":
    main()
