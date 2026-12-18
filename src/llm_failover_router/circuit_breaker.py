"""Lightweight per-provider Circuit Breaker to skip unhealthy LLM endpoints."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

CircuitState = Literal["closed", "open", "half_open"]


@dataclass
class _ProviderCircuit:
    consecutive_failures: int = 0
    opened_at: float | None = None
    total_failures: int = 0
    total_successes: int = 0


class CircuitBreaker:
    """Tracks consecutive failures per provider and opens a cooldown window on outages."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold <= 0:
            raise ValueError(f"failure_threshold must be positive, got {failure_threshold}")
        if cooldown_seconds < 0:
            raise ValueError(f"cooldown_seconds must be non-negative, got {cooldown_seconds}")

        self.failure_threshold: int = failure_threshold
        self.cooldown_seconds: float = cooldown_seconds
        self._clock: Callable[[], float] = clock
        self._circuits: dict[str, _ProviderCircuit] = {}

    def _entry(self, provider_name: str) -> _ProviderCircuit:
        if provider_name not in self._circuits:
            self._circuits[provider_name] = _ProviderCircuit()
        return self._circuits[provider_name]

    def state(self, provider_name: str) -> CircuitState:
        """Return current circuit state: `closed`, `open`, or `half_open`."""
        entry = self._entry(provider_name)
        if entry.opened_at is None:
            return "closed"
        elapsed = self._clock() - entry.opened_at
        if elapsed >= self.cooldown_seconds:
            return "half_open"
        return "open"

    def allow_request(self, provider_name: str) -> bool:
        """Return True when a request to `provider_name` should be attempted."""
        return self.state(provider_name) != "open"

    def record_success(self, provider_name: str) -> None:
        """Reset failure count and close the circuit after a successful call."""
        entry = self._entry(provider_name)
        entry.consecutive_failures = 0
        entry.opened_at = None
        entry.total_successes += 1

    def record_failure(self, provider_name: str) -> None:
        """Increment consecutive failures and open the circuit once threshold is reached."""
        entry = self._entry(provider_name)
        entry.consecutive_failures += 1
        entry.total_failures += 1
        if entry.consecutive_failures >= self.failure_threshold:
            entry.opened_at = self._clock()

    def reset(self, provider_name: str | None = None) -> None:
        """Reset one provider circuit or all circuits."""
        if provider_name is None:
            self._circuits.clear()
        else:
            self._circuits.pop(provider_name, None)

    def snapshot(self, provider_names: list[str] | None = None) -> dict[str, dict[str, object]]:
        """Return a JSON-serializable health snapshot across tracked providers."""
        names = provider_names if provider_names is not None else list(self._circuits.keys())
        result: dict[str, dict[str, object]] = {}
        for name in names:
            entry = self._entry(name)
            result[name] = {
                "state": self.state(name),
                "consecutive_failures": entry.consecutive_failures,
                "total_failures": entry.total_failures,
                "total_successes": entry.total_successes,
            }
        return result
