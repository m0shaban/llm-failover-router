"""Resilient multi-provider LLM failover router with retry, backoff, and Circuit Breaker."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence

from .circuit_breaker import CircuitBreaker
from .models import (
    AllProvidersFailedError,
    ProviderAttempt,
    ProviderCallError,
    ProviderConfig,
    RouterResponse,
)
from .providers import call_provider

logger = logging.getLogger("llm_failover_router")


class LLMRouter:
    """Automatic multi-provider LLM failover router with Circuit Breaker & retries."""

    def __init__(
        self,
        providers: Sequence[ProviderConfig],
        *,
        timeout_seconds: float = 10.0,
        max_retries: int = 1,
        backoff_base_seconds: float = 0.2,
        circuit_breaker: CircuitBreaker | None = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not providers:
            raise ValueError("LLMRouter requires at least one ProviderConfig.")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")

        self.providers: list[ProviderConfig] = list(providers)
        self.timeout_seconds: float = timeout_seconds
        self.max_retries: int = max_retries
        self.backoff_base_seconds: float = backoff_base_seconds
        self.circuit_breaker: CircuitBreaker = circuit_breaker or CircuitBreaker(
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
        )
        self._sleep: Callable[[float], None] = sleep_fn

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> RouterResponse:
        """Send chat `messages` across providers with automatic retries and failover."""
        msg_list = list(messages)
        if not msg_list:
            raise ValueError("messages must be non-empty.")

        errors: list[str] = []
        attempts: list[ProviderAttempt] = []
        route_start = time.perf_counter()

        for provider in self.providers:
            if not self.circuit_breaker.allow_request(provider.name):
                skip_msg = f"Provider {provider.name} skipped: circuit breaker OPEN"
                logger.info(skip_msg)
                errors.append(skip_msg)
                attempts.append(
                    ProviderAttempt(
                        provider=provider.name,
                        model=provider.model,
                        success=False,
                        latency_ms=0.0,
                        error=skip_msg,
                        skipped_circuit_open=True,
                    )
                )
                continue

            retries = self.max_retries if provider.max_retries is None else provider.max_retries
            timeout = self.timeout_seconds if provider.timeout_seconds is None else provider.timeout_seconds

            for retry_idx in range(retries + 1):
                attempt_start = time.perf_counter()
                try:
                    content, model_used, usage, raw = call_provider(
                        provider,
                        msg_list,
                        timeout_seconds=timeout,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                    )
                    attempt_ms = round((time.perf_counter() - attempt_start) * 1000.0, 2)
                    if not content:
                        raise ProviderCallError("Provider returned empty content.", retryable=True)

                    self.circuit_breaker.record_success(provider.name)
                    attempts.append(
                        ProviderAttempt(
                            provider=provider.name,
                            model=model_used,
                            success=True,
                            latency_ms=attempt_ms,
                            status_code=200,
                        )
                    )
                    total_ms = round((time.perf_counter() - route_start) * 1000.0, 2)
                    return RouterResponse(
                        content=content,
                        provider_used=provider.name,
                        model_used=model_used,
                        latency_ms=total_ms,
                        usage=usage,
                        errors=errors,
                        attempts=attempts,
                        raw_response=raw,
                    )
                except ProviderCallError as exc:
                    attempt_ms = round((time.perf_counter() - attempt_start) * 1000.0, 2)
                    err_msg = f"Provider {provider.name} failed: {exc}"
                    logger.warning(err_msg)
                    errors.append(err_msg)
                    attempts.append(
                        ProviderAttempt(
                            provider=provider.name,
                            model=provider.model,
                            success=False,
                            latency_ms=attempt_ms,
                            status_code=exc.status_code,
                            error=str(exc),
                        )
                    )
                    self.circuit_breaker.record_failure(provider.name)

                    # Do NOT retry non-retryable HTTP errors (e.g. 401/403/400) — fail over immediately
                    if not exc.retryable or retry_idx >= retries:
                        break
                    backoff = self.backoff_base_seconds * (2**retry_idx)
                    if backoff > 0:
                        self._sleep(backoff)

        raise AllProvidersFailedError(attempts)

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> RouterResponse:
        """Convenience wrapper around `chat()` for single-prompt generation."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )

    def get_health(self) -> dict[str, dict[str, object]]:
        """Return live Circuit Breaker health stats for all configured providers."""
        return self.circuit_breaker.snapshot([p.name for p in self.providers])

    def reset_circuits(self, provider_name: str | None = None) -> None:
        """Reset circuit state for one provider or all providers."""
        self.circuit_breaker.reset(provider_name)
