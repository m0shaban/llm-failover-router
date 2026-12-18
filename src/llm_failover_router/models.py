"""Domain models and typed exceptions for llm-failover-router."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ProviderType = Literal[
    "auto",
    "openai",
    "deepseek",
    "ollama",
    "anthropic",
    "gemini",
    "openai_compatible",
]


class RouterError(RuntimeError):
    """Base error for llm-failover-router (inherits RuntimeError for backwards compatibility)."""


class AllProvidersFailedError(RouterError):
    """Raised when every configured LLM provider fails or is open-circuited."""

    def __init__(self, attempts: list[ProviderAttempt]) -> None:
        self.attempts = list(attempts)
        summary = "; ".join(f"{a.provider}: {a.error}" for a in attempts)
        super().__init__(f"All LLM providers failed. Errors: {summary}")


class ProviderCallError(RouterError):
    """Internal error raised when a single provider HTTP attempt fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = True,
    ) -> None:
        self.status_code = status_code
        self.retryable = retryable
        super().__init__(message)


@dataclass
class ProviderConfig:
    """Configuration for a single upstream LLM provider."""

    name: str
    api_key: str = ""
    model: str = ""
    endpoint: str = ""
    provider_type: ProviderType = "auto"
    timeout_seconds: float | None = None
    max_retries: int | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def resolved_type(self) -> str:
        if self.provider_type != "auto":
            return self.provider_type
        lowered = self.name.lower()
        if "deepseek" in lowered:
            return "deepseek"
        if "openai" in lowered:
            return "openai"
        if "ollama" in lowered:
            return "ollama"
        if "anthropic" in lowered or "claude" in lowered:
            return "anthropic"
        if "gemini" in lowered or "google" in lowered:
            return "gemini"
        if self.endpoint:
            return "openai_compatible"
        return lowered


@dataclass(frozen=True)
class ProviderAttempt:
    """Telemetry record for a single provider attempt during routing."""

    provider: str
    model: str
    success: bool
    latency_ms: float
    status_code: int | None = None
    error: str = ""
    skipped_circuit_open: bool = False


@dataclass
class RouterResponse:
    """Normalized LLM completion response with routing telemetry."""

    content: str
    provider_used: str
    status: str = "success"
    errors: list[str] = field(default_factory=list)
    model_used: str = ""
    latency_ms: float = 0.0
    usage: dict[str, int] = field(default_factory=dict)
    attempts: list[ProviderAttempt] = field(default_factory=list)
    raw_response: dict[str, Any] = field(default_factory=dict)
