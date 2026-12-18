"""llm-failover-router: Resilient Multi-Provider LLM Failover Router with Circuit Breaker."""

from .circuit_breaker import CircuitBreaker, CircuitState
from .models import (
    AllProvidersFailedError,
    ProviderAttempt,
    ProviderCallError,
    ProviderConfig,
    ProviderType,
    RouterError,
    RouterResponse,
)
from .router import LLMRouter

__version__ = "0.2.0"
__author__ = "Mohamed Shaban"
__all__ = [
    "AllProvidersFailedError",
    "CircuitBreaker",
    "CircuitState",
    "LLMRouter",
    "ProviderAttempt",
    "ProviderCallError",
    "ProviderConfig",
    "ProviderType",
    "RouterError",
    "RouterResponse",
]
