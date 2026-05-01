"""Shared `AsyncAnthropic` client and typed exceptions.

Single client per process — `anthropic.AsyncAnthropic` is connection-pool
aware and fully thread/async safe; reusing it is the recommended pattern.
The SDK retries 429 and 5xx automatically; we set `max_retries=3` (one more
than the default of 2) to give a bit more headroom for the rare overloaded
hour without burning latency.

Model choice: spec.md §7.1 specifies Sonnet 4.5 for translate / critique /
explain. Sonnet 4.5 retired 2026-02-19; `claude-sonnet-4-6` is the drop-in
replacement at the same $3/$15 per MTok pricing, so the §7.4 cost
projection still holds.
"""

from __future__ import annotations

import structlog
from anthropic import AsyncAnthropic

from app.config import get_settings

logger = structlog.get_logger()

DEFAULT_MODEL: str = "claude-sonnet-4-6"

_client: AsyncAnthropic | None = None


class LLMConfigError(RuntimeError):
    """`ANTHROPIC_API_KEY` is unset on the server. Maps to HTTP 503."""


class LLMResponseError(RuntimeError):
    """The Anthropic API returned an error or an unparseable response.

    Carries the upstream HTTP status when available so the FastAPI layer can
    surface it faithfully (per the Phase 2 stop-point: "surface the exact
    error before swapping to the tool-use fallback. No silent fallback.").
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def get_client() -> AsyncAnthropic:
    """Lazy singleton. Tests inject a fake by patching this function or the
    module-level `_client` directly.
    """
    global _client
    if _client is None:
        settings = get_settings()
        if not settings.anthropic_api_key:
            raise LLMConfigError("ANTHROPIC_API_KEY is not configured; LLM endpoints unavailable.")
        _client = AsyncAnthropic(
            api_key=settings.anthropic_api_key,
            max_retries=3,
        )
        logger.info("anthropic.client_initialized", model_default=DEFAULT_MODEL)
    return _client


def reset_client() -> None:
    """Tests call this to drop the singleton between cases."""
    global _client
    _client = None
