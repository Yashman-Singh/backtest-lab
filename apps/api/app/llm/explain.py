"""Plain-English explanation of a backtest result — streaming text endpoint.

Unlike `translate` and `critique`, the explain call returns free-form prose
and uses Anthropic streaming so the UI can render tokens as they arrive.
The non-advice disclaimer is prepended to each stream up front so it is
delivered before any model output, even if the stream is interrupted.

Adaptive thinking is enabled: the model decides when to reason for harder
explanations and skips it on simple ones, without us tuning a fixed budget.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import structlog
from anthropic import APIError, AsyncAnthropic

from app.llm.anthropic_client import DEFAULT_MODEL, LLMResponseError, get_client
from app.llm.prompt_safety import NON_ADVICE_DISCLAIMER

logger = structlog.get_logger()

MAX_TOKENS = 4096

SYSTEM_PROMPT = """\
You are a quantitative analyst explaining a backtest result to the strategy's \
author. Be concise (under 200 words), specific, and grounded in the metrics \
provided. Do not give investment advice, do not predict future returns, and \
do not recommend that the user trade the strategy. Focus on:

- What the strategy does (one sentence).
- What the metrics suggest about its historical behavior.
- Notable caveats (overfitting risk, regime dependence, sample size) if \
present in the metrics.
"""


def _render_user_message(metrics: dict[str, Any], spec_summary: dict[str, Any]) -> str:
    import json

    return (
        "Explain this backtest result.\n\n"
        f"Strategy spec: {json.dumps(spec_summary, sort_keys=True)}\n\n"
        f"Metrics: {json.dumps(metrics, sort_keys=True)}\n"
    )


async def stream_explanation(
    metrics: dict[str, Any],
    spec_summary: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    client: AsyncAnthropic | None = None,
) -> AsyncIterator[str]:
    """Yield text chunks of the explanation as they stream from Anthropic.

    First chunk is always the non-advice disclaimer so the UI can render it
    before any model tokens arrive (mitigates the case where the stream
    is cut short).

    Raises `LLMResponseError` on API failure before streaming starts.
    Errors mid-stream propagate as the underlying `APIError`.
    """
    anthropic = client or get_client()

    yield NON_ADVICE_DISCLAIMER + "\n\n"

    try:
        async with anthropic.messages.stream(
            model=model,
            max_tokens=MAX_TOKENS,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": _render_user_message(metrics, spec_summary)}],
            thinking={"type": "adaptive"},
        ) as stream:
            async for text in stream.text_stream:
                yield text
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        logger.exception("explain.api_error", status=status)
        raise LLMResponseError(
            f"Anthropic API error during explain: {exc}", status_code=status
        ) from exc
