"""Backtest critique (spec.md §7.2) — the trustworthiness differentiator.

After every backtest, we ask Claude to play "skeptical quant reviewer" and
flag reasons the result might be misleading. The output is a JSON list of
`{severity, message, citation}` records, schema-constrained via Anthropic
structured outputs.

The metrics object is *deterministic* (it comes from `metrics.core`), so
prompt injection is not a concern at the input boundary. We still prepend a
non-advice disclaimer to the rendered narrative on the way out.
"""

from __future__ import annotations

import json
from typing import Any, Literal

import structlog
from anthropic import APIError, AsyncAnthropic
from pydantic import BaseModel, ConfigDict, Field

from app.llm._schema import sanitize_for_anthropic
from app.llm.anthropic_client import DEFAULT_MODEL, LLMResponseError, get_client
from app.metrics.core import CoreMetrics

logger = structlog.get_logger()

MAX_TOKENS = 2048

Severity = Literal["low", "medium", "high"]


class CritiqueSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(max_length=80)
    severity: Severity
    message: str = Field(max_length=400)
    citation: str = Field(max_length=120, default="")


class CritiqueReport(BaseModel):
    """Wrapper so the response is a JSON object with a top-level `signals`
    list. Anthropic structured outputs require a single root object schema.
    """

    model_config = ConfigDict(extra="forbid")
    signals: list[CritiqueSignal] = Field(min_length=0, max_length=20)


SYSTEM_PROMPT = """\
You are a quantitative researcher reviewing a backtest. Your job is to \
identify reasons the backtest result might be misleading. Look for:

- Survivorship bias in the universe.
- Look-ahead bias signals (e.g., suspiciously high Sharpe with low \
drawdown).
- Regime dependence — does the strategy only work in specific years or \
market conditions?
- Insufficient trade count (fewer than 30 trades).
- Parameters that seem overfit (very specific window sizes like 23 or 47).
- Strategy works in-sample but is likely to fail out-of-sample.

For each concern, output a record with:
- name: a short identifier for the signal (e.g. "low_sample_size").
- severity: "low", "medium", or "high".
- message: one sentence citing specific metrics from the input.
- citation: the metric or field name that supports this concern.

Output ONLY valid JSON matching the CritiqueReport schema. No commentary, \
no preamble. If you find no concerns, return an empty signals array.
"""


def _build_schema() -> dict[str, Any]:
    """JSON Schema with Anthropic-unsupported constraints stripped. Pydantic
    still enforces severity enum and message length bounds on the response.
    """
    return sanitize_for_anthropic(CritiqueReport.model_json_schema())


_schema_cache: dict[str, Any] | None = None


def get_schema() -> dict[str, Any]:
    global _schema_cache
    if _schema_cache is None:
        _schema_cache = _build_schema()
    return _schema_cache


def _render_user_message(metrics: CoreMetrics, spec_summary: dict[str, Any]) -> str:
    """Pack the metrics + spec summary into a structured user prompt. The
    model sees raw numbers — there is no free-form user text on this path.
    """
    return (
        "Review this backtest result and flag concerns.\n\n"
        f"Strategy spec: {json.dumps(spec_summary, sort_keys=True)}\n\n"
        f"Metrics: {json.dumps(dict(metrics), sort_keys=True)}\n"
    )


async def critique(
    metrics: CoreMetrics,
    spec_summary: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    client: AsyncAnthropic | None = None,
) -> CritiqueReport:
    """Run a critique pass on a completed backtest.

    Raises `LLMResponseError` on API failure or unparseable output.
    """
    anthropic = client or get_client()
    schema = get_schema()

    try:
        response = await anthropic.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            temperature=0,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": _render_user_message(metrics, spec_summary)}],
            output_config={
                "format": {"type": "json_schema", "schema": schema},
            },
        )
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        logger.exception("critique.api_error", status=status)
        raise LLMResponseError(
            f"Anthropic API error during critique: {exc}", status_code=status
        ) from exc

    text = _extract_json_text(response)
    if text is None:
        raise LLMResponseError("critique response contained no text block", status_code=None)

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"critique output was not valid JSON: {exc}", status_code=None
        ) from exc

    try:
        return CritiqueReport.model_validate(payload)
    except ValueError as exc:
        raise LLMResponseError(
            f"critique output failed schema validation: {exc}", status_code=None
        ) from exc


def _extract_json_text(response: Any) -> str | None:
    for block in getattr(response, "content", []):
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", None)
            if isinstance(text, str):
                return text
    return None
