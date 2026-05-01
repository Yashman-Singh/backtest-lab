"""Critique tests — mocked by default, live mode behind `ANTHROPIC_LIVE_TESTS=1`.

The mocked test asserts the request shape and the contract on the response
(`severity` enum, `signals` list bounded length). The live test feeds an
intentionally overfit-looking metrics fixture — high in-sample Sharpe, low
trade count, very specific window sizes — and asserts at least one
returned signal has `severity == "high"`. Per spec.md §7.2 the model
should flag overfitting risk when the inputs look implausible.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.llm import critique
from app.metrics.core import CoreMetrics

LIVE = os.environ.get("ANTHROPIC_LIVE_TESTS") == "1"


def _overfit_metrics() -> CoreMetrics:
    """Sharpe 4.2, max DD ~3%, only 12 trades — classic overfit signature."""
    return CoreMetrics(
        total_return=0.85,
        cagr=0.42,
        sharpe=4.2,
        sortino=6.1,
        max_drawdown=-0.03,
        max_drawdown_duration_days=8,
        win_rate=0.92,
        profit_factor=12.0,
        avg_trade_return=0.07,
        n_trades=12,
    )


def _spec_summary() -> dict[str, Any]:
    return {
        "name": "RSI 23/47 reversal",
        "family": "mean_reversion",
        "universe": ["AAPL"],
        "entry": "rsi(23) < 14",
        "exit": "rsi(47) > 73",
    }


def _fake_response(report: dict[str, Any]) -> SimpleNamespace:
    text_block = SimpleNamespace(type="text", text=json.dumps(report))
    return SimpleNamespace(content=[text_block])


# ---------------------------------------------------------------------------
# Mocked tests
# ---------------------------------------------------------------------------


async def test_critique_request_shape() -> None:
    fake_report = {
        "signals": [
            {
                "name": "low_sample_size",
                "severity": "high",
                "message": "12 trades is below the 30-trade minimum for significance.",
                "citation": "n_trades",
            }
        ]
    }
    fake = AsyncMock()
    fake.messages.create = AsyncMock(return_value=_fake_response(fake_report))

    report = await critique.critique(_overfit_metrics(), _spec_summary(), client=fake)

    fake.messages.create.assert_awaited_once()
    kwargs = fake.messages.create.call_args.kwargs
    assert kwargs["temperature"] == 0
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    assert kwargs["system"][0]["cache_control"] == {"type": "ephemeral"}
    # The user message contains the metrics + spec summary as JSON.
    user = kwargs["messages"][0]["content"]
    assert "n_trades" in user
    assert "12" in user

    assert len(report.signals) == 1
    assert report.signals[0].severity == "high"
    assert report.signals[0].name == "low_sample_size"


async def test_critique_accepts_empty_signals_list() -> None:
    fake = AsyncMock()
    fake.messages.create = AsyncMock(return_value=_fake_response({"signals": []}))
    report = await critique.critique(_overfit_metrics(), _spec_summary(), client=fake)
    assert report.signals == []


async def test_critique_rejects_unknown_severity() -> None:
    """Defense-in-depth: even if structured outputs returned a free-text
    severity not in the enum, Pydantic rejects it.
    """
    bad = {"signals": [{"name": "x", "severity": "catastrophic", "message": "...", "citation": ""}]}
    fake = AsyncMock()
    fake.messages.create = AsyncMock(return_value=_fake_response(bad))
    from app.llm.anthropic_client import LLMResponseError

    with pytest.raises(LLMResponseError):
        await critique.critique(_overfit_metrics(), _spec_summary(), client=fake)


# ---------------------------------------------------------------------------
# Live tests — opt in with `ANTHROPIC_LIVE_TESTS=1`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not LIVE, reason="set ANTHROPIC_LIVE_TESTS=1 to run live API tests")
async def test_live_overfit_metrics_get_high_severity() -> None:
    """A backtest with Sharpe 4.2, win rate 0.92, and 12 trades is the
    canonical overfit profile. The model should flag at least one
    high-severity concern.
    """
    report = await critique.critique(_overfit_metrics(), _spec_summary())
    severities = {s.severity for s in report.signals}
    assert "high" in severities, (
        f"expected at least one high-severity signal; got severities={severities}"
    )
