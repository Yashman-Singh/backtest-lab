"""Backtest runner — fetch -> indicators -> signals -> portfolio -> metrics.

The runner is the only module that knows about vectorbt. Family modules
emit boolean signal DataFrames; the runner converts them into a
`vbt.Portfolio` simulation with the requested costs and slippage applied.

Hygiene rules enforced here (spec.md §6.1):
- Costs and slippage are *always* applied (defaults 5 bps / 2 bps).
- Indicator warmup NaN is preserved; vectorbt's `from_signals` ignores
  False entries during NaN periods because the family module's signal
  computation already returns False there.
- Time-aware: entries/exits are aligned to the same DatetimeIndex as the
  price data; no shuffling anywhere in this pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, cast

import numpy as np
import pandas as pd
import structlog
import vectorbt as vbt

from app.data.cache import ParquetCache
from app.data.yfinance_loader import adj_close_panel, fetch_universe
from app.metrics.core import CoreMetrics, compute_core
from app.metrics.trustworthiness import TrustworthinessReport, compute_stub
from app.strategies.exceptions import BacktestError
from app.strategies.families import get_family
from app.strategies.spec import StrategySpec

logger = structlog.get_logger()

DEFAULT_COST_BPS = 5
DEFAULT_SLIPPAGE_BPS = 2


@dataclass(frozen=True)
class BacktestRequest:
    spec: StrategySpec
    start_date: date
    end_date: date
    initial_capital: float = 100_000.0
    transaction_cost_bps: float = DEFAULT_COST_BPS
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS
    risk_free_rate: float = 0.0


@dataclass(frozen=True)
class BacktestResult:
    metrics: CoreMetrics
    trustworthiness: TrustworthinessReport
    equity_curve: pd.Series
    trade_returns: pd.Series
    daily_returns: pd.Series


async def run_backtest(
    request: BacktestRequest,
    cache: ParquetCache | None = None,
) -> BacktestResult:
    """Execute one backtest end-to-end. Family module is dispatched on
    `request.spec.family` and validates the spec before any data is fetched.
    """
    family = get_family(request.spec.family)
    family.validate(request.spec)

    panel = await fetch_universe(
        request.spec.universe, request.start_date, request.end_date, cache=cache
    )
    prices = adj_close_panel(panel)

    return run_backtest_on_prices(request, prices)


def run_backtest_on_prices(
    request: BacktestRequest,
    prices: pd.DataFrame,
) -> BacktestResult:
    """Run the backtest against an already-loaded price panel. Split out so
    tests can hand-craft synthetic prices without touching yfinance.
    """
    family = get_family(request.spec.family)
    signals = family.build_signals(request.spec, prices)

    fees = request.transaction_cost_bps / 10_000.0
    slippage = request.slippage_bps / 10_000.0

    pf_kwargs: dict[str, Any] = {
        "close": prices,
        "entries": signals.entries,
        "exits": signals.exits,
        "fees": fees,
        "slippage": slippage,
        "init_cash": request.initial_capital,
        "freq": "1D",
    }
    if request.spec.stop_loss_pct is not None:
        pf_kwargs["sl_stop"] = request.spec.stop_loss_pct
    if request.spec.holding_period_days is not None:
        pf_kwargs["td_stop"] = pd.Timedelta(days=request.spec.holding_period_days)

    try:
        portfolio = vbt.Portfolio.from_signals(**pf_kwargs)
    except Exception as exc:
        logger.exception("backtest.vectorbt_failed", spec_name=request.spec.name)
        raise BacktestError(f"vectorbt simulation failed: {exc}") from exc

    return _summarise(portfolio, request)


def _summarise(portfolio: vbt.Portfolio, request: BacktestRequest) -> BacktestResult:
    """Convert a vectorbt Portfolio into the response shape. We pull *only*
    what's needed for the metric layer; the rest of vectorbt's surface area
    stays inside this module.
    """
    try:
        equity_raw = portfolio.value()
        if isinstance(equity_raw, pd.DataFrame):
            # Multi-ticker: equal-weight aggregate across columns.
            equity = cast(pd.Series, equity_raw.sum(axis=1)).astype(float)
        else:
            equity = cast(pd.Series, equity_raw).astype(float)

        daily_returns = equity.pct_change().dropna()

        trades_records = portfolio.trades.records_readable  # pyright: ignore[reportFunctionMemberAccess]
        if isinstance(trades_records, pd.DataFrame) and "Return" in trades_records.columns:
            trade_returns = cast(
                pd.Series,
                trades_records["Return"].astype(float).reset_index(drop=True),
            )
        else:
            trade_returns = pd.Series(dtype=float)
    except Exception as exc:
        logger.exception("backtest.summarise_failed")
        raise BacktestError(f"failed to summarise portfolio: {exc}") from exc

    metrics = compute_core(
        daily_returns=daily_returns,
        trade_returns=trade_returns,
        risk_free_rate=request.risk_free_rate,
    )

    return BacktestResult(
        metrics=metrics,
        trustworthiness=compute_stub(),
        equity_curve=equity,
        trade_returns=trade_returns,
        daily_returns=daily_returns,
    )


def warmup_numba() -> None:
    """Force vectorbt's Numba kernels to JIT-compile during FastAPI startup
    so the first user request doesn't pay the 3-8s warmup cost. Runs a
    10-bar dummy backtest against synthetic data.
    """
    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    prices = pd.Series(np.linspace(100.0, 109.0, 10), index=idx, name="warmup")
    entry_flags = [False] * 10
    entry_flags[1] = True
    exit_flags = [False] * 10
    exit_flags[5] = True
    entries = pd.Series(entry_flags, index=idx)
    exits = pd.Series(exit_flags, index=idx)
    vbt.Portfolio.from_signals(close=prices, entries=entries, exits=exits, freq="1D")
    logger.info("numba.warmup_complete")
