"""Core performance metrics computed from a return series.

These are pure functions on pandas Series of *daily* returns. The runner
extracts those from a vectorbt `Portfolio` and passes them in. Keeping the
metric layer decoupled from vectorbt means the trustworthiness module can
reuse the same primitives on bootstrap resamples.

Convention: returns are simple period returns (not log), indexed by date.
NaN is a structural signal that the strategy was not in a position; metrics
skip NaN rows rather than coercing them to zero (which would dilute Sharpe).
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


class CoreMetrics(TypedDict):
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    max_drawdown_duration_days: int
    win_rate: float
    profit_factor: float
    avg_trade_return: float
    n_trades: int


def total_return(returns: pd.Series) -> float:
    """Compounded total return over the whole series."""
    clean = returns.dropna()
    if clean.empty:
        return 0.0
    return float((1.0 + clean).prod() - 1.0)


def cagr(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Compound annual growth rate. Uses the in-position period count, not
    calendar years, so a strategy held for 6 months produces an annualised
    figure based on its actual holding period.
    """
    clean = returns.dropna()
    if clean.empty:
        return 0.0
    n = len(clean)
    growth = float((1.0 + clean).prod())
    if growth <= 0.0:
        return -1.0
    return growth ** (periods_per_year / n) - 1.0


def sharpe(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualised Sharpe. `risk_free_rate` is annual; converted to per-period."""
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    rf_per_period = risk_free_rate / periods_per_year
    excess = clean - rf_per_period
    sd = float(excess.std(ddof=1))
    if sd == 0.0:
        return 0.0
    return float(excess.mean()) / sd * np.sqrt(periods_per_year)


def sortino(
    returns: pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualised Sortino — only downside volatility in the denominator."""
    clean = returns.dropna()
    if len(clean) < 2:
        return 0.0
    rf_per_period = risk_free_rate / periods_per_year
    excess = clean - rf_per_period
    downside = excess[excess < 0.0]
    if len(downside) < 2:
        return 0.0
    dd = float(downside.std(ddof=1))
    if dd == 0.0:
        return 0.0
    return float(excess.mean()) / dd * np.sqrt(periods_per_year)


def max_drawdown(returns: pd.Series) -> tuple[float, int]:
    """Returns `(max_dd, duration_in_periods)`. `max_dd` is negative."""
    clean = returns.dropna()
    if clean.empty:
        return (0.0, 0)
    equity = (1.0 + clean).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = float(drawdown.min())

    # Duration: longest run between a new high and the next new high after
    # the trough. Counted in periods (rows), not calendar days.
    in_dd = drawdown < 0.0
    duration = 0
    current = 0
    for flag in in_dd.to_numpy():
        if flag:
            current += 1
            duration = max(duration, current)
        else:
            current = 0

    return (max_dd, duration)


def trade_stats(trade_returns: pd.Series) -> tuple[float, float, float, int]:
    """Per-trade stats: `(win_rate, profit_factor, avg_trade_return, n_trades)`.

    `trade_returns` is one row per closed trade, not daily returns.
    """
    clean = trade_returns.dropna()
    n = len(clean)
    if n == 0:
        return (0.0, 0.0, 0.0, 0)
    wins = clean[clean > 0.0]
    losses = clean[clean < 0.0]
    win_rate = float(len(wins)) / n
    gross_loss = float(-losses.sum())
    gross_win = float(wins.sum())
    if gross_loss == 0.0:
        profit_factor = float("inf") if gross_win > 0.0 else 0.0
    else:
        profit_factor = gross_win / gross_loss
    avg = float(clean.mean())
    return (win_rate, profit_factor, avg, n)


def monthly_returns(returns: pd.Series) -> pd.Series:
    """Compounds daily returns into monthly buckets. Preserves NaN months
    that had no in-position days.
    """
    clean = returns.dropna()
    if clean.empty:
        return pd.Series(dtype=float)
    return (1.0 + clean).resample("ME").prod() - 1.0


def rolling_sharpe(
    returns: pd.Series,
    window: int = TRADING_DAYS_PER_YEAR,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Rolling annualised Sharpe over a `window`-period look-back."""
    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    mean = excess.rolling(window).mean()
    std = excess.rolling(window).std(ddof=1)
    return mean / std * np.sqrt(periods_per_year)


def compute_core(
    daily_returns: pd.Series,
    trade_returns: pd.Series,
    risk_free_rate: float = 0.0,
) -> CoreMetrics:
    """Bundle the standard metric set the API surface returns."""
    mdd, mdd_duration = max_drawdown(daily_returns)
    win_rate, pf, avg_trade, n_trades = trade_stats(trade_returns)
    return CoreMetrics(
        total_return=total_return(daily_returns),
        cagr=cagr(daily_returns),
        sharpe=sharpe(daily_returns, risk_free_rate=risk_free_rate),
        sortino=sortino(daily_returns, risk_free_rate=risk_free_rate),
        max_drawdown=mdd,
        max_drawdown_duration_days=mdd_duration,
        win_rate=win_rate,
        profit_factor=pf,
        avg_trade_return=avg_trade,
        n_trades=n_trades,
    )
