"""FRED adapter — VIX and 10Y Treasury yield helpers.

Used by:
- `metrics.core.sharpe` for the risk-free rate (10Y yield, current spot).
- `metrics.trustworthiness` regime detection (Phase 4 — VIX percentile).

Graceful no-op when `FRED_API_KEY` is unset: helpers return `None`. The
runner falls back to a 0% risk-free rate in that case and logs a warning.
This keeps Phase 1 runnable without provisioning the FRED key.
"""

from __future__ import annotations

import asyncio
from datetime import date

import pandas as pd
import structlog
from fredapi import Fred

from app.config import get_settings
from app.strategies.exceptions import DataFetchError

logger = structlog.get_logger()

VIX_SERIES = "VIXCLS"
YIELD_10Y_SERIES = "DGS10"


def _client() -> Fred | None:
    settings = get_settings()
    if not settings.fred_api_key:
        return None
    return Fred(api_key=settings.fred_api_key)


async def fetch_series(series_id: str, start: date, end: date) -> pd.Series | None:
    """Fetch a FRED series. Returns `None` if `FRED_API_KEY` is unset.
    Raises `DataFetchError` on transport failure.
    """
    client = _client()
    if client is None:
        logger.warning("fred.unconfigured", series=series_id)
        return None

    def _get() -> pd.Series:
        return client.get_series(
            series_id,
            observation_start=start.isoformat(),
            observation_end=end.isoformat(),
        )

    try:
        return await asyncio.to_thread(_get)
    except Exception as exc:
        logger.exception("fred.fetch_failed", series=series_id)
        raise DataFetchError(f"FRED fetch failed for {series_id}") from exc


async def current_10y_yield() -> float:
    """Latest 10Y Treasury yield as a decimal (e.g., 0.042 for 4.2%).

    Returns 0.0 if `FRED_API_KEY` is unset — the metric layer falls back to
    a zero risk-free rate. Logs a warning so the absence is visible.
    """
    today = date.today()
    start = date(today.year - 1, today.month, today.day)
    series = await fetch_series(YIELD_10Y_SERIES, start, today)
    if series is None or series.empty:
        return 0.0
    # FRED publishes DGS10 as a percent (e.g., 4.2). Convert to decimal.
    latest = float(series.dropna().iloc[-1])
    return latest / 100.0


async def vix_series(start: date, end: date) -> pd.Series | None:
    """VIX close prices over the date range. `None` if FRED unconfigured."""
    return await fetch_series(VIX_SERIES, start, end)
