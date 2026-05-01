"""yfinance adapter — single and batch ticker fetches with parquet caching.

Boundary contract:
- Input: list of tickers, start/end ISO dates.
- Output: pandas DataFrame indexed by date, columns are a MultiIndex of
  `(ticker, field)` where field ∈ {open, high, low, close, adj_close,
  volume}. For single-ticker calls, callers can `xs(ticker, axis=1)`.
- Cache key: `yf:{ticker}:{start}:{end}` — keyed per-ticker so a 50-ticker
  universe overlap with a previous 30-ticker run reuses 30 cached entries.
- Adjusted close is the *only* price the backtest engine consumes. Raw OHLC
  is preserved for indicators that need intraday range (ATR, BBANDS).

`yfinance.download` is synchronous and HTTP-bound. We run it on a thread
via `asyncio.to_thread` so the FastAPI event loop is never blocked.
"""

from __future__ import annotations

import asyncio
import io
from datetime import date

import pandas as pd
import structlog
import yfinance as yf

from app.data.cache import ParquetCache, get_cache
from app.strategies.exceptions import DataFetchError

logger = structlog.get_logger()

EXPECTED_FIELDS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
)


def _cache_key(ticker: str, start: date, end: date) -> str:
    return f"yf:{ticker.upper()}:{start.isoformat()}:{end.isoformat()}"


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance varies between snake_case and Title Case across versions and
    between single vs multi-ticker calls. Coerce to lowercase snake_case.
    """
    df = df.copy()
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    return df


async def fetch_one(
    ticker: str,
    start: date,
    end: date,
    cache: ParquetCache | None = None,
) -> pd.DataFrame:
    """Fetch a single ticker's OHLCV between `start` (inclusive) and `end`
    (exclusive, per yfinance convention). DataFrame indexed by date, columns
    are lowercase fields.
    """
    cache = cache or get_cache()
    key = _cache_key(ticker, start, end)

    cached = await cache.get(key)
    if cached is not None:
        return pd.read_parquet(io.BytesIO(cached))

    def _download() -> pd.DataFrame | None:
        return yf.download(
            ticker,
            start=start.isoformat(),
            end=end.isoformat(),
            auto_adjust=False,
            progress=False,
            threads=False,
        )

    try:
        raw = await asyncio.to_thread(_download)
    except Exception as exc:
        logger.exception("yfinance.download_failed", ticker=ticker)
        raise DataFetchError(f"yfinance download failed for {ticker}") from exc

    if raw is None or raw.empty:
        raise DataFetchError(f"yfinance returned no data for {ticker} ({start}..{end})")

    if isinstance(raw.columns, pd.MultiIndex):
        raw = raw.droplevel(1, axis=1)

    df = _normalise_columns(raw)

    buf = io.BytesIO()
    df.to_parquet(buf)
    await cache.set(key, buf.getvalue())

    return df


async def fetch_universe(
    tickers: list[str],
    start: date,
    end: date,
    cache: ParquetCache | None = None,
) -> pd.DataFrame:
    """Fetch an entire universe and return a wide DataFrame keyed by
    `(ticker, field)`. Tickers fetched concurrently; cache hits are free.
    """
    cache = cache or get_cache()
    if not tickers:
        raise DataFetchError("fetch_universe called with empty universe")

    results = await asyncio.gather(*(fetch_one(t, start, end, cache=cache) for t in tickers))

    frames: dict[str, pd.DataFrame] = dict(zip(tickers, results, strict=True))
    return pd.concat(frames, axis=1, names=["ticker", "field"])


def adj_close_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Slice the multi-index panel from `fetch_universe` down to a wide
    DataFrame of adjusted-close prices, one column per ticker.
    """
    return panel.xs("adj_close", axis=1, level="field")
