"""yfinance loader hits its cache on repeat calls.

We don't talk to the real yfinance service; we patch `yf.download` and
count invocations. The L1 cache (in-process LRU) is sufficient to verify
the contract — Upstash is left unconfigured (graceful no-op), so the cache
is a single-layer LRU for this test, which is exactly what we want to
exercise.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from app.data import yfinance_loader
from app.data.cache import ParquetCache


@pytest.fixture
def fake_download(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Patch `yf.download` with a deterministic fake. Returns a counter dict
    so the test can assert call count.
    """
    counter = {"calls": 0}

    def _fake(
        ticker: str,
        start: str,
        end: str,
        auto_adjust: bool = False,
        progress: bool = False,
        threads: bool = False,
    ) -> pd.DataFrame:
        counter["calls"] += 1
        idx = pd.date_range(start=start, end=end, freq="B")[:5]
        return pd.DataFrame(
            {
                "Open": [100.0] * len(idx),
                "High": [101.0] * len(idx),
                "Low": [99.0] * len(idx),
                "Close": [100.5] * len(idx),
                "Adj Close": [100.5] * len(idx),
                "Volume": [1_000_000] * len(idx),
            },
            index=idx,
        )

    monkeypatch.setattr(yfinance_loader.yf, "download", _fake)
    return counter


async def test_second_fetch_hits_cache(fake_download: dict[str, int], no_upstash: None) -> None:
    cache = ParquetCache()
    start = date(2024, 1, 1)
    end = date(2024, 1, 8)

    first = await yfinance_loader.fetch_one("SPY", start, end, cache=cache)
    second = await yfinance_loader.fetch_one("SPY", start, end, cache=cache)

    assert fake_download["calls"] == 1
    # Parquet round-trip drops DatetimeIndex.freq (no equivalent in the
    # parquet schema); values and index entries match.
    pd.testing.assert_frame_equal(first, second, check_freq=False)


async def test_cache_does_not_raise_when_upstash_unset(no_upstash: None) -> None:
    """Contract: ParquetCache must be constructible with no Upstash env vars
    and must support get/set without raising. L2 is silently disabled.
    """
    cache = ParquetCache()
    assert cache.l2_configured is False
    await cache.set("key", b"value")
    assert await cache.get("key") == b"value"
    assert await cache.get("missing") is None
