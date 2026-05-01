"""Two-layer cache for OHLCV parquet payloads.

L1: in-process LRU on raw bytes. Cheap, per-worker, lost on restart.
L2: Upstash Redis REST. Shared across workers and survives restart.

**Graceful no-op when Upstash env is unset.** L1 still works; L2 calls
short-circuit and emit a one-time warning. This lets Phase 1 run end-to-end
with zero external services configured (yfinance is unauthenticated).

Values are parquet bytes — pandas DataFrames are serialised by the caller
(see `yfinance_loader`), keeping this module agnostic to the payload shape.
Redis stores them base64-encoded since the REST API is JSON-only.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from typing import TYPE_CHECKING, Final

import structlog

from app.config import get_settings

if TYPE_CHECKING:
    from upstash_redis.asyncio import Redis as UpstashRedis

logger = structlog.get_logger()

L1_MAX_ENTRIES: Final = 64
DEFAULT_TTL_SECONDS: Final = 60 * 60 * 24  # 24h


class _UpstashUnconfiguredWarning:
    """Emit the warning once per process, not on every cache miss."""

    fired: bool = False

    @classmethod
    def warn_once(cls) -> None:
        if not cls.fired:
            logger.warning(
                "cache.upstash_unconfigured",
                msg="UPSTASH_REDIS_REST_URL/TOKEN unset; L2 disabled, L1 only.",
            )
            cls.fired = True


class ParquetCache:
    """Two-layer cache. Instantiate once per process; pass into loaders.

    Async API throughout because the L2 backend is HTTP-bound.
    """

    def __init__(self, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> None:
        self._l1: OrderedDict[str, bytes] = OrderedDict()
        self._ttl = ttl_seconds
        self._redis: UpstashRedis | None = self._build_redis()

    @staticmethod
    def _build_redis() -> UpstashRedis | None:
        settings = get_settings()
        if not settings.upstash_redis_rest_url or not settings.upstash_redis_rest_token:
            _UpstashUnconfiguredWarning.warn_once()
            return None
        from upstash_redis.asyncio import Redis

        return Redis(
            url=settings.upstash_redis_rest_url,
            token=settings.upstash_redis_rest_token,
        )

    async def get(self, key: str) -> bytes | None:
        cached = self._l1.get(key)
        if cached is not None:
            self._l1.move_to_end(key)
            return cached

        if self._redis is None:
            return None

        encoded = await self._redis.get(key)
        if encoded is None:
            return None
        try:
            payload = base64.b64decode(encoded)
        except (ValueError, TypeError):
            logger.warning("cache.decode_failed", key=key)
            return None
        self._l1_put(key, payload)
        return payload

    async def set(self, key: str, value: bytes) -> None:
        self._l1_put(key, value)
        if self._redis is None:
            return
        encoded = base64.b64encode(value).decode("ascii")
        await self._redis.set(key, encoded, ex=self._ttl)

    def _l1_put(self, key: str, value: bytes) -> None:
        self._l1[key] = value
        self._l1.move_to_end(key)
        while len(self._l1) > L1_MAX_ENTRIES:
            self._l1.popitem(last=False)

    @property
    def l2_configured(self) -> bool:
        return self._redis is not None


_cache: ParquetCache | None = None


def get_cache() -> ParquetCache:
    """Lazy singleton. Tests construct their own instance."""
    global _cache
    if _cache is None:
        _cache = ParquetCache()
    return _cache
