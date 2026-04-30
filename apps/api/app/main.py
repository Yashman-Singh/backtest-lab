"""FastAPI entrypoint.

Phase 0 ships only `/healthz` and the structlog setup. Phase 1 adds the
Numba warmup hook in `lifespan` and the `/internal/*` routes guarded by the
shared-secret middleware.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Startup/shutdown hook. Numba warmup wired in Phase 1."""
    logger.info("api.startup", phase="0-scaffolding")
    yield
    logger.info("api.shutdown")


app = FastAPI(
    title="Backtest Lab API",
    version="0.0.0",
    lifespan=lifespan,
)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe. No auth, no env required."""
    return {"status": "ok"}
