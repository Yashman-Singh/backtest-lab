"""FastAPI entrypoint.

Phase 0 shipped `/healthz`. Phase 1 adds:
- Numba warmup in the lifespan startup hook so the first user request never
  pays vectorbt's 3-8s JIT cost.
- `X-Internal-Auth` shared-secret middleware on every `/internal/*` route.
- `POST /internal/validate-spec` — defensive Pydantic + family validation.
- `POST /internal/backtest` — full pipeline, returns metrics + equity curve.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import date
from typing import cast

import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app.config import get_settings
from app.metrics.core import CoreMetrics
from app.metrics.trustworthiness import TrustworthinessReport
from app.strategies.exceptions import (
    BacktestError,
    DataFetchError,
    StrategyValidationError,
)
from app.strategies.families import get_family
from app.strategies.runner import (
    DEFAULT_COST_BPS,
    DEFAULT_SLIPPAGE_BPS,
    BacktestRequest,
    run_backtest,
    warmup_numba,
)
from app.strategies.spec import StrategySpec

logger = structlog.get_logger()

INTERNAL_PREFIX = "/internal/"


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    logger.info("api.startup", phase="1-backend-core")
    try:
        warmup_numba()
    except Exception:
        # Warmup is a perf optimisation; if it fails the API still works,
        # the first real request will pay the JIT cost. Log and continue.
        logger.exception("numba.warmup_failed")
    yield
    logger.info("api.shutdown")


app = FastAPI(
    title="Backtest Lab API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def internal_auth(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Gate `/internal/*` behind the shared-secret header.

    - If the path is not `/internal/*`, pass through.
    - If the server has no secret configured, return 503 (misconfigured).
    - If the client header is missing or doesn't match, return bare 401.
    """
    if not request.url.path.startswith(INTERNAL_PREFIX):
        return await call_next(request)

    settings = get_settings()
    if settings.internal_api_secret is None:
        return Response(status_code=503)

    presented = request.headers.get("X-Internal-Auth")
    if presented is None or presented != settings.internal_api_secret:
        return Response(status_code=401)

    return await call_next(request)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness probe. No auth, no env required."""
    return {"status": "ok"}


class ValidateSpecRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: StrategySpec


class ValidateSpecResponse(BaseModel):
    ok: bool
    family: str


@app.post("/internal/validate-spec")
async def validate_spec(payload: ValidateSpecRequest) -> ValidateSpecResponse:
    """Defensive layer: validates a `StrategySpec` end-to-end (Pydantic +
    family-specific) without running a backtest. Useful for the Studio UI to
    surface errors before the user clicks Run.
    """
    family = get_family(payload.spec.family)
    try:
        family.validate(payload.spec)
    except StrategyValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ValidateSpecResponse(ok=True, family=payload.spec.family)


class BacktestApiRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spec: StrategySpec
    start_date: date
    end_date: date
    initial_capital: float = Field(default=100_000.0, gt=0.0)
    transaction_cost_bps: float = Field(default=DEFAULT_COST_BPS, ge=0.0, le=200.0)
    slippage_bps: float = Field(default=DEFAULT_SLIPPAGE_BPS, ge=0.0, le=200.0)
    risk_free_rate: float = Field(default=0.0, ge=0.0, le=0.2)


class BacktestApiResponse(BaseModel):
    metrics: CoreMetrics
    trustworthiness: TrustworthinessReport
    equity_curve: dict[str, float]
    trade_returns: list[float]


@app.post("/internal/backtest")
async def backtest(payload: BacktestApiRequest) -> BacktestApiResponse:
    """Run a backtest. Validates the spec, fetches prices, executes the
    family template, computes metrics, returns the equity curve as a
    date-indexed dict (JSON-serialisable).
    """
    if payload.end_date <= payload.start_date:
        raise HTTPException(status_code=422, detail="end_date must be after start_date")

    request = BacktestRequest(
        spec=payload.spec,
        start_date=payload.start_date,
        end_date=payload.end_date,
        initial_capital=payload.initial_capital,
        transaction_cost_bps=payload.transaction_cost_bps,
        slippage_bps=payload.slippage_bps,
        risk_free_rate=payload.risk_free_rate,
    )

    try:
        result = await run_backtest(request)
    except StrategyValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DataFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except BacktestError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    # The equity curve index is a DatetimeIndex (set by the price loader);
    # pandas types it as Hashable so we cast to satisfy pyright.
    equity_dict = {
        cast(pd.Timestamp, idx).isoformat(): float(v) for idx, v in result.equity_curve.items()
    }

    return BacktestApiResponse(
        metrics=result.metrics,
        trustworthiness=result.trustworthiness,
        equity_curve=equity_dict,
        trade_returns=[float(v) for v in result.trade_returns.tolist()],
    )
