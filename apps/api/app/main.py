"""FastAPI entrypoint.

Phase 0 shipped `/healthz`. Phase 1 added:
- Numba warmup in the lifespan startup hook so the first user request never
  pays vectorbt's 3-8s JIT cost.
- `X-Internal-Auth` shared-secret middleware on every `/internal/*` route.
- `POST /internal/validate-spec` — defensive Pydantic + family validation.
- `POST /internal/backtest` — full pipeline, returns metrics + equity curve.

Phase 2 adds the LLM layer:
- `POST /internal/translate` — English -> StrategySpec (Anthropic structured outputs).
- `POST /internal/critique`  — backtest metrics -> list of overfitting risks.
- `POST /internal/explain`   — backtest metrics -> streaming narrative (SSE).
"""

import hmac
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import date
from typing import cast

import pandas as pd
import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.config import get_settings
from app.llm.anthropic_client import LLMConfigError, LLMResponseError
from app.llm.critique import CritiqueReport
from app.llm.critique import critique as run_critique
from app.llm.explain import stream_explanation
from app.llm.translate import translate as run_translate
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

# FastAPI is not browser-facing (Next.js route handlers are the only callers).
# Deny all cross-origin requests explicitly rather than relying on the default.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_methods=[],
    allow_headers=[],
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
    if presented is None or not hmac.compare_digest(presented, settings.internal_api_secret):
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


# ---------------------------------------------------------------------------
# Phase 2 — LLM endpoints
# ---------------------------------------------------------------------------


def _llm_error_to_http(exc: LLMResponseError) -> HTTPException:
    """Surface upstream LLM failures as 502 with the exact upstream status
    in the detail message. Per the Phase 2 stop-point: no silent fallback —
    a 4xx from Anthropic (e.g. structured-output schema rejection) appears
    as 502 to the client with the verbatim error so the surface mismatch
    is visible end-to-end.
    """
    detail = f"upstream={exc.status_code}: {exc}" if exc.status_code is not None else str(exc)
    return HTTPException(status_code=502, detail=detail)


class TranslateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=4000)


class TranslateResponse(BaseModel):
    spec: StrategySpec


@app.post("/internal/translate")
async def translate(payload: TranslateRequest) -> TranslateResponse:
    """English -> StrategySpec via Anthropic structured outputs."""
    try:
        spec = await run_translate(payload.prompt)
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise _llm_error_to_http(exc) from exc
    return TranslateResponse(spec=spec)


class CritiqueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: CoreMetrics
    spec_summary: StrategySpec


@app.post("/internal/critique")
async def critique(payload: CritiqueRequest) -> CritiqueReport:
    """Run the trustworthiness critique pass on a backtest result."""
    try:
        return await run_critique(payload.metrics, payload.spec_summary.model_dump())
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise _llm_error_to_http(exc) from exc


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metrics: CoreMetrics
    spec_summary: StrategySpec


@app.post("/internal/explain")
async def explain(payload: ExplainRequest) -> StreamingResponse:
    """Stream a plain-English explanation of a backtest result as SSE.

    Each event is a `data: <chunk>\\n\\n` frame. The first frame is the
    non-advice disclaimer (emitted by the underlying generator).
    """

    async def event_stream() -> AsyncGenerator[bytes]:
        try:
            spec_dict = payload.spec_summary.model_dump()
            async for chunk in stream_explanation(dict(payload.metrics), spec_dict):
                # SSE framing: escape newlines per the spec — each line in
                # the data field becomes its own `data:` line.
                for line in chunk.splitlines() or [""]:
                    yield f"data: {line}\n".encode()
                yield b"\n"
        except LLMConfigError as exc:
            yield f"event: error\ndata: {exc}\n\n".encode()
        except LLMResponseError as exc:
            yield f"event: error\ndata: {exc}\n\n".encode()

    # Per spec.md §9.1 streaming routes must be force-dynamic; FastAPI does
    # this implicitly by returning a StreamingResponse.
    return StreamingResponse(event_stream(), media_type="text/event-stream")
