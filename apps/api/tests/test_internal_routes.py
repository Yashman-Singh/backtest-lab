"""HTTP-layer tests for `/internal/*` routes.

Covers:
- Shared-secret middleware: 503 when secret unset on server, 401 on missing
  or mismatched header, pass-through for non-`/internal/*` paths.
- `/internal/validate-spec` happy path and validation failure (422).
- `/internal/backtest` end-to-end via patched yfinance.

The yfinance patch returns a hand-crafted price series that the Phase 1
moving_average_crossover family will treat as a valid run; we only assert
the response shape, not specific metric values (those are pinned by
test_runner_sma).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from app.data import yfinance_loader
from app.main import app


def _spec_payload() -> dict[str, object]:
    return {
        "name": "SPY 3/5 SMA",
        "family": "moving_average_crossover",
        "universe": ["SPY"],
        "entry_conditions": [
            {
                "type": "crossover",
                "left": {"name": "sma", "window": 3},
                "right": {"name": "sma", "window": 5},
            }
        ],
        "exit_conditions": [
            {
                "type": "crossunder",
                "left": {"name": "sma", "window": 3},
                "right": {"name": "sma", "window": 5},
            }
        ],
        "position_sizing": "equal_weight",
        "rebalance": "daily",
    }


@pytest.fixture
def patched_yfinance(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake(
        ticker: str,
        start: str,
        end: str,
        auto_adjust: bool = False,
        progress: bool = False,
        threads: bool = False,
    ) -> pd.DataFrame:
        idx = pd.date_range(start=start, periods=60, freq="B")
        seg_a = np.arange(110, 100, -1, dtype=float)
        seg_b = np.arange(100, 110, 1, dtype=float)
        seg_c = np.arange(110, 100, -1, dtype=float)
        seg_d = np.full(30, 100.0)
        adj = np.concatenate([seg_a, seg_b, seg_c, seg_d])
        return pd.DataFrame(
            {
                "Open": adj,
                "High": adj + 0.5,
                "Low": adj - 0.5,
                "Close": adj,
                "Adj Close": adj,
                "Volume": np.full(60, 1_000_000),
            },
            index=idx,
        )

    monkeypatch.setattr(yfinance_loader.yf, "download", _fake)


async def _client() -> AsyncClient:
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


async def test_healthz_does_not_require_secret() -> None:
    async with await _client() as c:
        r = await c.get("/healthz")
    assert r.status_code == 200


async def test_internal_route_returns_503_when_secret_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Force the secret unset on the server side regardless of local .env.
    monkeypatch.delenv("INTERNAL_API_SECRET", raising=False)
    monkeypatch.setattr(
        "app.config.Settings.model_config",
        {"env_file": None, "extra": "ignore"},
        raising=False,
    )
    from app.config import reset_settings

    reset_settings()

    async with await _client() as c:
        r = await c.post("/internal/validate-spec", json={"spec": _spec_payload()})
    assert r.status_code == 503


async def test_internal_route_rejects_missing_header(internal_secret: str) -> None:
    async with await _client() as c:
        r = await c.post("/internal/validate-spec", json={"spec": _spec_payload()})
    assert r.status_code == 401
    assert r.text == ""  # bare 401, no body


async def test_internal_route_rejects_wrong_header(internal_secret: str) -> None:
    async with await _client() as c:
        r = await c.post(
            "/internal/validate-spec",
            json={"spec": _spec_payload()},
            headers={"X-Internal-Auth": "wrong"},
        )
    assert r.status_code == 401


async def test_validate_spec_happy_path(internal_secret: str) -> None:
    async with await _client() as c:
        r = await c.post(
            "/internal/validate-spec",
            json={"spec": _spec_payload()},
            headers={"X-Internal-Auth": internal_secret},
        )
    assert r.status_code == 200
    body = r.json()
    assert body == {"ok": True, "family": "moving_average_crossover"}


async def test_validate_spec_rejects_family_mismatch(internal_secret: str) -> None:
    payload = _spec_payload()
    # crossover but with non-MA indicator -> family validator rejects
    payload["entry_conditions"] = [
        {
            "type": "crossover",
            "left": {"name": "rsi", "window": 14},
            "right": {"name": "sma", "window": 5},
        }
    ]
    async with await _client() as c:
        r = await c.post(
            "/internal/validate-spec",
            json={"spec": payload},
            headers={"X-Internal-Auth": internal_secret},
        )
    assert r.status_code == 422


async def test_backtest_endpoint_returns_metrics(
    internal_secret: str, patched_yfinance: None
) -> None:
    body = {
        "spec": _spec_payload(),
        "start_date": date(2024, 1, 1).isoformat(),
        "end_date": date(2024, 12, 31).isoformat(),
        "initial_capital": 100_000.0,
        "transaction_cost_bps": 0,
        "slippage_bps": 0,
    }
    async with await _client() as c:
        r = await c.post(
            "/internal/backtest",
            json=body,
            headers={"X-Internal-Auth": internal_secret},
        )
    assert r.status_code == 200, r.text
    payload = r.json()
    assert "metrics" in payload
    assert "trustworthiness" in payload
    assert "equity_curve" in payload
    assert payload["metrics"]["n_trades"] == 1
