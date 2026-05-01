"""Typed exceptions for the strategy and backtest pipeline.

These are raised explicitly at the layer where the failure is local — never
caught silently. FastAPI maps them to 422 / 500 in `main.py` so the caller
sees a structured error rather than a stack trace.
"""


class StrategyValidationError(Exception):
    """A `StrategySpec` is structurally valid (Pydantic accepted it) but the
    family-specific validator rejected the entry/exit conditions or other
    semantic constraints. Maps to HTTP 422.
    """


class BacktestError(Exception):
    """Backtest execution failed for reasons other than spec validation —
    missing data, vectorbt error, metric computation failure. Maps to HTTP 500.
    """


class DataFetchError(Exception):
    """Underlying data adapter (yfinance, FRED) failed after retries. Distinct
    from `BacktestError` so the caller can surface a different message.
    """
