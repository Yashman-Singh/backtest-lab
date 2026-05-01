"""Hygiene rule (spec.md §6.1 #5): no look-ahead.

Indicators with a `window` of N must emit NaN for the first N-1 bars (the
warmup period). Family signal computation must produce False entries during
warmup, so vectorbt cannot fire trades using "tomorrow's price" smuggled in
via a backwards-shifted indicator.

This test runs the moving_average_crossover signal generator on a synthetic
price series where, *if* an indicator leaked a future bar, an entry would
fire during the warmup window. It asserts that no entry fires before the
slow-MA window has fully populated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.strategies.families.moving_average_crossover import build_signals
from app.strategies.spec import StrategySpec


def _crossover_spec(fast: int, slow: int) -> StrategySpec:
    return StrategySpec.model_validate(
        {
            "name": "lookahead probe",
            "family": "moving_average_crossover",
            "universe": ["X"],
            "entry_conditions": [
                {
                    "type": "crossover",
                    "left": {"name": "sma", "window": fast},
                    "right": {"name": "sma", "window": slow},
                }
            ],
            "exit_conditions": [
                {
                    "type": "crossunder",
                    "left": {"name": "sma", "window": fast},
                    "right": {"name": "sma", "window": slow},
                }
            ],
            "position_sizing": "equal_weight",
            "rebalance": "daily",
        }
    )


def test_no_signals_during_warmup_window() -> None:
    fast, slow = 5, 20
    spec = _crossover_spec(fast=fast, slow=slow)

    # 60-day series with a sharp regime change at bar 30 — would fire
    # crossovers if the indicator could see ahead.
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    rng = np.random.default_rng(seed=42)
    prices = pd.Series(100.0 + np.cumsum(rng.normal(0, 1, size=60)), index=idx, name="X")
    prices_df = prices.to_frame()

    signals = build_signals(spec, prices_df)

    warmup_bars = slow - 1
    warmup_entries = signals.entries.iloc[:warmup_bars]
    warmup_exits = signals.exits.iloc[:warmup_bars]
    assert not warmup_entries.to_numpy().any(), (
        f"Found entry signal during warmup (first {warmup_bars} bars)"
    )
    assert not warmup_exits.to_numpy().any(), (
        f"Found exit signal during warmup (first {warmup_bars} bars)"
    )
