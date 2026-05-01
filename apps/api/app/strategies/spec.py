"""Pydantic v2 models for the Strategy DSL (spec.md §5.2).

The LLM never writes Python. It fills out `StrategySpec`. Every model has
`extra="forbid"` so any hallucinated field is rejected at the boundary.

`family` is a routing key: each family module under
`app.strategies.families` validates that the entry/exit conditions match its
template's expectations and raises `StrategyValidationError` if not.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

IndicatorName = Literal[
    "sma",
    "ema",
    "rsi",
    "macd",
    "bbands",
    "atr",
    "vix",
    "yield_10y",
]

ConditionType = Literal["crossover", "crossunder", "above", "below", "between"]

LeftOperand = Literal["price", "returns", "volume"]

FamilyName = Literal[
    "moving_average_crossover",
    "momentum",
    "mean_reversion",
    "pairs_trading",
    "regime_filter",
]


class IndicatorRef(BaseModel):
    """Reference to a precomputed indicator with its window length."""

    model_config = ConfigDict(extra="forbid")

    name: IndicatorName
    window: int = Field(ge=2, le=500)


class Condition(BaseModel):
    """A boolean condition over indicators, raw price/returns/volume, or a
    constant.

    `left` is always something computed from market data. `right` is either
    another indicator/series or a numeric constant (for `above`/`below`/
    `between`). Family validators enforce stricter pairings.
    """

    model_config = ConfigDict(extra="forbid")

    type: ConditionType
    left: IndicatorRef | LeftOperand
    right: IndicatorRef | float


class StrategySpec(BaseModel):
    """The complete, validated specification of a strategy.

    Validation flow:
    1. Pydantic enforces the schema (`extra="forbid"` on every nested model).
    2. The family module under `app.strategies.families` is dispatched on
       `family` and runs `validate(spec)` to check semantic consistency
       (e.g., MA crossover requires two SMA/EMA indicators on `price`).
    3. The runner executes the family's pre-written vectorbt template.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(max_length=80)
    family: FamilyName
    universe: list[str] = Field(min_length=1, max_length=50)
    entry_conditions: list[Condition] = Field(min_length=1, max_length=5)
    exit_conditions: list[Condition] = Field(min_length=1, max_length=5)
    position_sizing: Literal["equal_weight", "vol_target", "kelly_fraction"]
    rebalance: Literal["daily", "weekly", "monthly"]
    holding_period_days: int | None = Field(default=None, ge=1, le=252)
    stop_loss_pct: float | None = Field(default=None, ge=0.005, le=0.5)
