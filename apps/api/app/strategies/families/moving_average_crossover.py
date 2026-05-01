"""Moving average crossover family.

Template shape:
- Exactly one entry condition of type `crossover` between two MA indicators
  on `price`. The faster (smaller window) is the `left`; the slower
  (larger window) is the `right`. SMA and EMA both allowed.
- Exactly one exit condition of type `crossunder` between the same two
  indicators (mirrored), or `below` price/MA, or `above` price/MA. Phase 1
  only supports the symmetric `crossunder` case.

`validate` enforces these constraints and raises `StrategyValidationError`
on mismatch — the runner trusts the family module to reject anything its
template can't faithfully execute.

`build_signals` computes the indicators with pandas (vectorised, no loops),
returns boolean entry/exit DataFrames keyed per ticker. NaN during the
warmup window is preserved — the runner masks NaN periods so no trades
fire during the indicator's lead-in (no look-ahead).
"""

from __future__ import annotations

from typing import cast

import pandas as pd

from app.strategies.exceptions import StrategyValidationError
from app.strategies.signals import SignalFrames
from app.strategies.spec import Condition, IndicatorRef, StrategySpec


def _is_ma(ref: IndicatorRef | object) -> bool:
    return isinstance(ref, IndicatorRef) and ref.name in ("sma", "ema")


def _expect_ma_pair(condition: Condition, kind: str) -> tuple[IndicatorRef, IndicatorRef]:
    """Pull the two MA indicators out of an entry/exit condition. Raises
    `StrategyValidationError` if the condition isn't a clean MA-vs-MA shape.
    """
    if not (_is_ma(condition.left) and _is_ma(condition.right)):
        raise StrategyValidationError(
            f"moving_average_crossover {kind} condition must compare two SMA/EMA "
            f"indicators; got left={condition.left!r}, right={condition.right!r}."
        )
    left = condition.left
    right = condition.right
    assert isinstance(left, IndicatorRef)
    assert isinstance(right, IndicatorRef)
    if left.window >= right.window:
        raise StrategyValidationError(
            f"moving_average_crossover {kind} condition: left window "
            f"({left.window}) must be strictly less than right window "
            f"({right.window}); the faster MA is the left operand."
        )
    return left, right


def validate(spec: StrategySpec) -> None:
    if spec.family != "moving_average_crossover":
        raise StrategyValidationError(
            f"Routing error: family '{spec.family}' dispatched to "
            f"moving_average_crossover validator."
        )
    if len(spec.entry_conditions) != 1 or len(spec.exit_conditions) != 1:
        raise StrategyValidationError(
            "moving_average_crossover requires exactly 1 entry and 1 exit condition."
        )

    entry = spec.entry_conditions[0]
    exit_ = spec.exit_conditions[0]

    if entry.type != "crossover":
        raise StrategyValidationError(
            f"moving_average_crossover entry condition must be 'crossover'; got '{entry.type}'."
        )
    if exit_.type != "crossunder":
        raise StrategyValidationError(
            f"moving_average_crossover exit condition must be 'crossunder'; got '{exit_.type}'."
        )

    entry_fast, entry_slow = _expect_ma_pair(entry, "entry")
    exit_fast, exit_slow = _expect_ma_pair(exit_, "exit")

    if (entry_fast.window != exit_fast.window) or (entry_slow.window != exit_slow.window):
        raise StrategyValidationError(
            "moving_average_crossover entry and exit must use the same MA windows "
            f"(entry {entry_fast.window}/{entry_slow.window}, "
            f"exit {exit_fast.window}/{exit_slow.window})."
        )


def _ma(prices: pd.Series, kind: str, window: int) -> pd.Series:
    if kind == "sma":
        return cast(pd.Series, prices.rolling(window=window, min_periods=window).mean())
    if kind == "ema":
        # adjust=False matches the standard recursive EMA definition; same
        # warmup convention (NaN until `window` observations have been seen).
        return cast(
            pd.Series,
            prices.ewm(span=window, adjust=False, min_periods=window).mean(),
        )
    raise StrategyValidationError(f"Unsupported MA kind: {kind}")


def build_signals(spec: StrategySpec, prices: pd.DataFrame) -> SignalFrames:
    validate(spec)

    entry = spec.entry_conditions[0]
    fast_ref = entry.left
    slow_ref = entry.right
    assert isinstance(fast_ref, IndicatorRef)
    assert isinstance(slow_ref, IndicatorRef)

    entries = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=bool)
    exits = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=bool)

    for ticker in prices.columns:
        series = cast(pd.Series, prices[ticker])
        fast = _ma(series, fast_ref.name, fast_ref.window)
        slow = _ma(series, slow_ref.name, slow_ref.window)

        diff = fast - slow
        prev = diff.shift(1)
        # crossover: prev <= 0 AND now > 0; crossunder: prev >= 0 AND now < 0.
        # NaN comparisons are False, so warmup bars naturally produce False.
        entries[ticker] = (prev <= 0) & (diff > 0)
        exits[ticker] = (prev >= 0) & (diff < 0)

    return SignalFrames(entries=entries.fillna(False), exits=exits.fillna(False))
