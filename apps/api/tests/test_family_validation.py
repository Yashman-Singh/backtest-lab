"""Family-specific semantic validation.

Pydantic accepts any condition shape the schema permits. The family module
is what rejects "structurally valid but template-incompatible" specs and
raises `StrategyValidationError`. This test pins those boundaries.
"""

from __future__ import annotations

import pytest

from app.strategies.exceptions import StrategyValidationError
from app.strategies.families import get_family
from app.strategies.spec import StrategySpec


def _spec(**overrides: object) -> StrategySpec:
    base: dict[str, object] = {
        "name": "ma test",
        "family": "moving_average_crossover",
        "universe": ["SPY"],
        "entry_conditions": [
            {
                "type": "crossover",
                "left": {"name": "sma", "window": 5},
                "right": {"name": "sma", "window": 10},
            }
        ],
        "exit_conditions": [
            {
                "type": "crossunder",
                "left": {"name": "sma", "window": 5},
                "right": {"name": "sma", "window": 10},
            }
        ],
        "position_sizing": "equal_weight",
        "rebalance": "daily",
    }
    base.update(overrides)
    return StrategySpec.model_validate(base)


def test_valid_ma_crossover_passes() -> None:
    family = get_family("moving_average_crossover")
    family.validate(_spec())


def test_entry_condition_must_be_crossover() -> None:
    spec = _spec(
        entry_conditions=[
            {
                "type": "above",
                "left": {"name": "sma", "window": 5},
                "right": {"name": "sma", "window": 10},
            }
        ]
    )
    with pytest.raises(StrategyValidationError):
        get_family("moving_average_crossover").validate(spec)


def test_exit_condition_must_be_crossunder() -> None:
    spec = _spec(
        exit_conditions=[
            {
                "type": "below",
                "left": {"name": "sma", "window": 5},
                "right": {"name": "sma", "window": 10},
            }
        ]
    )
    with pytest.raises(StrategyValidationError):
        get_family("moving_average_crossover").validate(spec)


def test_fast_window_must_be_less_than_slow() -> None:
    spec = _spec(
        entry_conditions=[
            {
                "type": "crossover",
                "left": {"name": "sma", "window": 50},
                "right": {"name": "sma", "window": 10},
            }
        ],
        exit_conditions=[
            {
                "type": "crossunder",
                "left": {"name": "sma", "window": 50},
                "right": {"name": "sma", "window": 10},
            }
        ],
    )
    with pytest.raises(StrategyValidationError):
        get_family("moving_average_crossover").validate(spec)


def test_entry_and_exit_must_use_same_windows() -> None:
    spec = _spec(
        exit_conditions=[
            {
                "type": "crossunder",
                "left": {"name": "sma", "window": 7},
                "right": {"name": "sma", "window": 14},
            }
        ]
    )
    with pytest.raises(StrategyValidationError):
        get_family("moving_average_crossover").validate(spec)


def test_non_ma_indicator_is_rejected() -> None:
    spec = _spec(
        entry_conditions=[
            {
                "type": "crossover",
                "left": {"name": "rsi", "window": 5},
                "right": {"name": "sma", "window": 10},
            }
        ]
    )
    with pytest.raises(StrategyValidationError):
        get_family("moving_average_crossover").validate(spec)


def test_unimplemented_family_raises() -> None:
    with pytest.raises(StrategyValidationError):
        get_family("momentum")
