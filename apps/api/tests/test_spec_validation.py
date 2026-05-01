"""Pydantic validation contracts for `StrategySpec`.

`extra="forbid"` is the security boundary against LLM hallucinations: any
field the model invents is rejected at the parsing layer, before the spec
ever reaches a family validator or the runner.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.strategies.spec import Condition, IndicatorRef, StrategySpec


def _valid_spec_dict() -> dict[str, object]:
    return {
        "name": "SPY 5/10 SMA",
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


def test_valid_spec_parses() -> None:
    spec = StrategySpec.model_validate(_valid_spec_dict())
    assert spec.family == "moving_average_crossover"
    assert spec.universe == ["SPY"]


def test_extra_field_on_spec_is_rejected() -> None:
    payload = _valid_spec_dict()
    payload["secret_backdoor"] = "rm -rf /"
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(payload)


def test_extra_field_on_indicator_is_rejected() -> None:
    payload = _valid_spec_dict()
    payload["entry_conditions"][0]["left"]["malicious"] = True  # type: ignore[index]
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(payload)


def test_unknown_indicator_name_is_rejected() -> None:
    with pytest.raises(ValidationError):
        IndicatorRef.model_validate({"name": "wizardry", "window": 10})


def test_indicator_window_out_of_range_is_rejected() -> None:
    with pytest.raises(ValidationError):
        IndicatorRef.model_validate({"name": "sma", "window": 1})  # below ge=2
    with pytest.raises(ValidationError):
        IndicatorRef.model_validate({"name": "sma", "window": 501})  # above le=500


def test_unknown_family_is_rejected() -> None:
    payload = _valid_spec_dict()
    payload["family"] = "quantum_alpha"
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(payload)


def test_empty_universe_is_rejected() -> None:
    payload = _valid_spec_dict()
    payload["universe"] = []
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(payload)


def test_unknown_condition_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Condition.model_validate(
            {
                "type": "lol_not_a_real_op",
                "left": {"name": "sma", "window": 5},
                "right": {"name": "sma", "window": 10},
            }
        )


def test_stop_loss_pct_out_of_range_is_rejected() -> None:
    payload = _valid_spec_dict()
    payload["stop_loss_pct"] = 0.9  # above le=0.5
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(payload)
