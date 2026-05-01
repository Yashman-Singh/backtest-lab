"""Family registry — `StrategySpec.family` is a routing key.

Each family file exports two callables:
- `validate(spec) -> None` — raises `StrategyValidationError` if the spec's
  conditions are not consistent with this family's template.
- `build_signals(spec, prices) -> SignalFrames` — emits the boolean entry
  and exit DataFrames the runner hands to vectorbt.

The registry is a plain dict, populated at import time. Adding a new family
is one new file plus one new entry below — no schema changes.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd

from app.strategies.exceptions import StrategyValidationError
from app.strategies.families import moving_average_crossover
from app.strategies.signals import SignalFrames
from app.strategies.spec import FamilyName, StrategySpec

__all__ = ["FamilyModule", "SignalFrames", "get_family"]


class FamilyModule(Protocol):
    def validate(self, spec: StrategySpec) -> None: ...

    def build_signals(self, spec: StrategySpec, prices: pd.DataFrame) -> SignalFrames: ...


_REGISTRY: dict[FamilyName, FamilyModule] = {
    "moving_average_crossover": moving_average_crossover,  # type: ignore[dict-item]
}


def get_family(name: FamilyName) -> FamilyModule:
    """Look up a family module. Raises `StrategyValidationError` if the
    family name is structurally valid (passed Pydantic) but no implementation
    is registered yet — Phase 1 only ships `moving_average_crossover`.
    """
    family = _REGISTRY.get(name)
    if family is None:
        raise StrategyValidationError(
            f"Family '{name}' is not implemented in this build. "
            f"Phase 1 ships only 'moving_average_crossover'."
        )
    return family
