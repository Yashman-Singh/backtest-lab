"""Trustworthiness signals (spec.md §6.4) — Phase 1 stub.

Phase 4 fills in:
- Deflated Sharpe ratio (Bailey & López de Prado, 2014)
- Bootstrap CI on Sharpe (1000 resamples)
- Regime breakdown (bull/bear/sideways via SPY 200-day SMA)
- Cost-sensitivity rerun at 2x and 5x

Phase 1 emits a placeholder so the runner can include the field in its
response shape without crashing. Contract: dict with `score: int | None` and
a list of signals. The frontend treats `null` as "not yet computed."
"""

from __future__ import annotations

from typing import TypedDict


class TrustworthinessSignal(TypedDict):
    name: str
    severity: str
    message: str


class TrustworthinessReport(TypedDict):
    score: int | None
    signals: list[TrustworthinessSignal]


def compute_stub() -> TrustworthinessReport:
    """Phase 1 stub. Phase 4 replaces this with the real implementation."""
    return TrustworthinessReport(
        score=None,
        signals=[
            TrustworthinessSignal(
                name="not_implemented",
                severity="info",
                message="Trustworthiness signals are computed in Phase 4.",
            ),
        ],
    )
