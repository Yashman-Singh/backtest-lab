"""Signal payload type shared between family modules and the runner.

Lives in its own module so family files can import it without pulling in
`app.strategies.families.__init__` (which itself imports each family — that
would create a circular import).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SignalFrames:
    """Wide DataFrames keyed by ticker, indexed by date, dtype bool."""

    entries: pd.DataFrame
    exits: pd.DataFrame
