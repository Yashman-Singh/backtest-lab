"""End-to-end runner test on synthetic prices with deterministic crossovers.

Per the build-plan amendment: this test asserts the **exact trade count**
and that the computed Sharpe is within ±0.01 of a hand-computed reference.
The reference derivation lives in the comment block above the assertion so
the next person reading can audit it without having to rerun the test.

The synthetic price series is engineered so SMA(3) crosses SMA(5):
- once upward (entry) on a known bar
- once downward (exit) on a known bar

By using zero transaction cost / slippage, the equity curve is fully
determined by the entry and exit fills — making the Sharpe analytically
recoverable from a 1-line formula over the known daily returns.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from app.strategies.runner import BacktestRequest, run_backtest_on_prices
from app.strategies.spec import StrategySpec


def _sma_crossover_spec(fast: int, slow: int) -> StrategySpec:
    return StrategySpec.model_validate(
        {
            "name": "synthetic SMA test",
            "family": "moving_average_crossover",
            "universe": ["SYN"],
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


def _synthetic_prices() -> pd.DataFrame:
    """60-bar series, three regimes:

    - bars  0..9  : monotone decline 110 -> 101
    - bars 10..19 : monotone rise    100 -> 109
    - bars 20..29 : monotone decline 110 -> 101
    - bars 30..59 : flat at 100

    With SMA(3) vs SMA(5), the faster MA leads the slower in both directions.
    Working through the windowed averages bar-by-bar produces:
      - SMA(3) crosses ABOVE SMA(5) on bar 13 (price = 103) -> ENTRY
      - SMA(3) crosses BELOW SMA(5) on bar 23 (price = 107) -> EXIT
    """
    seg_decline_a = np.arange(110, 100, -1, dtype=float)  # 110..101 (10 bars)
    seg_rise = np.arange(100, 110, 1, dtype=float)  # 100..109 (10 bars)
    seg_decline_b = np.arange(110, 100, -1, dtype=float)  # 110..101 (10 bars)
    seg_flat = np.full(30, 100.0)
    prices = np.concatenate([seg_decline_a, seg_rise, seg_decline_b, seg_flat])
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="B")
    return pd.DataFrame({"SYN": prices}, index=idx)


def test_sma_crossover_runner_produces_expected_trade_and_sharpe() -> None:
    # ------------------------------------------------------------------
    # Hand-computed reference (auditable; do not delete the math below).
    # ------------------------------------------------------------------
    # Price series: defined in `_synthetic_prices()`. With SMA(3) and SMA(5):
    #
    #   bar  price   SMA(3)    SMA(5)    diff = SMA(3) - SMA(5)
    #   ---  -----   -------   -------   -----------------------
    #    4   106     107.0     108.0     -1.000
    #    5   105     106.0     107.0     -1.000
    #   ...   (steady decline, diff stays at -1.0)
    #   12   102     101.0     101.2     -0.200
    #   13   103     102.0     101.4     +0.600   <- crossover (entry)
    #   14   104     103.0     102.0     +1.000
    #   ...   (steady rise, diff stays positive)
    #   22   108     109.0     108.8     +0.200
    #   23   107     108.0     108.6     -0.600   <- crossunder (exit)
    #
    # Trade: enter at close[13]=$103, exit at close[23]=$107.
    # n_trades = 1.
    #
    # With init_cash=$100,000 and zero costs, vectorbt buys
    #   shares = 100_000 / 103 = 970.873786...
    # Equity curve (vbt.Portfolio.value()) at each bar:
    #   bars  0..13 : $100,000.00 (cash, no position; entry at close of 13)
    #   bar   14    : 970.874 * 104 = $100,970.87
    #   bar   15    : 970.874 * 105 = $101,941.75
    #   bar   16    : 970.874 * 106 = $102,912.62
    #   bar   17    : 970.874 * 107 = $103,883.50
    #   bar   18    : 970.874 * 108 = $104,854.37
    #   bar   19    : 970.874 * 109 = $105,825.24
    #   bar   20    : 970.874 * 110 = $106,796.12
    #   bar   21    : 970.874 * 109 = $105,825.24
    #   bar   22    : 970.874 * 108 = $104,854.37
    #   bar   23    : 970.874 * 107 = $103,883.50  (sold to cash)
    #   bars 24..59 : $103,883.50 (cash, flat)
    #
    # Daily returns (pct_change, dropna -> 59 values). The non-zero ones are:
    #   r14 = 104/103 - 1 = +0.00970874
    #   r15 = 105/104 - 1 = +0.00961538
    #   r16 = 106/105 - 1 = +0.00952381
    #   r17 = 107/106 - 1 = +0.00943396
    #   r18 = 108/107 - 1 = +0.00934579
    #   r19 = 109/108 - 1 = +0.00925926
    #   r20 = 110/109 - 1 = +0.00917431
    #   r21 = 109/110 - 1 = -0.00909091
    #   r22 = 108/109 - 1 = -0.00917431
    #   r23 = 107/108 - 1 = -0.00925926
    # All other 49 bars: 0.0.
    #
    # sum(r)        = 0.03853677
    # mean(r)       = 0.03853677 / 59 = 0.00065317
    # std(r, ddof=1):
    #   sum((r - mean)^2) ≈ 0.00085088
    #   variance         = 0.00085088 / 58 = 1.4670e-5
    #   stdev            = sqrt(1.4670e-5)  = 0.0038302
    # Annualised Sharpe = mean / stdev * sqrt(252)
    #                   = 0.00065317 / 0.0038302 * 15.8745
    #                   ≈ 2.708
    #
    # Tolerance: ±0.01 absolute. The result is robust to vectorbt's exact
    # share-rounding because pct_change normalises by prior equity, which
    # cancels the share count.
    expected_trade_count = 1
    expected_sharpe = 2.708

    prices = _synthetic_prices()
    spec = _sma_crossover_spec(fast=3, slow=5)

    request = BacktestRequest(
        spec=spec,
        start_date=date(2024, 1, 1),
        end_date=date(2024, 12, 31),
        initial_capital=100_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        risk_free_rate=0.0,
    )

    result = run_backtest_on_prices(request, prices)

    assert result.metrics["n_trades"] == expected_trade_count, (
        f"expected exactly {expected_trade_count} trade, got {result.metrics['n_trades']}"
    )
    assert abs(result.metrics["sharpe"] - expected_sharpe) <= 0.01, (
        f"sharpe {result.metrics['sharpe']:.4f} differs from reference {expected_sharpe} "
        f"by more than 0.01"
    )

    # Sanity: total return should match (exit - entry) / entry within machine
    # precision, since costs and slippage are zero.
    expected_total_return = 107.0 / 103.0 - 1.0
    assert abs(result.metrics["total_return"] - expected_total_return) <= 1e-4
