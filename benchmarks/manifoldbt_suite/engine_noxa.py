"""noxa adapter.

Public API only: a ``Strategy`` that computes its indicators with ``noxa.indicators`` and one call
to ``run_backtest``, then reading the headline numbers off the result. Building the ``MarketData``
panel happens once, before timing, as every other engine is handed its data ready to use.

Conventions, chosen to line up with the reference
-------------------------------------------------
* ``execution="same_close"`` fills at the close of the signal bar, the reference's ``signal_delay=0``
  plus ``execution_price="AtClose"``. Noxa's default is the next open; this one is optimistic.
* Full-equity sizing is what ``Signals`` does. Fixed units go through ``Orders`` with a
  ``target_units`` size, given only on the bars where the target changes.
* ``multi_asset`` is one shared account (``portfolio="shared"``).
* ``noxa.indicators.ema`` emits from bar ``span - 1`` and its ``rsi`` is seeded on the first delta,
  which moves one round-trip near the start. ``ema_rsi_fees`` therefore computes both in pandas,
  with the very definitions of the vectorbt adapter: slower than Noxa's own indicators.
* Ratios are annualised on per-bar returns, not on daily ones: the basis is ``native``.
"""

from __future__ import annotations

import importlib.metadata as md
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import data as data_mod
import numpy as np
import pandas as pd
from noxa import BacktestConfig, MarketData, run_backtest
from noxa import indicators as ta
from noxa.strategy import Orders, Signals, Strategy
from workloads import CAPITAL, WORKLOADS


def _ema(close, span):
    return close.ewm(span=span, adjust=False).mean()


def _rsi(close, period):
    """Wilder's RSI, seeded with the simple average of the first ``period`` deltas."""
    delta = close.diff()
    gain, loss = delta.clip(lower=0.0), -delta.clip(upper=0.0)
    for side in (gain, loss):
        side.iloc[period] = side.iloc[1 : period + 1].mean()
        side.iloc[:period] = np.nan
    gain, loss = (side.ewm(alpha=1.0 / period, adjust=False).mean() for side in (gain, loss))
    return (100.0 - 100.0 / (1.0 + gain / loss)).where(loss != 0.0, 100.0)


NAME = "noxa"


def probe() -> dict[str, Any]:
    return {"engine": NAME, "version": md.version("noxa")}


@dataclass(frozen=True)
class Crossover(Strategy):
    """Long while the fast average is above the slow one, and the RSI, if any, inside its band."""

    fast: int = 30
    slow: int = 150
    exponential: bool = False
    rsi_period: int = 0
    rsi_lo: float = 0.0
    rsi_hi: float = 100.0
    units: float = 0.0  # 0: the whole account

    def generate(self, data):
        average = _ema if self.exponential else ta.sma
        level = average(data.close, self.fast) > average(data.close, self.slow)
        if self.rsi_period:
            rsi = _rsi(data.close, self.rsi_period)
            level &= (rsi > self.rsi_lo) & (rsi < self.rsi_hi)
        if not self.units:
            return Signals(level, ~level)
        held = level.to_numpy()
        size = np.full(held.shape, np.nan, order="F")
        change = held.copy()
        change[1:] ^= held[:-1]
        size[change] = np.where(held[change], self.units, 0.0)
        return Orders(
            pd.DataFrame(size, index=level.index, columns=level.columns, copy=False), "target_units"
        )


def prepare(key: str, df, workdir: str | None = None) -> Callable[[], dict[str, Any]]:
    """Untimed setup; returns the closure the harness times."""
    p = WORKLOADS[key].params
    assets = int(p.get("assets", 1))
    frames = data_mod.make_universe(len(df), assets) if assets > 1 else {1: df}
    data = MarketData.from_frames(
        {f"A{sid}": frame.set_index("timestamp") for sid, frame in frames.items()}, "1m"
    )
    strategy = Crossover(
        fast=p["fast"],
        slow=p["slow"],
        exponential=key == "ema_rsi_fees",
        rsi_period=p.get("rsi_period", 0),
        rsi_lo=p.get("rsi_lo", 0.0),
        rsi_hi=p.get("rsi_hi", 100.0),
        units=p.get("units", 0.0),
    )
    config = BacktestConfig(
        init_cash=CAPITAL,
        fees=float(p.get("fee_bps", 0.0)) / 10_000.0,
        slippage=float(p.get("slippage_bps", 0.0)) / 10_000.0,
        execution="same_close",
        portfolio="shared" if assets > 1 else "independent",
        sl_stop=p["sl_pct"] / 100.0 if "sl_pct" in p else None,
        tp_stop=p["tp_pct"] / 100.0 if "tp_pct" in p else None,
        benchmark=None,
    )
    wants_metrics = bool(p.get("metrics"))

    def run() -> dict[str, Any]:
        result = run_backtest(data, strategy, config)
        final = float(result.sim.equity[-1])
        out = {
            "total_return": final / CAPITAL - 1.0,
            "final_equity": final,
            "round_trips": int(result.sim.closed_trades.shape[1]),
            "fills": len(result.sim.order_idx),
            "total_fees": float(result.sim.order_fees.sum()),
        }
        if wants_metrics:
            summary = result.summary()
            out.update(
                {
                    name: float(summary[name])
                    for name in ("max_drawdown", "sharpe", "sortino", "volatility")
                }
            )
        return out

    return run
