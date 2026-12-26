# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["raptorbt==1.2.0", "numpy", "pandas"]
# ///
"""raptorbt : `run_single_backtest` par actif, `batch_single_backtest` pour les balayages.

Une position à la fois et un seul sens par run : pas de retournement long/short en un appel.
"""

import numpy as np
import raptorbt as rbt
from common import FEE, GRIDS, SLIP, combos, main, zscore

CONFIG = {"initial_capital": 1e6, "fees": FEE, "slippage": SLIP, "fill_timing": "next_bar_open"}


def prepare(d):
    columns = range(d.close.shape[1])
    bars = [
        tuple(
            np.ascontiguousarray(getattr(d, f)[:, i])
            for f in ("open", "high", "low", "close", "volume")
        )
        for i in columns
    ]
    signals = [tuple(np.ascontiguousarray(s[:, i]) for s in (d.entries, d.exits)) for i in columns]
    return d.ts, bars, signals


def long_only(state):
    ts, bars, signals = state
    config = rbt.BacktestConfig(**CONFIG)
    final, orders = [], 0
    for ohlcv, (entries, exits) in zip(bars, signals, strict=True):
        m = rbt.run_single_backtest(ts, *ohlcv, entries, exits, config=config).metrics
        final.append(m.end_value / 1e6)
        orders += 2 * m.total_closed_trades + m.total_open_trades
    return final, orders


def sweep(n):
    def run(state):
        ts, bars, close = state
        config = rbt.BacktestConfig(**CONFIG)
        z = {w: zscore(close, w) for w in GRIDS[n][0]}
        total = np.zeros(n)
        for i, ohlcv in enumerate(bars):
            items = [
                rbt.BatchSingleItem(
                    str(k),
                    np.ascontiguousarray(z[w][:, i] < -e),
                    np.ascontiguousarray(z[w][:, i] >= 0.0),
                )
                for k, (w, e) in enumerate(combos(n))
            ]
            for key, out in rbt.batch_single_backtest(ts, *ohlcv, items, config=config):
                total[int(key)] += out.metrics.end_value / 1e6
        return total / len(bars), None

    return (lambda d: (*prepare(d)[:2], d.close)), run


if __name__ == "__main__":
    main(
        "raptorbt",
        {
            "un_actif": (prepare, long_only),
            "panel": (prepare, long_only),
            **{f"balayage_{n}": sweep(n) for n in GRIDS},
        },
    )
