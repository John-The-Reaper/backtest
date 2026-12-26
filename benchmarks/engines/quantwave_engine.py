# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["quantwave[polars]==0.13.2", "numpy", "pandas", "pyarrow"]
# ///
"""quantwave : `LazyFrame.bt`, moteur Rust, un livre indépendant par symbole.

Le signal vaut une quantité fixe d'une unité, sans réinvestir le capital : le résultat final ne se
compare pas à celui des autres moteurs. Un seul prix par barre, ici l'ouverture.
"""

import warnings

import numpy as np
import polars as pl
from common import FEE, SLIP, main

warnings.filterwarnings("ignore")
import quantwave  # noqa: F401  (enregistre LazyFrame.bt)

COSTS = {"commission_bps": FEE * 1e4, "slippage_bps": SLIP * 1e4, "initial_cash": 1e6}


def position(d):
    state = np.zeros(d.close.shape[1])
    out = np.empty_like(d.close)
    for t in range(len(out)):
        state = np.where(d.exits[t], 0.0, np.where(d.entries[t], 1.0, state))
        out[t] = state
    return out


def signals(d):
    held = position(d)
    return [
        pl.DataFrame({"timestamp": d.ts // 1_000_000, "close": d.open[:, i], "signal": held[:, i]})
        for i in range(d.close.shape[1])
    ]


def long_only(state):
    final, orders = [], 0
    for bars in state:
        out = bars.lazy().bt.backtest(signal="signal", execution_delay="next_bar", **COSTS)
        curve = out.equity_curve
        final.append(float(pl.DataFrame(curve)["equity"][-1]) / 1e6)
        orders += 2 * len(out.trades)
    return final, orders


if __name__ == "__main__":
    main("quantwave", {"un_actif": (signals, long_only), "panel": (signals, long_only)})
