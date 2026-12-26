# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["polars-backtest==0.1.7", "polars", "pyarrow", "numpy"]
# ///
"""polars-backtest : poids cibles sur un portefeuille, au format large.

Le moteur ne connaît que des frais proportionnels : le glissement y est ajouté. Un signal
devient un poids de 0 ou 1, servi à la barre suivante : le prix donné est l'ouverture.
"""

import numpy as np
import polars as pl
import polars_backtest as bt
from common import FEE, SLIP, main


def wide(ts, values):
    # le moteur exige une colonne de dates ; une barre horaire devient un jour
    days = pl.Series("date", np.arange(len(ts)), dtype=pl.Int32).cast(pl.Date)
    return pl.DataFrame(
        {"date": days, **{f"S{i:03d}": values[:, i] for i in range(values.shape[1])}}
    )


def held(d):
    """Position voulue à la clôture de chaque barre : dernière consigne, la sortie prime."""
    state = np.zeros(d.close.shape[1])
    out = np.empty_like(d.close)
    for t in range(len(out)):
        state = np.where(d.exits[t], 0.0, np.where(d.entries[t], 1.0, state))
        out[t] = state
    return out


def signals(d):
    position = held(d)
    return [
        (
            wide(d.ts, d.open[:, [i]]),
            wide(d.ts, position[:, [i]]),
            [0, *(np.flatnonzero(np.diff(position[:, i])) + 1).tolist()],
        )
        for i in range(d.close.shape[1])
    ]


def long_only(state):
    final, orders = [], 0
    for close, position, rows in state:
        out = bt.backtest_wide(
            close, position[rows], rebalance_indices=rows, fee_ratio=FEE + SLIP, tax_ratio=0.0
        )
        final.append(out["creturn"][-1])
        orders += len(rows) - 1
    return final, orders


def target(d):
    rows = np.flatnonzero(~np.isnan(d.weights).all(axis=1)).tolist()
    return wide(d.ts, d.close), wide(d.ts, np.nan_to_num(d.weights))[rows], rows


def weights(state):
    close, position, rows = state
    out = bt.backtest_wide(close, position, rebalance_indices=rows, fee_ratio=FEE, tax_ratio=0.0)
    return out["creturn"][-1], None


if __name__ == "__main__":
    main(
        "polars-backtest",
        {
            "un_actif": (signals, long_only),
            "panel": (signals, long_only),
            "coupe": (target, weights),
        },
    )
