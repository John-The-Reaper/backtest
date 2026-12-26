# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["bt==1.4.1", "numpy", "pandas"]
# ///
"""bt : arbre de portefeuille, poids cibles. Le glissement est ajouté aux frais."""

import bt
import numpy as np
import pandas as pd
from common import FEE, SLIP, main


def costs(rate):
    return lambda quantity, price: abs(quantity) * price * rate


def simulate(name, prices, target, rate):
    # consigne connue à la clôture de t, exécutée à la clôture suivante
    strategy = bt.Strategy(
        name,
        [
            bt.algos.RunOnDate(*target.index),
            bt.algos.WeighTarget(target),
            bt.algos.Rebalance(),
        ],
    )
    test = bt.Backtest(
        strategy,
        prices,
        initial_capital=1e6,
        commissions=costs(rate),
        integer_positions=False,
        progress_bar=False,
    )
    bt.run(test)
    trades = test.strategy.get_transactions()
    return float(test.strategy.value) / 1e6, len(trades)


def signals(d):
    index = pd.DatetimeIndex(d.ts)
    out = []
    for i in range(d.close.shape[1]):
        name, held, rows, values = f"S{i:03d}", False, [], []
        for t in np.flatnonzero(d.entries[:, i] | d.exits[:, i]):
            wanted = not d.exits[t, i]
            if wanted != held:
                held = wanted
                rows.append(t)  # l'ouverture suivante vaut cette clôture
                values.append(float(wanted))
        out.append(
            (
                name,
                pd.DataFrame({name: d.close[:, i]}, index=index),
                pd.DataFrame({name: values}, index=index[rows]),
            )
        )
    return out


def long_only(state):
    results = [simulate(name, prices, target, FEE + SLIP) for name, prices, target in state]
    return [final for final, _ in results], sum(orders for _, orders in results)


def target(d):
    index = pd.DatetimeIndex(d.ts)
    prices = pd.DataFrame(d.close, index=index).add_prefix("S")
    wanted = pd.DataFrame(d.weights, index=index).add_prefix("S").shift(1).dropna(how="all")
    return prices, wanted


if __name__ == "__main__":
    main(
        "bt",
        {
            "un_actif": (signals, long_only),
            "panel": (signals, long_only),
            "coupe": (target, lambda state: simulate("coupe", *state, FEE)),
        },
    )
