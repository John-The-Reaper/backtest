# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["fast-trade==3.0.0", "polars", "numpy"]
# ///
"""fast-trade : stratégie déclarative, un actif par run, exécution à la clôture de la barre.

Le signal est connu à cette même clôture ; le glissement est ajouté aux frais. Les règles ne
lisent que des colonnes connues : le signal passe par la colonne de volume, inutilisée ici.
"""

import numpy as np
import polars as pl
from common import FEE, SLIP, main
from fast_trade import run_backtest

RULES = {
    "base_balance": 1e6,
    "freq": "1h",
    "comission": (FEE + SLIP) * 100,
    "datapoints": [],
    "enter": [["volume", ">", 0]],
    "exit": [["volume", "<", 0]],
    "exit_on_end": False,
    "start": "1990-01-01 00:00:00",
    "stop": "2050-01-01 00:00:00",
}


def signals(d):
    dates = pl.Series("date", d.ts).cast(pl.Datetime("ns")).cast(pl.Datetime("us"))
    return [
        pl.DataFrame(
            {
                "date": dates,
                **{f: getattr(d, f)[:, i] for f in ("open", "high", "low", "close")},
                "volume": np.where(d.exits[:, i], -1.0, d.entries[:, i].astype(float)),
            }
        )
        for i in range(d.close.shape[1])
    ]


def long_only(state):
    final, orders = [], 0
    for bars in state:
        frame = run_backtest(RULES, df=bars, summary=False)["df"]
        final.append(frame["adj_account_value"][-1] / 1e6)
        orders += int((frame["in_trade"].cast(pl.Int8).diff().fill_null(0) != 0).sum())
    return final, orders


if __name__ == "__main__":
    main("fast-trade", {"un_actif": (signals, long_only), "panel": (signals, long_only)})
