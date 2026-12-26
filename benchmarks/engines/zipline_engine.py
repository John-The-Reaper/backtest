# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["zipline-reloaded==3.2.1", "numpy", "pandas"]
# ///
"""zipline-reloaded : barres journalières, calendrier continu, ordres servis à la clôture suivante.

Zipline ne lit que des données ingérées dans un « bundle », en séances journalières ou à la
minute, à trois décimales, et négocie des titres entiers. L'épreuve de poids en coupe, en barres
journalières, est donc la seule où il est comparé.
"""

import os
import tempfile

import numpy as np
import pandas as pd
from common import FEE, main

os.environ["ZIPLINE_ROOT"] = tempfile.mkdtemp(prefix="zipline")

from zipline import run_algorithm
from zipline.api import order_target_percent, set_commission, set_slippage, symbol
from zipline.data.bundles import ingest, register
from zipline.finance import commission, slippage

CASH = 1e8


def prepare(d):
    index = pd.DatetimeIndex(d.ts)
    names = [f"S{i:03d}" for i in range(d.close.shape[1])]

    def load(environ, assets, minute, daily, adjustments, *_args, show_progress, **_kwargs):
        assets.write(
            pd.DataFrame(
                {
                    "symbol": names,
                    "asset_name": names,
                    "exchange": "SIM",
                    "start_date": index[0],
                    "end_date": index[-1],
                }
            )
        )
        daily.write(
            (
                i,
                pd.DataFrame(
                    {f: getattr(d, f)[:, i] for f in ("open", "high", "low", "close")}
                    | {"volume": np.full(len(index), 4e9)},
                    index=index,
                ),
            )
            for i in range(len(names))
        )
        adjustments.write()

    register(
        "noxa-bench",
        lambda environ, assets, minute, daily, adjustments, calendar, start, end, cache, show_progress, output: (
            load(environ, assets, minute, daily, adjustments, show_progress=show_progress)
        ),
        calendar_name="24/7",
        start_session=index[0],
        end_session=index[-1],
    )
    ingest("noxa-bench", show_progress=False)
    return index, names, d.weights


def weights(state):
    index, names, target = state
    # avec le calendrier continu, la séance n° k lit et exécute les prix de la barre k - 1
    rows = {t + 1: target[t] for t in np.flatnonzero(~np.isnan(target).all(axis=1))}

    def initialize(context):
        context.assets = [symbol(name) for name in names]
        context.bar = -1
        set_commission(commission.PerDollar(cost=FEE))
        set_slippage(slippage.FixedBasisPointsSlippage(basis_points=0.0, volume_limit=1.0))

    def handle_data(context, data):
        context.bar += 1
        if context.bar in rows:
            for asset, w in zip(context.assets, rows[context.bar], strict=True):
                order_target_percent(asset, w)

    out = run_algorithm(
        start=index[0],
        end=index[-1],
        initialize=initialize,
        handle_data=handle_data,
        capital_base=CASH,
        bundle="noxa-bench",
        data_frequency="daily",
        trading_calendar=calendar(),
        benchmark_returns=pd.Series(0.0, index=index),
    )
    return out["portfolio_value"].iloc[-1] / CASH, int(out["transactions"].map(len).sum())


def calendar():
    from zipline.utils.calendar_utils import get_calendar

    return get_calendar("24/7")


if __name__ == "__main__":
    main("zipline-reloaded", {"coupe": (prepare, weights)})
