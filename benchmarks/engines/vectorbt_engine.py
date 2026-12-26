# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["vectorbt==1.2.3", "numpy", "pandas"]
# ///
"""vectorbt : `Portfolio.from_signals` et `from_orders`, un appel pour tout le panel."""

import numpy as np
import pandas as pd
import vectorbt as vbt
from common import FEE, GRIDS, SLIP, STOP, TARGET, combos, main

COSTS = {"fees": FEE, "slippage": SLIP, "init_cash": 100.0, "freq": "1h"}


def frames(d, *names):
    index = pd.DatetimeIndex(d.ts, tz="UTC")
    return [pd.DataFrame(getattr(d, n), index=index) for n in names]


def late(signal):
    """Connu à la clôture de t, exécuté à t + 1 : c'est à l'appelant de décaler."""
    return signal.shift(1, fill_value=False)


def outcome(portfolio, start):
    return portfolio.final_value().to_numpy() / start, len(portfolio.orders.records_arr)


def long_only(state):
    close, open_, entries, exits = state
    pf = vbt.Portfolio.from_signals(close, late(entries), late(exits), price=open_, **COSTS)
    return outcome(pf, 100.0)


def stops(state):
    close, open_, high, low, longs, shorts, flat = state
    pf = vbt.Portfolio.from_signals(
        close,
        late(longs),
        late(flat),
        short_entries=late(shorts),
        short_exits=late(flat),
        price=open_,
        open=open_,
        high=high,
        low=low,
        sl_stop=STOP,
        tp_stop=TARGET,
        **COSTS,
    )
    return outcome(pf, 100.0)


def weights(state):
    close, target = state
    pf = vbt.Portfolio.from_orders(
        close,
        size=target.shift(1),
        size_type="targetpercent",
        group_by=True,
        cash_sharing=True,
        call_seq="auto",
        fees=FEE,
        init_cash=100.0,
        freq="1D",
    )
    return float(pf.final_value()) / 100.0, len(pf.orders.records_arr)


def sweep(n):
    def run(state):
        close, open_ = state
        out = []
        for window, entry in combos(n):
            rolling = close.rolling(window)
            z = (close - rolling.mean()) / rolling.std(ddof=0)
            pf = vbt.Portfolio.from_signals(
                close, late(z < -entry), late(z >= 0.0), price=open_, **COSTS
            )
            out.append(pf.final_value().sum() / (100.0 * close.shape[1]))
        return np.array(out), None

    return (lambda d: frames(d, "close", "open")), run


if __name__ == "__main__":
    signals = lambda d: frames(d, "close", "open", "entries", "exits")
    both = lambda d: frames(d, "close", "open", "high", "low", "longs", "shorts", "flat")
    main(
        "vectorbt",
        {
            "un_actif": (signals, long_only),
            "panel": (signals, long_only),
            "stops": (both, stops),
            "coupe": (lambda d: frames(d, "close", "weights"), weights),
            **{f"balayage_{n}": sweep(n) for n in GRIDS},
        },
    )
