# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["backtrader==1.9.78.123", "numpy", "pandas"]
# ///
"""backtrader : boucle événementielle, ordres au marché servis à l'ouverture suivante."""

import backtrader as bt
import numpy as np
import pandas as pd
from common import FEE, SLIP, main


class Bars(bt.feeds.PandasData):
    lines = ("buy", "sell")
    params = (("buy", "buy"), ("sell", "sell"))


class LongOnly(bt.Strategy):
    """Décision à la clôture précédente, quantité calculée sur l'ouverture (cheat-on-open)."""

    def next_open(self):
        if len(self) < 2:
            return
        bar = self.data
        if self.position:
            if bar.sell[-1]:
                self.close()
        elif bar.buy[-1] and not bar.sell[-1]:
            cost = bar.open[0] * (1 + SLIP) * (1 + FEE)
            self.buy(size=self.broker.getcash() / cost * (1 - 1e-12))


class Rebalance(bt.Strategy):
    def __init__(self):
        self.rows = self.env.target_rows

    def next(self):
        row = self.rows.get(len(self) - 2)  # consigne de la veille, servie à cette clôture
        if row is None:
            return
        value = self.broker.getvalue()
        deltas = [
            (w * value / data.close[0] - self.getposition(data).size, data)
            for w, data in zip(row, self.datas, strict=True)
        ]
        for delta, data in sorted(deltas, key=lambda pair: pair[0]):
            if delta < 0:
                self.sell(data, size=-delta)
        for delta, data in deltas:
            if delta > 0:
                self.buy(data, size=delta)


def broker(cerebro, slippage):
    cerebro.broker.setcash(1e6)
    cerebro.broker.setcommission(commission=FEE)
    if slippage:
        cerebro.broker.set_slippage_perc(SLIP, slip_open=True, slip_match=True, slip_out=True)


def frames(d, **columns):
    index = pd.DatetimeIndex(d.ts)
    fields = {f: getattr(d, f) for f in ("open", "high", "low", "close", "volume")}
    return [
        pd.DataFrame({k: v[:, i] for k, v in {**fields, **columns}.items()}, index=index)
        for i in range(d.close.shape[1])
    ]


def executed(strategy):
    return sum(o.status == o.Completed for o in strategy.broker.orders)


def long_only(state):
    final, orders = [], 0
    for bars in state:
        cerebro = bt.Cerebro(stdstats=False, cheat_on_open=True)
        cerebro.adddata(Bars(dataname=bars))
        cerebro.addstrategy(LongOnly)
        broker(cerebro, True)
        strategy = cerebro.run()[0]
        final.append(cerebro.broker.getvalue() / 1e6)
        orders += executed(strategy)
    return final, orders


def weights(state):
    bars, rows = state
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.target_rows = rows
    for i, frame in enumerate(bars):
        cerebro.adddata(bt.feeds.PandasData(dataname=frame), name=str(i))
    cerebro.addstrategy(Rebalance)
    broker(cerebro, False)
    cerebro.broker.set_coc(True)
    strategy = cerebro.run()[0]
    return cerebro.broker.getvalue() / 1e6, executed(strategy)


def target(d):
    known = np.flatnonzero(~np.isnan(d.weights).all(axis=1))
    return frames(d), {int(t): d.weights[t].tolist() for t in known}


if __name__ == "__main__":
    signals = lambda d: frames(d, buy=d.entries.astype(float), sell=d.exits.astype(float))
    main(
        "backtrader",
        {
            "un_actif": (signals, long_only),
            "panel": (signals, long_only),
            "coupe": (target, weights),
        },
    )
