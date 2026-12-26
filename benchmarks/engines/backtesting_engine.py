# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["backtesting==0.6.6", "numpy", "pandas"]
# ///
"""backtesting.py : une `Strategy`, un actif par run. Le glissement est ajouté aux frais."""

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from common import FEE, SLIP, STOP, TARGET, main

CASH = 1e9  # quantités entières : un grand capital rend l'arrondi négligeable


class LongOnly(Strategy):
    def init(self):
        pass

    def next(self):
        if self.data.sell[-1]:
            self.position.close()
        elif self.data.buy[-1] and not self.position:
            self.buy()


class LongShort(Strategy):
    def init(self):
        pass

    def next(self):
        price = self.data.Close[-1]
        if self.data.flat[-1]:
            self.position.close()
        elif self.data.buy[-1] and not self.position.is_long:
            self.position.close()
            self.buy(sl=price * (1 - STOP), tp=price * (1 + TARGET))
        elif self.data.sell[-1] and not self.position.is_short:
            self.position.close()
            self.sell(sl=price * (1 + STOP), tp=price * (1 - TARGET))


def frames(d, **columns):
    index = pd.DatetimeIndex(d.ts)
    fields = {"Open": d.open, "High": d.high, "Low": d.low, "Close": d.close, "Volume": d.volume}
    return [
        pd.DataFrame({k: v[:, i] for k, v in {**fields, **columns}.items()}, index=index)
        for i in range(d.close.shape[1])
    ]


def runner(strategy):
    def run(state):
        final, orders = [], 0
        for bars in state:
            stats = Backtest(
                bars, strategy, cash=CASH, commission=FEE + SLIP, finalize_trades=True
            ).run()
            final.append(stats["Equity Final [$]"] / CASH)
            orders += 2 * int(stats["# Trades"])
        return np.array(final), orders

    return run


if __name__ == "__main__":
    long_only = (lambda d: frames(d, buy=d.entries, sell=d.exits)), runner(LongOnly)
    both = (lambda d: frames(d, buy=d.longs, sell=d.shorts, flat=d.flat)), runner(LongShort)
    main("backtesting", {"un_actif": long_only, "panel": long_only, "stops": both})
