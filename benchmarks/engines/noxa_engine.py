# /// script
# requires-python = ">=3.12"
# dependencies = ["noxa", "luce"]
# [tool.uv.sources]
# noxa = { path = "../../packages/noxa", editable = true }
# luce = { path = "../../packages/luce", editable = true }
# ///
"""Noxa : moteur de référence du comparatif."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from common import FEE, GRIDS, SLIP, STOP, TARGET, main
from noxa import BacktestConfig, MarketData, run_backtest, run_sweep
from noxa.simulation import lob
from noxa.strategies import ZScoreReversion
from noxa.strategy import Signals, Strategy, Weights

COSTS = BacktestConfig(init_cash=100.0, fees=FEE, slippage=SLIP, execution="next_open")


@dataclass(frozen=True)
class Given(Strategy):
    """Renvoie les signaux ou les poids calculés à l'avance."""

    output: object = None

    def generate(self, data):
        return self.output


def market(d):
    index = pd.DatetimeIndex(d.ts, tz="UTC")
    names = [f"S{i:03d}" for i in range(d.close.shape[1])]
    frames = {
        name: pd.DataFrame(
            {f: getattr(d, f)[:, i] for f in ("open", "high", "low", "close", "volume")},
            index=index,
        )
        for i, name in enumerate(names)
    }
    data = MarketData.from_frames(frames, str(d.timeframe), source="synthétique")
    return data, lambda values: pd.DataFrame(values, index=data.index, columns=data.close.columns)


def result(state):
    data, strategy, config = state
    out = run_backtest(data, strategy, config)
    capital = (
        out.sim.account_value
        if out.sim.account_value is not None
        else out.equity.to_numpy()[:, None]
    )
    return capital[-1] / 100.0, len(out.sim.order_idx)


def long_only(d):
    data, frame = market(d)
    return data, Given(Signals(frame(d.entries), frame(d.exits))), COSTS


def stops(d):
    data, frame = market(d)
    signals = Signals(frame(d.longs), frame(d.flat), frame(d.shorts), frame(d.flat))
    return data, Given(signals), replace(COSTS, sl_stop=STOP, tp_stop=TARGET, stop_model="vectorbt")


def weights(d):
    data, frame = market(d)
    # Noxa n'émet pas d'ordre pour un poids reconduit à l'identique, les autres moteurs si :
    # un écart de 1e-12, une consigne sur deux, lui fait passer les mêmes ordres
    known = ~np.isnan(d.weights).all(axis=1)
    target = d.weights * (1 + 1e-12 * (np.cumsum(known) % 2))[:, None]
    config = replace(COSTS, slippage=0.0, execution="next_close", portfolio="shared")
    return data, Given(Weights(frame(target))), config


def order_book(d):
    names = (
        "bid_px",
        "bid_sz",
        "ask_px",
        "ask_sz",
        "trade_ts",
        "trade_px",
        "trade_sz",
        "trade_side",
    )
    book = lob.BookData(d.ts, *(getattr(d, n) for n in names), tick_size=float(d.tick))
    config = lob.BookConfig(
        taker_fee=0.0004, entry_latency="5ms", cancel_latency="5ms", wake_interval="100ms"
    )
    return book, lob.market_maker(size=1.0, max_position=10.0), config


def market_making(state):
    out = lob.run_book(*state)
    return out.final_equity - out.config.init_cash, len(out.fills)


def sweep(n):
    windows, entries = GRIDS[n]

    def run(data):
        out = run_sweep(data, ZScoreReversion(), {"window": windows, "entry": entries}, COSTS)
        return np.asarray(out.table["total_return"]) + 1, None

    return (lambda d: market(d)[0]), run


if __name__ == "__main__":
    main(
        "noxa",
        {
            "un_actif": (long_only, result),
            "panel": (long_only, result),
            "stops": (stops, result),
            "coupe": (weights, result),
            "carnet": (order_book, market_making),
            **{f"balayage_{n}": sweep(n) for n in GRIDS},
        },
    )
