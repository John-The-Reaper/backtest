"""Mesures des modules généraux : moteur d'ordres, indicateurs, carnet d'ordres, balayage.

Données synthétiques (marches aléatoires de `gen_data.make`, carnet de
`lob.synthetic_book`) : ces temps mesurent le calcul, pas une performance de marché.

- `moteur_ordres` : la même stratégie à signaux par le noyau rapide et par le moteur
  d'ordres général (mêmes ordres attendus), puis des ordres que seul ce dernier simule.
- `indicateurs` : `noxa.indicators` contre l'équivalent pandas.
- `balayage` : un thread (noyaux parallèles par colonne) contre un thread par cœur.
- `carnet` : débit du simulateur sur carnet avec le teneur de marché fourni.

    uv run --locked --group research python benchmarks/bench_general.py <résultats.json> [rapide]
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import sys
import time
import warnings
from dataclasses import dataclass
from statistics import median

import numpy as np
from numba import njit

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from noxa import BacktestConfig, lob, run_backtest, run_sweep, threads
from noxa import indicators as ind
from noxa import order_engine as oe
from noxa.simulation.engine import simulate
from noxa.strategies import CrossSectionalMomentum
from noxa.strategy import OrderRule, Orders, Strategy

WINDOW, ENTRY, CASH, FEES, SLIPPAGE = 12, 2.0, 100.0, 0.001, 0.0005
SL_STOP, TP_STOP = 0.02, 0.03


def panel(n_symbols, n_bars):
    from gen_data import make
    from noxa import MarketData

    long = make(n_symbols, n_bars)
    frames = {
        symbol: group.drop(columns="symbol").set_index("timestamp")
        for symbol, group in long.groupby("symbol", sort=True)
    }
    return MarketData.from_frames(frames, "1h", source="synthétique")


def grid(n_combos):
    windows = {12: [12, 24, 48, 96], 48: list(range(12, 108, 12)), 192: list(range(12, 108, 6))}
    entries = {
        12: [1.5, 2.0, 2.5],
        48: [1.0, 1.4, 1.8, 2.2, 2.6, 3.0],
        192: [1 + 0.2 * k for k in range(12)],
    }
    return {"window": windows[n_combos], "entry": entries[n_combos]}


def native_modes():
    import pandas as pd
    from bench_vs_vectorbt import DriftingWeights
    from noxa import BacktestConfig
    from noxa.research.stats import zscore
    from noxa.strategies import ZScoreReversion
    from noxa.strategy import Signals, Strategy

    @dataclass(frozen=True)
    class BandReversal(Strategy):
        """Long sous la bande basse, short au-dessus de la bande haute, sinon position conservée."""

        window: int = WINDOW
        entry: float = ENTRY

        def generate(self, data):
            z = zscore(data.close, self.window)
            never = pd.DataFrame(False, index=data.index, columns=data.close.columns)
            return Signals(z < -self.entry, never, z > self.entry, never)

    costs = {"init_cash": CASH, "fees": FEES, "slippage": SLIPPAGE}
    return {
        "signaux long": (ZScoreReversion(window=WINDOW, entry=ENTRY), BacktestConfig(**costs)),
        "signaux long/short": (BandReversal(), BacktestConfig(**costs)),
        "signaux long/short avec stops": (
            BandReversal(),
            BacktestConfig(sl_stop=SL_STOP, tp_stop=TP_STOP, stop_model="vectorbt", **costs),
        ),
        "poids en coupe à chaque barre": (
            DriftingWeights(),
            BacktestConfig(init_cash=CASH * 36, fees=0.0, slippage=0.0, portfolio="shared"),
        ),
    }


def warm_ms(fn, reps):
    fn()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return round(median(times) * 1000.0, 3)


@dataclass(frozen=True)
class LimitDip(Strategy):
    """Ordre limite d'achat sous la clôture, valable `valid_for` barres, sorties attachées."""

    discount: float = 0.01
    valid_for: int = 6

    def generate(self, data):
        low = ind.rolling_min(data.close, 48)
        size = (data.close <= low).astype("float64").where(data.close <= low)
        return Orders(
            size=size * 0.5,
            size_type="target_percent",
            limit=data.close * (1.0 - self.discount),
            valid_for=self.valid_for,
            sl_stop=0.03,
            tp_stop=0.04,
        )


@njit
def _time_exit(i, col, position, cash, equity, entry, held, open_, high, low, close, z, max_bars):
    if position == 0.0:
        if z[i, col] < -2.0:
            return oe.market(1.0, oe.TARGET_PERCENT)
        return oe.no_order()
    if held >= max_bars or z[i, col] >= 0.0:
        return oe.close_position()
    return oe.no_order()


@dataclass(frozen=True)
class TimeExit(Strategy):
    """Retour à la moyenne avec sortie au temps : une règle qui lit l'âge de la position."""

    window: int = 12
    max_bars: int = 24

    def generate(self, data):
        return OrderRule(_time_exit, (ind.zscore(data.close, self.window), self.max_bars))


def order_engine(data, reps):
    rows = []
    for name, (strategy, config) in native_modes().items():
        if config.portfolio != "independent":
            continue
        output = strategy.generate(data)
        general = dataclasses.replace(config, engine="orders")
        fast = simulate(data, output, config)
        full = simulate(data, output, general)
        # avec des stops, les deux moteurs n'ont pas la même règle (niveau calculé sur la
        # clôture de la barre d'entrée pour l'un, sur le prix d'exécution pour l'autre)
        same = config.sl_stop is None and config.tp_stop is None
        if same:
            assert np.array_equal(fast.order_idx, full.order_idx), name
            assert np.allclose(fast.order_size, full.order_size, rtol=1e-9), name
            assert np.allclose(fast.equity, full.equity, rtol=1e-9), name
        rows.append(
            {
                "mode": name,
                "ordres": len(fast.order_idx),
                "ordres_moteur_ordres": len(full.order_idx),
                "noyau_rapide_ms": warm_ms(lambda o=output, c=config: simulate(data, o, c), reps),
                "moteur_ordres_ms": warm_ms(lambda o=output, c=general: simulate(data, o, c), reps),
                "mêmes_ordres": same,
            }
        )
        print(rows[-1], flush=True)
    costs = {"init_cash": CASH, "fees": FEES, "slippage": SLIPPAGE}
    extras = {
        "ordres limite valables 6 barres, stop et objectif": (
            LimitDip(),
            BacktestConfig(**costs, maker_fees=0.0002),
        ),
        "règle compilée, sortie au temps": (TimeExit(), BacktestConfig(**costs)),
        "signaux, stop suiveur, emprunt, levier 2": (
            native_modes()["signaux long/short"][0],
            BacktestConfig(**costs, trail_stop=0.03, borrow_rate=0.05, leverage=2.0),
        ),
        "momentum en coupe, compte partagé à levier 1": (
            CrossSectionalMomentum(lookback=48, top=0.25, rebalance_every=24),
            BacktestConfig(**costs, portfolio="shared", engine="orders"),
        ),
    }
    for name, (strategy, config) in extras.items():
        result = run_backtest(data, strategy, config)
        assert result.sim.engine == "orders", name
        rows.append(
            {
                "mode": name,
                "ordres": len(result.sim.order_idx),
                "moteur_ordres_ms": warm_ms(
                    lambda s=strategy, c=config: simulate(data, s.generate(data), c), reps
                ),
            }
        )
        print(rows[-1], flush=True)
    return rows


def indicator_cases(data):
    c, h, lo, v = data.close, data.high, data.low, data.volume
    delta = c.diff()
    return {
        "sma(20)": (lambda: ind.sma(c, 20), lambda: c.rolling(20).mean()),
        "ema(20)": (lambda: ind.ema(c, 20), lambda: c.ewm(span=20, adjust=False).mean()),
        "rolling_std(20)": (lambda: ind.rolling_std(c, 20), lambda: c.rolling(20).std()),
        "zscore(20)": (
            lambda: ind.zscore(c, 20),
            lambda: (c - c.rolling(20).mean()) / c.rolling(20).std(ddof=0),
        ),
        "bollinger(20)": (
            lambda: ind.bollinger(c, 20),
            lambda: (c.rolling(20).mean(), c.rolling(20).std(ddof=0)),
        ),
        "rsi(14)": (
            lambda: ind.rsi(c, 14),
            lambda: (
                delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
                / (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
            ),
        ),
        "macd(12, 26, 9)": (
            lambda: ind.macd(c),
            lambda: (
                (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean())
                .ewm(span=9, adjust=False)
                .mean()
            ),
        ),
        "atr(14)": (
            lambda: ind.atr(h, lo, c, 14),
            lambda: (
                np.maximum(h - lo, np.maximum((h - c.shift()).abs(), (lo - c.shift()).abs()))
                .ewm(alpha=1 / 14, adjust=False)
                .mean()
            ),
        ),
        "rolling_max(50)": (lambda: ind.rolling_max(h, 50), lambda: h.rolling(50).max()),
        "rolling_median(21)": (
            lambda: ind.rolling_median(c, 21),
            lambda: c.rolling(21).median(),
        ),
        "rolling_quantile(50, 0.9)": (
            lambda: ind.rolling_quantile(c, 50, 0.9),
            lambda: c.rolling(50).quantile(0.9),
        ),
        "rolling_corr(50)": (lambda: ind.rolling_corr(c, v, 50), lambda: c.rolling(50).corr(v)),
        "rolling_skew(30)": (lambda: ind.rolling_skew(c, 30), lambda: c.rolling(30).skew()),
        "cs_rank": (lambda: ind.cs_rank(c), lambda: c.rank(axis=1, pct=True)),
    }


def indicator_times(data, reps):
    rows = []
    for name, (ours, pandas_way) in indicator_cases(data).items():
        row = {
            "indicateur": name,
            "noxa_ms": warm_ms(ours, reps),
            "pandas_ms": warm_ms(pandas_way, reps),
        }
        row["facteur"] = round(row["pandas_ms"] / row["noxa_ms"], 1)
        rows.append(row)
        print(row, flush=True)
    return rows


def sweeps(data, reps, sizes):
    modes = native_modes()
    cases = {
        "signaux long": modes["signaux long"],
        "signaux long/short avec stops": modes["signaux long/short avec stops"],
        "signaux long/short, moteur d'ordres": (
            modes["signaux long/short"][0],
            dataclasses.replace(modes["signaux long/short"][1], engine="orders"),
        ),
    }
    rows = []
    pool = threads.default_workers()  # explicite : le moteur d'ordres reste sinon sur un thread
    for name, (strategy, config) in cases.items():
        for n in sizes:
            one = run_sweep(data, strategy, grid(n), config, workers=1)
            many = run_sweep(data, strategy, grid(n), config, workers=pool)
            assert np.array_equal(one.returns.to_numpy(), many.returns.to_numpy()), (name, n)
            rows.append(
                {
                    "mode": name,
                    "combinaisons": n,
                    "un_thread_ms": warm_ms(
                        lambda s=strategy, c=config, n=n: run_sweep(data, s, grid(n), c, workers=1),
                        reps,
                    ),
                    "threads_ms": warm_ms(
                        lambda s=strategy, c=config, n=n: run_sweep(
                            data, s, grid(n), c, workers=pool
                        ),
                        reps,
                    ),
                    "threads": pool,
                    "mêmes_rendements": True,
                }
            )
            print(rows[-1], flush=True)
    return rows


def book(n_snapshots, reps):
    start = time.perf_counter()
    data = lob.synthetic_book(n_snapshots, depth=5, trades_per_snapshot=2.0, seed=0)
    built = time.perf_counter() - start
    rows = []
    for wake in ("100ms", "1s"):
        config = lob.BookConfig(
            maker_fee=0.0, taker_fee=0.0004, entry_latency="5ms", cancel_latency="5ms",
            wake_interval=wake,
        )  # fmt: skip
        strategy = lob.market_maker(size=1.0, skew_ticks_per_unit=0.5, max_position=10.0)
        result = lob.run_book(data, strategy, config)
        elapsed = warm_ms(lambda c=config, s=strategy: lob.run_book(data, s, c), reps)
        rows.append(
            {
                "réveil": wake,
                "instantanés": data.n_snapshots,
                "transactions": data.n_trades,
                "événements": result.stats["events"],
                "ordres": len(result.orders),
                "exécutions": len(result.fills),
                "run_book_ms": elapsed,
                "événements_par_s": round(result.stats["events"] / (elapsed / 1000.0)),
            }
        )
        print(rows[-1], flush=True)
    twap = lob.run_book(data, lob.twap(500.0, 100), lob.BookConfig(taker_fee=0.0004))
    summary = twap.summary()
    return {
        "génération_s": round(built, 2),
        "teneur_de_marché": rows,
        "twap_500_unités_100_tranches": {
            "exécutions": len(twap.fills),
            "glissement_bps": round(float(summary["market_slippage_bps"]), 3),
            "non_servi": float(summary["market_unfilled"]),
        },
    }


def main():
    out_path = sys.argv[1]
    quick = len(sys.argv) > 2
    reps = 3 if quick else 9
    data = panel(8, 3000) if quick else panel(36, 24_000)
    results = {
        "machine": {
            "système": platform.platform(),
            "processeur": platform.processor(),
            "cœurs": os.cpu_count(),
            "python": platform.python_version(),
        },
        "panel": {"symboles": len(data.symbols), "barres": len(data)},
        "moteur_ordres": order_engine(data, reps),
        "indicateurs": indicator_times(data, reps),
        "balayage": sweeps(data, max(reps // 2, 2), (12,) if quick else (12, 48, 192)),
        "carnet": book(20_000 if quick else 1_000_000, 2 if quick else 5),
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=1, ensure_ascii=False, default=str)
    print("écrit", out_path)


if __name__ == "__main__":
    main()
