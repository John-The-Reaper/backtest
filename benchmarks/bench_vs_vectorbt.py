"""Noyau numba de backtest_lib contre vectorbt, mode par mode, sur les mêmes entrées.

Pour chaque mode, les sorties de la stratégie sont calculées une fois, puis chaque
moteur est chronométré à chaud (médiane) sur trois périmètres :

- `simulation` : des signaux ou des poids jusqu'aux ordres exécutés ;
- `capital` : la simulation et la courbe de rendements du capital total ;
- `métriques` : le tout, avec rendement total, Sharpe et drawdown maximal.

Les deux moteurs doivent donner le même nombre d'ordres et le même capital final,
sinon le script s'arrête.

    uv run --locked python benchmarks/bench_vs_vectorbt.py [symboles] [barres] [répétitions]
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import dataclass
from statistics import median

import numpy as np
import pandas as pd
from gen_data import make

from backtest_lib import BacktestConfig, MarketData, metrics
from backtest_lib.simulation.engine import simulate, simulate_vectorbt
from backtest_lib.strategies import CrossSectionalMomentum, ZScoreReversion
from backtest_lib.strategy import Strategy, Weights

warnings.filterwarnings("ignore")

COSTS = {"init_cash": 10_000.0, "fees": 0.001, "slippage": 0.0005}


@dataclass(frozen=True)
class DriftingWeights(Strategy):
    """Poids long/short qui changent à chaque barre : un ordre par actif et par barre."""

    def generate(self, data: MarketData) -> Weights:
        momentum = data.close.pct_change(24, fill_method=None)
        centered = momentum.sub(momentum.mean(axis=1), axis=0)
        return Weights(centered.div(centered.abs().sum(axis=1), axis=0))


MODES = {
    "signaux long, comptes indépendants": (ZScoreReversion(window=12, entry=2.0), {}),
    "signaux long/short": (ZScoreReversion(window=12, entry=2.0, allow_short=True), {}),
    "signaux long/short avec stops": (
        ZScoreReversion(window=12, entry=2.0, allow_short=True),
        {"sl_stop": 0.02, "tp_stop": 0.03, "stop_model": "vectorbt"},
    ),
    "signaux, compte partagé": (
        ZScoreReversion(window=12, entry=2.0, allow_short=True),
        {"portfolio": "shared"},
    ),
    "poids cibles, rééquilibrage périodique": (
        CrossSectionalMomentum(lookback=168, top=0.25),
        {"portfolio": "shared"},
    ),
    # sans frais : avec des frais, ce test de charge ramène le capital à presque rien
    "poids cibles, ordres à chaque barre": (
        DriftingWeights(),
        {"portfolio": "shared", "fees": 0.0, "slippage": 0.0},
    ),
}


def clock(fn, reps: int):
    out = fn()  # premier appel hors mesure : compilation et caches
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return median(times) * 1000.0, out


def vectorbt_returns(portfolio, shared: bool) -> np.ndarray:
    value = portfolio.value()
    total = value if shared else value.sum(axis=1)
    return total.pct_change().fillna(0.0).to_numpy()


def three_metrics(returns: np.ndarray, ppy: float) -> tuple[float, float, float]:
    series = pd.Series(returns)
    return (
        float(metrics.total_return(series)),
        float(metrics.sharpe(series, ppy)),
        float(metrics.max_drawdown(series)),
    )


def bench(data: MarketData, name: str, strategy: Strategy, extra: dict, reps: int) -> dict:
    output = strategy.generate(data)
    native_cfg = BacktestConfig(**{**COSTS, **extra})
    shared = native_cfg.portfolio == "shared"
    ppy = 24 * 365.0

    def native_sim():
        return simulate(data, output, native_cfg)

    def vbt_sim():
        return simulate_vectorbt(data, output, native_cfg)

    row = {"mode": name}
    stages = {
        "simulation": (native_sim, vbt_sim),
        "capital": (
            lambda: native_sim().returns,
            lambda: vectorbt_returns(vbt_sim(), shared),
        ),
        "métriques": (
            lambda: metrics.summary_arrays(native_sim().returns[:, None], ppy)[1],
            lambda: three_metrics(vectorbt_returns(vbt_sim(), shared), ppy),
        ),
    }
    for stage, (ours, theirs) in stages.items():
        ours_ms, ours_out = clock(ours, reps)
        theirs_ms, theirs_out = clock(theirs, max(2, reps // 4))
        row[stage] = {
            "noyau_ms": round(ours_ms, 3),
            "vectorbt_ms": round(theirs_ms, 3),
            "facteur": round(theirs_ms / ours_ms, 1),
        }
        if stage == "simulation":
            n_orders = len(ours_out.order_idx)
            assert n_orders == len(theirs_out.orders.records_arr), name
            row["ordres"] = n_orders
        if stage == "capital":
            ours_equity = np.cumprod(1.0 + ours_out)[-1]
            theirs_equity = np.cumprod(1.0 + theirs_out)[-1]
            assert np.isclose(ours_equity, theirs_equity, rtol=1e-7), (
                name,
                ours_equity,
                theirs_equity,
            )
            row["capital_final_relatif"] = round(float(ours_equity), 6)
    return row


if __name__ == "__main__":
    n_symbols = int(sys.argv[1]) if len(sys.argv) > 1 else 36
    n_bars = int(sys.argv[2]) if len(sys.argv) > 2 else 24_000
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    long = make(n_symbols, n_bars)
    frames = {
        symbol: group.drop(columns="symbol").set_index("timestamp")
        for symbol, group in long.groupby("symbol", sort=True)
    }
    data = MarketData.from_frames(frames, "1h", source="synthétique")
    print(json.dumps({"symboles": n_symbols, "barres": n_bars, "répétitions": reps}))
    for mode, (strategy, extra) in MODES.items():
        print(json.dumps(bench(data, mode, strategy, extra, reps), ensure_ascii=False), flush=True)
