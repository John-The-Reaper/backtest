"""Mesures du rapport de benchmark : backtest_lib, vectorbt appelé directement, ancien moteur.

Pendant de `bench_full_mbt.py` : mêmes panels synthétiques (`gen_data.make`), mêmes
règles (signal connu à la clôture, exécuté à l'ouverture suivante, frais 10 bps,
glissement 5 bps, 100 de capital par actif).

- `simulation` : le noyau et vectorbt reçoivent les mêmes signaux ou poids (voir
  `bench_vs_vectorbt.py`) ; les deux doivent passer les mêmes ordres.
- `complet` : des prix en mémoire jusqu'aux métriques, indicateurs compris. Pour
  backtest_lib : `run_backtest`, `summary()` et `per_asset()`. Pour vectorbt :
  indicateurs pandas, `Portfolio`, puis rendement, Sharpe, drawdown et trades par actif.

    uv run --locked --group research python benchmarks/bench_full_native.py <résultats.json> <dossier de travail> [rapide]
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from statistics import median

warnings.filterwarnings("ignore")

WINDOW, ENTRY, CASH, FEES, SLIPPAGE = 12, 2.0, 100.0, 0.001, 0.0005
SL_STOP, TP_STOP = 0.02, 0.03
HERE = os.path.dirname(os.path.abspath(__file__))


def clock(fn, reps):
    start = time.perf_counter()
    out = fn()
    cold = time.perf_counter() - start
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
    return {"froid_ms": cold * 1000.0, "chaud_ms": median(times) * 1000.0}, out


def panel(n_symbols, n_bars):
    from gen_data import make

    from backtest_lib import MarketData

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


# --------------------------------------------------------------------------- #
# backtest_lib
# --------------------------------------------------------------------------- #
def native_modes():
    import pandas as pd
    from bench_vs_vectorbt import DriftingWeights

    from backtest_lib import BacktestConfig
    from backtest_lib.research.stats import zscore
    from backtest_lib.strategies import ZScoreReversion
    from backtest_lib.strategy import Signals, Strategy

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
            BacktestConfig(sl_stop=SL_STOP, tp_stop=TP_STOP, **costs),
        ),
        "poids en coupe à chaque barre": (
            DriftingWeights(),
            BacktestConfig(init_cash=CASH * 36, fees=0.0, slippage=0.0, portfolio="shared"),
        ),
    }


def native_run(data, strategy, config):
    from backtest_lib import run_backtest

    result = run_backtest(data, strategy, config)
    summary = result.summary()
    per_asset = result.per_asset()
    return {
        "rendement_total": float(summary["total_return"]),
        "ordres": len(result.sim.order_idx),
        "premier_actif": float(per_asset["total_return"].iloc[0]),
    }


# --------------------------------------------------------------------------- #
# vectorbt appelé directement
# --------------------------------------------------------------------------- #
def vectorbt_run(data, mode, window=WINDOW, entry=ENTRY):
    import pandas as pd
    import vectorbt as vbt

    close, open_ = data.close, data.open
    costs = {"fees": FEES, "slippage": SLIPPAGE, "init_cash": CASH, "freq": "1h"}
    if mode == "poids en coupe à chaque barre":
        momentum = close.pct_change(24, fill_method=None)
        centered = momentum.sub(momentum.mean(axis=1), axis=0)
        target = centered.div(centered.abs().sum(axis=1), axis=0).shift(1)
        portfolio = vbt.Portfolio.from_orders(
            close,
            size=target,
            size_type="targetpercent",
            price=open_,
            group_by=True,
            cash_sharing=True,
            call_seq="auto",
            fees=0.0,
            slippage=0.0,
            init_cash=CASH * close.shape[1],
            freq="1h",
        )
    else:
        z = (close - close.rolling(window).mean()) / close.rolling(window).std(ddof=0)
        # connu à la clôture de t, exécuté à l'ouverture de t+1
        entries = (z < -entry).shift(1, fill_value=False)
        extra = {}
        if mode == "signaux long":
            exits = (z >= 0.0).shift(1, fill_value=False)
        else:
            exits = pd.DataFrame(False, index=close.index, columns=close.columns)
            extra = {"short_entries": (z > entry).shift(1, fill_value=False), "short_exits": exits}
        if mode.endswith("stops"):
            extra.update(open=open_, high=data.high, low=data.low, sl_stop=SL_STOP, tp_stop=TP_STOP)
        portfolio = vbt.Portfolio.from_signals(close, entries, exits, price=open_, **costs, **extra)
    total, _sharpe, _drawdown, trades = (
        portfolio.total_return(),
        portfolio.sharpe_ratio(),
        portfolio.max_drawdown(),
        portfolio.trades.count(),
    )
    value = portfolio.value()
    equity = value if isinstance(value, pd.Series) else value.sum(axis=1)
    return {
        "rendement_total": float(equity.iloc[-1] / equity.iloc[0] - 1.0),
        "ordres": len(portfolio.orders.records_arr),
        "premier_actif": float(total.iloc[0]) if hasattr(total, "iloc") else float(total),
        "trades": int(trades.sum()) if hasattr(trades, "sum") else int(trades),
    }


def zscore_check(data, window=WINDOW, entry=ENTRY):
    """Signaux d'entrée qui diffèrent entre le z-score de pandas et celui de backtest_lib.

    Chaque désaccord est tranché par un calcul direct sur la fenêtre.
    """
    import numpy as np

    from backtest_lib.research.stats import zscore

    close = data.close
    rolling = (close - close.rolling(window).mean()) / close.rolling(window).std(ddof=0)
    compiled = zscore(close, window)
    differs = ((rolling < -entry) != (compiled < -entry)).to_numpy()
    values = close.to_numpy()
    right = {"backtest_lib": 0, "pandas": 0}
    for row, col in zip(*np.nonzero(differs), strict=True):
        sample = values[row - window + 1 : row + 1, col]
        exact = (values[row, col] - sample.mean()) / np.sqrt(((sample - sample.mean()) ** 2).mean())
        right["backtest_lib"] += bool((compiled.iat[row, col] < -entry) == (exact < -entry))
        right["pandas"] += bool((rolling.iat[row, col] < -entry) == (exact < -entry))
    return {"signaux": int(close.size), "désaccords": int(differs.sum()), "conformes": right}


def cold(engine, parquet, started):
    """Processus neuf : imports, panel depuis un fichier Parquet, un run complet."""
    import pandas as pd

    from backtest_lib import MarketData

    if engine == "vectorbt":
        import vectorbt  # noqa: F401
    imported = time.time()
    long = pd.read_parquet(parquet)
    frames = {
        symbol: group.drop(columns="symbol").set_index("timestamp")
        for symbol, group in long.groupby("symbol", sort=True)
    }
    data = MarketData.from_frames(frames, "1h", source="synthétique")
    if engine == "vectorbt":
        vectorbt_run(data, "signaux long")
    else:
        strategy, config = native_modes()["signaux long"]
        native_run(data, strategy, config)
    print(json.dumps({"imports_s": imported - started, "premier_run_s": time.time() - imported}))


if __name__ == "__main__":
    if sys.argv[1] == "--cold":
        cold(sys.argv[2], sys.argv[3], float(sys.argv[4]))
        sys.exit(0)

    import numba
    import numpy as np
    import pandas as pd
    import vectorbt as vbt
    from bench_vs_vectorbt import MODES, bench
    from gen_data import make

    from backtest_lib import run_sweep

    out_path, root = sys.argv[1], sys.argv[2]
    quick = len(sys.argv) > 3
    os.makedirs(root, exist_ok=True)
    reps = 3 if quick else 15
    results = {
        "machine": {
            "processeur": subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            or platform.processor(),
            "cœurs": os.cpu_count(),
            "système": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
            "python": platform.python_version(),
        },
        "versions": {
            "numba": numba.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "vectorbt": vbt.__version__,
        },
        "simulation": [],
        "complet": [],
        "échelle": [],
        "balayage": [],
    }

    data = panel(36, 24_000)
    for name, (strategy, extra) in MODES.items():
        results["simulation"].append(bench(data, name, strategy, extra, reps))
        print(
            results["simulation"][-1]["mode"], results["simulation"][-1]["simulation"], flush=True
        )

    for name, (strategy, config) in native_modes().items():
        ours, ours_out = clock(lambda s=strategy, c=config: native_run(data, s, c), reps)
        theirs, theirs_out = clock(lambda m=name: vectorbt_run(data, m), max(2, reps // 4))
        assert ours_out["ordres"] == theirs_out["ordres"], (name, ours_out, theirs_out)
        assert np.isclose(ours_out["rendement_total"], theirs_out["rendement_total"], rtol=1e-6), (
            name
        )
        results["complet"].append(
            {
                "mode": name,
                "backtest_lib": {**ours, **ours_out},
                "vectorbt": {**theirs, **theirs_out},
            }
        )
        print(name, round(ours["chaud_ms"], 2), round(theirs["chaud_ms"], 2), ours_out, flush=True)

    sizes = (
        [(36, 2_000), (36, 24_000)]
        if quick
        else [
            (36, 2_000),
            (36, 8_000),
            (36, 24_000),
            (36, 80_000),
            (36, 240_000),
            (5, 8_000),
            (150, 8_000),
            (400, 8_000),
        ]
    )
    strategy, config = native_modes()["signaux long"]
    for n_symbols, n_bars in sizes:
        scaled = data if (n_symbols, n_bars) == (36, 24_000) else panel(n_symbols, n_bars)
        few = 2 if n_symbols * n_bars > 2_000_000 else max(2, reps // 3)
        ours, ours_out = clock(lambda d=scaled: native_run(d, strategy, config), few * 2)
        theirs, theirs_out = clock(lambda d=scaled: vectorbt_run(d, "signaux long"), few)
        # pas d'égalité exigée ici : sur un long historique, l'arrondi du z-score glissant de
        # pandas (côté vectorbt) déplace quelques signaux au seuil ; les deux comptes sont notés
        results["échelle"].append(
            {
                "symboles": n_symbols,
                "barres": n_bars,
                "backtest_lib": {**ours, **ours_out},
                "vectorbt": {**theirs, **theirs_out},
            }
        )
        print(
            "échelle",
            n_symbols,
            n_bars,
            round(ours["chaud_ms"], 2),
            round(theirs["chaud_ms"], 2),
            flush=True,
        )
        if (n_symbols, n_bars) == max(sizes, key=lambda size: size[0] * size[1]):
            results["zscore"] = {"symboles": n_symbols, "barres": n_bars, **zscore_check(scaled)}
            print("z-score", results["zscore"], flush=True)

    for n_combos in [12] if quick else [12, 48, 192]:
        combos = grid(n_combos)
        ours, sweep = clock(lambda g=combos: run_sweep(data, strategy, g, config), 3)
        pairs = [(w, e) for w in combos["window"] for e in combos["entry"]]
        theirs, _ = clock(
            lambda p=pairs: [vectorbt_run(data, "signaux long", w, e) for w, e in p], 1
        )
        results["balayage"].append(
            {
                "combinaisons": n_combos,
                "backtest_lib": ours,
                "vectorbt": theirs,
                "meilleur": sweep.best_params(),
            }
        )
        print(
            "balayage",
            n_combos,
            round(ours["chaud_ms"], 1),
            round(theirs["chaud_ms"], 1),
            flush=True,
        )

    parquet = os.path.join(root, "panel_36x24000.parquet")
    make(36, 24_000).to_parquet(parquet, index=False)
    results["démarrage"] = {}
    for engine in ("backtest_lib", "vectorbt"):
        runs = []
        for _ in range(4):
            start = time.time()
            proc = subprocess.run(
                [sys.executable, __file__, "--cold", engine, parquet, repr(start)],
                capture_output=True,
                text=True,
                check=True,
            )
            runs.append(
                {
                    **json.loads(proc.stdout.strip().splitlines()[-1]),
                    "processus_s": time.time() - start,
                }
            )
        results["démarrage"][engine] = runs[1:]  # le premier lancement remplit les caches disque
        print("démarrage", engine, [round(r["processus_s"], 2) for r in runs], flush=True)

    old = subprocess.run(
        [sys.executable, os.path.join(HERE, "bench_engines.py"), parquet, "old", "3"],
        capture_output=True,
        text=True,
        check=True,
        cwd=os.path.dirname(HERE),
    )
    results["ancien_moteur"] = [
        json.loads(line) for line in old.stdout.splitlines() if line.startswith("{")
    ]
    print(
        "ancien moteur", [(r["moteur"], r["chaud_s"]) for r in results["ancien_moteur"]], flush=True
    )

    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=1, ensure_ascii=False, default=str)
    print("écrit", out_path)
