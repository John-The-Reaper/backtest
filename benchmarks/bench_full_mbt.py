"""Mesures manifoldbt pour le rapport de benchmark (à lancer dans un environnement où il est installé).

Mêmes panels synthétiques (`gen_data.make`) et mêmes règles que `bench_full_native.py` :
signal connu à la clôture, exécuté à l'ouverture suivante, frais 10 bps, glissement 5 bps.
Chaque appel `mbt.run` relit les barres dans son magasin de données : ce temps est compris.

    python benchmarks/bench_full_mbt.py <résultats.json> <dossier de travail> [rapide]
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from statistics import median

warnings.filterwarnings("ignore")
import manifoldbt as mbt
import pandas as pd
from gen_data import make
from manifoldbt.helpers import Interval, Slippage
from manifoldbt.indicators import bollinger_bands, close, cs_demean, cs_scale, roc

WINDOW, ENTRY, CASH = 12, 2.0, 100.0
FEES_BPS, SLIPPAGE_BPS = 10.0, 5.0
START = pd.Timestamp("2022-03-28", tz="UTC")


def waited() -> float:
    """Secondes d'attente ajoutées par l'édition Community depuis le début du processus."""
    return float(mbt._run_wait_stats_native()[1])


def clock(fn, reps):
    """Premier appel, puis médiane à chaud ; l'attente Community est mesurée à part."""
    start = time.perf_counter()
    out = fn()
    cold = time.perf_counter() - start
    times, waits = [], []
    for _ in range(reps):
        before = waited()
        start = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - start)
        waits.append(waited() - before)
    timing = {
        "froid_ms": cold * 1000.0,
        "chaud_ms": median(times) * 1000.0,
        "attente_ms": median(waits) * 1000.0,
    }
    return timing, out


def build_store(root, n_symbols, n_bars):
    """Importe le panel dans un magasin manifoldbt ; renvoie (magasin, durée d'import)."""
    path = os.path.join(root, f"store_{n_symbols}x{n_bars}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    long = make(n_symbols, n_bars)
    start = time.perf_counter()
    store = None
    for number, (_symbol, frame) in enumerate(long.groupby("symbol", sort=True), start=1):
        store = mbt.import_dataframe(
            frame.drop(columns="symbol").reset_index(drop=True),
            symbol=f"S{number:03d}USDT",
            symbol_id=number,
            interval="1h",
            data_root=os.path.join(path, "data"),
            metadata_db=os.path.join(path, "meta.sqlite"),
        )
    return store, time.perf_counter() - start, path


def config(n_symbols, n_bars, *, short, sizing, capital, fees=FEES_BPS, slippage=SLIPPAGE_BPS):
    end = START + pd.Timedelta(hours=n_bars)
    return mbt.BacktestConfig(
        universe=list(range(1, n_symbols + 1)),
        time_range_start=int(START.value),
        time_range_end=int(end.value),
        bar_interval=Interval.hours(1),
        initial_capital=capital,
        execution=mbt.ExecutionConfig(
            signal_delay=1,
            execution_price="AtOpen",
            allow_short=short,
            max_position_pct=1.0,
            position_sizing_mode=sizing,
        ),
        fees=mbt.FeeConfig(maker_fee_bps=fees, taker_fee_bps=fees),
        slippage=Slippage.fixed_bps(slippage),
        warmup_bars=24,
    )


def bands(window=WINDOW, entry=ENTRY):
    upper, mid, lower = bollinger_bands(close, window, entry)
    return (
        mbt.Strategy.create("zscore")
        .signal("lower", lower)
        .signal("mid", mid)
        .signal("upper", upper)
    )


def long_only(fraction, window=WINDOW, entry=ENTRY):
    # achat sous la bande basse, sortie au retour à la moyenne, sinon position conservée
    target = mbt.when(close < mbt.col("lower"), fraction, mbt.when(close >= mbt.col("mid"), 0.0))
    return bands(window, entry).size(target)


def long_short(fraction):
    # long sous la bande basse, short au-dessus de la bande haute, position conservée entre les deux
    target = mbt.when(
        close < mbt.col("lower"), fraction, mbt.when(close > mbt.col("upper"), -fraction)
    )
    return bands().size(target)


def modes(n_symbols, n_bars):
    fraction = 1.0 / n_symbols
    signals = {"sizing": "FractionOfInitialCapital", "capital": CASH * n_symbols}
    # à découvert, une mise fixe peut perdre plus que le compte : fraction du capital courant
    both = {"sizing": "FractionOfEquity", "capital": CASH * n_symbols}
    return {
        "signaux long": (long_only(fraction), config(n_symbols, n_bars, short=False, **signals)),
        "signaux long/short": (long_short(fraction), config(n_symbols, n_bars, short=True, **both)),
        "signaux long/short avec stops": (
            long_short(fraction).stop_loss(2.0).take_profit(3.0),
            config(n_symbols, n_bars, short=True, **both),
        ),
        "poids en coupe à chaque barre": (
            mbt.Strategy.create("poids")
            .signal("momentum", roc(close, 24))
            .signal("centré", cs_demean(mbt.col("momentum")))
            .signal("poids", cs_scale(mbt.col("centré")))
            .size(mbt.col("poids")),
            config(
                n_symbols,
                n_bars,
                short=True,
                sizing="FractionOfEquity",
                capital=CASH * n_symbols,
                fees=0.0,
                slippage=0.0,
            ),
        ),
    }


def run_metrics(strategy, cfg, store):
    result = mbt.run(strategy, cfg, store)
    metrics = result.metrics
    return {
        "rendement_total": metrics.get("total_return"),
        "trades": (metrics.get("trade_stats") or {}).get("total_trades"),
    }


def grid(n_combos):
    windows = {12: [12, 24, 48, 96], 48: list(range(12, 108, 12)), 192: list(range(12, 108, 6))}[
        n_combos
    ]
    entries = {
        12: [1.5, 2.0, 2.5],
        48: [1.0, 1.4, 1.8, 2.2, 2.6, 3.0],
        192: [1 + 0.2 * k for k in range(12)],
    }[n_combos]
    return {"window": windows, "entry": entries}


if __name__ == "__main__":
    out_path, root = sys.argv[1], sys.argv[2]
    quick = len(sys.argv) > 3
    if out_path == "--sweep":  # processus neuf : `calls` balayages de `n_combos` combinaisons
        function, n_combos, calls = sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        store = mbt.DataStore(os.path.join(root, "data"), os.path.join(root, "meta.sqlite"))
        upper, mid, lower = bollinger_bands(
            close, mbt.param("window", default=12), mbt.param("entry", default=2.0)
        )
        swept = (
            mbt.Strategy.create("zscore")
            .signal("lower", lower)
            .signal("mid", mid)
            .size(
                mbt.when(close < mbt.col("lower"), 1.0 / 36, mbt.when(close >= mbt.col("mid"), 0.0))
            )
        )
        cfg = config(36, 24_000, short=False, sizing="FractionOfInitialCapital", capital=CASH * 36)
        combos = {"window": [12], "entry": [2.0]} if n_combos == 1 else grid(n_combos)
        extra = {"device": "cpu"} if function == "run_sweep_lite" else {}
        times = []
        for _ in range(calls):
            start = time.perf_counter()
            getattr(mbt, function)(swept, combos, cfg, store, **extra)
            times.append((time.perf_counter() - start) * 1000.0)
        print(json.dumps(times))
        sys.exit(0)
    if out_path == "--cold":  # processus neuf : import, ouverture du magasin, un run
        started = float(sys.argv[4])
        store = mbt.DataStore(os.path.join(root, "data"), os.path.join(root, "meta.sqlite"))
        strategy, cfg = modes(36, 24_000)["signaux long"]
        imported = time.time()
        run_metrics(strategy, cfg, store)
        first = time.time() - imported
        print(
            json.dumps(
                {"imports_s": imported - started, "premier_run_s": first, "attente_s": waited()}
            )
        )
        sys.exit(0)

    os.makedirs(root, exist_ok=True)
    results = {
        "version": mbt.__version__,
        "édition": mbt.license_info()[0],
        "modes": [],
        "échelle": [],
        "balayage": [],
    }
    reps = 3 if quick else 9

    store, import_s, base_path = build_store(root, 36, 24_000)
    results["import_magasin_36x24000_s"] = round(import_s, 3)
    for name, (strategy, cfg) in modes(36, 24_000).items():
        timing, out = clock(lambda s=strategy, c=cfg: run_metrics(s, c, store), reps)
        results["modes"].append({"mode": name, **timing, **out})
        print(name, timing, out, flush=True)

    # un seul actif avec tout le capital : comparable à un compte indépendant
    single = config(1, 24_000, short=False, sizing="FractionOfEquity", capital=CASH)
    results["actif_seul"] = run_metrics(long_only(1.0), single, store)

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
    for n_symbols, n_bars in sizes:
        scale_store, import_s, _ = (
            (store, import_s, base_path)
            if (n_symbols, n_bars) == (36, 24_000)
            else build_store(root, n_symbols, n_bars)
        )
        strategy, cfg = modes(n_symbols, n_bars)["signaux long"]
        timing, out = clock(
            lambda s=strategy, c=cfg, st=scale_store: run_metrics(s, c, st),
            3 if n_bars > 50_000 else reps,
        )
        results["échelle"].append(
            {"symboles": n_symbols, "barres": n_bars, **timing, "import_s": import_s, **out}
        )
        print("échelle", n_symbols, n_bars, timing, flush=True)

    # Un processus par mesure : l'édition Community plafonne à 256 combinaisons de balayage
    # par session, ce qui ne laisse qu'un seul appel à 192 combinaisons.
    for n_combos in [1, 12] if quick else [1, 12, 48, 192]:
        for function in ("run_sweep", "run_sweep_lite"):
            calls = max(1, min(3, 256 // n_combos))
            proc = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--sweep",
                    base_path,
                    function,
                    str(n_combos),
                    str(calls),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-600:])
            times = json.loads(proc.stdout.strip().splitlines()[-1])
            row = {
                "combinaisons": n_combos,
                "fonction": function,
                "appels": calls,
                "froid_ms": times[0],
                "chaud_ms": median(times[1:]) if calls > 1 else times[0],
            }
            results["balayage"].append(row)
            print("balayage", row, flush=True)

    cold_runs = []
    for _ in range(3):
        start = time.time()
        proc = subprocess.run(
            [sys.executable, __file__, "--cold", base_path, "x", repr(start)],
            capture_output=True,
            text=True,
            check=True,
        )
        cold_runs.append(
            {**json.loads(proc.stdout.strip().splitlines()[-1]), "processus_s": time.time() - start}
        )
    results["démarrage"] = cold_runs

    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=1, ensure_ascii=False, default=str)
    print("écrit", out_path)
