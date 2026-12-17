"""manifoldbt sur le meme panel : z-score via bandes de Bollinger (fenetre 12, 2 ecarts-types)."""

import json
import os
import shutil
import sys
import time
import warnings
from statistics import median

warnings.filterwarnings("ignore")
import manifoldbt as mbt
import pandas as pd
from manifoldbt.helpers import Interval, Slippage
from manifoldbt.indicators import bollinger_bands, close

W, ENTRY, CASH, SLIP_BPS = 12, 2.0, 100.0, 5


def timed(fn, reps):
    out, times = None, []
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, times


def report(name, times, **extra):
    print(
        json.dumps(
            {
                "moteur": name,
                "froid_s": round(times[0], 4),
                "chaud_s": round(median(times[1:]), 4) if len(times) > 1 else None,
                **extra,
            },
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    path, root, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    long = pd.read_parquet(path)
    syms = sorted(long["symbol"].unique())
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    t0 = time.perf_counter()
    store = None
    for i, s in enumerate(syms, start=1):
        df = long[long["symbol"] == s].drop(columns="symbol").reset_index(drop=True)
        store = mbt.import_dataframe(
            df,
            symbol=s.replace("/", ""),
            symbol_id=i,
            interval="1h",
            data_root=os.path.join(root, "data"),
            metadata_db=os.path.join(root, "meta.sqlite"),
        )
    t_import = time.perf_counter() - t0
    n = len(syms)
    start_ns, end_ns = int(long["timestamp"].min().value), int(long["timestamp"].max().value) + 1
    unit = str(long["timestamp"].dtype)

    def strategy(frac):
        _upper, mid, lower = bollinger_bands(close, W, ENTRY)
        return (
            mbt.Strategy.create("zscore_reversion")
            .signal("lower", lower)
            .signal("mid", mid)
            # achat sous la bande basse, sortie au retour a la moyenne, sinon position conservee
            .size(mbt.when(close < mbt.col("lower"), frac, mbt.when(close >= mbt.col("mid"), 0.0)))
        )

    def config(universe, capital, mode):
        return mbt.BacktestConfig(
            universe=universe,
            time_range_start=start_ns,
            time_range_end=end_ns,
            bar_interval=Interval.hours(1),
            initial_capital=capital,
            execution=mbt.ExecutionConfig(
                signal_delay=1,
                execution_price="AtOpen",
                allow_short=False,
                max_position_pct=1.0,
                position_sizing_mode=mode,
            ),
            fees=mbt.FeeConfig.zero(),
            slippage=Slippage.fixed_bps(SLIP_BPS),
            warmup_bars=W,
        )

    # 1) panel complet : un seul compte, 100 de capital initial alloue par actif
    strat, cfg = (
        strategy(1.0 / n),
        config(list(range(1, n + 1)), CASH * n, "FractionOfInitialCapital"),
    )

    def run():
        res = mbt.run(strat, cfg, store)
        return res, res.metrics

    (_, m), t = timed(run, reps)
    ts = m.get("trade_stats", {}) if isinstance(m, dict) else {}
    report(
        f"manifoldbt {mbt.__version__} (mbt.run, lecture du store incluse)",
        t,
        rendement_total=m.get("total_return"),
        trades=ts.get("total_trades"),
        import_store_s=round(t_import, 3),
        unite_ts=unit,
        cles_metrics=sorted(m)[:30],
        cles_trades=sorted(ts)[:20],
    )

    # 2) un seul actif, tout le capital : comparable au compte independant de vectorbt
    strat1, cfg1 = strategy(1.0), config([1], CASH, "FractionOfEquity")
    m1, t = timed(lambda: mbt.run(strat1, cfg1, store).metrics, 3)
    report(
        "manifoldbt - S00 seul, 100 % du capital",
        t,
        s00=m1.get("total_return"),
        s00_trades=m1.get("trade_stats", {}).get("total_trades"),
    )
