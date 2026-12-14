import json
import os
import sys
import time
import warnings
from statistics import median

warnings.filterwarnings("ignore")
import manifoldbt as mbt
import pandas as pd
from manifoldbt.helpers import Interval, Slippage
from manifoldbt.indicators import bollinger_bands, close

path, root = sys.argv[1], sys.argv[2]
long = pd.read_parquet(path, columns=["timestamp", "symbol"])
n = long["symbol"].nunique()
start_ns, end_ns = int(long["timestamp"].min().value), int(long["timestamp"].max().value) + 1
store = (
    mbt.DataStore(os.path.join(root, "data"), os.path.join(root, "meta.sqlite"))
    if len(sys.argv) < 4
    else None
)
upper, mid, lower = bollinger_bands(
    close, mbt.param("window", default=12), mbt.param("entry", default=2.0)
)
strat = (
    mbt.Strategy.create("zscore_reversion")
    .signal("lower", lower)
    .signal("mid", mid)
    .size(mbt.when(close < mbt.col("lower"), 1.0 / n, mbt.when(close >= mbt.col("mid"), 0.0)))
)
cfg = mbt.BacktestConfig(
    universe=list(range(1, n + 1)),
    time_range_start=start_ns,
    time_range_end=end_ns,
    bar_interval=Interval.hours(1),
    initial_capital=100.0 * n,
    execution=mbt.ExecutionConfig(
        signal_delay=1,
        execution_price="AtOpen",
        allow_short=False,
        max_position_pct=1.0,
        position_sizing_mode="FractionOfInitialCapital",
    ),
    fees=mbt.FeeConfig.zero(),
    slippage=Slippage.fixed_bps(5),
    warmup_bars=96,
)
grid = {"window": [12, 24, 48, 96], "entry": [1.5, 2.0, 2.5]}
for label, par in (("tous les coeurs", 0), ("1 thread", 1)):
    times = []
    for _ in range(4):
        t = time.perf_counter()
        sw = mbt.run_sweep(strat, grid, cfg, store, max_parallelism=par)
        times.append(time.perf_counter() - t)
    print(
        json.dumps(
            {
                "moteur": f"manifoldbt - balayage 12 combinaisons ({label})",
                "froid_s": round(times[0], 4),
                "chaud_s": round(median(times[1:]), 4),
            }
        )
    )
for label, par in (("tous les coeurs", 0), ("1 thread", 1)):
    times = []
    for _ in range(4):
        t = time.perf_counter()
        sw = mbt.run_sweep_lite(strat, grid, cfg, store, max_parallelism=par, device="cpu")
        times.append(time.perf_counter() - t)
    print(
        json.dumps(
            {
                "moteur": f"manifoldbt - balayage lite 12 combinaisons ({label})",
                "froid_s": round(times[0], 4),
                "chaud_s": round(median(times[1:]), 4),
            }
        )
    )
