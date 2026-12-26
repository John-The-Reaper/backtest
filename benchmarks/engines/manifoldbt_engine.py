# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["manifoldbt==0.37.0", "numpy", "pandas", "pyarrow"]
# ///
"""manifoldbt : les signaux sont importés comme colonnes, un compte par actif.

L'édition Community s'impose une attente à chaque run. Elle annonce 20 ms, mais la pause dure de 20 à
26 ms sur Mac : on retire la partie du profil du run qu'aucune étape n'explique. Pour les balayages,
où le moteur ne la déclare pas, `balayage_1` (une seule combinaison) en donne la durée. Le balayage
tient un compte commun à tous les actifs, au lieu d'un compte par actif. Chaque run relit
les barres dans le magasin de données : ce temps est compris.
"""

import tempfile

import manifoldbt as mbt
import numpy as np
import pandas as pd
from common import FEE, GRIDS, SLIP, STOP, TARGET, main
from manifoldbt.helpers import Interval, Slippage
from manifoldbt.indicators import bollinger_bands, close

CASH = 1e6


def store_of(d, interval, **columns):
    root, store = tempfile.mkdtemp(prefix="mbt"), None
    for i in range(d.close.shape[1]):
        fields = {f: getattr(d, f) for f in ("open", "high", "low", "close", "volume")} | columns
        frame = pd.DataFrame({k: np.asarray(v[:, i], dtype=float) for k, v in fields.items()})
        frame.insert(0, "timestamp", pd.DatetimeIndex(d.ts, tz="UTC"))
        store = mbt.import_dataframe(
            frame,
            symbol=f"S{i:03d}USDT",
            symbol_id=i + 1,
            interval=interval,
            data_root=f"{root}/data",
            metadata_db=f"{root}/meta.sqlite",
        )
    return store


def config(universe, d, interval, *, short=False, slip=SLIP, price="AtOpen"):
    step = int(d.ts[1] - d.ts[0])
    return mbt.BacktestConfig(
        universe=universe,
        time_range_start=int(d.ts[0]),
        time_range_end=int(d.ts[-1]) + step,
        bar_interval=interval,
        initial_capital=CASH,
        execution=mbt.ExecutionConfig(
            signal_delay=1,
            execution_price=price,
            allow_short=short,
            max_position_pct=1.0,
            position_sizing_mode="FractionOfEquity",
        ),
        fees=mbt.FeeConfig(maker_fee_bps=FEE * 1e4, taker_fee_bps=FEE * 1e4),
        slippage=Slippage.fixed_bps(slip * 1e4),
        warmup_bars=0,
    )


WAITED = 0.0


def outcome(result):
    global WAITED
    profile = result.profile
    WAITED += (2 * profile["total_us"] - sum(profile.values())) / 1e6
    stats = result.metrics.get("trade_stats") or {}
    return 1 + result.metrics["total_return"], stats.get("total_trades")


def per_asset(state):
    strategy, configs, store = state
    results = [outcome(mbt.run(strategy, cfg, store)) for cfg in configs]
    return [r[0] for r in results], sum(r[1] or 0 for r in results)


def long_only(d):
    store = store_of(d, "1h", buy=d.entries, sell=d.exits)
    size = mbt.when(mbt.col("sell") > 0.5, 0.0, mbt.when(mbt.col("buy") > 0.5, 1.0))
    configs = [config([i + 1], d, Interval.hours(1)) for i in range(d.close.shape[1])]
    return (
        mbt.Strategy.create("signaux").signal("cible", size).size(mbt.col("cible")),
        configs,
        store,
    )


def stops(d):
    store = store_of(d, "1h", buy=d.longs, sell=d.shorts, flat=d.flat)
    size = mbt.when(
        mbt.col("flat") > 0.5,
        0.0,
        mbt.when(mbt.col("buy") > 0.5, 1.0, mbt.when(mbt.col("sell") > 0.5, -1.0)),
    )
    strategy = mbt.Strategy.create("stops").signal("cible", size).size(mbt.col("cible"))
    strategy = strategy.stop_loss(STOP * 100).take_profit(TARGET * 100)
    configs = [config([i + 1], d, Interval.hours(1), short=True) for i in range(d.close.shape[1])]
    return strategy, configs, store


def sweep(n):
    def prepare(d):
        k = d.close.shape[1]
        _upper, mid, lower = bollinger_bands(
            close, mbt.param("window", default=12), mbt.param("entry", default=2.0)
        )
        size = mbt.when(close < mbt.col("lower"), 1.0 / k, mbt.when(close >= mbt.col("mid"), 0.0))
        strategy = mbt.Strategy.create("z").signal("lower", lower).signal("mid", mid).size(size)
        cfg = config(list(range(1, k + 1)), d, Interval.hours(1))
        return strategy, cfg, store_of(d, "1h")

    def run(state):
        strategy, cfg, store = state
        windows, entries = GRIDS[n] if n > 1 else ([12], [2.0])
        out = mbt.run_sweep(strategy, {"window": windows, "entry": entries}, cfg, store)
        return [1 + result.metrics["total_return"] for result in out], None

    return prepare, run


def waited():
    return WAITED


if __name__ == "__main__":
    main(
        "manifoldbt",
        {
            "un_actif": (long_only, per_asset),
            "panel": (long_only, per_asset),
            "stops": (stops, per_asset),
            **{f"balayage_{n}": sweep(n) for n in (1, *GRIDS)},
        },
        wait=waited,
    )
