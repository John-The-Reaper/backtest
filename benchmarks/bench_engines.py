"""vectorbt brut, ancien moteur (TradingSimulator) et nouveau (backtest_lib) sur le meme panel.

Strategie commune : z-score du prix (fenetre 12, ecart-type de population), achat
quand z < -2, sortie quand z >= 0 ; 100 de capital par actif, frais 0, glissement 5 bps.
"""

import json
import sys
import tempfile
import time
import warnings
from statistics import median
from types import SimpleNamespace

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

W, ENTRY, EXIT, CASH, SLIP = 12, 2.0, 0.0, 100.0, 0.0005


def timed(fn, reps):
    out, times = None, []
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, times


def report(name, times, **extra):
    row = {
        "moteur": name,
        "froid_s": round(times[0], 4),
        "chaud_s": round(median(times[1:]), 4) if len(times) > 1 else None,
        **extra,
    }
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    path, which, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    long = pd.read_parquet(path)
    frames = {
        s: g.drop(columns="symbol").set_index("timestamp")
        for s, g in long.groupby("symbol", sort=True)
    }
    syms = list(frames)

    if which == "vbt":
        import vectorbt as vbt

        close = pd.DataFrame({s: f["close"] for s, f in frames.items()})
        open_ = pd.DataFrame({s: f["open"] for s, f in frames.items()})

        def run(grid=((W, ENTRY),)):
            res = []
            for w, e in grid:
                z = (close - close.rolling(w).mean()) / close.rolling(w).std(ddof=0)
                entries = (z < -e).shift(1, fill_value=False)  # connu a la cloture t,
                exits = (z >= EXIT).shift(1, fill_value=False)  # execute a l'ouverture t+1
                pf = vbt.Portfolio.from_signals(
                    close,
                    entries,
                    exits,
                    price=open_,
                    init_cash=CASH,
                    fees=0.0,
                    slippage=SLIP,
                    freq="1h",
                )
                res.append(
                    (pf.total_return(), pf.sharpe_ratio(), pf.max_drawdown(), pf.trades.count())
                )
            return res

        r, t = timed(run, reps)
        tr, _, _, n = r[0]
        report(
            "vectorbt brut (1 appel, panel large)",
            t,
            rendement_moyen=round(float(tr.mean()), 6),
            trades=int(n.sum()),
            s00=round(float(tr.iloc[0]), 6),
            s00_trades=int(n.iloc[0]),
        )
        grid = [(w, e) for w in (12, 24, 48, 96) for e in (1.5, 2.0, 2.5)]
        _, t = timed(lambda: run(grid), 2)
        report("vectorbt brut - balayage 12 combinaisons", t)

    elif which == "new":
        from backtest_lib import BacktestConfig, MarketData, run_backtest, run_sweep
        from backtest_lib.strategies import ZScoreReversion

        t0 = time.perf_counter()
        data = MarketData.from_frames(frames, "1h", source="synthetique")
        t_panel = time.perf_counter() - t0
        strat = ZScoreReversion(window=W, entry=ENTRY, exit=EXIT)

        def run(execution):
            cfg = BacktestConfig(init_cash=CASH, fees=0.0, slippage=SLIP, execution=execution)
            res = run_backtest(data, strat, cfg)
            return res, res.summary(), res.per_asset()

        (res, s, pa), t = timed(lambda: run("next_open"), reps)
        report(
            "nouveau moteur backtest_lib (next_open)",
            t,
            rendement_moyen=round(float(pa["total_return"].mean()), 6),
            trades=int(s["n_trades"]),
            s00=round(float(pa["total_return"].iloc[0]), 6),
            s00_trades=int(pa["n_trades"].iloc[0]) if "n_trades" in pa else None,
            panel_s=round(t_panel, 4),
            colonnes_per_asset=list(pa.columns)[:12],
        )
        (res, s, pa), t = timed(lambda: run("same_close"), 3)
        report(
            "nouveau moteur backtest_lib (same_close)",
            t,
            rendement_moyen=round(float(pa["total_return"].mean()), 6),
            trades=int(s["n_trades"]),
            s00=round(float(pa["total_return"].iloc[0]), 6),
        )
        cfg = BacktestConfig(init_cash=CASH, fees=0.0, slippage=SLIP)
        _, t = timed(
            lambda: run_sweep(
                data, strat, {"window": [12, 24, 48, 96], "entry": [1.5, 2.0, 2.5]}, cfg
            ),
            2,
        )
        report("nouveau moteur - balayage 12 combinaisons", t)

    elif which == "old":
        from legacy_engine.simulator import TradingSimulator
        from legacy_engine.strategies.zscore_simple import ZScoreSimpleStrategy

        params = {
            "window": W,
            "z_score_entry": ENTRY,
            "z_score_exit": EXIT,
            "capital_initial": CASH,
            "timeframe": "1h",
            "fees": 0.0,
            "slippage_base": SLIP,
        }
        with tempfile.TemporaryDirectory() as tmp:
            sim = TradingSimulator(
                config=SimpleNamespace(PORTFOLIO_DIR=tmp, default_params=params),
                strategy=ZScoreSimpleStrategy(),
            )

            def batch():
                return sim.run_batch_simulations(syms, frames, reload=True)

            (res, pfs), t = timed(batch, min(reps, 3))
            report("ancien moteur TradingSimulator (lot, ProcessPool)", t, ok=len(pfs))

            def seq():
                return [
                    sim.run_simulation(s, sim._subset_data(frames, s), params=params, reload=True)
                    for s in syms
                ]

            r, t = timed(seq, min(reps, 3))
            tr = [x["portfolio_data"]["total_return"] for x in r]
            keys = sorted(r[0]["portfolio_data"])[:40]
            report(
                "ancien moteur TradingSimulator (sequentiel)",
                t,
                rendement_moyen=round(float(np.mean(tr)), 6),
                s00=round(float(tr[0]), 6),
                cles=keys,
            )
