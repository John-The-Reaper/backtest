"""Gestionnaire de donnees : ancienne copie (legacy), version avant correctif, version corrigee.

Hors ligne : un faux provider sert 36 symboles x 24 000 barres 1h (2022-2024, toutes closes).
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import time

mode, extra_path = sys.argv[1], sys.argv[2]
if extra_path != "-":
    sys.path.insert(0, extra_path)
import data_manager
import numpy as np
import pandas as pd
from data_manager import DataManager
from data_manager.providers.base import Provider

H = 3_600_000
T0 = int(pd.Timestamp("2022-03-28", tz="UTC").timestamp() * 1000)
N, SYMS = 24_000, [f"S{i:02d}/USDT" for i in range(36)]
rng = np.random.default_rng(0)
PRICES = {s: (10 + i) * np.exp(np.cumsum(rng.normal(0, 0.008, N + 48))) for i, s in enumerate(SYMS)}
TS = T0 + np.arange(N + 48, dtype="int64") * H


class Fake(Provider):
    name = "fake"
    continuous = True
    calls = 0

    def fetch(self, symbol, timeframe, start_ms, end_ms):
        Fake.calls += 1
        m = (TS >= start_ms) & (TS <= end_ms)
        c = PRICES[symbol][m]
        return pd.DataFrame(
            {"timestamp": TS[m], "open": c, "high": c, "low": c, "close": c, "volume": 1.0}
        )


def quiet(fn):
    buf = io.StringIO()
    t = time.perf_counter()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        out = fn()
    return out, time.perf_counter() - t


with tempfile.TemporaryDirectory() as tmp:
    dm = DataManager(Fake(), data_dir=tmp)
    end, end2 = T0 + (N - 1) * H, T0 + (N + 23) * H
    out, cold = quiet(lambda: dm.get_many(SYMS, "1h", T0, end))
    c1 = Fake.calls
    warm = []
    for _ in range(5):
        out, t = quiet(lambda: dm.get_many(SYMS, "1h", T0, end))
        warm.append(t)
    c2 = Fake.calls
    out2, incr = quiet(lambda: dm.get_many(SYMS, "1h", T0, end2))
    one = []
    for _ in range(20):
        _, t = quiet(lambda: dm.get("S00/USDT", "1h", T0, end2))
        one.append(t)
    size = sum(os.path.getsize(os.path.join(tmp, f)) for f in os.listdir(tmp)) / 1e6
    row = {
        "version": mode,
        "module": os.path.dirname(data_manager.__file__),
        "froid_36_symboles_s": round(cold, 3),
        "relecture_cache_s": round(sorted(warm)[2], 3),
        "ajout_24_barres_s": round(incr, 3),
        "get_1_symbole_ms": round(sorted(one)[10] * 1000, 2),
        "appels_provider": [c1, c2 - c1, Fake.calls - c2],
        "barres": [len(out["S00/USDT"]), len(out2["S00/USDT"])],
        "cache_Mo": round(size, 1),
    }
    if mode == "corrige":
        from backtest_lib import MarketData

        t = []
        for _ in range(3):
            md, dt = quiet(lambda: MarketData.from_manager(dm, SYMS, "1h", T0, end2))
            t.append(dt)
        row["MarketData.from_manager_s"] = round(sorted(t)[1], 3)
        row["panel"] = list(md.close.shape)
    print(json.dumps(row), file=sys.__stdout__)
