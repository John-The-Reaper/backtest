"""Données communes : marches aléatoires, signaux et poids calculés une seule fois.

`python benchmarks/engines/make_data.py <dossier>`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import zscore
from gen_data import make
from noxa.simulation import lob

FIELDS = ("open", "high", "low", "close", "volume")
SIZES = {
    "petit": (36, 2_000),
    "base": (36, 24_000),
    "long": (36, 80_000),
    "très_long": (36, 240_000),
}


def arrays(n_symbols, n_bars):
    long = make(n_symbols, n_bars)
    return {f: long[f].to_numpy().reshape(n_symbols, n_bars).T.copy() for f in FIELDS}


def hourly(n_symbols, n_bars):
    """Z-score 12 barres : achat sous -2, sortie au retour à 0 ; ou retournement à ±2."""
    d = arrays(n_symbols, n_bars)
    z = zscore(d["close"], 12)
    z[np.isnan(z)] = 0.0
    entries, exits = z < -2.0, z > 0.0
    flat = np.zeros_like(entries)
    longs, shorts = z < -2.0, z > 2.0
    for signal in (entries, longs, shorts):
        signal[-5:] = False  # tout est soldé avant la fin
    exits[-4] = flat[-4] = True
    start = np.datetime64("1990-01-01T00:00:00", "ns").astype("int64")
    ts = start + np.arange(n_bars, dtype="int64") * 3_600_000_000_000
    return {
        **d,
        "ts": ts,
        "timeframe": "1h",
        "entries": entries,
        "exits": exits,
        "flat": flat,
        "longs": longs,
        "shorts": shorts,
    }


def daily(n_symbols=36, n_bars=2_520):
    """Momentum 20 jours, 12 meilleurs actifs à parts égales, tous les 5 jours, 95 % investi."""
    d = arrays(n_symbols, n_bars)
    close = d["close"]
    weights = np.full_like(close, np.nan)
    for t in range(20, n_bars - 5, 5):
        best = np.argsort(-(close[t] / close[t - 20]), kind="stable")[:12]
        weights[t] = 0.0
        weights[t, best] = 0.95 / 12
    weights[-4] = 0.0
    start = np.datetime64("2010-01-01T00:00:00", "ns").astype("int64")
    ts = start + np.arange(n_bars, dtype="int64") * 86_400_000_000_000
    return {**d, "ts": ts, "timeframe": "1d", "weights": weights}


def order_book(n_snapshots=200_000):
    """Carnet synthétique de profondeur 5, un instantané toutes les 100 ms, 2 transactions chacun."""
    book = lob.synthetic_book(n_snapshots, depth=5, trades_per_snapshot=2.0, seed=0)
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
    return {"ts": book.book_ts, "tick": book.tick_size, **{n: getattr(book, n) for n in names}}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "un.npz", **hourly(1, 24_000))
    np.savez(folder / "coupe.npz", **daily())
    np.savez(folder / "carnet.npz", **order_book())
    for name, size in SIZES.items():
        np.savez(folder / f"{name}.npz", **hourly(*size))
