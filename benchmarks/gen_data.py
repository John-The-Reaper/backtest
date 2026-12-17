"""Panel synthétique commun aux quatre moteurs : 36 symboles x 24 000 barres 1h."""

import sys

import numpy as np
import pandas as pd


def make(n_sym=36, n=24_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-03-28", periods=n, freq="1h", tz="UTC")
    rows = []
    for i in range(n_sym):
        close = (10 + i) * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
        open_ = np.concatenate([[close[0]], close[:-1]])
        rows.append(
            pd.DataFrame(
                {
                    "timestamp": idx,
                    "symbol": f"S{i:02d}/USDT",
                    "open": open_,
                    "high": np.maximum(open_, close),
                    "low": np.minimum(open_, close),
                    "close": close,
                    "volume": rng.uniform(100, 10_000, n),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    n_sym, n = int(sys.argv[1]), int(sys.argv[2])
    make(n_sym, n).to_parquet(sys.argv[3], index=False)
    print("ecrit", sys.argv[3], n_sym, "x", n)
