"""Produce synthetic prices with one designed cointegrated pair and an independent walk."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=1100)
    args = parser.parse_args()
    if args.rows < 400:
        parser.error("--rows must be >= 400")
    rng = np.random.default_rng(1729)
    common = np.cumsum(rng.normal(0.0003, 0.012, args.rows)) + np.log(100)
    spread = np.empty(args.rows)
    spread[0] = 0
    for i in range(1, args.rows):
        spread[i] = 0.86 * spread[i - 1] + rng.normal(0, 0.018)
    independent = np.cumsum(rng.normal(0.0003, 0.016, args.rows)) + np.log(75)
    dates = pd.bdate_range("2019-01-01", periods=args.rows)
    data = pd.DataFrame(
        {
            "date": dates,
            "AAA": np.exp(1.1 * common + spread - 0.46),
            "BBB": np.exp(common),
            "CCC": np.exp(independent),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"Synthetic demonstration data written to {args.output}")


if __name__ == "__main__":
    main()
