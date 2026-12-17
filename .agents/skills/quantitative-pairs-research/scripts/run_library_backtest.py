"""Replay a saved DataManager snapshot through the existing single-asset simulator."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from legacy_engine.simulator import TradingSimulator
from legacy_engine.strategies import (
    MovingAverageStrategy,
    PairsTradingStrategy,
    ZScorePairsStrategy,
    ZScoreSimpleStrategy,
)


class NextCloseStrategy:
    """Delegate indicators, then delay every order signal by one observed bar."""

    def __init__(self, strategy):
        self.strategy = strategy
        self.name = strategy.name + "NextClose"

    def prepare_data(self, data_dict, symbol):
        return self.strategy.prepare_data(data_dict, symbol)

    def generate_signals(self, data, asset_name, params):
        output = self.strategy.generate_signals(data, asset_name, params)
        return (output[0], *(frame.shift(1, fill_value=False) for frame in output[1:]))


def replay(manifest_path, outdir, *, symbol, strategy, params):
    manifest_path, outdir = Path(manifest_path), Path(outdir)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError("Only a complete acquisition manifest can be replayed")
    if symbol not in manifest["coverage"]:
        raise ValueError("Symbol absent from manifest")
    for key in ("capital_initial", "fees", "slippage_base", "timeframe"):
        if key not in params:
            raise ValueError(f"Explicit simulation parameter required: {key}")
    if params["timeframe"] != manifest["timeframe"]:
        raise ValueError("Timeframe must match acquisition")
    if params["capital_initial"] <= 0 or not all(
        0 <= params[key] < 1 for key in ("fees", "slippage_base")
    ):
        raise ValueError("Invalid capital or cost assumptions")
    data = {}
    for name, row in manifest["coverage"].items():
        path = (manifest_path.parent / row["snapshot"]).resolve()
        if not path.is_relative_to(manifest_path.parent.resolve()):
            raise ValueError("Snapshot must remain inside the acquisition directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Acquisition snapshot hash mismatch")
        data[name] = pd.read_parquet(path)
    outdir.mkdir(parents=True, exist_ok=False)
    config = SimpleNamespace(PORTFOLIO_DIR=str(outdir / "portfolios"))
    simulator = TradingSimulator(config=config, strategy=NextCloseStrategy(strategy))
    simulator_result = simulator.run_simulation(symbol, data, params=params, reload=True)
    results = {symbol: simulator_result["portfolio_data"]}
    simulator.export_results_to_json(
        results, [symbol], output_path=str(outdir / "summary.json"), params=params
    )
    (outdir / "run_config.json").write_text(
        json.dumps(
            {
                "data_manifest": str(manifest_path.resolve()),
                "data_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "strategy": strategy.name,
                "params": params,
                "symbol": symbol,
                "execution": "signal close[t], fill close[t+1]",
                "reload": True,
                "engine": "TradingSimulator/vectorbt",
                "legs": 1,
                "costs": "explicit assumptions, not verified account costs",
                "adjusted_prices": manifest["adjusted"],
            },
            indent=2,
        )
        + "\n"
    )
    return simulator_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument(
        "--strategy",
        choices=("zscore", "moving-average", "pairs-like", "zscore-pairs"),
        required=True,
    )
    parser.add_argument("--reference")
    parser.add_argument(
        "--params", type=Path, required=True, help="JSON parameters, including fees as fractions"
    )
    args = parser.parse_args()
    if args.strategy in {"pairs-like", "zscore-pairs"} and (
        not args.reference or args.reference == args.symbol
    ):
        parser.error("A distinct --reference is required for these single-leg spread strategies")
    factories = {
        "zscore": ZScoreSimpleStrategy,
        "moving-average": MovingAverageStrategy,
        "pairs-like": lambda: PairsTradingStrategy(args.reference),
        "zscore-pairs": lambda: ZScorePairsStrategy(args.reference),
    }
    replay(
        args.manifest,
        args.outdir,
        symbol=args.symbol,
        strategy=factories[args.strategy](),
        params=json.loads(args.params.read_text()),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
