"""Fetch read-only eToro candles using credentials exported by your shell.

Run from outside the old backtest/luce package:
    cd /home/faucheur/code/luce
    uv run python examples/etoro_ohlcv.py AAPL --period 30d
"""

import argparse

from luce import DataManager, EToroProvider
from luce.providers.etoro_provider import EToroDataError


def main() -> int:
    parser = argparse.ArgumentParser(description="Download eToro OHLCV without trading")
    parser.add_argument("symbol", nargs="?", default="AAPL")
    parser.add_argument("--period", default="30d")
    parser.add_argument("--timeframe", default="1d", choices=sorted(EToroProvider.TIMEFRAMES))
    parser.add_argument("--side", default="bid", choices=("bid", "ask"))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--coverage", action="store_true", help="Show available history per interval"
    )
    args = parser.parse_args()
    try:
        provider = EToroProvider(side=args.side)
        if args.coverage:
            for row in provider.get_coverage(args.symbol)["intervals"]:
                print(row)
            return 0
        manager = DataManager(provider, data_dir=args.data_dir)
        bars = manager.get(args.symbol, args.timeframe, args.period)
    except (EToroDataError, ValueError) as exc:
        print(str(exc))
        return 1
    print(bars.tail())
    print(f"{len(bars)} candles; source={manager.provider.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
