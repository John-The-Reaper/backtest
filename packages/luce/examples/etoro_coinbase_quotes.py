"""Compare BTC/ETH USD bid/ask snapshots without sending orders.

uv run python examples/etoro_coinbase_quotes.py --samples 10 --interval 3
Fees in basis points (100 bps = 1%) must be supplied to estimate net returns.
"""

import argparse
import asyncio
import json
import math
from decimal import Decimal
from pathlib import Path

from data_manager import EToroProvider
from data_manager.coinbase import CoinbaseMarketDataClient
from data_manager.quote_comparison import number, sample_quotes


def nonnegative(value: str) -> Decimal:
    try:
        return number(value, positive=False)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


async def run(args) -> int:
    provider = EToroProvider(timeout=10, max_retries=1)
    client = CoinbaseMarketDataClient()
    settings = {
        "etoro_fee_bps": args.etoro_fee_bps,
        "coinbase_fee_bps": args.coinbase_fee_bps,
        "buffer_bps": args.buffer_bps,
        "max_age": args.max_age,
        "max_skew": args.max_skew,
    }
    symbols = tuple(dict.fromkeys(args.symbols))
    # Resolve instruments before the parallel sampling so search latency is excluded.
    for symbol in symbols:
        await asyncio.to_thread(provider.validate, symbol)
    records = []
    output = None
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        output = path.open("x", encoding="utf-8")  # noqa: ASYNC230 - small local JSONL log
    try:
        for index in range(args.samples):
            rows = await sample_quotes(provider, client, symbols, **settings)
            for row in rows:
                row["sample"] = index + 1
                records.append(row)
                if output:
                    output.write(json.dumps(row) + "\n")
                    output.flush()
                if row["status"] == "error":
                    print(f"{index + 1} {row['symbol']}: ERROR {row['error']}", flush=True)
                    continue
                quotes = {q["venue"]: q for q in row["quotes"]}
                print(
                    f"{index + 1} {row['symbol']}/USD {row['status']}: "
                    f"eToro {quotes['etoro']['bid']}/{quotes['etoro']['ask']} | "
                    f"Coinbase {quotes['coinbase']['bid']}/{quotes['coinbase']['ask']} | "
                    f"skew={row['timestamp_skew_seconds']:.3f}s",
                    flush=True,
                )
                for route in row["routes"]:
                    net = (
                        "unknown fees"
                        if route["net_bps"] is None
                        else f"{Decimal(route['net_bps']):+.3f} bps"
                    )
                    print(
                        f"  buy {route['buy']} -> sell {route['sell']}: "
                        f"gross={Decimal(route['gross_bps']):+.3f} bps; net={net}",
                        flush=True,
                    )
            if index + 1 < args.samples:
                await asyncio.sleep(args.interval)
    finally:
        if output:
            output.close()
    for symbol in symbols:
        valid = [row for row in records if row["symbol"] == symbol and row["status"] == "fresh"]
        print(f"{symbol}: {len(valid)}/{args.samples} fresh comparisons")
        for direction in (0, 1):
            if valid:
                values = [Decimal(row["routes"][direction]["gross_bps"]) for row in valid]
                route = valid[0]["routes"][direction]
                print(
                    f"  {route['buy']} -> {route['sell']}: gross min/max {min(values):+.3f}/{max(values):+.3f} bps"
                )
    print("Indicative only: eToro depth unknown; no execution or rebalancing tested.")
    return 0 if all(row["status"] == "fresh" for row in records) else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only eToro/Coinbase USD bid/ask comparison")
    parser.add_argument("--symbols", nargs="+", choices=("BTC", "ETH"), default=["BTC", "ETH"])
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--interval", type=float, default=3)
    parser.add_argument("--max-age", type=float, default=5)
    parser.add_argument("--max-skew", type=float, default=2)
    parser.add_argument("--etoro-fee-bps", type=nonnegative)
    parser.add_argument("--coinbase-fee-bps", type=nonnegative)
    parser.add_argument("--buffer-bps", type=nonnegative, default=Decimal(0))
    parser.add_argument(
        "--output", help="New JSONL output file (never overwrites existing results)"
    )
    args = parser.parse_args()
    if args.samples < 1 or not math.isfinite(args.interval) or args.interval < 1:
        parser.error("samples must be >= 1 and interval finite and >= 1 second")
    if (
        not math.isfinite(args.max_age)
        or args.max_age <= 0
        or not math.isfinite(args.max_skew)
        or args.max_skew < 0
    ):
        parser.error("max-age must be finite and positive; max-skew finite and nonnegative")
    if any(
        fee is not None and fee >= 10_000 for fee in (args.etoro_fee_bps, args.coinbase_fee_bps)
    ):
        parser.error("fees must be less than 10000 bps")
    try:
        return asyncio.run(run(args))
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Comparison stopped: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
