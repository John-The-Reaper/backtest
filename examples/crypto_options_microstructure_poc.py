"""Explicit bounded POC, no DB or background collector: ten public calls maximum."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from math import fsum
from pathlib import Path

from data_manager.options.crypto import CryptoOptionsError
from data_manager.options.crypto_microstructure import DeribitOptionsMicrostructureClient


def run(client=None):
    client = client or DeribitOptionsMicrostructureClient()
    records = []
    for asset in ("BTC", "ETH"):
        record = {"asset": asset, "status": "error"}
        try:
            contracts = client.discover(asset)
            index = client.index_price(asset)
            cutoff = datetime.now(UTC) + timedelta(hours=24)
            eligible = [c for c in contracts if c.right == "call" and c.expiry_at > cutoff]
            if not eligible:
                raise ValueError("No eligible contract")
            first = min(c.expiry_at for c in eligible)
            contract = min(
                (c for c in eligible if c.expiry_at == first), key=lambda c: abs(c.strike - index)
            )
            tape = client.trades(contract, count=100)
            books = [client.book(contract, depth=10), client.book(contract, depth=10)]
            signed = fsum(
                t["amount_base"] * (1 if t["taker_direction"] == "buy" else -1)
                for t in tape["trades"]
            )
            record.update(
                status="observed",
                contract=contract.model_dump(mode="json"),
                index_at_discovery=index,
                tape=tape,
                book_samples=books,
                observed_taker_signed_base=signed,
                dom_history_available=False,
                dom_reason="Two independent REST samples do not prove delta-stream continuity",
                dealer_flow_available=False,
            )
        except (CryptoOptionsError, ValueError, TypeError, OverflowError) as exc:
            record["error_type"] = type(exc).__name__
        records.append(record)
    return {
        "schema_version": 1,
        "captured_at": datetime.now(UTC).isoformat(),
        "max_calls": 10,
        "scope": "one near-ATM call per asset, recent 100 trades and two top-10 books",
        "records": records,
        "not_a_live_feed": True,
        "writes_database": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.execute:
        print(
            json.dumps(
                {
                    "execute": False,
                    "max_public_calls": 10,
                    "private_calls": 0,
                    "orders": 0,
                    "db_writes": 0,
                }
            )
        )
        return 0
    if args.output and args.output.exists():
        parser.error("Output already exists; preserve previous evidence")
    result = run()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "assets": [
                    {
                        "asset": r["asset"],
                        "status": r["status"],
                        "trades": len(r.get("tape", {}).get("trades", [])),
                        "book_samples": len(r.get("book_samples", [])),
                        "error_type": r.get("error_type"),
                    }
                    for r in result["records"]
                ],
                "output": str(args.output) if args.output else None,
            }
        )
    )
    return int(any(r["status"] == "error" for r in result["records"]))


if __name__ == "__main__":
    raise SystemExit(main())
