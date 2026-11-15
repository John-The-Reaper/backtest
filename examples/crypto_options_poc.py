"""Bounded public API probe. No network without --execute; stdout JSON only.

Run from the package: .venv/bin/python examples/crypto_options_poc.py --execute
Two discoveries, two index requests and eight tickers (two rounds, C/P, BTC/ETH).
Never a chain completeness claim; no daemon, DB, orders, credentials or GEX.
"""

import argparse
import json
from datetime import UTC, datetime

from data_manager.options.crypto import CryptoOptionsError, DeribitOptionsClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print("Plan only: 12 public Deribit requests maximum; use --execute to run.")
        return 0
    client = DeribitOptionsClient()
    results = {"started_at": datetime.now(UTC).isoformat(), "assets": {}}
    failed = False
    for asset in ("BTC", "ETH"):
        observations = []
        try:
            contracts = client.discover(asset)
            index = client.index_price(asset)
            expiry = min(c.expiry_at for c in contracts)
            targets = [
                min(
                    (c for c in contracts if c.expiry_at == expiry and c.right == right),
                    key=lambda c: abs(c.strike - index),
                )
                for right in ("call", "put")
            ]
            for _ in range(2):
                for contract in targets:
                    snapshot = client.snapshot(contract)
                    observations.append(
                        {
                            **snapshot.model_dump(mode="json"),
                            "freshness": snapshot.freshness(now=datetime.now(UTC)),
                        }
                    )
            results["assets"][asset] = {
                "status": "observed",
                "discovered_contracts": len(contracts),
                "expiries": len({c.expiry_at for c in contracts}),
                "observations": observations,
            }
        except (CryptoOptionsError, ValueError) as exc:
            failed = True
            results["assets"][asset] = {
                "status": "failed",
                "error": str(exc),
                "observations": observations,
            }
    results["finished_at"] = datetime.now(UTC).isoformat()
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
