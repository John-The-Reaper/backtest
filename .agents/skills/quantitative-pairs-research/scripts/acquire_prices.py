"""Export DataManager OHLCV snapshots and a wide price table for pair research."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from data_manager import CCXTProvider, DataManager, YFinanceProvider


def export_prices(manager, symbols, start, end, timeframe, outdir, *, currency, adjusted):
    symbols = tuple(dict.fromkeys(symbols))
    if len(symbols) < 2:
        raise ValueError("At least two distinct symbols are required")
    start_time, end_time = pd.Timestamp(start), pd.Timestamp(end)
    if start_time.tzinfo is None:
        start_time = start_time.tz_localize("UTC")
    if end_time.tzinfo is None:
        end_time = end_time.tz_localize("UTC")
    if start_time >= end_time:
        raise ValueError("start must precede end")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "provider": manager.provider.name,
        "requested_start": start_time.isoformat(),
        "requested_end": end_time.isoformat(),
        "timeframe": timeframe,
        "currency": currency,
        "currency_verification": "user_declared",
        "adjusted": adjusted,
        "observed_at": datetime.now(UTC).isoformat(),
        "price_meaning": "adjusted_close_research_proxy" if adjusted else "close",
        "symbols": list(symbols),
        "coverage": {},
    }
    manifest_path = outdir / "data_manifest.json"
    try:
        bars = manager.get_many(list(symbols), timeframe, start, end, max_workers=1)
        closes = {}
        for symbol in symbols:
            frame = bars[symbol]
            if frame.empty or frame.index.tz is None or not frame.index.is_unique:
                raise ValueError(f"Empty, timezone-naive or duplicate bars for {symbol}")
            if not frame.index.is_monotonic_increasing:
                raise ValueError(f"Unsorted bars for {symbol}")
            values = frame["close"].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"Invalid closing prices for {symbol}")
            name = f"bars_{len(closes):03d}.parquet"
            frame.to_parquet(outdir / name)
            closes[symbol] = frame["close"]
            manifest["coverage"][symbol] = {
                "rows": len(frame),
                "first": frame.index[0].isoformat(),
                "last": frame.index[-1].isoformat(),
                "snapshot": name,
                "sha256": hashlib.sha256((outdir / name).read_bytes()).hexdigest(),
            }
        # Outer alignment preserves holes for the research gates; no fill/drop.
        prices = pd.concat(closes, axis=1).sort_index()
        prices.index.name = "date"
        output = outdir / "prices.csv"
        prices.to_csv(output)
        manifest.update(
            status="complete",
            rows=len(prices),
            prices_file="prices.csv",
            prices_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            missing_cells=int(prices.isna().sum().sum()),
        )
    except Exception:
        manifest["status"] = "error"
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("yfinance", "ccxt"), required=True)
    parser.add_argument("--exchange", help="Explicit CCXT exchange (no automatic fallback)")
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--timeframe", default="1d")
    parser.add_argument(
        "--currency", required=True, help="Declared common quote currency; verify instruments"
    )
    parser.add_argument("--unadjusted", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/research"))
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    if args.provider == "ccxt" and not args.exchange:
        parser.error("--exchange is required for CCXT")
    if args.provider == "ccxt" and any(
        "/" not in symbol or symbol.split("/")[-1] != args.currency for symbol in args.symbols
    ):
        parser.error("CCXT symbols must share the declared quote currency")
    adjusted = args.provider == "yfinance" and not args.unadjusted
    provider = (
        YFinanceProvider(adjusted=adjusted)
        if args.provider == "yfinance"
        else CCXTProvider(args.exchange)
    )
    result = export_prices(
        DataManager(provider, data_dir=str(args.cache_dir)),
        args.symbols,
        args.start,
        args.end,
        args.timeframe,
        args.outdir,
        currency=args.currency,
        adjusted=adjusted,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
