"""Small live diagnostic CLI for the IBKR acquisition layer."""

from __future__ import annotations

import argparse
import asyncio

from rich.console import Console
from rich.table import Table

from .client import IBKRDataClient
from .config import IBKRSettings, OptionChainSelection
from .models import MarketDataType


async def _run(args: argparse.Namespace) -> int:
    console = Console()
    settings = IBKRSettings.from_env().model_copy(
        update={
            "host": args.host,
            "port": args.port,
            "client_id": args.client_id,
            "snapshot_wait": args.wait,
            "market_data_type": MarketDataType(args.market_data_type),
        }
    )
    selection = OptionChainSelection(
        max_expiries=args.max_expiries,
        min_days_to_expiry=args.min_days_to_expiry,
        strike_range_pct=args.strike_range_pct,
    )

    async with IBKRDataClient(settings) as client:
        result = await client.collect_option_chain(args.symbol, selection=selection)

    fallback_errors: tuple[str, ...] = ()
    if args.yfinance_fallback:
        from ..options import YFinanceOptionsProvider, fill_missing_from_external

        expirations = {option.contract.expiry for option in result.options}
        external = await asyncio.to_thread(
            YFinanceOptionsProvider().snapshot,
            args.symbol,
            expirations=expirations,
            max_expiries=len(expirations),
        )
        fallback_errors = external.errors
        result = fill_missing_from_external(result, external)

    gex = None
    if args.calculate_greeks:
        from ..options import GreekCalculationSettings, calculate_gex, fill_missing_greeks

        result = fill_missing_greeks(
            result,
            GreekCalculationSettings(
                risk_free_rate=args.risk_free_rate,
                dividend_yield=args.dividend_yield,
            ),
        )
        gex = calculate_gex(result)

    quote = result.underlying
    console.print(
        f"[bold]{result.symbol}[/bold] spot={quote.reference_price!r} "
        f"type={quote.market_data_type.value} contracts={len(result.options)}"
    )
    table = Table(show_lines=False)
    for column in ("Expiry", "Strike", "Type", "Bid", "Ask", "IV", "Delta", "Gamma", "OI", "Vol"):
        table.add_column(column, justify="right" if column not in {"Expiry", "Type"} else "left")
    for row in result.options:
        table.add_row(
            row.contract.expiry.isoformat(),
            f"{row.contract.strike:g}",
            row.contract.right.value,
            _format(row.bid),
            _format(row.ask),
            _format(row.implied_volatility, 4),
            _format(row.delta, 4),
            _format(row.gamma, 6),
            _format(row.open_interest, 0),
            _format(row.volume, 0),
        )
    console.print(table)
    console.print(
        "Completeness:", {key: f"{value:.0%}" for key, value in result.completeness.items()}
    )
    if args.yfinance_fallback:
        yahoo_fields = sum(
            source == "yfinance"
            for option in result.options
            for source in option.field_sources.values()
        )
        console.print(f"Yahoo fallback fields: {yahoo_fields}")
        if fallback_errors:
            console.print("[yellow]Yahoo partial errors:[/yellow]", fallback_errors)
    if gex is not None:
        console.print(
            "GEX:",
            {
                "call": f"{gex.total_call_gex:,.0f}",
                "put": f"{gex.total_put_gex:,.0f}",
                "net": f"{gex.net_gex:,.0f}",
                "coverage": f"{gex.coverage:.0%}",
                "call_wall": gex.call_wall,
                "put_wall": gex.put_wall,
            },
        )
    return 0


def _format(value: float | None, decimals: int = 2) -> str:
    return "—" if value is None else f"{value:.{decimals}f}"


def build_parser() -> argparse.ArgumentParser:
    defaults = IBKRSettings.from_env()
    parser = argparse.ArgumentParser(description="Inspect an IBKR option chain")
    parser.add_argument("symbol", type=str.upper)
    parser.add_argument("--host", default=defaults.host)
    parser.add_argument("--port", type=int, default=defaults.port)
    parser.add_argument("--client-id", type=int, default=defaults.client_id)
    parser.add_argument("--wait", type=float, default=defaults.snapshot_wait)
    parser.add_argument(
        "--market-data-type",
        choices=[item.value for item in MarketDataType if item is not MarketDataType.UNKNOWN],
        default=defaults.market_data_type.value,
    )
    parser.add_argument("--max-expiries", type=int, default=1)
    parser.add_argument("--min-days-to-expiry", type=int, default=0)
    parser.add_argument("--strike-range-pct", type=float, default=0.05)
    parser.add_argument(
        "--yfinance-fallback",
        action="store_true",
        help="Fill missing delayed fields with Yahoo data and retain per-field provenance",
    )
    parser.add_argument(
        "--calculate-greeks",
        action="store_true",
        help="Estimate missing IV/Greeks locally and print conventional GEX",
    )
    parser.add_argument("--risk-free-rate", type=float, default=0.04)
    parser.add_argument("--dividend-yield", type=float, default=0.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
