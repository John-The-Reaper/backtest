"""Read-only BTC/ETH USD quote comparison, with freshness and explicit fees.

Top-of-book estimates are indicative: eToro publishes no size/depth in rates,
and snapshots are not atomic across venues. No execution endpoints are used.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from .coinbase import CoinbaseMarketDataClient
from .providers.etoro_provider import EToroProvider


def number(value: Any, *, positive: bool = True) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("Invalid numeric quote value") from None
    if not result.is_finite() or (result <= 0 if positive else result < 0):
        raise ValueError("Quote values must be finite and positive/nonnegative")
    return result


def timestamp(value: Any) -> datetime:
    try:
        stamp = datetime.fromisoformat(str(value))
    except ValueError:
        raise ValueError("Missing or invalid source timestamp") from None
    if stamp.tzinfo is None:
        raise ValueError("Source timestamp must include a timezone")
    return stamp.astimezone(UTC)


@dataclass(frozen=True)
class BidAskQuote:
    venue: str
    symbol: str
    currency: str
    bid: Decimal
    ask: Decimal
    source_time: datetime
    received_at: datetime
    bid_size: Decimal | None = None
    ask_size: Decimal | None = None

    def __post_init__(self) -> None:
        number(self.bid)
        number(self.ask)
        if self.bid > self.ask:
            raise ValueError("Crossed order book")
        for stamp in (self.source_time, self.received_at):
            if stamp.tzinfo is None:
                raise ValueError("Quote timestamps must include a timezone")
        for size in (self.bid_size, self.ask_size):
            if size is not None:
                number(size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue": self.venue,
            "symbol": self.symbol,
            "currency": self.currency,
            "bid": str(self.bid),
            "ask": str(self.ask),
            "source_time": self.source_time.isoformat(),
            "received_at": self.received_at.isoformat(),
            "bid_size": str(self.bid_size) if self.bid_size is not None else None,
            "ask_size": str(self.ask_size) if self.ask_size is not None else None,
        }


def etoro_quote(symbol: str, row: dict[str, Any], received_at: datetime) -> BidAskQuote:
    # Deliberately limited to known USD crypto instruments; no silent FX conversion.
    if symbol not in {"BTC", "ETH"}:
        raise ValueError("Only BTC/USD and ETH/USD are supported by this comparison")
    if any(number(row.get(key)) != 1 for key in ("conversionRateBid", "conversionRateAsk")):
        raise ValueError("eToro quote requires currency conversion; USD comparison rejected")
    return BidAskQuote(
        "etoro",
        symbol,
        "USD",
        number(row.get("bid")),
        number(row.get("ask")),
        timestamp(row.get("date", row.get("timestamp"))),
        received_at,
    )


def coinbase_quote(symbol: str, payload: dict[str, Any], received_at: datetime) -> BidAskQuote:
    book = payload.get("pricebook", {})
    if not isinstance(book, dict) or book.get("product_id") != f"{symbol}-USD":
        raise ValueError("Coinbase product/currency mismatch")
    try:
        bids = book["bids"]
        asks = book["asks"]
        # Reject empty books and find best prices even if rows are not sorted.
        bid = max(bids, key=lambda row: number(row["price"]))
        ask = min(asks, key=lambda row: number(row["price"]))
        return BidAskQuote(
            "coinbase",
            symbol,
            "USD",
            number(bid["price"]),
            number(ask["price"]),
            timestamp(book.get("time")),
            received_at,
            number(bid["size"]),
            number(ask["size"]),
        )
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid Coinbase book, prices, sizes or timestamp") from None


def compare_quotes(
    etoro: BidAskQuote,
    coinbase: BidAskQuote,
    *,
    now: datetime,
    etoro_fee_bps: Decimal | None = None,
    coinbase_fee_bps: Decimal | None = None,
    buffer_bps: Decimal = Decimal(0),
    max_age: float = 5,
    max_skew: float = 2,
) -> dict[str, Any]:
    """Estimate both directions per base unit; unknown fees stay unknown.

    Fees are modeled as proportional quote-currency costs per buy/sell operation.
    Buffer covers a user-specified slippage/rebalancing scenario, not measured costs.
    """
    if (etoro.symbol, etoro.currency) != (coinbase.symbol, coinbase.currency):
        raise ValueError("Quotes must have the same asset and quote currency")
    if etoro.venue != "etoro" or coinbase.venue != "coinbase":
        raise ValueError("Unexpected quote venue")
    if now.tzinfo is None:
        raise ValueError("Comparison time must include a timezone")
    number(max_age)
    number(max_skew, positive=False)
    buffer_bps = number(buffer_bps, positive=False)
    fees = {
        "etoro": number(etoro_fee_bps, positive=False) if etoro_fee_bps is not None else None,
        "coinbase": number(coinbase_fee_bps, positive=False)
        if coinbase_fee_bps is not None
        else None,
    }
    for fee in fees.values():
        if fee is not None and fee >= 10_000:
            raise ValueError("Fee must be less than 10000 bps")
    ages = {quote.venue: (now - quote.source_time).total_seconds() for quote in (etoro, coinbase)}
    skew = abs((etoro.source_time - coinbase.source_time).total_seconds())
    issues = []
    if any(age < -1 for age in ages.values()) or any(
        quote.received_at > now for quote in (etoro, coinbase)
    ):
        issues.append("future_timestamp")
    if any(age > max_age for age in ages.values()):
        issues.append("stale")
    if skew > max_skew:
        issues.append("timestamp_skew")
    routes = []
    for buy, sell in ((etoro, coinbase), (coinbase, etoro)):
        gross = (sell.bid / buy.ask - 1) * 10_000
        net = None
        if all(fee is not None for fee in fees.values()):
            buy_cost = buy.ask * (1 + fees[buy.venue] / 10_000)
            sell_proceeds = sell.bid * (1 - fees[sell.venue] / 10_000)
            net = (sell_proceeds / buy_cost - 1) * 10_000 - buffer_bps
        routes.append(
            {
                "buy": buy.venue,
                "sell": sell.venue,
                "gross_bps": str(gross),
                "net_bps": str(net) if net is not None else None,
                "positive_net_estimate": not issues and net is not None and net > 0,
            }
        )
    return {
        "symbol": etoro.symbol,
        "currency": etoro.currency,
        "status": "invalid" if issues else "fresh",
        "issues": issues,
        "age_seconds": ages,
        "timestamp_skew_seconds": skew,
        "quotes": [etoro.to_dict(), coinbase.to_dict()],
        "routes": routes,
        "fees_bps": {venue: str(fee) if fee is not None else None for venue, fee in fees.items()},
        "buffer_bps": str(buffer_bps),
        "executable": False,
        "limitation": "Indicative snapshots; eToro depth unknown; no orders or account eligibility checked",
    }


async def sample_quotes(
    provider: EToroProvider,
    client: CoinbaseMarketDataClient,
    symbols: tuple[str, ...] = ("BTC", "ETH"),
    **settings: Any,
) -> list[dict[str, Any]]:
    if not symbols or any(symbol not in {"BTC", "ETH"} for symbol in symbols):
        raise ValueError("Select BTC and/or ETH (USD quotes only)")

    async def etoro_rates():
        payload = await asyncio.to_thread(provider.get_rates, symbols)
        return payload, datetime.now(UTC)

    async def coinbase_book(symbol):
        payload = await client.fetch_product_book(f"{symbol}-USD")
        return payload, datetime.now(UTC)

    responses = await asyncio.gather(
        etoro_rates(),
        *(coinbase_book(symbol) for symbol in symbols),
        return_exceptions=True,
    )
    now = datetime.now(UTC)
    rows = []
    for symbol, cb_response in zip(symbols, responses[1:]):
        try:
            if isinstance(responses[0], Exception):
                raise RuntimeError("eToro rate request failed") from None  # noqa: TRY004
            if isinstance(cb_response, Exception):
                raise RuntimeError("Coinbase book request failed") from None  # noqa: TRY004
            rates, et_received = responses[0]
            cb_payload, cb_received = cb_response
            row = compare_quotes(
                etoro_quote(symbol, rates[symbol], et_received),
                coinbase_quote(symbol, cb_payload, cb_received),
                now=now,
                **settings,
            )
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            row = {
                "symbol": symbol,
                "currency": "USD",
                "status": "error",
                "error": str(exc),
                "executable": False,
            }
        row["observed_at"] = now.isoformat()
        rows.append(row)
    return rows
