"""Best-effort global equity quote snapshots."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class GlobalEquityQuote:
    symbol: str
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    exchange: str | None
    observed_at: datetime
    source: str = "yahoo"


class YahooGlobalQuoteClient:
    """Read timestamped bid/ask snapshots for primary listings via yfinance."""

    def __init__(self, *, ticker_factory: Callable[[str], Any] | None = None) -> None:
        self._ticker_factory = ticker_factory

    async def fetch(self, symbol: str) -> GlobalEquityQuote | None:
        return await asyncio.to_thread(self._fetch, symbol)

    async def fetch_many(
        self,
        symbols: Iterable[str],
        *,
        concurrency: int = 4,
    ) -> tuple[GlobalEquityQuote, ...]:
        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def guarded(symbol: str) -> GlobalEquityQuote | None:
            async with semaphore:
                try:
                    return await self.fetch(symbol)
                except Exception:  # noqa: BLE001 - isolate best-effort provider failures
                    return None

        normalized = tuple(dict.fromkeys(symbol.strip().upper() for symbol in symbols))
        rows = await asyncio.gather(*(guarded(symbol) for symbol in normalized))
        return tuple(row for row in rows if row is not None)

    def _fetch(self, symbol: str) -> GlobalEquityQuote | None:
        ticker = symbol.strip().upper()
        info = self._ticker(ticker).get_info() or {}
        bid = _positive_float(info.get("bid"))
        ask = _positive_float(info.get("ask"))
        observed_at = _timestamp(info.get("regularMarketTime"))
        if bid is None or ask is None or ask < bid or observed_at is None:
            return None
        return GlobalEquityQuote(
            symbol=ticker,
            bid=bid,
            ask=ask,
            bid_size=_non_negative_int(info.get("bidSize")),
            ask_size=_non_negative_int(info.get("askSize")),
            exchange=_optional_string(info.get("exchange")),
            observed_at=observed_at,
        )

    def _ticker(self, symbol: str) -> Any:
        if self._ticker_factory is not None:
            return self._ticker_factory(symbol)
        import yfinance as yf

        return yf.Ticker(symbol)

    async def fetch_premarket(self, symbol: str) -> dict[str, Any]:
        """Native Yahoo pre-market quote, not a candle or synthetic bid/ask.

        Session/reference-close qualification belongs to the consuming application.
        A new Ticker is constructed per call so its info cache cannot freeze polling.
        """
        info = await asyncio.to_thread(lambda: self._ticker(symbol).get_info() or {})
        price = _positive_float(info.get("preMarketPrice"))
        stamp = _timestamp(info.get("preMarketTime"))
        if price is None or stamp is None:
            raise ValueError("Pre-market quote unavailable")
        regular_stamp = _timestamp(info.get("regularMarketTime"))
        return {
            "price": price, "quoted_at": stamp.isoformat(),
            "currency": _optional_string(info.get("currency")),
            "regular_price": _positive_float(info.get("regularMarketPrice")),
            "regular_at": regular_stamp.isoformat() if regular_stamp else None,
            "previous_close": _positive_float(info.get("regularMarketPreviousClose")),
            "delay_minutes": info.get("exchangeDataDelayedBy"),
            "source": "Yahoo Finance",
        }


def _positive_float(value: object) -> float | None:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if isfinite(parsed) and parsed > 0 else None


def _non_negative_int(value: object) -> int:
    try:
        return max(0, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def _timestamp(value: object) -> datetime | None:
    try:
        return datetime.fromtimestamp(float(value), UTC)  # type: ignore[arg-type]
    except (TypeError, ValueError, OSError):
        return None


def _optional_string(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None
