"""Small asynchronous Finnhub client for free-tier research endpoints."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from data_manager.fmp.models import FMPAnalystConsensus, FMPEarningsEvent

FINNHUB_API_URL = "https://finnhub.io/api/v1"


class FinnhubClient:
    """Normalize Finnhub data into the dashboard's provider-neutral records."""

    def __init__(self, api_key: str, *, transport: Callable[[str], object] | None = None) -> None:
        if not api_key.strip():
            raise ValueError("Finnhub API key is required")
        self._api_key = api_key.strip()
        self._transport = transport or _fetch_json

    async def fetch_earnings(self, symbol: str) -> list[FMPEarningsEvent]:
        ticker = symbol.strip().upper()
        today = datetime.now(UTC).date()
        url = self._url(
            "calendar/earnings",
            symbol=ticker,
            **{"from": today - timedelta(days=31), "to": today + timedelta(days=370)},
        )
        payload = await asyncio.to_thread(self._transport, url)
        items = payload.get("earningsCalendar", []) if isinstance(payload, dict) else []
        now = datetime.now(UTC)
        rows: list[FMPEarningsEvent] = []
        for item in items:
            try:
                rows.append(
                    FMPEarningsEvent(
                        symbol=ticker,
                        earnings_date=date.fromisoformat(item["date"]),
                        eps_actual=_number(item.get("epsActual")),
                        eps_estimated=_number(item.get("epsEstimate")),
                        revenue_actual=_number(item.get("revenueActual")),
                        revenue_estimated=_number(item.get("revenueEstimate")),
                        last_updated=None,
                        source_url=f"{FINNHUB_API_URL}/calendar/earnings?symbol={ticker}",
                        fetched_at=now,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return rows

    async def fetch_analyst_consensus(self, symbol: str) -> FMPAnalystConsensus | None:
        ticker = symbol.strip().upper()
        payload = await asyncio.to_thread(
            self._transport, self._url("stock/recommendation", symbol=ticker)
        )
        if not isinstance(payload, list) or not payload or not isinstance(payload[0], dict):
            return None
        item = payload[0]
        counts = {
            "strong_buy": int(item.get("strongBuy") or 0),
            "buy": int(item.get("buy") or 0),
            "hold": int(item.get("hold") or 0),
            "sell": int(item.get("sell") or 0),
            "strong_sell": int(item.get("strongSell") or 0),
        }
        return FMPAnalystConsensus(
            symbol=ticker,
            **counts,
            consensus=_consensus_label(**counts),
            source_url=f"{FINNHUB_API_URL}/stock/recommendation?symbol={ticker}",
            fetched_at=datetime.now(UTC),
        )

    async def fetch_earnings_for_symbols(
        self, symbols: Iterable[str]
    ) -> list[FMPEarningsEvent]:
        batches = await asyncio.gather(
            *(self.fetch_earnings(symbol) for symbol in _tickers(symbols)),
            return_exceptions=True,
        )
        return [row for batch in batches if isinstance(batch, list) for row in batch]

    async def fetch_consensus_for_symbols(
        self, symbols: Iterable[str]
    ) -> list[FMPAnalystConsensus]:
        batches = await asyncio.gather(
            *(self.fetch_analyst_consensus(symbol) for symbol in _tickers(symbols)),
            return_exceptions=True,
        )
        return [row for row in batches if isinstance(row, FMPAnalystConsensus)]

    def _url(self, endpoint: str, **parameters: object) -> str:
        return f"{FINNHUB_API_URL}/{endpoint}?{urlencode({**parameters, 'token': self._api_key})}"


def _tickers(symbols: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(symbol.strip().upper() for symbol in symbols))


def _number(value: object) -> float | None:
    return float(value) if value is not None else None


def _consensus_label(
    *, strong_buy: int, buy: int, hold: int, sell: int, strong_sell: int
) -> str:
    scores = {
        "Strong Buy": strong_buy,
        "Buy": buy,
        "Hold": hold,
        "Sell": sell,
        "Strong Sell": strong_sell,
    }
    return max(scores, key=scores.get) if any(scores.values()) else "Unavailable"


def _fetch_json(url: str) -> object:
    request = Request(url, headers={"User-Agent": "ArgusMarketIntelligence/0.1"})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))
