"""Historical and reconnectable live Alpaca stock market-data client."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ..news.models import NewsArticle
from ..ownership import BorrowAvailability
from .models import EquityMarketEvent, EquityQuote, EquityTrade


class AlpacaMarketDataClient:
    def __init__(self, api_key: str, secret_key: str) -> None:
        if not api_key.strip() or not secret_key.strip():
            raise ValueError("Alpaca API key and secret are required")
        self.api_key = api_key
        self.secret_key = secret_key

    async def fetch_borrow_availability(
        self, symbols: tuple[str, ...]
    ) -> tuple[BorrowAvailability, ...]:
        """Return Trading API shortability and borrow classification."""

        def request_assets() -> list[BorrowAvailability]:
            now = datetime.now(UTC)
            rows = []
            for symbol in dict.fromkeys(value.strip().upper() for value in symbols):
                headers = {
                    "APCA-API-KEY-ID": self.api_key,
                    "APCA-API-SECRET-KEY": self.secret_key,
                    "Accept": "application/json",
                }
                for host in ("api.alpaca.markets", "paper-api.alpaca.markets"):
                    url = f"https://{host}/v2/assets/{symbol}"
                    try:
                        with urlopen(Request(url, headers=headers), timeout=30) as response:
                            payload = json.load(response)
                        break
                    except HTTPError as exc:
                        if exc.code != 401 or host == "paper-api.alpaca.markets":
                            raise
                easy = payload.get("easy_to_borrow")
                borrow_status = str(payload.get("borrow_status") or "").lower()
                if not borrow_status:
                    borrow_status = "easy_to_borrow" if easy else "hard_to_borrow"
                rows.append(
                    BorrowAvailability(
                        symbol=symbol,
                        as_of_date=now.date(),
                        shortable=bool(payload.get("shortable")),
                        borrow_status=borrow_status,
                        easy_to_borrow=bool(easy) if easy is not None else None,
                        marginable=payload.get("marginable"),
                        tradable=payload.get("tradable"),
                        source_url=url,
                        fetched_at=now,
                    )
                )
            return rows

        return tuple(await asyncio.to_thread(request_assets))

    async def fetch_trades(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        *,
        feed: str = "sip",
        limit: int = 100_000,
    ) -> tuple[EquityTrade, ...]:
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockTradesRequest

        def request() -> dict[str, Any]:
            client = StockHistoricalDataClient(
                self.api_key,
                self.secret_key,
                raw_data=True,
            )
            return client.get_stock_trades(
                StockTradesRequest(
                    symbol_or_symbols=symbol,
                    start=start,
                    end=end,
                    feed=DataFeed(feed),
                    limit=limit,
                )
            )

        raw = await asyncio.to_thread(request)
        return tuple(_trade(symbol, row, feed) for row in raw.get(symbol, ()))

    async def fetch_quotes(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
        *,
        feed: str = "sip",
        limit: int = 100_000,
    ) -> tuple[EquityQuote, ...]:
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockQuotesRequest

        def request() -> dict[str, Any]:
            client = StockHistoricalDataClient(
                self.api_key,
                self.secret_key,
                raw_data=True,
            )
            return client.get_stock_quotes(
                StockQuotesRequest(
                    symbol_or_symbols=symbol,
                    start=start,
                    end=end,
                    feed=DataFeed(feed),
                    limit=limit,
                )
            )

        raw = await asyncio.to_thread(request)
        return tuple(_quote(symbol, row, feed) for row in raw.get(symbol, ()))

    async def fetch_news(
        self,
        start: datetime,
        end: datetime,
        *,
        symbols: tuple[str, ...] = (),
        limit: int = 250,
        include_content: bool = False,
    ) -> tuple[NewsArticle, ...]:
        """Fetch and normalize paginated Alpaca stock and crypto news."""
        if limit < 1:
            return ()
        universe = tuple(dict.fromkeys(symbol.strip().upper() for symbol in symbols if symbol.strip()))

        def request_pages() -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            page_token: str | None = None
            while len(rows) < limit:
                params: dict[str, str | int] = {
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "sort": "desc",
                    "limit": min(50, limit - len(rows)),
                    "include_content": str(include_content).lower(),
                }
                if universe:
                    params["symbols"] = ",".join(universe)
                if page_token:
                    params["page_token"] = page_token
                request = Request(
                    f"https://data.alpaca.markets/v1beta1/news?{urlencode(params)}",
                    headers={
                        "APCA-API-KEY-ID": self.api_key,
                        "APCA-API-SECRET-KEY": self.secret_key,
                        "Accept": "application/json",
                    },
                )
                with urlopen(request, timeout=30) as response:
                    payload = json.load(response)
                rows.extend(payload.get("news", ()))
                page_token = payload.get("next_page_token")
                if not page_token or not payload.get("news"):
                    break
            return rows[:limit]

        raw = await asyncio.to_thread(request_pages)
        return tuple(_news(row) for row in raw)

    async def stream(
        self,
        symbols: tuple[str, ...],
        *,
        feed: str = "delayed_sip",
    ) -> AsyncIterator[EquityMarketEvent]:
        import websockets

        universe = tuple(dict.fromkeys(symbol.strip().upper() for symbol in symbols))
        if not universe:
            raise ValueError("At least one Alpaca stock symbol is required")
        url = f"wss://stream.data.alpaca.markets/v2/{feed}"
        delay = 1.0
        while True:
            try:
                async with websockets.connect(
                    url,
                    max_size=8 * 1024 * 1024,
                    ping_interval=20,
                    ping_timeout=20,
                ) as socket:
                    await socket.send(
                        json.dumps(
                            {
                                "action": "auth",
                                "key": self.api_key,
                                "secret": self.secret_key,
                            }
                        )
                    )
                    auth = json.loads(await socket.recv())
                    if not any(row.get("T") == "success" for row in auth):
                        raise PermissionError(f"Alpaca stream authentication failed: {auth}")
                    await socket.send(
                        json.dumps(
                            {
                                "action": "subscribe",
                                "trades": list(universe),
                                "quotes": list(universe),
                            }
                        )
                    )
                    delay = 1.0
                    async for raw in socket:
                        for row in json.loads(raw):
                            if row.get("T") == "t":
                                yield _trade(row["S"], row, feed)
                            elif row.get("T") == "q":
                                yield _quote(row["S"], row, feed)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - reconnect boundary
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)


def _trade(symbol: str, row: dict[str, Any], feed: str) -> EquityTrade:
    return EquityTrade(
        symbol=symbol,
        trade_id=str(row["i"]),
        observed_at=row["t"],
        exchange=row.get("x", ""),
        price=Decimal(str(row["p"])),
        size=int(row["s"]),
        conditions=tuple(row.get("c", ())),
        tape=row.get("z"),
        feed=feed,
    )


def _quote(symbol: str, row: dict[str, Any], feed: str) -> EquityQuote:
    return EquityQuote(
        symbol=symbol,
        observed_at=row["t"],
        bid_exchange=row.get("bx"),
        bid_price=Decimal(str(row.get("bp", 0))),
        bid_size=int(row.get("bs", 0)),
        ask_exchange=row.get("ax"),
        ask_price=Decimal(str(row.get("ap", 0))),
        ask_size=int(row.get("as", 0)),
        conditions=tuple(row.get("c", ())),
        tape=row.get("z"),
        feed=feed,
    )


def _news(row: dict[str, Any]) -> NewsArticle:
    return NewsArticle(
        article_id=str(row["id"]),
        headline=str(row["headline"]).strip(),
        summary=str(row.get("summary") or "").strip(),
        author=row.get("author"),
        created_at=row["created_at"],
        updated_at=row.get("updated_at") or row["created_at"],
        url=row.get("url"),
        content=row.get("content"),
        symbols=tuple(row.get("symbols") or ()),
        source=str(row.get("source") or "alpaca"),
    )
