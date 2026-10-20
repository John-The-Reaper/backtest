"""Coinbase Advanced Trade clients with normalized output."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .models import (
    CoinbaseAccount,
    CoinbaseMarketEvent,
    CryptoCandle,
    CryptoOrderBookUpdate,
    CryptoTicker,
    CryptoTrade,
)

MARKET_DATA_URL = "wss://advanced-trade-ws.coinbase.com"


class CoinbaseMarketDataClient:
    """Reconnectable public Advanced Trade WebSocket consumer."""

    def __init__(self, *, url: str = MARKET_DATA_URL) -> None:
        self.url = url

    async def fetch_product_book(self, product_id: str) -> dict[str, Any]:
        """Read the public Advanced Trade top of book, with its source timestamp.

        No API key or trading permission is needed. Public REST data may be cached;
        callers must check pricebook.time before treating the quote as fresh.
        """
        product = product_id.strip().upper()
        if not product or any(
            char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-" for char in product
        ):
            raise ValueError("Invalid Coinbase product identifier")

        def request() -> dict[str, Any]:
            query = urlencode({"product_id": product, "limit": 1})
            url = f"https://api.coinbase.com/api/v3/brokerage/market/product_book?{query}"
            http_request = Request(
                url,
                headers={
                    "User-Agent": "market-data-manager/0.1.0",
                    "Cache-Control": "no-cache",
                },
            )
            with urlopen(http_request, timeout=15) as response:
                payload = json.load(response)
            if not isinstance(payload, dict):
                raise TypeError("Invalid Coinbase product book response")
            return payload

        return await asyncio.to_thread(request)

    async def stream(
        self,
        product_ids: tuple[str, ...],
        *,
        channels: tuple[str, ...] = ("ticker", "market_trades", "candles", "level2"),
    ) -> AsyncIterator[CoinbaseMarketEvent]:
        import websockets

        products = tuple(dict.fromkeys(product.strip().upper() for product in product_ids))
        if not products:
            raise ValueError("At least one Coinbase product is required")
        delay = 1.0
        while True:
            try:
                async with websockets.connect(
                    self.url,
                    max_size=8 * 1024 * 1024,
                    ping_interval=20,
                    ping_timeout=20,
                ) as socket:
                    for channel in (*channels, "heartbeats"):
                        message: dict[str, Any] = {"type": "subscribe", "channel": channel}
                        if channel != "heartbeats":
                            message["product_ids"] = list(products)
                        await socket.send(json.dumps(message))
                    delay = 1.0
                    async for raw in socket:
                        for event in parse_websocket_message(json.loads(raw)):
                            yield event
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - reconnect boundary for remote WebSocket failures
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30.0)

    async def fetch_daily_candles(
        self,
        product_id: str,
        start: datetime,
        end: datetime,
    ) -> tuple[CryptoCandle, ...]:
        """Fetch public Coinbase Exchange daily candles (maximum 300 per call)."""

        def request() -> list[list[Any]]:
            query = urlencode(
                {
                    "granularity": 86_400,
                    "start": start.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                    "end": end.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                }
            )
            url = f"https://api.exchange.coinbase.com/products/{product_id}/candles?{query}"
            http_request = Request(
                url,
                headers={"User-Agent": "ArgusMarketIntelligence/0.1"},
            )
            with urlopen(http_request, timeout=30) as response:
                return json.loads(response.read())

        rows = await asyncio.to_thread(request)
        candles = (
            CryptoCandle(
                product_id=product_id.upper(),
                start=int(row[0]),
                low=Decimal(str(row[1])),
                high=Decimal(str(row[2])),
                open=Decimal(str(row[3])),
                close=Decimal(str(row[4])),
                volume=Decimal(str(row[5])),
                sequence_num=0,
            )
            for row in rows
        )
        return tuple(sorted(candles, key=lambda row: row.start))


class CoinbaseAccountClient:
    """Read-only account adapter backed by Coinbase's official Python SDK."""

    def __init__(
        self,
        api_key_name: str,
        private_key: str,
        *,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not api_key_name.strip() or not private_key.strip():
            raise ValueError("Coinbase API key name and private key are required")
        normalized_key = private_key.replace("\\n", "\n")
        if client_factory is None:
            if not normalized_key.startswith("-----BEGIN EC PRIVATE KEY-----"):
                raise ValueError(
                    "Coinbase Advanced Trade requires an ECDSA key in EC PEM format; "
                    "the configured key appears to be Ed25519 or otherwise unsupported"
                )
            from coinbase.rest import RESTClient

            client_factory = RESTClient
        self._client = client_factory(api_key=api_key_name, api_secret=normalized_key)

    async def list_accounts(self) -> tuple[CoinbaseAccount, ...]:
        response = await asyncio.to_thread(self._client.get_accounts, limit=250)
        payload = response.to_dict() if hasattr(response, "to_dict") else response
        return tuple(_account(item) for item in payload.get("accounts", ()))

    async def permissions(self) -> dict[str, bool | str | None]:
        response = await asyncio.to_thread(self._client.get_api_key_permissions)
        payload = response.to_dict() if hasattr(response, "to_dict") else response
        return {
            "can_view": bool(payload.get("can_view")),
            "can_trade": bool(payload.get("can_trade")),
            "can_transfer": bool(payload.get("can_transfer")),
            "can_receive": bool(payload.get("can_receive")),
            "portfolio_uuid": payload.get("portfolio_uuid"),
        }


def parse_websocket_message(payload: dict[str, Any]) -> tuple[CoinbaseMarketEvent, ...]:
    channel = payload.get("channel")
    sequence = int(payload.get("sequence_num", 0))
    received_at = _timestamp(payload.get("timestamp"))
    normalized: list[CoinbaseMarketEvent] = []
    for event in payload.get("events", ()):
        if channel in {"ticker", "ticker_batch"}:
            normalized.extend(
                _ticker(row, received_at, sequence) for row in event.get("tickers", ())
            )
        elif channel == "market_trades":
            normalized.extend(_trade(row, sequence) for row in event.get("trades", ()))
        elif channel == "candles":
            normalized.extend(_candle(row, sequence) for row in event.get("candles", ()))
        elif channel in {"level2", "l2_data"}:
            normalized.extend(
                _book_update(
                    event.get("product_id", ""),
                    row,
                    is_snapshot=event.get("type") == "snapshot",
                    sequence=sequence,
                    fallback_time=received_at,
                )
                for row in event.get("updates", ())
            )
    return tuple(normalized)


def _ticker(row: dict[str, Any], observed_at: datetime, sequence: int) -> CryptoTicker:
    return CryptoTicker(
        product_id=row["product_id"],
        observed_at=observed_at,
        price=Decimal(row["price"]),
        best_bid=_decimal(row.get("best_bid")),
        best_ask=_decimal(row.get("best_ask")),
        best_bid_quantity=_decimal(row.get("best_bid_quantity")),
        best_ask_quantity=_decimal(row.get("best_ask_quantity")),
        volume_24h=_decimal(row.get("volume_24_h")),
        low_24h=_decimal(row.get("low_24_h")),
        high_24h=_decimal(row.get("high_24_h")),
        price_change_24h_percent=_decimal(row.get("price_percent_chg_24_h")),
        sequence_num=sequence,
    )


def _trade(row: dict[str, Any], sequence: int) -> CryptoTrade:
    return CryptoTrade(
        trade_id=str(row["trade_id"]),
        product_id=row["product_id"],
        observed_at=row["time"],
        price=Decimal(row["price"]),
        size=Decimal(row["size"]),
        maker_side=row["side"],
        sequence_num=sequence,
    )


def _candle(row: dict[str, Any], sequence: int) -> CryptoCandle:
    return CryptoCandle(
        product_id=row["product_id"],
        start=row["start"],
        open=Decimal(row["open"]),
        high=Decimal(row["high"]),
        low=Decimal(row["low"]),
        close=Decimal(row["close"]),
        volume=Decimal(row["volume"]),
        sequence_num=sequence,
    )


def _book_update(
    product_id: str,
    row: dict[str, Any],
    *,
    is_snapshot: bool,
    sequence: int,
    fallback_time: datetime,
) -> CryptoOrderBookUpdate:
    return CryptoOrderBookUpdate(
        product_id=product_id,
        observed_at=_timestamp(row.get("event_time"), fallback=fallback_time),
        side=row["side"],
        price_level=Decimal(row["price_level"]),
        new_quantity=Decimal(row["new_quantity"]),
        is_snapshot=is_snapshot,
        sequence_num=sequence,
    )


def _account(row: dict[str, Any]) -> CoinbaseAccount:
    return CoinbaseAccount(
        uuid=row["uuid"],
        name=row.get("name", row.get("currency", "")),
        currency=row["currency"],
        available_balance=Decimal(row.get("available_balance", {}).get("value", "0")),
        hold=Decimal(row.get("hold", {}).get("value", "0")),
        active=bool(row.get("active", False)),
        ready=bool(row.get("ready", False)),
        account_type=row.get("type", "UNKNOWN"),
        portfolio_id=row.get("retail_portfolio_id"),
    )


def _decimal(value: Any) -> Decimal | None:
    return Decimal(str(value)) if value not in (None, "") else None


def _timestamp(value: Any, *, fallback: datetime | None = None) -> datetime:
    if not value or str(value).startswith("1970-01-01"):
        return fallback or datetime.now(UTC)
    return datetime.fromisoformat(str(value)).astimezone(UTC)
