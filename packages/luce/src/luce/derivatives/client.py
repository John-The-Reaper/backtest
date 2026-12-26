"""Public Binance, Bybit and OKX perpetual-market adapter."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .models import PerpetualMarketSnapshot, PerpetualVenueSnapshot

JsonFetcher = Callable[[str], dict[str, Any]]


class PerpetualMarketDataClient:
    """Fetch and normalize public USDT perpetual OI and funding data."""

    exchanges = ("Binance", "Bybit", "OKX")

    def __init__(self, *, fetcher: JsonFetcher | None = None, timeout: float = 10.0) -> None:
        self._fetcher = fetcher or self._fetch_json
        self.timeout = timeout

    async def fetch(self, asset: str) -> PerpetualMarketSnapshot:
        normalized_asset = asset.strip().upper()
        if not normalized_asset.isalnum():
            raise ValueError("Asset must be an alphanumeric ticker")
        results = await asyncio.gather(
            self._fetch_binance(normalized_asset),
            self._fetch_bybit(normalized_asset),
            self._fetch_okx(normalized_asset),
            return_exceptions=True,
        )
        venues = tuple(row for row in results if isinstance(row, PerpetualVenueSnapshot))
        unavailable = tuple(
            exchange
            for exchange, row in zip(self.exchanges, results, strict=True)
            if isinstance(row, BaseException)
        )
        total_oi = sum(row.open_interest_usd for row in venues)
        weighted = (
            sum(row.funding_rate_8h * row.open_interest_usd for row in venues) / total_oi
            if total_oi > 0
            else None
        )
        return PerpetualMarketSnapshot(
            asset=normalized_asset,
            observed_at=datetime.now(UTC),
            total_open_interest_usd=total_oi,
            weighted_funding_rate_8h=weighted,
            venues=venues,
            unavailable_exchanges=unavailable,
        )

    async def _fetch_binance(self, asset: str) -> PerpetualVenueSnapshot:
        instrument = f"{asset}USDT"
        premium_url = self._url(
            "https://fapi.binance.com/fapi/v1/premiumIndex", {"symbol": instrument}
        )
        oi_url = self._url(
            "https://fapi.binance.com/fapi/v1/openInterest", {"symbol": instrument}
        )
        premium, oi = await asyncio.gather(
            asyncio.to_thread(self._fetcher, premium_url),
            asyncio.to_thread(self._fetcher, oi_url),
        )
        mark = float(premium["markPrice"])
        oi_base = float(oi["openInterest"])
        rate = float(premium["lastFundingRate"])
        return self._snapshot(
            exchange="Binance",
            asset=asset,
            instrument=instrument,
            observed_ms=premium.get("time"),
            mark_price=mark,
            open_interest_base=oi_base,
            open_interest_usd=oi_base * mark,
            funding_rate=rate,
            interval_hours=8.0,
            next_funding_ms=premium.get("nextFundingTime"),
        )

    async def _fetch_bybit(self, asset: str) -> PerpetualVenueSnapshot:
        instrument = f"{asset}USDT"
        url = self._url(
            "https://api.bybit.com/v5/market/tickers",
            {"category": "linear", "symbol": instrument},
        )
        payload = await asyncio.to_thread(self._fetcher, url)
        row = payload["result"]["list"][0]
        return self._snapshot(
            exchange="Bybit",
            asset=asset,
            instrument=instrument,
            observed_ms=payload.get("time"),
            mark_price=float(row["markPrice"]),
            open_interest_base=float(row["openInterest"]),
            open_interest_usd=float(row["openInterestValue"]),
            funding_rate=float(row["fundingRate"]),
            interval_hours=float(row.get("fundingIntervalHour") or 8),
            next_funding_ms=row.get("nextFundingTime"),
        )

    async def _fetch_okx(self, asset: str) -> PerpetualVenueSnapshot:
        instrument = f"{asset}-USDT-SWAP"
        oi_url = self._url(
            "https://www.okx.com/api/v5/public/open-interest",
            {"instType": "SWAP", "instId": instrument},
        )
        funding_url = self._url(
            "https://www.okx.com/api/v5/public/funding-rate", {"instId": instrument}
        )
        mark_url = self._url(
            "https://www.okx.com/api/v5/public/mark-price",
            {"instType": "SWAP", "instId": instrument},
        )
        oi_payload, funding_payload, mark_payload = await asyncio.gather(
            asyncio.to_thread(self._fetcher, oi_url),
            asyncio.to_thread(self._fetcher, funding_url),
            asyncio.to_thread(self._fetcher, mark_url),
        )
        oi = oi_payload["data"][0]
        funding = funding_payload["data"][0]
        mark = mark_payload["data"][0]
        funding_ms = _optional_int(funding.get("fundingTime"))
        next_funding_ms = _optional_int(funding.get("nextFundingTime"))
        interval = (
            (next_funding_ms - funding_ms) / 3_600_000
            if funding_ms and next_funding_ms and next_funding_ms > funding_ms
            else 8.0
        )
        return self._snapshot(
            exchange="OKX",
            asset=asset,
            instrument=instrument,
            observed_ms=oi.get("ts"),
            mark_price=float(mark["markPx"]),
            open_interest_base=float(oi["oiCcy"]),
            open_interest_usd=float(oi["oiUsd"]),
            funding_rate=float(funding["fundingRate"]),
            interval_hours=interval,
            next_funding_ms=funding_ms,
        )

    def _snapshot(
        self,
        *,
        exchange: str,
        asset: str,
        instrument: str,
        observed_ms: object,
        mark_price: float,
        open_interest_base: float | None,
        open_interest_usd: float,
        funding_rate: float,
        interval_hours: float,
        next_funding_ms: object,
    ) -> PerpetualVenueSnapshot:
        return PerpetualVenueSnapshot(
            exchange=exchange,
            asset=asset,
            instrument=instrument,
            observed_at=_timestamp(observed_ms),
            mark_price=mark_price,
            open_interest_base=open_interest_base,
            open_interest_usd=open_interest_usd,
            funding_rate=funding_rate,
            funding_interval_hours=interval_hours,
            funding_rate_8h=funding_rate * 8 / interval_hours,
            next_funding_at=_timestamp(next_funding_ms) if next_funding_ms else None,
        )

    def _fetch_json(self, url: str) -> dict[str, Any]:
        request = Request(url, headers={"User-Agent": "ArgusMarketIntelligence/0.1"})
        with urlopen(request, timeout=self.timeout) as response:
            payload: dict[str, Any] = json.loads(response.read())
        return payload

    @staticmethod
    def _url(base: str, params: dict[str, str]) -> str:
        return f"{base}?{urlencode(params)}"


def _optional_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    return int(str(value))


def _timestamp(value: object) -> datetime:
    milliseconds = _optional_int(value)
    return (
        datetime.fromtimestamp(milliseconds / 1000, tz=UTC)
        if milliseconds is not None
        else datetime.now(UTC)
    )
