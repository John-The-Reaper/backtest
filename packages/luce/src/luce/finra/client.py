"""Client for FINRA consolidated daily short-sale volume files."""

from __future__ import annotations

import asyncio
import csv
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from io import StringIO
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .models import ShortSaleVolume

FINRA_SHORT_VOLUME_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{date}.txt"
FINRA_SOURCE_PAGE = (
    "https://www.finra.org/finra-data/browse-catalog/"
    "short-sale-volume-data/daily-short-sale-volume-files"
)


class FinraShortVolumeClient:
    """Download and normalize the public consolidated NMS daily files."""

    def __init__(
        self,
        *,
        transport: Callable[[str], str | None] | None = None,
        concurrency: int = 6,
    ) -> None:
        self._transport = transport or _fetch_text
        self._concurrency = concurrency

    async def fetch_day(
        self,
        trade_date: date,
        symbols: Iterable[str] | None = None,
    ) -> list[ShortSaleVolume]:
        url = FINRA_SHORT_VOLUME_URL.format(date=trade_date.strftime("%Y%m%d"))
        text = await asyncio.to_thread(self._transport, url)
        if text is None:
            return []
        return parse_short_volume_file(text, source_url=url, symbols=symbols)

    async def fetch_range(
        self,
        start: date,
        end: date,
        symbols: Iterable[str] | None = None,
    ) -> list[ShortSaleVolume]:
        if end < start:
            raise ValueError("end must not be before start")
        semaphore = asyncio.Semaphore(self._concurrency)

        async def fetch_one(day: date) -> list[ShortSaleVolume]:
            async with semaphore:
                return await self.fetch_day(day, symbols)

        days = []
        cursor = start
        while cursor <= end:
            if cursor.weekday() < 5:
                days.append(cursor)
            cursor += timedelta(days=1)
        batches = await asyncio.gather(*(fetch_one(day) for day in days))
        return sorted(
            (row for batch in batches for row in batch),
            key=lambda row: (row.trade_date, row.symbol),
        )


def parse_short_volume_file(
    text: str,
    *,
    source_url: str,
    symbols: Iterable[str] | None = None,
    fetched_at: datetime | None = None,
) -> list[ShortSaleVolume]:
    """Parse one pipe-delimited consolidated file, ignoring its trailer row."""

    wanted = {symbol.strip().upper() for symbol in symbols} if symbols is not None else None
    observed_at = fetched_at or datetime.now(UTC)
    rows = []
    for raw in csv.DictReader(StringIO(text), delimiter="|"):
        symbol = (raw.get("Symbol") or "").strip().upper()
        if not symbol or (wanted is not None and symbol not in wanted):
            continue
        try:
            trade_date = date.fromisoformat(_compact_date(raw.get("Date", "")))
            short_volume = Decimal(raw.get("ShortVolume", ""))
            short_exempt = Decimal(raw.get("ShortExemptVolume", "0") or "0")
            total_volume = Decimal(raw.get("TotalVolume", ""))
        except (InvalidOperation, ValueError):
            continue
        if short_volume < 0 or short_exempt < 0 or total_volume <= 0:
            continue
        markets = tuple(
            market.strip() for market in (raw.get("Market") or "").split(",") if market.strip()
        )
        rows.append(
            ShortSaleVolume(
                trade_date=trade_date,
                symbol=symbol,
                short_volume=short_volume,
                short_exempt_volume=short_exempt,
                total_volume=total_volume,
                markets=markets,
                source_url=source_url,
                fetched_at=observed_at,
            )
        )
    return rows


def _compact_date(value: str) -> str:
    raw = value.strip()
    if len(raw) != 8 or not raw.isdigit():
        raise ValueError("invalid FINRA date")
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"


def _fetch_text(url: str) -> str | None:
    request = Request(url, headers={"User-Agent": "ArgusMarketIntelligence/0.1"})
    try:
        with urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        # The FINRA CDN returns 403, rather than 404, for dates without a file
        # (weekends and exchange holidays included).
        if exc.code in {403, 404}:
            return None
        raise
