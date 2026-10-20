"""Best-effort public ownership and short-interest adapter."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from typing import Any

from .models import InstitutionalHolding, OwnershipSnapshot, ShortInterestSnapshot


class YahooOwnershipClient:
    def __init__(self, *, ticker_factory: Callable[[str], Any] | None = None) -> None:
        self._ticker_factory = ticker_factory

    async def fetch(
        self, symbols: Iterable[str]
    ) -> tuple[list[OwnershipSnapshot], list[InstitutionalHolding], list[ShortInterestSnapshot]]:
        batches = await asyncio.gather(
            *(asyncio.to_thread(self._fetch_symbol, symbol) for symbol in _symbols(symbols)),
            return_exceptions=True,
        )
        ownership: list[OwnershipSnapshot] = []
        holdings: list[InstitutionalHolding] = []
        short_interest: list[ShortInterestSnapshot] = []
        for batch in batches:
            if isinstance(batch, tuple):
                snapshot, symbol_holdings, short = batch
                if snapshot is not None:
                    ownership.append(snapshot)
                holdings.extend(symbol_holdings)
                if short is not None:
                    short_interest.append(short)
        return ownership, holdings, short_interest

    def _fetch_symbol(
        self, symbol: str
    ) -> tuple[OwnershipSnapshot | None, list[InstitutionalHolding], ShortInterestSnapshot | None]:
        ticker = symbol.strip().upper()
        source = self._ticker(ticker)
        now = datetime.now(UTC)
        url = f"https://finance.yahoo.com/quote/{ticker}/holders/"
        major_raw = source.get_major_holders()
        if (
            major_raw is not None
            and hasattr(major_raw, "columns")
            and "Breakdown" not in major_raw.columns
        ):
            major_raw = major_raw.reset_index().rename(columns={"index": "Breakdown"})
        major = _records(major_raw)
        major_values = {
            str(row.get("Breakdown")): _number(row.get("Value")) for row in major
        }
        snapshot = None
        if major_values:
            snapshot = OwnershipSnapshot(
                symbol=ticker,
                as_of_date=now.date(),
                insiders_percent_held=major_values.get("insidersPercentHeld"),
                institutions_percent_held=major_values.get("institutionsPercentHeld"),
                institutions_float_percent_held=major_values.get(
                    "institutionsFloatPercentHeld"
                ),
                institutions_count=_integer(major_values.get("institutionsCount")),
                source_url=url,
                fetched_at=now,
            )
        holdings = []
        for row in _records(source.get_institutional_holders()):
            holder = str(row.get("Holder") or "").strip()
            report_date = _date(row.get("Date Reported"))
            if not holder or report_date is None:
                continue
            holdings.append(
                InstitutionalHolding(
                    symbol=ticker,
                    holder=holder,
                    report_date=report_date,
                    shares=_number(row.get("Shares")),
                    value=_number(row.get("Value")),
                    percent_held=_number(row.get("pctHeld")),
                    percent_change=_number(row.get("pctChange")),
                    source_url=url,
                    fetched_at=now,
                )
            )
        info = source.get_info() or {}
        settlement_date = _timestamp_date(info.get("dateShortInterest"))
        shares_short = _number(info.get("sharesShort"))
        short = None
        if settlement_date is not None and shares_short is not None:
            short = ShortInterestSnapshot(
                symbol=ticker,
                settlement_date=settlement_date,
                shares_short=shares_short,
                shares_short_prior_month=_number(info.get("sharesShortPriorMonth")),
                short_percent_float=_number(info.get("shortPercentOfFloat")),
                shares_percent_outstanding=_number(info.get("sharesPercentSharesOut")),
                days_to_cover=_number(info.get("shortRatio")),
                float_shares=_number(info.get("floatShares")),
                shares_outstanding=_number(info.get("sharesOutstanding")),
                source_url=f"https://finance.yahoo.com/quote/{ticker}/key-statistics/",
                fetched_at=now,
            )
        return snapshot, holdings, short

    def _ticker(self, symbol: str) -> Any:
        if self._ticker_factory is not None:
            return self._ticker_factory(symbol)
        import yfinance as yf

        return yf.Ticker(symbol)


def _symbols(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value.strip().upper() for value in values if value.strip()))


def _records(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    converter = getattr(value, "to_dict", None)
    if converter is None:
        return []
    if getattr(getattr(value, "index", None), "name", None):
        value = value.reset_index()
        converter = value.to_dict
    return list(converter(orient="records"))


def _number(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
        return None if math.isnan(number) else number
    except (TypeError, ValueError):
        return None


def _integer(value: object) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _timestamp_date(value: object) -> date | None:
    try:
        return datetime.fromtimestamp(float(value), UTC).date()
    except (TypeError, ValueError, OSError):
        return None
