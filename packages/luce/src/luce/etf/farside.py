"""Farside daily US spot ETF flow table adapter."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from html.parser import HTMLParser
from urllib.request import Request, urlopen

from .models import ETFFlowDay

BTC_URL = "https://farside.co.uk/bitcoin-etf-flow-all-data/"
BTC_FUNDS = (
    "IBIT",
    "FBTC",
    "BITB",
    "ARKB",
    "BTCO",
    "EZBC",
    "BRRR",
    "HODL",
    "BTCW",
    "MSBT",
    "GBTC",
    "BTC",
)


class FarsideETFFlowClient:
    def __init__(
        self,
        *,
        url: str = BTC_URL,
        html_fetcher: Callable[[str], str] | None = None,
    ) -> None:
        self.url = url
        self._html_fetcher = html_fetcher or _fetch_html

    async def fetch_bitcoin_flows(self) -> tuple[ETFFlowDay, ...]:
        html = await asyncio.to_thread(self._html_fetcher, self.url)
        return parse_farside_html(html, source_url=self.url)


def parse_farside_html(
    html: str,
    *,
    source_url: str = BTC_URL,
    fetched_at: datetime | None = None,
) -> tuple[ETFFlowDay, ...]:
    parser = _ETFTableParser()
    parser.feed(html)
    observed = fetched_at or datetime.now(UTC)
    flows: list[ETFFlowDay] = []
    for cells in parser.rows:
        if len(cells) < len(BTC_FUNDS) + 2:
            continue
        try:
            flow_date = datetime.strptime(cells[0].strip(), "%d %b %Y").replace(tzinfo=UTC).date()
        except ValueError:
            continue
        fund_flows = {ticker: _number(cells[index + 1]) for index, ticker in enumerate(BTC_FUNDS)}
        if not any(value is not None for value in fund_flows.values()):
            continue
        total = _number(cells[len(BTC_FUNDS) + 1])
        if total is None:
            total = sum((value or Decimal(0)) for value in fund_flows.values())
        flows.append(
            ETFFlowDay(
                asset="BTC",
                flow_date=flow_date,
                fund_flows_usd_millions=fund_flows,
                total_usd_millions=total,
                source="farside",
                source_url=source_url,
                fetched_at=observed,
            )
        )
    if not flows:
        raise ValueError("No dated ETF flow rows found in the Farside table")
    return tuple(sorted(flows, key=lambda row: row.flow_date))


class _ETFTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.rows: list[list[str]] = []
        self._row: list[str] = []
        self._cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "table" and "etf" in (attributes.get("class") or "").split():
            self.in_table = True
        elif self.in_table and tag == "tr":
            self.in_row = True
            self._row = []
        elif self.in_row and tag in {"td", "th"}:
            self.in_cell = True
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.in_cell and tag in {"td", "th"}:
            self._row.append(" ".join("".join(self._cell).split()))
            self.in_cell = False
        elif self.in_row and tag == "tr":
            if self._row:
                self.rows.append(self._row)
            self.in_row = False
        elif self.in_table and tag == "table":
            self.in_table = False


def _number(value: str) -> Decimal | None:
    normalized = value.strip().replace(",", "")
    if normalized in {"", "-", "—"}:
        return None
    if normalized.startswith("(") and normalized.endswith(")"):
        normalized = f"-{normalized[1:-1]}"
    return Decimal(normalized)


def _fetch_html(url: str) -> str:
    request = Request(
        url,
        headers={
            "User-Agent": "ArgusMarketIntelligence/0.1",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8", errors="replace")
