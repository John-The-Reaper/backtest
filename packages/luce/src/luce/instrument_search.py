"""Bounded Yahoo discovery of US-listed equities, not IBKR contract resolution."""

import asyncio
import re

import yfinance as yf

US_EXCHANGES = {"NMS", "NGM", "NCM", "NYQ", "ASE", "PCX", "BTS", "BATS"}


def us_equities(quotes: list[dict]) -> list[dict[str, str]]:
    result = {}
    for row in quotes:
        symbol = str(row.get("symbol", "")).upper()
        if (row.get("quoteType") != "EQUITY" or row.get("exchange") not in US_EXCHANGES
                or not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,14}", symbol)):
            continue
        result[symbol] = {"symbol": symbol, "name": row.get("longname") or row.get("shortname") or symbol,
                          "exchange": row["exchange"], "source": "Yahoo search"}
    return list(result.values())


async def search_us_equities(query: str) -> list[dict[str, str]]:
    search = await asyncio.to_thread(yf.Search, query, max_results=8, news_count=0,
                                    lists_count=0, timeout=10, raise_errors=True)
    return us_equities(search.quotes)
