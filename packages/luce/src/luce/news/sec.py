"""Official SEC EDGAR filing feed normalized as market news."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from .models import NewsArticle


class SecFilingsClient:
    """Read recent material filings from SEC's unauthenticated JSON APIs."""

    _TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
    _SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
    _ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

    def __init__(self, user_agent: str = "Argus personal dashboard contact@example.com") -> None:
        self.user_agent = user_agent

    async def fetch_filings(
        self,
        symbols: tuple[str, ...],
        start: datetime,
        end: datetime,
        *,
        forms: tuple[str, ...] = ("8-K", "10-Q", "10-K", "6-K", "20-F", "40-F"),
    ) -> tuple[NewsArticle, ...]:
        return await asyncio.to_thread(self._fetch_filings, symbols, start, end, forms)

    def _fetch_filings(
        self,
        symbols: tuple[str, ...],
        start: datetime,
        end: datetime,
        forms: tuple[str, ...],
    ) -> tuple[NewsArticle, ...]:
        ticker_rows = self._get_json(self._TICKERS_URL)
        by_symbol = {
            str(row["ticker"]).upper(): (int(row["cik_str"]), str(row["title"]))
            for row in ticker_rows.values()
        }
        articles: list[NewsArticle] = []
        for symbol in dict.fromkeys(item.upper() for item in symbols):
            company = by_symbol.get(symbol)
            if company is None:
                continue
            cik, company_name = company
            payload = self._get_json(self._SUBMISSIONS_URL.format(cik=f"{cik:010d}"))
            recent = payload.get("filings", {}).get("recent", {})
            for index, form in enumerate(recent.get("form", ())):
                if form not in forms:
                    continue
                filed_at = _filing_time(recent, index)
                if filed_at < start.astimezone(UTC) or filed_at > end.astimezone(UTC):
                    continue
                accession = str(recent["accessionNumber"][index])
                primary_document = str(recent["primaryDocument"][index])
                descriptions = recent.get("primaryDocDescription", ())
                description = str(descriptions[index] or "") if index < len(descriptions) else ""
                compact_accession = accession.replace("-", "")
                articles.append(
                    NewsArticle(
                        article_id=accession,
                        headline=f"{company_name} filed {form}",
                        summary=description or _form_summary(form),
                        author="U.S. Securities and Exchange Commission",
                        created_at=filed_at,
                        updated_at=filed_at,
                        url=self._ARCHIVES_URL.format(
                            cik=cik,
                            accession=compact_accession,
                            document=quote(primary_document),
                        ),
                        symbols=(symbol,),
                        source="SEC EDGAR",
                    )
                )
        return tuple(sorted(articles, key=lambda article: article.created_at, reverse=True))

    def _get_json(self, url: str) -> dict[str, Any]:
        request = Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            return json.load(response)


def _filing_time(recent: dict[str, list[Any]], index: int) -> datetime:
    accepted = recent.get("acceptanceDateTime", [])
    if index < len(accepted) and accepted[index]:
        value = str(accepted[index])
        if value.endswith("Z"):
            value = f"{value[:-1]}+00:00"
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return datetime.fromisoformat(str(recent["filingDate"][index])).replace(tzinfo=UTC)


def _form_summary(form: str) -> str:
    descriptions = {
        "8-K": "Official current report disclosing a material corporate event.",
        "10-Q": "Official quarterly financial report.",
        "10-K": "Official annual financial report.",
        "6-K": "Official report furnished by a foreign private issuer.",
        "20-F": "Official annual report from a foreign private issuer.",
        "40-F": "Official annual report from a Canadian foreign private issuer.",
    }
    return descriptions.get(form, f"Official SEC filing ({form}).")
