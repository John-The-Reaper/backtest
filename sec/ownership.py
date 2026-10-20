"""SEC Forms 4/4-A acquisition for issuer insider transactions."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from data_manager.ownership import InsiderTransaction

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{issuer_cik}/{accession}/{document}"


class SecOwnershipClient:
    def __init__(self, user_agent: str = "Argus personal dashboard contact@example.com", *, json_transport: Callable[[str], object] | None = None, text_transport: Callable[[str], str] | None = None) -> None:
        self.user_agent = user_agent
        self._json_transport = json_transport or self._get_json
        self._text_transport = text_transport or self._get_text
        self._cache: dict[str, object] = {}

    async def fetch_insider_transactions(self, symbols: Iterable[str], *, filing_limit: int = 16) -> list[InsiderTransaction]:
        """Fetch recent filings with bounded concurrency below SEC's rate ceiling."""
        semaphore = asyncio.Semaphore(3)

        async def one(symbol: str) -> list[InsiderTransaction]:
            async with semaphore:
                return await asyncio.to_thread(self._fetch, (symbol,), filing_limit)

        batches = await asyncio.gather(
            *(one(symbol) for symbol in dict.fromkeys(value.strip().upper() for value in symbols))
        )
        return [row for batch in batches for row in batch]

    def _fetch(self, symbols: Iterable[str], filing_limit: int) -> list[InsiderTransaction]:
        payload = self._json_transport(_TICKERS_URL)
        if not isinstance(payload, dict):
            raise TypeError("Unexpected SEC company ticker response")
        ciks = {str(row["ticker"]).upper(): int(row["cik_str"]) for row in payload.values() if isinstance(row, dict) and row.get("ticker") and row.get("cik_str")}
        results: list[InsiderTransaction] = []
        for symbol in dict.fromkeys(value.strip().upper() for value in symbols):
            cik = ciks.get(symbol)
            if cik is None:
                continue
            submissions = self._json_transport(_SUBMISSIONS_URL.format(cik=f"{cik:010d}"))
            if not isinstance(submissions, dict):
                continue
            recent = submissions.get("filings", {}).get("recent", {})
            candidates = [i for i, form in enumerate(recent.get("form", ())) if form in ("4", "4/A")][:filing_limit]
            for index in candidates:
                accession = str(recent["accessionNumber"][index])
                primary = str(recent["primaryDocument"][index]).rsplit("/", 1)[-1]
                url = _ARCHIVE_URL.format(issuer_cik=cik, accession=accession.replace("-", ""), document=primary)
                try:
                    results.extend(_parse_form4(self._text_transport(url), expected_symbol=symbol, accession=accession, filing_date=date.fromisoformat(str(recent["filingDate"][index])), source_url=url))
                except (ElementTree.ParseError, HTTPError, URLError, ValueError):
                    continue
        return results

    def _request(self, url: str, accept: str) -> bytes:
        request = Request(url, headers={"User-Agent": self.user_agent, "Accept": accept})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=45) as response:
                    return response.read()
            except HTTPError:
                raise
            except (IncompleteRead, TimeoutError, URLError):
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("SEC request retry loop exited unexpectedly")

    def _get_json(self, url: str) -> object:
        cached = self._cache.get(url)
        if cached is not None:
            return cached
        payload = json.loads(self._request(url, "application/json"))
        self._cache[url] = payload
        return payload

    def _get_text(self, url: str) -> str:
        cached = self._cache.get(url)
        if isinstance(cached, str):
            return cached
        payload = self._request(url, "application/xml,text/xml").decode("utf-8")
        self._cache[url] = payload
        return payload


def _parse_form4(xml: str, *, expected_symbol: str, accession: str, filing_date: date, source_url: str) -> list[InsiderTransaction]:
    root = ElementTree.fromstring(xml)
    symbol = _text(root, "./issuer/issuerTradingSymbol").upper()
    if symbol != expected_symbol:
        return []
    owner = _text(root, "./reportingOwner/reportingOwnerId/rptOwnerName") or "Unknown"
    role = _role(root.find("./reportingOwner/reportingOwnerRelationship"))
    is_10b5_1 = _bool(_text(root, "./aff10b5One"))
    now = datetime.now(UTC)
    results = []
    for index, transaction in enumerate(root.findall("./nonDerivativeTable/nonDerivativeTransaction")):
        transaction_date = _as_date(_text(transaction, "./transactionDate/value"))
        shares = _float(_text(transaction, "./transactionAmounts/transactionShares/value"))
        if transaction_date is None or shares is None:
            continue
        price = _float(_text(transaction, "./transactionAmounts/transactionPricePerShare/value"))
        results.append(InsiderTransaction(
            symbol=symbol, accession_number=accession, transaction_index=index,
            filing_date=filing_date, transaction_date=transaction_date, owner_name=owner,
            owner_role=role, security_title=_text(transaction, "./securityTitle/value") or "Security",
            transaction_code=_text(transaction, "./transactionCoding/transactionCode"),
            acquired_disposed=_text(transaction, "./transactionAmounts/transactionAcquiredDisposedCode/value"),
            shares=shares, price_per_share=price,
            transaction_value=shares * price if price is not None else None,
            shares_owned_after=_float(_text(transaction, "./postTransactionAmounts/sharesOwnedFollowingTransaction/value")),
            direct_indirect=_text(transaction, "./ownershipNature/directOrIndirectOwnership/value") or None,
            is_10b5_1=is_10b5_1, source_url=source_url, fetched_at=now,
        ))
    return results


def _role(node: ElementTree.Element | None) -> str:
    if node is None:
        return "Insider"
    roles = []
    if _bool(_text(node, "./isOfficer")):
        roles.append(_text(node, "./officerTitle") or "Officer")
    if _bool(_text(node, "./isDirector")):
        roles.append("Director")
    if _bool(_text(node, "./isTenPercentOwner")):
        roles.append("10% owner")
    if _bool(_text(node, "./isOther")):
        roles.append(_text(node, "./otherText") or "Other")
    return " · ".join(dict.fromkeys(roles)) or "Insider"


def _text(node: ElementTree.Element, path: str) -> str:
    found = node.find(path)
    return (found.text or "").strip() if found is not None else ""


def _float(value: str) -> float | None:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def _as_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _bool(value: str) -> bool | None:
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    return None
