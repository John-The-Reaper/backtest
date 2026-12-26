"""SEC insider filings: Forms 3/4/5 (and amendments), Form 144 notices and 8-K events."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from data_manager.ownership import (
    Form144Notice,
    InsiderFiling,
    InsiderHolding,
    InsiderTransaction,
    MaterialEvent,
)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
_SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{issuer_cik}/{accession}/{document}"

OWNERSHIP_FORMS = ("3", "3/A", "4", "4/A", "5", "5/A")
FORM144_FORMS = ("144", "144/A")
EVENT_FORMS = ("8-K", "8-K/A")
ALL_FORMS = OWNERSHIP_FORMS + FORM144_FORMS + EVENT_FORMS

_PLAN = re.compile(r"10b5-?1", re.IGNORECASE)
_WEIGHTED = re.compile(r"(?<!volume )weighted[- ]average|prices? ranging from", re.IGNORECASE)
_NOT_PLAN = re.compile(r"\bnot (?:\w+ ){0,4}(?:pursuant to|under) (?:an? )?(?:rule )?10b5-?1", re.IGNORECASE)
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = rf"(?:(?:{_MONTHS})\s+\d{{1,2}},\s+\d{{4}}|\d{{1,2}}/\d{{1,2}}/\d{{4}})"
_ADOPTION = re.compile(rf"adopt\w*\b[^.;]*?({_DATE})", re.IGNORECASE)


class _RateLimiter:
    """Process-wide pacing; SEC fair access allows at most 10 requests per second."""

    def __init__(self, per_second: float) -> None:
        self._interval = 1 / per_second
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self._interval
        if delay > 0:
            time.sleep(delay)


_SEC_RATE = _RateLimiter(8)


@dataclass
class InsiderActivity:
    filings: list[InsiderFiling] = field(default_factory=list)
    transactions: list[InsiderTransaction] = field(default_factory=list)
    holdings: list[InsiderHolding] = field(default_factory=list)
    form144: list[Form144Notice] = field(default_factory=list)
    events: list[MaterialEvent] = field(default_factory=list)
    # Documents listed by EDGAR that could not be downloaded or parsed.
    failed_documents: int = 0

    def extend(self, other: InsiderActivity) -> None:
        self.filings.extend(other.filings)
        self.transactions.extend(other.transactions)
        self.holdings.extend(other.holdings)
        self.form144.extend(other.form144)
        self.events.extend(other.events)
        self.failed_documents += other.failed_documents


class SecOwnershipClient:
    def __init__(self, user_agent: str = "Argus personal dashboard contact@example.com", *, json_transport: Callable[[str], object] | None = None, text_transport: Callable[[str], str] | None = None) -> None:
        self.user_agent = user_agent
        self._json_transport = json_transport or self._get_json
        self._text_transport = text_transport or self._get_text
        self._cache: dict[str, object] = {}

    async def fetch_insider_transactions(self, symbols: Iterable[str], *, filing_limit: int = 16) -> list[InsiderTransaction]:
        """Legacy view: non-derivative Form 4/4-A rows from the most recent filings."""
        semaphore = asyncio.Semaphore(3)

        async def one(symbol: str) -> list[InsiderTransaction]:
            async with semaphore:
                return await asyncio.to_thread(self._fetch, (symbol,), filing_limit)

        batches = await asyncio.gather(
            *(one(symbol) for symbol in dict.fromkeys(value.strip().upper() for value in symbols))
        )
        return [row for batch in batches for row in batch]

    async def fetch_insider_activity(
        self,
        symbols: Iterable[str],
        *,
        since: date,
        known_accessions: Collection[str] = (),
        forms: Collection[str] = ALL_FORMS,
    ) -> InsiderActivity:
        """Fetch filings dated on or after ``since``; known accessions are not downloaded."""
        semaphore = asyncio.Semaphore(3)
        known = frozenset(known_accessions)

        async def one(symbol: str) -> InsiderActivity:
            async with semaphore:
                return await asyncio.to_thread(self._fetch_activity, symbol, since, known, frozenset(forms))

        result = InsiderActivity()
        for batch in await asyncio.gather(
            *(one(symbol) for symbol in dict.fromkeys(value.strip().upper() for value in symbols))
        ):
            result.extend(batch)
        return result

    def _ciks(self) -> dict[str, int]:
        payload = self._json_transport(_TICKERS_URL)
        if not isinstance(payload, dict):
            raise TypeError("Unexpected SEC company ticker response")
        return {str(row["ticker"]).upper(): int(row["cik_str"]) for row in payload.values() if isinstance(row, dict) and row.get("ticker") and row.get("cik_str")}

    def _fetch(self, symbols: Iterable[str], filing_limit: int) -> list[InsiderTransaction]:
        ciks = self._ciks()
        results: list[InsiderTransaction] = []
        for symbol in dict.fromkeys(value.strip().upper() for value in symbols):
            cik = ciks.get(symbol)
            if cik is None:
                continue
            submissions = self._json_transport(_SUBMISSIONS_URL.format(cik=f"{cik:010d}"))
            if not isinstance(submissions, dict):
                continue
            rows = [row for row in _rows(submissions.get("filings", {}).get("recent", {})) if row["form"] in ("4", "4/A")][:filing_limit]
            for row in rows:
                url = _document_url(cik, row)
                try:
                    parsed = parse_ownership_document(self._text_transport(url), symbol=symbol, issuer_cik=cik, accession=row["accessionNumber"], filing_date=date.fromisoformat(row["filingDate"]), accepted_at=_accepted_at(row), source_url=url)
                except (ElementTree.ParseError, HTTPError, URLError, ValueError):
                    continue
                if parsed is not None:
                    results.extend(row for row in parsed[1] if row.table_kind == "non_derivative")
        return results

    def _fetch_activity(self, symbol: str, since: date, known: frozenset[str], forms: frozenset[str]) -> InsiderActivity:
        result = InsiderActivity()
        cik = self._ciks().get(symbol)
        if cik is None:
            return result
        now = datetime.now(UTC)
        for row in self._submission_rows(cik, since):
            form = row["form"]
            if form not in forms or row["accessionNumber"] in known:
                continue
            filing_date = date.fromisoformat(row["filingDate"])
            if filing_date < since:
                continue
            url = _document_url(cik, row)
            if form in EVENT_FORMS:
                result.events.append(MaterialEvent(
                    symbol=symbol, accession_number=row["accessionNumber"], form_type=form,
                    filing_date=filing_date, accepted_at=_accepted_at(row),
                    report_date=_as_date(str(row.get("reportDate") or "")),
                    item_codes=str(row.get("items") or ""), source_url=url, fetched_at=now,
                ))
                continue
            try:
                document = self._text_transport(url)
                if form in FORM144_FORMS:
                    notice = parse_form144(document, symbol=symbol, issuer_cik=cik, accession=row["accessionNumber"], filing_date=filing_date, accepted_at=_accepted_at(row), source_url=url, fetched_at=now)
                    if notice is not None:
                        result.form144.append(notice)
                    continue
                parsed = parse_ownership_document(document, symbol=symbol, issuer_cik=cik, accession=row["accessionNumber"], filing_date=filing_date, accepted_at=_accepted_at(row), source_url=url, fetched_at=now)
            except (ElementTree.ParseError, HTTPError, URLError, ValueError):
                result.failed_documents += 1
                continue
            # None: the company is the reporting owner of another issuer's stock.
            if parsed is not None:
                result.filings.append(parsed[0])
                result.transactions.extend(parsed[1])
                result.holdings.extend(parsed[2])
        return result

    def _submission_rows(self, cik: int, since: date) -> list[dict[str, str]]:
        submissions = self._json_transport(_SUBMISSIONS_URL.format(cik=f"{cik:010d}"))
        if not isinstance(submissions, dict):
            return []
        filings = submissions.get("filings", {})
        rows = _rows(filings.get("recent", {}))
        oldest = min((row["filingDate"] for row in rows), default="")
        if oldest and oldest <= since.isoformat():
            return rows
        # The recent block holds about a year or 1,000 filings; older pages are separate.
        for page in filings.get("files", ()):
            if str(page.get("filingTo", "")) < since.isoformat():
                continue
            payload = self._json_transport(_SUBMISSIONS_PAGE_URL.format(name=page["name"]))
            if isinstance(payload, dict):
                rows.extend(_rows(payload))
        return rows

    def _request(self, url: str, accept: str) -> bytes:
        request = Request(url, headers={"User-Agent": self.user_agent, "Accept": accept})
        for attempt in range(3):
            _SEC_RATE.wait()
            try:
                with urlopen(request, timeout=45) as response:
                    return response.read()
            except HTTPError as error:
                if error.code not in (429, 503) or attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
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


def parse_ownership_document(
    xml: str,
    *,
    symbol: str,
    accession: str,
    filing_date: date,
    source_url: str,
    issuer_cik: int | None = None,
    accepted_at: datetime | None = None,
    fetched_at: datetime | None = None,
) -> tuple[InsiderFiling, list[InsiderTransaction], list[InsiderHolding]] | None:
    """Parse a Forms 3/4/5 ``ownershipDocument``; ``None`` when it concerns another issuer.

    The issuer is matched on CIK rather than on the reported ticker, which goes stale
    after a ticker change.
    """
    root = _strip_namespaces(ElementTree.fromstring(xml))
    document_cik = _int(_text(root, "./issuer/issuerCik"))
    if issuer_cik is not None and document_cik != issuer_cik:
        return None
    now = fetched_at or datetime.now(UTC)
    form_type = _text(root, "./documentType") or "4"
    period = _as_date(_text(root, "./periodOfReport"))
    owners = [
        (
            _text(node, "./reportingOwnerId/rptOwnerName") or "Unknown",
            _text(node, "./reportingOwnerId/rptOwnerCik").lstrip("0") or None,
            _role(node.find("./reportingOwnerRelationship")),
        )
        for node in root.findall("./reportingOwner")
    ] or [("Unknown", None, "Insider")]
    owner_name, owner_cik, owner_role = owners[0]
    co_owners = "; ".join(name for name, _, _ in owners[1:]) or None
    footnotes = {node.get("id", ""): " ".join((node.text or "").split()) for node in root.findall("./footnotes/footnote")}
    filing_plan_flag = _bool(_text(root, "./aff10b5One"))
    symbol = symbol.strip().upper()

    entries = [
        (kind, element, _footnotes_of(element, footnotes))
        for kind, path in (("non_derivative", "./nonDerivativeTable/nonDerivativeTransaction"), ("derivative", "./derivativeTable/derivativeTransaction"))
        for element in root.findall(path)
    ]
    # The checkbox says "one or more" rows follow a plan, and filers often attach the plan
    # footnote to the first row only. With the box checked, open-market rows inherit the plan
    # unless a footnote says otherwise; other codes (grants, withholding) need their own note.
    plan_notes = [footnote for footnote in footnotes.values() if _PLAN.search(footnote)]
    filing_adoption = next((day for day in map(_adoption_date, plan_notes) if day), None)
    transactions: list[InsiderTransaction] = []
    counters = {"non_derivative": 0, "derivative": 0}
    for kind, element, notes in entries:
        index = counters[kind]
        counters[kind] += 1
        transaction_date = _as_date(_value(element, "./transactionDate"))
        shares = _float(_value(element, "./transactionAmounts/transactionShares"))
        if transaction_date is None or shares is None:
            continue
        price = _float(_value(element, "./transactionAmounts/transactionPricePerShare"))
        code = _text(element, "./transactionCoding/transactionCode")
        if _NOT_PLAN.search(notes):
            planned: bool | None = False
        elif _PLAN.search(notes) or (filing_plan_flag and code in ("P", "S")):
            planned = True
        else:
            planned = None if filing_plan_flag is None else False
        transactions.append(InsiderTransaction(
            symbol=symbol, accession_number=accession, transaction_index=index,
            filing_date=filing_date, transaction_date=transaction_date, owner_name=owner_name,
            owner_role=owner_role, security_title=_value(element, "./securityTitle") or "Security",
            transaction_code=code,
            acquired_disposed=_value(element, "./transactionAmounts/transactionAcquiredDisposedCode"),
            shares=shares, price_per_share=price,
            transaction_value=shares * price if price is not None else None,
            shares_owned_after=_float(_value(element, "./postTransactionAmounts/sharesOwnedFollowingTransaction")),
            direct_indirect=_value(element, "./ownershipNature/directOrIndirectOwnership") or None,
            is_10b5_1=planned,
            source_url=source_url, fetched_at=now,
            form_type=form_type, table_kind=kind, owner_cik=owner_cik, co_owner_names=co_owners,
            accepted_at=accepted_at, period_of_report=period,
            equity_swap=_bool(_text(element, "./transactionCoding/equitySwapInvolved")),
            exercise_price=_float(_value(element, "./conversionOrExercisePrice")),
            underlying_title=_value(element, "./underlyingSecurity/underlyingSecurityTitle") or None,
            underlying_shares=_float(_value(element, "./underlyingSecurity/underlyingSecurityShares")),
            expiration_date=_as_date(_value(element, "./expirationDate")),
            price_is_weighted_average=bool(_WEIGHTED.search(notes)),
            plan_adoption_date=(_adoption_date(notes) or filing_adoption) if planned else None,
            footnotes=notes or None,
        ))

    holdings: list[InsiderHolding] = []
    for kind, path in (("non_derivative", "./nonDerivativeTable/nonDerivativeHolding"), ("derivative", "./derivativeTable/derivativeHolding")):
        for index, element in enumerate(root.findall(path)):
            holdings.append(InsiderHolding(
                symbol=symbol, accession_number=accession, holding_index=index, table_kind=kind,
                form_type=form_type, filing_date=filing_date, period_of_report=period,
                owner_name=owner_name, owner_cik=owner_cik, owner_role=owner_role,
                security_title=_value(element, "./securityTitle") or "Security",
                shares_owned=_float(_value(element, "./postTransactionAmounts/sharesOwnedFollowingTransaction")),
                direct_indirect=_value(element, "./ownershipNature/directOrIndirectOwnership") or None,
                nature_of_ownership=_value(element, "./ownershipNature/natureOfOwnership") or None,
                exercise_price=_float(_value(element, "./conversionOrExercisePrice")),
                underlying_title=_value(element, "./underlyingSecurity/underlyingSecurityTitle") or None,
                underlying_shares=_float(_value(element, "./underlyingSecurity/underlyingSecurityShares")),
                expiration_date=_as_date(_value(element, "./expirationDate")),
                footnotes=_footnotes_of(element, footnotes) or None,
                source_url=source_url, fetched_at=now,
            ))

    filing = InsiderFiling(
        symbol=symbol, accession_number=accession, form_type=form_type,
        issuer_cik=str(document_cik or issuer_cik or ""), filing_date=filing_date,
        accepted_at=accepted_at, period_of_report=period,
        owner_names="; ".join(name for name, _, _ in owners),
        owner_ciks="; ".join(cik for _, cik, _ in owners if cik) or None,
        owner_roles="; ".join(role for _, _, role in owners),
        is_10b5_1=filing_plan_flag, no_securities_owned=_bool(_text(root, "./noSecuritiesOwned")),
        transaction_count=len(transactions), holding_count=len(holdings),
        source_url=source_url, fetched_at=now,
    )
    return filing, transactions, holdings


def parse_form144(
    xml: str,
    *,
    symbol: str,
    accession: str,
    filing_date: date,
    source_url: str,
    issuer_cik: int | None = None,
    accepted_at: datetime | None = None,
    fetched_at: datetime | None = None,
) -> Form144Notice | None:
    """Parse an electronic Form 144 ``edgarSubmission``; ``None`` for another issuer."""
    root = _strip_namespaces(ElementTree.fromstring(xml))
    data = root.find("./formData")
    if data is None:
        raise ValueError("Form 144 without formData")
    if issuer_cik is not None and _int(_text(data, "./issuerInfo/issuerCik")) != issuer_cik:
        return None
    sections = data.findall("./securitiesInformation")
    first = sections[0] if sections else None
    sale_dates = [value for value in (_us_date(_text(node, "./approxSaleDate")) for node in sections) if value]
    adoption = [value for value in (_us_date(node.text or "") for node in data.findall("./noticeSignature/planAdoptionDates/planAdoptionDate")) if value]
    natures = dict.fromkeys(text for text in (_text(node, "./natureOfAcquisitionTransaction") for node in data.findall("./securitiesToBeSold")) if text)
    nothing_sold = _text(data, "./nothingToReportFlagOnSecuritiesSoldInPast3Months").upper()
    return Form144Notice(
        symbol=symbol.strip().upper(), accession_number=accession,
        form_type=_text(root, "./headerData/submissionType") or "144",
        filing_date=filing_date, accepted_at=accepted_at,
        seller_name=_text(data, "./issuerInfo/nameOfPersonForWhoseAccountTheSecuritiesAreToBeSold") or "Unknown",
        relationships="; ".join(dict.fromkeys((node.text or "").strip() for node in data.findall("./issuerInfo/relationshipsToIssuer/relationshipToIssuer") if (node.text or "").strip())) or "Unknown",
        security_class=_text(first, "./securitiesClassTitle") if first is not None else "Security",
        broker_name=(_text(first, "./brokerOrMarketmakerDetails/name") or None) if first is not None else None,
        shares_to_sell=_sum(_float(_text(node, "./noOfUnitsSold")) for node in sections),
        aggregate_market_value=_sum(_float(_text(node, "./aggregateMarketValue")) for node in sections),
        shares_outstanding=_float(_text(first, "./noOfUnitsOutstanding")) if first is not None else None,
        approx_sale_date=min(sale_dates) if sale_dates else None,
        exchange=(_text(first, "./securitiesExchangeName") or None) if first is not None else None,
        acquisition_nature="; ".join(natures) or None,
        plan_adoption_date=max(adoption) if adoption else None,
        nothing_sold_past_3_months={"Y": True, "N": False}.get(nothing_sold),
        source_url=source_url, fetched_at=fetched_at or datetime.now(UTC),
    )


def _rows(block: dict) -> list[dict[str, str]]:
    columns = [key for key, values in block.items() if isinstance(values, list)]
    if "form" not in columns:
        return []
    return [{key: block[key][index] for key in columns if index < len(block[key])} for index in range(len(block["form"]))]


def _document_url(cik: int, row: dict[str, str]) -> str:
    # primaryDocument points at the XSL rendering (xslF345X05/...); strip it for raw XML.
    document = str(row.get("primaryDocument") or "").rsplit("/", 1)[-1]
    return _ARCHIVE_URL.format(issuer_cik=cik, accession=str(row["accessionNumber"]).replace("-", ""), document=document)


def _accepted_at(row: dict[str, str]) -> datetime | None:
    value = str(row.get("acceptanceDateTime") or "")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _strip_namespaces(root: ElementTree.Element) -> ElementTree.Element:
    for node in root.iter():
        if isinstance(node.tag, str) and "}" in node.tag:
            node.tag = node.tag.split("}", 1)[1]
    return root


def _footnotes_of(element: ElementTree.Element, footnotes: dict[str, str]) -> str:
    ids = dict.fromkeys(node.get("id", "") for node in element.iter("footnoteId"))
    return " | ".join(footnotes[key] for key in ids if footnotes.get(key))


def _adoption_date(notes: str) -> date | None:
    match = _ADOPTION.search(notes)
    if match is None:
        return None
    value = match.group(1)
    if "/" in value:
        return _us_date(value)
    try:
        return datetime.strptime(" ".join(value.replace(",", " ").split()), "%B %d %Y").replace(tzinfo=UTC).date()
    except ValueError:
        return None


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


def _value(node: ElementTree.Element, path: str) -> str:
    return _text(node, f"{path}/value")


def _float(value: str) -> float | None:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


def _int(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def _sum(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) if present else None


def _as_date(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _us_date(value: str) -> date | None:
    try:
        return datetime.strptime(value.strip(), "%m/%d/%Y").replace(tzinfo=UTC).date()
    except ValueError:
        return None


def _bool(value: str) -> bool | None:
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    return None

