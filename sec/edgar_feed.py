"""Market-wide EDGAR feed of insider filings: nightly form index and the live Atom list."""

import asyncio
import re
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from urllib.error import HTTPError, URLError
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from .ownership import (
    FORM144_FORMS,
    OWNERSHIP_FORMS,
    InsiderActivity,
    SecOwnershipClient,
    parse_form144,
    parse_ownership_document,
)

_DAILY_INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{quarter}/form.{day:%Y%m%d}.idx"
_CURRENT_URL = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type={form}&company=&dateb=&owner=only&start={start}&count=100&output=atom"
_SUBMISSION_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{accession}.txt"

FEED_FORMS = OWNERSHIP_FORMS + FORM144_FORMS
_EASTERN = ZoneInfo("America/New_York")
_ATOM = "{http://www.w3.org/2005/Atom}"
_INDEX_ROW = re.compile(r"^(?P<form>\S+(?: \S+)?)\s{2,}(?P<company>.+?)\s{2,}(?P<cik>\d+)\s+(?P<filed>\d{8})\s+(?P<path>edgar/data/\S+\.txt)\s*$")
_ACCESSION = re.compile(r"(\d{10}-\d{2}-\d{6})")
_TITLE_CIK = re.compile(r"\((\d{10})\)")
_XML_BLOCK = re.compile(r"<XML>\s*(.*?)\s*</XML>", re.DOTALL)
_ACCEPTED = re.compile(r"<ACCEPTANCE-DATETIME>(\d{14})")


@dataclass(frozen=True)
class FeedEntry:
    form: str
    cik: int
    company: str
    filing_date: date
    accession: str


def parse_daily_form_index(text: str, forms: Collection[str] = FEED_FORMS) -> list[FeedEntry]:
    """One entry per accession; EDGAR lists Forms 3/4/5 under both issuer and owner."""
    entries: dict[str, FeedEntry] = {}
    for line in text.splitlines():
        match = _INDEX_ROW.match(line)
        if match is None or match["form"] not in forms:
            continue
        accession = _ACCESSION.search(match["path"])
        if accession is None or accession[1] in entries:
            continue
        entries[accession[1]] = FeedEntry(
            form=match["form"], cik=int(match["cik"]), company=match["company"].strip(),
            filing_date=datetime.strptime(match["filed"], "%Y%m%d").replace(tzinfo=UTC).date(), accession=accession[1],
        )
    return list(entries.values())


def parse_current_atom(xml: str, forms: Collection[str] = FEED_FORMS) -> list[FeedEntry]:
    """The ``type`` filter is a prefix (type=4 also returns 424B2): match the exact form."""
    root = ElementTree.fromstring(xml)
    entries: dict[str, FeedEntry] = {}
    for entry in root.findall(f"{_ATOM}entry"):
        category = entry.find(f"{_ATOM}category")
        form = category.get("term", "") if category is not None else ""
        accession = _ACCESSION.search(entry.findtext(f"{_ATOM}id", ""))
        cik = _TITLE_CIK.search(entry.findtext(f"{_ATOM}title", ""))
        updated = entry.findtext(f"{_ATOM}updated", "")
        if form not in forms or accession is None or cik is None or accession[1] in entries:
            continue
        title = entry.findtext(f"{_ATOM}title", "")
        entries[accession[1]] = FeedEntry(
            form=form, cik=int(cik[1]), company=title.split(" - ", 1)[-1].rsplit(" (", 2)[0],
            filing_date=datetime.fromisoformat(updated).date(), accession=accession[1],
        )
    return list(entries.values())


def split_full_submission(text: str) -> tuple[datetime | None, str | None]:
    """Acceptance time (EDGAR header, US Eastern) and the first XML document."""
    accepted = _ACCEPTED.search(text)
    accepted_at = (
        datetime.strptime(accepted[1], "%Y%m%d%H%M%S").replace(tzinfo=_EASTERN).astimezone(UTC)
        if accepted else None
    )
    document = _XML_BLOCK.search(text)
    return accepted_at, document[1] if document else None


class EdgarFeedClient:
    def __init__(self, user_agent: str = "Argus personal dashboard contact@example.com", *, text_transport: Callable[[str], str] | None = None, sec_client: SecOwnershipClient | None = None) -> None:
        self._sec = sec_client or SecOwnershipClient(user_agent)
        # Feed documents are read once; no per-client cache that would grow all day.
        self._text = text_transport or (lambda url: self._sec._request(url, "text/plain,application/xml").decode("utf-8", "replace"))

    async def fetch_daily_index(self, day: date, forms: Collection[str] = FEED_FORMS) -> list[FeedEntry]:
        """Entries of a published nightly index; empty before publication or on holidays."""
        url = _DAILY_INDEX_URL.format(year=day.year, quarter=(day.month - 1) // 3 + 1, day=day)
        try:
            text = await asyncio.to_thread(self._text, url)
        except HTTPError as error:
            if error.code in (403, 404):
                return []
            raise
        return parse_daily_form_index(text, forms)

    async def fetch_current(self, forms: Collection[str] = FEED_FORMS, *, stop_at: Collection[str] = (), max_pages: int = 5) -> list[FeedEntry]:
        """Live list, newest first, paged until a known accession is reached."""
        entries: dict[str, FeedEntry] = {}
        for form in dict.fromkeys(form.split("/")[0] for form in forms):
            for page in range(max_pages):
                xml = await asyncio.to_thread(self._text, _CURRENT_URL.format(form=form, start=page * 100))
                batch = parse_current_atom(xml, forms)
                entries.update((entry.accession, entry) for entry in batch if entry.accession not in entries)
                if not batch or any(entry.accession in stop_at for entry in batch):
                    break
        return list(entries.values())

    async def fetch_entries(self, entries: Iterable[FeedEntry], *, tickers_by_cik: dict[int, str] | None = None) -> InsiderActivity:
        """Download and parse feed entries; issuers without a listed ticker are skipped."""
        tickers = tickers_by_cik if tickers_by_cik is not None else await asyncio.to_thread(self.tickers_by_cik)
        semaphore = asyncio.Semaphore(3)

        async def one(entry: FeedEntry) -> InsiderActivity:
            async with semaphore:
                return await asyncio.to_thread(self._fetch_entry, entry, tickers)

        result = InsiderActivity()
        for batch in await asyncio.gather(*(one(entry) for entry in entries)):
            result.extend(batch)
        return result

    def tickers_by_cik(self) -> dict[int, str]:
        mapping: dict[int, str] = {}
        # company_tickers.json is ordered by size; keep the first (primary) ticker per CIK.
        for ticker, cik in self._sec._ciks().items():
            mapping.setdefault(cik, ticker)
        return mapping

    def _fetch_entry(self, entry: FeedEntry, tickers: dict[int, str]) -> InsiderActivity:
        result = InsiderActivity()
        url = _SUBMISSION_URL.format(cik=entry.cik, folder=entry.accession.replace("-", ""), accession=entry.accession)
        try:
            accepted_at, xml = split_full_submission(self._text(url))
            if xml is None:
                raise ValueError("Submission without XML document")
            if entry.form in FORM144_FORMS:
                issuer = _issuer_cik(xml, "./formData/issuerInfo/issuerCik")
                symbol = tickers.get(issuer or -1)
                notice = parse_form144(xml, symbol=symbol, issuer_cik=issuer, accession=entry.accession, filing_date=entry.filing_date, accepted_at=accepted_at, source_url=url) if symbol else None
                if notice is not None:
                    result.form144.append(notice)
                return result
            issuer = _issuer_cik(xml, "./issuer/issuerCik")
            symbol = tickers.get(issuer or -1)
            parsed = parse_ownership_document(xml, symbol=symbol, issuer_cik=issuer, accession=entry.accession, filing_date=entry.filing_date, accepted_at=accepted_at, source_url=url) if symbol else None
        except (ElementTree.ParseError, HTTPError, URLError, ValueError):
            result.failed_documents += 1
            return result
        if parsed is not None:
            result.filings.append(parsed[0])
            result.transactions.extend(parsed[1])
            result.holdings.extend(parsed[2])
        return result


def _issuer_cik(xml: str, path: str) -> int | None:
    root = ElementTree.fromstring(xml)
    for node in root.iter():
        if isinstance(node.tag, str) and "}" in node.tag:
            node.tag = node.tag.split("}", 1)[1]
    found = root.find(path)
    try:
        return int((found.text or "").strip()) if found is not None else None
    except ValueError:
        return None
