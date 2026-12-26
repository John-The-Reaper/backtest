import asyncio
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.error import HTTPError

from data_manager.sec.edgar_feed import (
    EdgarFeedClient,
    FeedEntry,
    parse_current_atom,
    parse_daily_form_index,
    split_full_submission,
)

FIXTURES = Path(__file__).parent / "fixtures" / "sec"


def test_daily_index_keeps_insider_forms_once_per_accession():
    entries = parse_daily_form_index((FIXTURES / "form.20261026.idx").read_text())
    forms = [entry.form for entry in entries]
    assert set(forms) == {"4", "144"}
    assert forms.count("4") == 6 and forms.count("144") == 4
    assert entries[0] == FeedEntry(form="4", cik=1659494, company="51Talk Online Education Group",
                                   filing_date=date(2026, 10, 26), accession="0001104659-26-118926")
    doubled = (FIXTURES / "form.20261026.idx").read_text() + "\n4                SOME OWNER  LLC                                        999         20261026    edgar/data/999/0001104659-26-118926.txt\n"
    assert len(parse_daily_form_index(doubled)) == len(entries)


def test_atom_matches_exact_form():
    # Six Form 4 entries (issuer and owner rows) for three filings, plus a 424B2.
    entries = parse_current_atom((FIXTURES / "current_4.atom").read_text(encoding="latin-1"))
    assert len(entries) == 3 and {entry.form for entry in entries} == {"4"}
    assert entries[0].cik == 1756908 and entries[0].accession == "0001510281-26-000378"
    assert entries[0].filing_date == date(2026, 10, 27)


def test_full_submission_header_is_eastern_time():
    accepted_at, xml = split_full_submission((FIXTURES / "full_form4_aapl.txt").read_text())
    assert accepted_at == datetime(2026, 10, 19, 22, 32, 55, tzinfo=UTC)
    assert xml.startswith("<?xml") and "<ownershipDocument>" in xml


def test_fetch_entries_maps_issuer_and_skips_unlisted():
    full = (FIXTURES / "full_form4_aapl.txt").read_text()
    form144 = (FIXTURES / "form144_aapl.xml").read_text()
    documents = {
        "0001140361-26-040127.txt": full,
        "0001950047-26-010286.txt": f"<ACCEPTANCE-DATETIME>20261016162907\n<XML>\n{form144}\n</XML>",
        "0000000000-26-000003.txt": full,
        "0000000000-26-000004.txt": "<SEC-DOCUMENT>no xml</SEC-DOCUMENT>",
    }
    client = EdgarFeedClient(text_transport=lambda url: documents[url.rsplit("/", 1)[-1]])
    entries = [
        FeedEntry("4", 2100523, "Borders Ben", date(2026, 10, 19), "0001140361-26-040127"),
        FeedEntry("144", 2050912, "PAREKH KEVAN", date(2026, 10, 16), "0001950047-26-010286"),
        FeedEntry("4", 1, "x", date(2026, 10, 19), "0000000000-26-000004"),
    ]
    activity = asyncio.run(client.fetch_entries(entries, tickers_by_cik={320193: "AAPL"}))
    assert [filing.symbol for filing in activity.filings] == ["AAPL"]
    assert activity.filings[0].accepted_at == datetime(2026, 10, 19, 22, 32, 55, tzinfo=UTC)
    assert activity.form144[0].accepted_at == datetime(2026, 10, 16, 20, 29, 7, tzinfo=UTC)
    assert activity.failed_documents == 1
    unlisted = asyncio.run(client.fetch_entries(entries[:1], tickers_by_cik={}))
    assert unlisted.filings == [] and unlisted.failed_documents == 0


def test_unpublished_daily_index_is_empty():
    def missing(url):
        raise HTTPError(url, 404, "Not Found", None, None)

    assert asyncio.run(EdgarFeedClient(text_transport=missing).fetch_daily_index(date(2026, 10, 31))) == []


def test_current_feed_pages_until_known_accession():
    page = (FIXTURES / "current_4.atom").read_text(encoding="latin-1")
    requested = []

    def text(url):
        requested.append(url)
        return page

    client = EdgarFeedClient(text_transport=text)
    entries = asyncio.run(client.fetch_current(("4", "4/A"), stop_at={"0001510281-26-000378"}))
    assert len(requested) == 1 and "owner=only" in requested[0] and "type=4&" in requested[0]
    assert len(entries) == 3
