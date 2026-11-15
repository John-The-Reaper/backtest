"""SecFilingsClient hors réseau : pagination, filtres, heure UTC, dédoublonnage."""
from datetime import UTC, date, datetime

import pytest
from data_manager.sec import SecFilingsClient, SecFilingsError


def _cols(rows):
    keys = ["form", "accessionNumber", "filingDate", "acceptanceDateTime", "items"]
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


PAYLOADS = {
    "https://www.sec.gov/files/company_tickers.json": {
        "0": {"ticker": "JPM", "cik_str": 19617}, "1": {"ticker": "BRK-B", "cik_str": 1067983}},
    "https://data.sec.gov/submissions/CIK0000019617.json": {"filings": {
        "recent": _cols([
            ("8-K", "a3", "2024-04-12", "2024-04-12T10:30:38.000Z", "2.02,9.01"),
            ("4", "a2", "2024-03-01", "2024-03-01T21:00:00.000Z", ""),
        ]),
        "files": [
            {"name": "CIK0000019617-submissions-001.json", "filingFrom": "2017-01-01",
             "filingTo": "2023-12-31"},
            {"name": "CIK0000019617-submissions-002.json", "filingFrom": "2010-01-01",
             "filingTo": "2016-12-31"},
        ]}},
    "https://data.sec.gov/submissions/CIK0000019617-submissions-001.json": _cols([
        ("8-K", "a1", "2019-01-15", "2019-01-15T11:41:09.000Z", "2.02"),
        ("8-K", "a3", "2024-04-12", "2024-04-12T10:30:38.000Z", "2.02,9.01"),
        ("8-K", "a0", "2017-12-01", "2017-12-01T11:00:00.000Z", "8.01"),
    ]),
}


def _client(calls):
    def transport(url):
        calls.append(url)
        return PAYLOADS[url]
    return SecFilingsClient(transport=transport)


def test_pagination_filtres_et_heure():
    calls = []
    rows = _client(calls).filings("jpm", forms={"8-K"}, since=date(2018, 1, 1))
    assert [r["accession"] for r in rows] == ["a3", "a1"]  # dédoublonné, trié, filtré
    assert rows[0]["accepted_at"] == datetime(2024, 4, 12, 10, 30, 38, tzinfo=UTC)
    assert rows[0]["items"] == ["2.02", "9.01"]
    assert not any("002.json" in u for u in calls)  # page antérieure à `since` non lue


def test_ticker_a_point_et_inconnu():
    c = _client([])
    assert c.cik("BRK.B") == 1067983
    with pytest.raises(SecFilingsError):
        c.filings("ZZZZ")
