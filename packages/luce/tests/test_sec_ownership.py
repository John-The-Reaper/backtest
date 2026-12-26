import asyncio
from datetime import UTC, date, datetime
from pathlib import Path

from data_manager.sec import SecOwnershipClient, parse_form144, parse_ownership_document

FIXTURES = Path(__file__).parent / "fixtures" / "sec"
APPLE = 320193


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text()


def parse(name: str, symbol: str, cik: int):
    return parse_ownership_document(
        fixture(name), symbol=symbol, issuer_cik=cik, accession="0000000000-26-000001",
        filing_date=date(2026, 10, 17), source_url="https://example.test/doc.xml",
    )


def test_form4_splits_tables_and_reads_plan_footnotes():
    filing, transactions, holdings = parse("form4_aapl_derivative.xml", "AAPL", APPLE)
    assert filing.form_type == "4" and filing.is_10b5_1 is True and holdings == []
    open_market = [row for row in transactions if row.table_kind == "non_derivative"]
    derivative = [row for row in transactions if row.table_kind == "derivative"]
    assert [row.transaction_code for row in open_market] == ["M", "F", "S", "S", "S", "S", "S"]
    assert {row.transaction_code for row in derivative} == {"M"}
    assert [row.transaction_index for row in derivative] == [0, 1, 2, 3]
    sale = open_market[2]
    assert sale.is_10b5_1 is True
    assert sale.plan_adoption_date == date(2026, 2, 6)
    assert sale.price_is_weighted_average is True
    assert sale.owner_cik == "2100523"
    # The filing checkbox is set, but the RSU settlement is not a plan sale.
    assert open_market[0].is_10b5_1 is False
    assert derivative[0].underlying_shares == 540


def test_form4_purchase_with_indirect_holdings():
    filing, transactions, holdings = parse("form4_intc_purchase.xml", "INTC", 50863)
    (purchase,) = transactions
    assert purchase.transaction_code == "P" and purchase.acquired_disposed == "A"
    assert purchase.transaction_value == 105263 * 95.0
    assert purchase.owner_role == "CEO · Director"
    assert purchase.is_10b5_1 is False
    assert [holding.nature_of_ownership for holding in holdings] == [None, "by 401(k)"]
    assert filing.holding_count == 2


def test_collar_codes_stay_in_derivative_table():
    filing, transactions, _ = parse("form4_rddt_multi_owner.xml", "RDDT", 1713445)
    assert filing.owner_names == "Advance Magazine Publishers Inc.; ADVANCE PUBLICATIONS, INC"
    assert {row.table_kind for row in transactions} == {"derivative"}
    assert transactions[0].co_owner_names == "ADVANCE PUBLICATIONS, INC"
    # "volume weighted average price" describes the collar, not an execution price.
    assert not any(row.price_is_weighted_average for row in transactions)


def test_gift_under_plan():
    _, (gift,), _ = parse("form4_nvda_gift_plan.xml", "NVDA", 1045810)
    assert gift.transaction_code == "G"
    assert gift.plan_adoption_date == date(2026, 3, 19)


def test_form3_and_form5():
    filing, transactions, holdings = parse("form3_aapl.xml", "AAPL", APPLE)
    assert filing.form_type == "3" and transactions == [] and len(holdings) == 8
    assert holdings[0].shares_owned == 34155
    assert {holding.table_kind for holding in holdings} == {"non_derivative", "derivative"}
    filing, (row,), _ = parse("form5_aapl.xml", "AAPL", APPLE)
    assert filing.form_type == "5" and row.form_type == "5" and row.transaction_code == "W"


def test_other_issuer_is_ignored():
    assert parse("form4_intc_purchase.xml", "AAPL", APPLE) is None


def test_form144():
    notice = parse_form144(
        fixture("form144_aapl.xml"), symbol="aapl", issuer_cik=APPLE,
        accession="0001950047-26-010286", filing_date=date(2026, 10, 16), source_url="u",
    )
    assert notice.symbol == "AAPL" and notice.seller_name == "KEVAN PAREKH"
    assert notice.relationships == "Officer" and notice.shares_to_sell == 1392
    assert notice.aggregate_market_value == 476064.0
    assert notice.approx_sale_date == date(2026, 10, 16)
    assert notice.plan_adoption_date == date(2025, 11, 21)
    assert notice.nothing_sold_past_3_months is True
    assert parse_form144(fixture("form144_aapl.xml"), symbol="X", issuer_cik=1, accession="a",
                         filing_date=date(2026, 10, 16), source_url="u") is None


def submissions(rows, files=()):
    columns = ("accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form",
               "items", "primaryDocument")
    return {"filings": {"recent": {key: [row.get(key, "") for row in rows] for key in columns},
                        "files": list(files)}}


def row(accession, form, filed, document, items=""):
    return {"accessionNumber": accession, "form": form, "filingDate": filed,
            "acceptanceDateTime": f"{filed}T20:30:28.000Z", "reportDate": filed,
            "primaryDocument": document, "items": items}


def test_client_fetches_window_skips_known_and_paginates():
    recent = [
        row("A-1", "4", "2026-10-17", "xslF345X05/form4.xml"),
        row("A-2", "144", "2026-10-16", "xsl144X01/primary_doc.xml"),
        row("A-3", "8-K", "2026-07-30", "aapl-8k.htm", items="2.02,9.01"),
        row("A-4", "4", "2026-10-15", "xslF345X05/known.xml"),
        row("A-5", "4", "2026-10-14", "xslF345X05/other_issuer.xml"),
        row("A-6", "10-Q", "2026-08-01", "q.htm"),
        row("A-7", "4", "2026-10-13", "xslF345X05/broken.xml"),
    ]
    older = submissions([row("B-1", "3", "2025-01-10", "xslF345X02/form3.xml")])["filings"]["recent"]
    json_payloads = {
        "https://www.sec.gov/files/company_tickers.json": {"0": {"ticker": "AAPL", "cik_str": APPLE}},
        "https://data.sec.gov/submissions/CIK0000320193.json": submissions(
            recent, files=[{"name": "CIK0000320193-submissions-001.json", "filingTo": "2025-06-30"},
                           {"name": "CIK0000320193-submissions-000.json", "filingTo": "2019-01-01"}]),
        "https://data.sec.gov/submissions/CIK0000320193-submissions-001.json": older,
    }
    documents = {"form4.xml": fixture("form4_aapl_derivative.xml"),
                 "primary_doc.xml": fixture("form144_aapl.xml"),
                 "other_issuer.xml": fixture("form4_intc_purchase.xml"),
                 "broken.xml": "<ownershipDocument>",
                 "form3.xml": fixture("form3_aapl.xml")}
    requested = []

    def text(url):
        requested.append(url)
        return documents[url.rsplit("/", 1)[-1]]

    client = SecOwnershipClient(json_transport=json_payloads.__getitem__, text_transport=text)
    activity = asyncio.run(client.fetch_insider_activity(["aapl"], since=date(2025, 1, 1),
                                                         known_accessions={"A-4"}))
    assert sorted(filing.accession_number for filing in activity.filings) == ["A-1", "B-1"]
    assert activity.form144[0].accession_number == "A-2"
    (event,) = activity.events
    assert event.item_codes == "2.02,9.01" and event.accepted_at == datetime(2026, 7, 30, 20, 30, 28, tzinfo=UTC)
    assert activity.failed_documents == 1
    assert not any(url.endswith(("known.xml", "q.htm")) for url in requested)
    assert requested[0] == "https://www.sec.gov/Archives/edgar/data/320193/A1/form4.xml"
    assert all(row.accepted_at is not None for row in activity.transactions)


def test_recent_block_is_enough_for_short_window():
    payloads = {
        "https://www.sec.gov/files/company_tickers.json": {"0": {"ticker": "AAPL", "cik_str": APPLE}},
        "https://data.sec.gov/submissions/CIK0000320193.json": submissions(
            [row("A-1", "8-K", "2026-10-01", "x.htm", items="5.02")],
            files=[{"name": "never-requested.json", "filingTo": "2026-01-01"}]),
    }
    client = SecOwnershipClient(json_transport=payloads.__getitem__, text_transport=lambda url: "")
    activity = asyncio.run(client.fetch_insider_activity(["AAPL"], since=date(2026, 9, 1)))
    assert [event.item_codes for event in activity.events] == ["5.02"]


def test_legacy_method_keeps_open_market_rows_only():
    payloads = {
        "https://www.sec.gov/files/company_tickers.json": {"0": {"ticker": "RDDT", "cik_str": 1713445}},
        "https://data.sec.gov/submissions/CIK0001713445.json": submissions(
            [row("R-1", "4", "2024-11-22", "xslF345X05/form4.xml")]),
    }
    client = SecOwnershipClient(json_transport=payloads.__getitem__,
                                text_transport=lambda url: fixture("form4_rddt_multi_owner.xml"))
    assert asyncio.run(client.fetch_insider_transactions(["RDDT"])) == []


def test_plan_footnote_on_first_row_covers_every_sale():
    _, transactions, _ = parse("form4_rddt_plan_first_row.xml", "RDDT", 1713445)
    sales = [row for row in transactions if row.transaction_code == "S"]
    assert len(sales) == 12
    assert all(row.is_10b5_1 for row in sales)
    assert {row.plan_adoption_date for row in sales} == {date(2025, 5, 19)}
    # "executed in multiple trades at prices ranging from" is an averaged price too.
    assert all(row.price_is_weighted_average for row in sales)
