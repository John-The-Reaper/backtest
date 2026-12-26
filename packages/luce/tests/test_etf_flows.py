from datetime import UTC, datetime
from decimal import Decimal

from data_manager.etf import FarsideETFFlowClient, dated_flows, parse_farside_html

HTML = """
<table class="etf"><tbody>
<tr><th>Date</th><th>IBIT</th><th>FBTC</th><th>BITB</th><th>ARKB</th>
<th>BTCO</th><th>EZBC</th><th>BRRR</th><th>HODL</th><th>BTCW</th>
<th>MSBT</th><th>GBTC</th><th>BTC</th><th>Total</th></tr>
<tr><td>31 Aug 2026</td><td>205.9</td><td>6.9</td><td>4.3</td><td>0.0</td>
<td>0.0</td><td>0.0</td><td>0.0</td><td>(13.4)</td><td>0.0</td>
<td>3.6</td><td>-</td><td>9.4</td><td>216.7</td></tr>
<tr><td>01 Sep 2026</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td>
<td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0.0</td></tr>
</tbody></table>
"""


def test_parse_farside_table_preserves_missing_and_outflows() -> None:
    rows = parse_farside_html(
        HTML,
        fetched_at=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert len(rows) == 1
    assert rows[0].total_usd_millions == Decimal("216.7")
    assert rows[0].fund_flows_usd_millions["HODL"] == Decimal("-13.4")
    assert rows[0].fund_flows_usd_millions["GBTC"] is None


async def test_farside_client_supports_injected_transport() -> None:
    client = FarsideETFFlowClient(html_fetcher=lambda _: HTML)

    rows = await client.fetch_bitcoin_flows()

    assert rows[0].asset == "BTC"


def test_dated_flows_wait_for_the_table_to_be_complete() -> None:
    def rows(fetched_at: datetime):
        return dated_flows(parse_farside_html(HTML, fetched_at=fetched_at))

    assert rows(datetime(2026, 9, 1, 14, tzinfo=UTC)).empty
    (row,) = rows(datetime(2026, 9, 1, 15, tzinfo=UTC)).to_dict("records")
    assert row["timestamp"] == datetime(2026, 8, 31, tzinfo=UTC)
    assert row["available_at"] == datetime(2026, 9, 1, 15, tzinfo=UTC)
    assert row["value"] == 216.7
