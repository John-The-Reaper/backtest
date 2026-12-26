from datetime import UTC, date, datetime
from decimal import Decimal

import pytest
from data_manager.finra import FinraShortVolumeClient, parse_short_volume_file

SAMPLE = """Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market
20260831|NVDA|1234.500000|20|3000.750000|B,Q,N
20260831|AAPL|900|0|2000|Q,N
2
"""


def test_parse_short_volume_file_filters_and_preserves_fractional_shares() -> None:
    rows = parse_short_volume_file(
        SAMPLE,
        source_url="https://example.test/CNMS.txt",
        symbols=["nvda"],
        fetched_at=datetime(2026, 9, 1, tzinfo=UTC),
    )

    assert len(rows) == 1
    assert rows[0].trade_date == date(2026, 8, 31)
    assert rows[0].symbol == "NVDA"
    assert rows[0].short_volume == Decimal("1234.500000")
    assert rows[0].total_volume == Decimal("3000.750000")
    assert rows[0].markets == ("B", "Q", "N")


@pytest.mark.asyncio
async def test_client_returns_empty_for_missing_sessions_and_sorts_range() -> None:
    def transport(url: str) -> str | None:
        return None if "20260828" in url else SAMPLE

    client = FinraShortVolumeClient(transport=transport, concurrency=2)
    rows = await client.fetch_range(date(2026, 8, 28), date(2026, 8, 31), ["AAPL"])

    assert [(row.trade_date, row.symbol) for row in rows] == [(date(2026, 8, 31), "AAPL")]
