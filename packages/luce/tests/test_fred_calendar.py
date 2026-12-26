from datetime import date
from urllib.parse import parse_qs, urlparse

import pytest
from data_manager.fred import FredClient


@pytest.mark.asyncio
async def test_release_dates_include_future_dates_without_inventing_hours():
    calls = []
    def transport(url):
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        calls.append(parsed.path)
        if parsed.path.endswith("series/release"):
            return {"releases": [{"id": 10, "name": "CPI"}]}
        assert query["include_release_dates_with_no_data"] == ["true"]
        return {"release_dates": [{"date": "2026-10-13"}, {"date": "invalid"}, {"date": "2026-12-13"}]}
    rows = await FredClient("test-key", transport=transport).fetch_release_calendar(("CPIAUCSL",), start=date(2026, 10, 12), end=date(2026, 11, 12))
    assert len(rows) == 1
    assert rows[0]["date"] == date(2026, 10, 13)
    assert "time" not in rows[0]
    assert rows[0]["source_url"].startswith("https://fred.stlouisfed.org/")
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_missing_release_metadata_is_not_an_empty_valid_calendar():
    with pytest.raises(ValueError, match="Missing FRED release metadata"):
        await FredClient("test-key", transport=lambda url: {}).fetch_release_calendar(
            ("CPIAUCSL",), start=date(2026, 10, 12), end=date(2026, 11, 12))
