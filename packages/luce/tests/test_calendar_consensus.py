from datetime import UTC, datetime

import pytest
from data_manager.calendar_consensus import parse_week


def test_weekly_consensus_preserves_units_zero_and_timezone():
    now = datetime(2026, 10, 16, tzinfo=UTC)
    payload = [{"title": "CPI m/m", "country": "USD", "impact": "High", "date": "2026-10-14T08:30:00-04:00", "forecast": "0.3%", "previous": "0.4%"},
               {"title": "Claims", "country": "USD", "impact": "Medium", "date": "2026-10-15T08:30:00-04:00", "forecast": "215K", "previous": "", "actual": 0},
               {"title": "Euro CPI", "country": "EUR", "impact": "High", "date": "2026-10-14T08:30:00-04:00", "forecast": "2.1%"}]
    rows = parse_week(payload, fetched_at=now)
    assert len(rows) == 2
    assert rows[0]["consensus"] == "0.3%"
    assert rows[0]["release_at"].hour == 12
    assert rows[0]["actual"] is None
    assert rows[1]["actual"] == "0"
    assert rows[1]["previous"] is None
    assert rows[1]["consensus"] == "215K"
    earlier = parse_week(payload, fetched_at=datetime(2026, 10, 12, tzinfo=UTC))
    assert earlier[1]["actual"] is None


def test_missing_timezone_or_bad_response_is_not_success():
    now = datetime.now(UTC)
    with pytest.raises(ValueError):
        parse_week({}, fetched_at=now)
    with pytest.raises(ValueError):
        parse_week([{"title": "CPI", "country": "USD", "impact": "High", "date": "2026-10-14T08:30:00"}], fetched_at=now)
