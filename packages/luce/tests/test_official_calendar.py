from datetime import date

import pytest
from data_manager.economic_calendar import parse_fomc, parse_ism


def meeting(month, days):
    return f'<div class="fomc-meeting__month"><strong>{month}</strong></div><div class="fomc-meeting__date">{days}</div>'


def test_fomc_uses_final_meeting_day_and_handles_cross_month_and_year():
    html = ("<h4><a>2026 FOMC Meetings</a></h4>" + meeting("October", "27-28") + meeting("December", "8-9*")
            + "<h4>2027 FOMC Meetings</h4>" + meeting("January", "26-27") + meeting("Apr/May", "30-1"))
    rows = parse_fomc(html, start=date(2026, 12, 1), end=date(2027, 5, 2))
    assert [row["date"] for row in rows] == [date(2026, 12, 9), date(2027, 1, 27), date(2027, 5, 1)]
    assert all("time" not in row for row in rows)
    assert len(parse_fomc(html, start=date(2026, 11, 1), end=date(2026, 11, 30))) == 0
    assert parse_fomc("<h4>2027 FOMC Meetings</h4>" + meeting("Jan/Feb", "31–1"),
                      start=date(2027, 1, 1), end=date(2027, 2, 2))[0]["date"] == date(2027, 2, 1)


def test_changed_or_incomplete_fomc_structure_is_not_empty_success():
    with pytest.raises(ValueError):
        parse_fomc("<h4>2026 FOMC Meetings</h4>Access denied", start=date(2026, 1, 1), end=date(2026, 2, 1))
    with pytest.raises(ValueError):
        parse_fomc("<h4>2025 FOMC Meetings</h4>" + meeting("December", "9-10"), start=date(2026, 1, 1), end=date(2026, 2, 1))


def test_ism_parses_published_dates_not_business_day_estimates():
    html = '<table><tr><td>November&nbsp;2026</td><td>2</td><td>4</td></tr><tr><td>July 2026</td><td>1</td><td>6<sup>**</sup></td></tr></table>'
    rows = parse_ism(html, start=date(2026, 7, 1), end=date(2026, 11, 10))
    assert [row["date"] for row in rows] == [date(2026, 7, 1), date(2026, 7, 6), date(2026, 11, 2), date(2026, 11, 4)]
    assert rows[1]["name"] == "ISM Services PMI"
    with pytest.raises(ValueError):
        parse_ism("Access denied", start=date(2026, 1, 1), end=date(2026, 2, 1))
