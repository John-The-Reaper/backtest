import copy
from urllib.error import HTTPError

import pytest
from data_manager import MassiveProvider
from data_manager.providers.massive_provider import MassiveDataError

START = 1792157400000


def payload(rows=None, **kwargs):
    return {"status": "OK", "ticker": "AAPL", "adjusted": False,
            "results": rows if rows is not None else [{"t": START, "o": 10, "h": 12, "l": 9, "c": 11, "v": 20}], **kwargs}


def test_exports_units_pagination_sort_and_adjustment():
    calls = []
    pages = [payload(next_url="https://api.massive.com/v2/aggs/ticker/AAPL/range/15/minute/1/2?cursor=x"), payload()]
    def transport(url, headers):
        calls.append((url, headers))
        return pages.pop(0)
    provider = MassiveProvider("private", transport=transport, min_request_interval=0)
    frame = provider.fetch("AAPL", "15m", START, START+900000)
    assert len(calls) == 2 and len(frame) == 1
    assert frame.timestamp.iloc[0] == START
    assert frame.volume.iloc[0] == 20
    assert frame.attrs["adjusted"] is False
    assert "private" not in calls[0][0]
    assert calls[0][1]["Authorization"] == "Bearer private"
    assert "adjusted=false" in calls[0][0]
    assert copy.deepcopy(provider)._gate is provider._gate


@pytest.mark.parametrize("data", [payload(adjusted=True), payload(status="ERROR"), payload(ticker="MSFT"),
    payload(rows=[{"t": START, "o": 10, "h": 8, "l": 9, "c": 11, "v": 20}]),
    payload(rows=[{"t": START, "o": 10, "h": 12, "l": 9, "c": 11}]),
    payload(next_url="https://evil.example/v2/aggs/ticker/AAPL/range/1")])
def test_unqualified_responses_fail_without_partial_success(data):
    provider = MassiveProvider("private", transport=lambda *args: data, min_request_interval=0)
    with pytest.raises(MassiveDataError) as error:
        provider.fetch("AAPL", "15m", START, START+1)
    assert "private" not in str(error.value)


def test_empty_is_distinct_from_entitlement_failure_and_page_cap():
    provider = MassiveProvider("private", transport=lambda *args: payload(rows=[]), min_request_interval=0)
    assert provider.fetch("AAPL", "1d", START, START+1).empty
    def forbidden(*args):
        raise HTTPError("https://secret", 403, "private", {}, None)
    provider.transport = forbidden
    with pytest.raises(MassiveDataError, match="HTTP 403"):
        provider.fetch("AAPL", "1d", START, START+1)
    provider.transport = lambda *args: payload(next_url="https://api.massive.com/v2/aggs/ticker/AAPL/range/1/day/1/2?cursor=x")
    provider.max_pages = 1
    with pytest.raises(MassiveDataError, match="pagination limit"):
        provider.fetch("AAPL", "1d", START, START+1)


def test_rate_limit_retries_are_bounded_and_daily_timestamp_is_not_shifted():
    calls = []
    def transport(*args):
        calls.append(1)
        if len(calls) == 1:
            raise HTTPError("url", 429, "private", {"Retry-After": "0"}, None)
        return payload()
    provider = MassiveProvider("retry-fixture", transport=transport, min_request_interval=0)
    frame = provider.fetch("AAPL", "1d", START, START+1)
    assert len(calls) == 2
    assert frame.timestamp.iloc[0] == START
