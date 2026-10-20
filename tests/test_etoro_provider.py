from __future__ import annotations

import copy
from email.message import Message
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest
from data_manager import DataManager, EToroProvider
from data_manager.cache import OHLCV_COLS
from data_manager.providers import EToroProvider as ExportedProvider
from data_manager.providers.etoro_provider import EToroDataError

START = 1_791_158_400_000  # 2026-10-05T00:00:00Z
DAY = 86_400_000


def provider(transport, **kwargs):
    return EToroProvider(
        "app-secret", "user-secret", transport=transport, min_request_interval=0, **kwargs
    )


def candle(ms, close="102", volume="12.5"):
    return {
        "time": pd.Timestamp(ms, unit="ms", tz="UTC").isoformat(),
        "open": "100",
        "high": "104",
        "low": "98",
        "close": close,
        "volume": volume,
    }


def page(rows, *, cursor=None, side="bid"):
    return {
        "instrumentId": 1001,
        "interval": "1d",
        "side": side,
        "results": rows,
        "pagination": {"hasNext": cursor is not None, "nextCursor": cursor},
    }


def search(items=None, total=None):
    rows = items if items is not None else [{"instrumentId": 1001, "internalSymbolFull": "AAPL"}]
    return {"items": rows, "totalItems": len(rows) if total is None else total}


def test_market_rates_select_exact_instrument_and_reject_missing():
    replies = iter(
        [search(), {"rates": [{"instrumentID": 1001, "bid": 99, "ask": 100}]}, {"rates": []}]
    )
    calls = []

    def transport(url, headers):
        calls.append(url)
        return next(replies)

    p = provider(transport)
    assert p.get_rates(("aapl", "AAPL"))["AAPL"]["bid"] == 99
    assert parse_qs(urlparse(calls[-1]).query)["instrumentIds"] == ["1001"]
    with pytest.raises(EToroDataError, match="Missing or ambiguous"):
        p.get_rates(("AAPL",))


def test_exports_and_credentials(monkeypatch):
    assert ExportedProvider is EToroProvider
    monkeypatch.delenv("ETORO_API_KEY", raising=False)
    monkeypatch.delenv("ETORO_USER_KEY", raising=False)
    monkeypatch.delenv("ETORO_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("ETORO_PRIVATE_KEY", raising=False)
    with pytest.raises(ValueError, match="ETORO_USER_KEY"):
        EToroProvider("only-one-key")
    monkeypatch.setenv("ETORO_API_KEY", "app-secret")
    monkeypatch.setenv("ETORO_USER_KEY", "user-secret")
    assert EToroProvider().name == "etoro_bid"
    assert EToroProvider(side="ask").name == "etoro_ask"


def test_public_application_key_and_personal_api_key(monkeypatch):
    monkeypatch.setenv("ETORO_PUBLIC_KEY", "application")
    monkeypatch.setenv("ETORO_API_KEY", "personal")
    monkeypatch.delenv("ETORO_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("ETORO_USER_KEY", raising=False)
    calls = []
    p = EToroProvider(transport=lambda u, h: calls.append(h) or search(), min_request_interval=0)
    p.validate("AAPL")
    assert calls[0]["x-api-key"] == "application"
    assert calls[0]["x-user-key"] == "personal"
    # Explicit user keys override the personal API key alias.
    p = EToroProvider(
        "explicit-app",
        "explicit-user",
        transport=lambda u, h: calls.append(h) or search(),
        min_request_interval=0,
    )
    p.validate("AAPL")
    assert calls[-1]["x-api-key"] == "explicit-app"
    assert calls[-1]["x-user-key"] == "explicit-user"


def test_public_private_keys_take_priority_over_normal_api_key(monkeypatch):
    monkeypatch.setenv("ETORO_PUBLIC_KEY", "application")
    monkeypatch.setenv("ETORO_PRIVATE_KEY", "user-token")
    monkeypatch.setenv("ETORO_API_KEY", "other-key")
    monkeypatch.delenv("ETORO_USER_KEY", raising=False)
    calls = []
    p = EToroProvider(transport=lambda u, h: calls.append(h) or search(), min_request_interval=0)
    p.validate("AAPL")
    assert calls[0]["x-api-key"] == "application"
    assert calls[0]["x-user-key"] == "user-token"
    monkeypatch.setenv("ETORO_USER_KEY", "canonical-user-token")
    p = EToroProvider(transport=lambda u, h: calls.append(h) or search(), min_request_interval=0)
    p.validate("AAPL")
    assert calls[-1]["x-user-key"] == "canonical-user-token"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"side": "both"},
        {"page_size": 2001},
        {"max_pages": 0},
        {"max_retries": -1},
        {"timeout": float("nan")},
        {"min_request_interval": -1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        EToroProvider("app", "user", **kwargs)


def test_fetch_pagination_normalization_and_inclusive_end():
    calls = []

    def transport(url, headers):
        query = parse_qs(urlparse(url).query)
        calls.append((url, headers.copy(), query))
        if "/search?" in url:
            return search()
        if "cursor" not in query:
            return page([candle(START + DAY), candle(START)], cursor="older")
        return page(
            [
                candle(START),
                candle(START - DAY),
                candle(START + 2 * DAY),
                candle(START + 1, close="NaN"),
            ]
        )

    p = provider(transport)
    p.validate("aapl")
    df = p.fetch("AAPL", "1d", START, START + DAY)
    assert list(df.columns) == OHLCV_COLS
    assert df.timestamp.tolist() == [START, START + DAY]
    assert df.volume.tolist() == [12.5, 12.5]
    assert str(df.timestamp.dtype) == "int64"
    assert len(calls) == 3  # validate's ID mapping reused by fetch
    assert calls[1][2]["to"] == [p._iso(START + DAY + 1)]
    assert calls[2][2]["cursor"] == ["older"]
    assert calls[1][2]["format"] == ["verbose"]
    assert all(
        h["x-api-key"] == "app-secret" and h["x-user-key"] == "user-secret" for _, h, _ in calls
    )
    assert len({h["x-request-id"] for _, h, _ in calls}) == 3


def test_search_uses_exact_match_and_pages():
    calls = []

    def transport(url, headers):
        query = parse_qs(urlparse(url).query)
        calls.append(query)
        if query["page"] == ["1"]:
            return search([{"instrumentId": 9, "internalSymbolFull": "AAPL2"}], total=101)
        return search(total=101)

    p = provider(transport)
    p.validate("AAPL")
    p.validate("AAPL")
    assert len(calls) == 2
    assert calls[0]["internalSymbolFull"] == ["AAPL"]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"instrumentId": 2, "internalSymbolFull": "AAPL2"}],
        [
            {"instrumentId": 1, "internalSymbolFull": "AAPL"},
            {"instrumentId": 2, "internalSymbolFull": "AAPL"},
        ],
    ],
)
def test_unknown_or_ambiguous_symbol(rows):
    with pytest.raises(ValueError):
        provider(lambda u, h: search(rows)).validate("AAPL")


def test_empty_response_and_missing_volume():
    replies = iter([search(), page([]), page([candle(START, volume=None)])])
    p = provider(lambda u, h: next(replies))
    assert list(p.fetch("AAPL", "1d", START, START + DAY).columns) == OHLCV_COLS
    df = p.fetch("AAPL", "1d", START, START + DAY)
    assert pd.isna(df.volume.iloc[0])


@pytest.mark.parametrize(
    "reply", [page([candle(START)], side="ask"), {"results": []}, page([{"time": "invalid"}])]
)
def test_malformed_or_wrong_series_fails(reply):
    replies = iter([search(), reply])
    with pytest.raises(EToroDataError):
        provider(lambda u, h: next(replies)).fetch("AAPL", "1d", START, START + DAY)


def test_repeated_cursor_and_page_limit_fail_before_caching(tmp_path):
    def transport(url, headers):
        return search() if "/search?" in url else page([candle(START)], cursor="same")

    dm = DataManager(provider(transport), data_dir=str(tmp_path))
    with pytest.raises(EToroDataError, match="did not advance"):
        dm.get("AAPL", "1d", START, START + DAY)
    assert not list(tmp_path.glob("*.feather"))
    with pytest.raises(EToroDataError, match="exceeded max_pages"):
        provider(transport, max_pages=1).fetch("AAPL", "1d", START, START + DAY)


def test_429_retry_after_and_auth_errors_do_not_leak(monkeypatch):
    sleeps, attempts = [], []
    monkeypatch.setattr("data_manager.providers.etoro_provider.time.sleep", sleeps.append)
    headers = Message()
    headers["Retry-After"] = "2"

    def transport(url, request_headers):
        attempts.append(request_headers["x-request-id"])
        if len(attempts) == 1:
            raise HTTPError(url, 429, "app-secret", headers, None)
        return search()

    provider(transport).validate("AAPL")
    assert sleeps == [2.0]
    assert len(set(attempts)) == 2

    def unauthorized(url, request_headers):
        raise HTTPError(url, 401, "user-secret", None, None)

    with pytest.raises(EToroDataError, match="HTTP 401") as exc:
        provider(unauthorized).validate("AAPL")
    assert "secret" not in str(exc.value)
    assert exc.value.__suppress_context__


def test_copies_share_pacing_but_not_symbol_cache():
    p = provider(lambda u, h: search())
    p.validate("AAPL")
    clone = copy.deepcopy(p)
    assert clone._gate is p._gate
    assert clone._instrument_ids == p._instrument_ids
    assert clone._instrument_ids is not p._instrument_ids


def test_manager_cache_roundtrip(tmp_path):
    calls = []

    def transport(url, headers):
        calls.append(url)
        return search() if "/search?" in url else page([candle(START), candle(START + DAY)])

    dm = DataManager(provider(transport), data_dir=str(tmp_path))
    bars = dm.get("AAPL", "1d", START, START + DAY)
    again = dm.get("AAPL", "1d", START, START + DAY)
    pd.testing.assert_frame_equal(bars, again)
    assert len(calls) == 2
    assert str(bars.index.tz) == "UTC"
    assert (tmp_path / "AAPL_1d_etoro_bid.feather").exists()


def test_invalid_timeframe_makes_no_request():
    def transport(url, headers):
        pytest.fail("Invalid timeframe must be rejected before a network request")

    with pytest.raises(ValueError, match="timeframe"):
        provider(transport).fetch("AAPL", "2h", START, START + DAY)


def test_historical_coverage():
    coverage = {
        "instrumentId": 1001,
        "symbol": "AAPL",
        "intervals": [
            {
                "interval": "1d",
                "firstCandle": "2018-08-28T21:00:00Z",
                "lastCandle": "2026-09-27T21:00:00Z",
                "candles": 2006,
                "loadedAt": "2026-09-29T10:03:12Z",
            },
        ],
    }
    replies = iter([search(), coverage, {"instrumentId": 9, "intervals": []}])
    p = provider(lambda u, h: next(replies))
    assert p.get_coverage("AAPL") == coverage
    with pytest.raises(EToroDataError, match="coverage"):
        p.get_coverage("AAPL")
