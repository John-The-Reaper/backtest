"""Deterministic crypto options contracts; no network in this suite."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from urllib.error import HTTPError

import pytest
from data_manager.options.crypto import CryptoOptionsError, DeribitOptionsClient
from pydantic import ValidationError

NOW = datetime(2026, 10, 22, 10, tzinfo=UTC)
EXPIRY = datetime(2026, 10, 23, 8, tzinfo=UTC)


def metadata(asset="BTC"):
    return {
        "kind": "option",
        "state": "open",
        "is_active": True,
        "instrument_type": "reversed",
        "instrument_name": f"{asset}-23OCT26-80000-C",
        "instrument_id": 123,
        "base_currency": asset,
        "quote_currency": asset,
        "settlement_currency": asset,
        "counter_currency": "USD",
        "expiration_timestamp": int(EXPIRY.timestamp() * 1000),
        "strike": 80000,
        "option_type": "call",
        "contract_size": 1,
        "min_trade_amount": 0.1,
        "price_index": f"{asset.lower()}_usd",
    }


def ticker():
    return {
        "instrument_name": metadata()["instrument_name"],
        "timestamp": int(NOW.timestamp() * 1000),
        "state": "open",
        "best_bid_price": 0.01,
        "best_ask_price": 0.02,
        "mark_price": 0.015,
        "index_price": 81000,
        "underlying_price": 81010,
        "underlying_index": "BTC-23OCT26",
        "open_interest": 0.2,
        "stats": {"volume": 0},
        "mark_iv": 60,
        "greeks": {"delta": 0.5, "gamma": 0.0001, "vega": 15, "theta": -100, "rho": 2},
    }


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("data_manager.options.crypto.time.sleep", lambda _: None)


def client(rows=None, quote=None):
    def fetch(url):
        assert url.startswith("https://www.deribit.com/api/v2/public/")
        assert "private/" not in url
        result = rows if "get_instruments?" in url else quote
        return {"jsonrpc": "2.0", "result": result}

    return DeribitOptionsClient(fetcher=fetch, clock=lambda: NOW)


@pytest.mark.parametrize("asset", ["BTC", "ETH"])
def test_discovery_identity_units_expiry(asset):
    (contract,) = client([metadata(asset)]).discover(asset)
    assert contract.key == "deribit:123"
    assert contract.expiry_at == EXPIRY
    assert contract.premium_currency == contract.settlement_currency == asset
    assert contract.contract_size_base == 1
    assert contract.strike_currency == "USD"


def test_snapshot_units_zero_freshness_and_serialization():
    c = client([metadata()], ticker())
    (contract,) = c.discover("BTC")
    snapshot = c.snapshot(contract)
    assert snapshot.mark_iv == 0.60
    assert snapshot.open_interest_base == snapshot.open_interest_contracts == 0.2
    assert snapshot.volume_24h_base == 0
    assert snapshot.greeks_native["theta"] == -100
    assert snapshot.market_at == snapshot.fetched_at == NOW
    assert snapshot.quality_issues == ()
    assert snapshot.freshness(now=NOW + timedelta(seconds=121)) == "stale"
    assert snapshot.freshness(now=NOW - timedelta(seconds=10)) == "clock_error"
    assert '"schema_version":1' in snapshot.model_dump_json()
    with pytest.raises(ValidationError):
        type(snapshot).model_validate({**snapshot.model_dump(), "market_at": "2026-10-22T10:00:00"})


@pytest.mark.parametrize("value", [None, -1, float("nan"), float("inf"), True])
def test_invalid_oi_is_not_zero(value):
    quote = ticker()
    quote["open_interest"] = value
    c = client([metadata()], quote)
    s = c.snapshot(c.discover("BTC")[0])
    assert s.open_interest_base is None and s.open_interest_contracts is None
    assert "open_interest:missing_or_invalid" in s.quality_issues


def test_valid_zero_oi_and_missing_quotes_remain_distinct():
    quote = ticker()
    quote.update(open_interest=0, best_bid_price=None, mark_iv=0, greeks=None, stats=None)
    c = client([metadata()], quote)
    s = c.snapshot(c.discover("BTC")[0])
    assert s.open_interest_contracts == 0
    assert s.bid is None and s.mark_iv is None
    assert all(value is None for value in s.greeks_native.values())
    assert s.volume_24h_base is None


@pytest.mark.parametrize(
    "change",
    [
        {"quote_currency": "USD"},
        {"contract_size": 0},
        {"option_type": "other"},
        {"expiration_timestamp": None},
        {"settlement_currency": "USDC"},
    ],
)
def test_metadata_drift_fails_closed(change):
    row = {**metadata(), **change}
    with pytest.raises(CryptoOptionsError):
        client([row]).discover("BTC")


def test_empty_duplicate_inactive_and_unsupported():
    for rows in ([], [metadata(), metadata()], [{**metadata(), "state": "halted"}]):
        with pytest.raises(CryptoOptionsError):
            client(rows).discover("BTC")
    with pytest.raises(ValueError):
        client().discover("SOL")


@pytest.mark.parametrize(
    "change", [{"instrument_name": "ETH-WRONG"}, {"timestamp": None}, {"state": None}]
)
def test_bad_ticker_fails(change):
    c = client([metadata()], {**ticker(), **change})
    with pytest.raises(CryptoOptionsError):
        c.snapshot(c.discover("BTC")[0])


def test_multipliers_are_read_not_hardcoded():
    c = client([{**metadata(), "contract_size": 0.1}], ticker())
    assert c.snapshot(c.discover("BTC")[0]).open_interest_contracts == 2


@pytest.mark.parametrize(
    "payload",
    [{"jsonrpc": "2.0", "error": {"code": 10028}}, {}, {"jsonrpc": "2.0", "result": None}],
)
def test_rpc_failures_not_empty_success(payload):
    c = DeribitOptionsClient(fetcher=lambda _: deepcopy(payload))
    with pytest.raises(CryptoOptionsError):
        c.discover("BTC")


def test_http_429_no_retry():
    calls = []

    def fetch(url):
        calls.append(url)
        raise HTTPError(url, 429, "rate limit", {}, None)

    with pytest.raises(CryptoOptionsError, match="HTTPError"):
        DeribitOptionsClient(fetcher=fetch).discover("BTC")
    assert len(calls) == 1


def test_index_and_pacing(monkeypatch):
    sleeps = []
    monkeypatch.setattr("data_manager.options.crypto.time.sleep", sleeps.append)
    monkeypatch.setattr("data_manager.options.crypto.time.monotonic", lambda: 10)
    c = DeribitOptionsClient(fetcher=lambda _: {"jsonrpc": "2.0", "result": {"index_price": 80000}})
    assert c.index_price("BTC") == c.index_price("ETH") == 80000
    assert sleeps == [1]


def test_crossed_and_closed_quotes_are_qualified():
    c = client([metadata()], {**ticker(), "best_bid_price": 1, "state": "halted"})
    s = c.snapshot(c.discover("BTC")[0])
    assert "crossed_quote" in s.quality_issues and "market_not_open" in s.quality_issues
