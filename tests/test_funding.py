"""Historique de funding: pagination, validation et cache, sans reseau."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from data_manager.derivatives import CCXTFundingProvider, FundingManager, FundingTruncated
from data_manager.derivatives.funding import SETTLE_LAG_MS

HOUR = 3_600_000
T0 = 1_700_000_000_000 - 1_700_000_000_000 % (8 * HOUR)  # un reglement de 8 h
NOW = T0 + 10_000 * HOUR


class FakeExchange:
    """Source de funding en memoire, qui pagine vers l'avant ou vers l'arriere."""

    def __init__(self, events, *, direction="forward", symbol="BTC/USDT:USDT", swap=True):
        self.id = "fake"
        self.has = {"fetchFundingRateHistory": True}
        self.events = sorted(events)
        self.direction = direction
        self.markets = {symbol: {"swap": swap}, "ETH/USDT": {"swap": False}}
        self.calls = []

    def load_markets(self):
        return self.markets

    def fetch_funding_rate_history(self, symbol, since, limit, params):
        assert symbol in self.markets
        until = params["until"]
        self.calls.append((since, until))
        rows = [(t, r) for t, r in self.events if since <= t <= until]
        rows = rows[:limit] if self.direction == "forward" else rows[-limit:]
        return [{"symbol": symbol, "timestamp": t, "fundingRate": r} for t, r in rows]


def provider_for(exchange, monkeypatch, page_limit=10):
    monkeypatch.setattr(CCXTFundingProvider, "_build", staticmethod(lambda name: exchange))
    monkeypatch.setattr(CCXTFundingProvider, "_retryable", lambda self: (ConnectionError,))
    return CCXTFundingProvider("fake", page_limit=page_limit)


def eight_hourly(count, start=T0):
    return [(start + i * 8 * HOUR, 1e-4 * (1 + i % 7)) for i in range(count)]


def test_contract_symbol_maps_spot_to_the_linear_perpetual():
    assert CCXTFundingProvider.contract_symbol("BTC/USDT") == "BTC/USDT:USDT"
    assert CCXTFundingProvider.contract_symbol("BTC/USD:BTC") == "BTC/USD:BTC"
    with pytest.raises(ValueError, match="BASE/QUOTE"):
        CCXTFundingProvider.contract_symbol("BTCUSDT")


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_pagination_returns_every_event_whatever_the_direction(monkeypatch, direction):
    events = eight_hourly(95)
    provider = provider_for(FakeExchange(events, direction=direction), monkeypatch)
    start, end = T0 + 3 * 8 * HOUR, T0 + 80 * 8 * HOUR
    frame = provider.fetch_funding("BTC/USDT", start, end)
    expected = [(t, r) for t, r in events if start <= t <= end]
    assert list(frame.columns) == ["timestamp", "funding_rate"]
    assert frame["timestamp"].tolist() == [t for t, _ in expected]
    assert frame["funding_rate"].tolist() == pytest.approx([r for _, r in expected])
    assert str(frame["timestamp"].dtype) == "int64"


def test_changing_funding_interval_is_kept_as_published(monkeypatch):
    # 8 h puis 4 h: aucun intervalle n'est suppose, les evenements font foi
    events = eight_hourly(12) + [(T0 + 12 * 8 * HOUR + i * 4 * HOUR, 2e-4) for i in range(30)]
    provider = provider_for(FakeExchange(events), monkeypatch)
    frame = provider.fetch_funding("BTC/USDT", T0, T0 + 1000 * HOUR)
    assert len(frame) == len(events)
    assert sorted(frame["timestamp"].diff().dropna().unique()) == [4 * HOUR, 8 * HOUR]


def test_range_before_listing_is_empty_and_typed(monkeypatch):
    provider = provider_for(FakeExchange(eight_hourly(5)), monkeypatch)
    frame = provider.fetch_funding("BTC/USDT", T0 - 500 * HOUR, T0 - HOUR)
    assert frame.empty and list(frame.columns) == ["timestamp", "funding_rate"]


def test_request_budget_stops_a_source_that_never_ends(monkeypatch):
    provider = provider_for(FakeExchange(eight_hourly(400)), monkeypatch)
    provider.MAX_REQUESTS = 5
    with pytest.raises(FundingTruncated, match="5 requetes"):
        provider.fetch_funding("BTC/USDT", T0, T0 + 400 * 8 * HOUR)


def test_retry_then_success(monkeypatch):
    exchange = FakeExchange(eight_hourly(4))
    original = exchange.fetch_funding_rate_history
    failures = iter([ConnectionError("coupure")])

    def flaky(*args):
        for error in failures:
            raise error
        return original(*args)

    exchange.fetch_funding_rate_history = flaky
    monkeypatch.setattr("data_manager.derivatives.funding.time.sleep", lambda seconds: None)
    provider = provider_for(exchange, monkeypatch)
    assert len(provider.fetch_funding("BTC/USDT", T0, T0 + 100 * HOUR)) == 4
    assert provider.requests == 2


def test_validate_rejects_unknown_and_non_perpetual_markets(monkeypatch):
    provider = provider_for(FakeExchange(eight_hourly(3)), monkeypatch)
    provider.validate("BTC/USDT")
    with pytest.raises(ValueError, match="inconnu"):
        provider.validate("DOGE/USDT")
    exchange = FakeExchange([], symbol="ETH/USDT:USDT", swap=False)
    with pytest.raises(ValueError, match="pas un contrat perpetuel"):
        provider_for(exchange, monkeypatch).validate("ETH/USDT")
    exchange = FakeExchange([])
    exchange.has = {"fetchFundingRateHistory": False}
    with pytest.raises(ValueError, match="ne publie pas"):
        provider_for(exchange, monkeypatch).validate("BTC/USDT")


# ---- Cache -------------------------------------------------------------------


def manager_for(tmp_path, monkeypatch, events, now=NOW):
    exchange = FakeExchange(events)
    manager = FundingManager(provider_for(exchange, monkeypatch), data_dir=str(tmp_path))
    monkeypatch.setattr(FundingManager, "_now_ms", staticmethod(lambda: now))
    return manager, exchange


def iso(ms):
    return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()


def test_get_returns_utc_index_and_reuses_the_cache(tmp_path, monkeypatch):
    events = eight_hourly(40)
    manager, exchange = manager_for(tmp_path, monkeypatch, events)
    start, end = T0, T0 + 30 * 8 * HOUR
    first = manager.get("BTC/USDT", iso(start), iso(end))
    assert first.index.name == "timestamp" and str(first.index.tz) == "UTC"
    assert list(first.columns) == ["funding_rate"]
    assert len(first) == 31 and first.attrs["source"] == "fake"
    assert first.index[0] == pd.Timestamp(T0, unit="ms", tz="UTC")

    calls = len(exchange.calls)
    again = manager.get("BTC/USDT", iso(start), iso(end))
    assert len(exchange.calls) == calls  # rien redemande
    pd.testing.assert_frame_equal(first, again)
    inner = manager.get("BTC/USDT", iso(start + 8 * HOUR), iso(end - 8 * HOUR))
    assert len(exchange.calls) == calls and len(inner) == 29


def test_extending_the_range_only_fetches_what_is_missing(tmp_path, monkeypatch):
    manager, exchange = manager_for(tmp_path, monkeypatch, eight_hourly(60))
    manager.get("BTC/USDT", iso(T0 + 80 * HOUR), iso(T0 + 160 * HOUR))
    exchange.calls.clear()
    wider = manager.get("BTC/USDT", iso(T0), iso(T0 + 240 * HOUR))
    assert len(wider) == 31
    assert all(b < T0 + 80 * HOUR or a > T0 + 160 * HOUR for a, b in exchange.calls)
    assert wider.index.is_monotonic_increasing and wider.index.is_unique


def test_empty_range_before_listing_is_not_requested_twice(tmp_path, monkeypatch):
    manager, exchange = manager_for(tmp_path, monkeypatch, eight_hourly(10))
    early = (iso(T0 - 1000 * HOUR), iso(T0 - 10 * HOUR))
    assert manager.get("BTC/USDT", *early).empty
    calls = len(exchange.calls)
    assert manager.get("BTC/USDT", *early).empty
    assert len(exchange.calls) == calls


def test_last_hour_is_requested_again_until_it_settles(tmp_path, monkeypatch):
    events = eight_hourly(10)
    end = events[-1][0] + 8 * HOUR
    now = end - SETTLE_LAG_MS // 2  # le dernier reglement peut encore manquer
    manager, exchange = manager_for(tmp_path, monkeypatch, events, now=now)
    assert len(manager.get("BTC/USDT", iso(T0), iso(end))) == 10
    exchange.events.append((end, 5e-4))  # publie apres coup
    assert len(manager.get("BTC/USDT", iso(T0), iso(end))) == 11
    meta = json.loads((tmp_path / "BTC_USDT_funding_fake.feather.meta.json").read_text())
    assert meta["covered"] == [[T0, now - SETTLE_LAG_MS]]


def test_a_failed_fetch_leaves_the_cache_untouched(tmp_path, monkeypatch):
    manager, exchange = manager_for(tmp_path, monkeypatch, eight_hourly(20))
    manager.get("BTC/USDT", iso(T0), iso(T0 + 40 * HOUR))

    def broken(*args):
        raise RuntimeError("source en panne")

    exchange.fetch_funding_rate_history = broken
    with pytest.raises(RuntimeError, match="en panne"):
        manager.get("BTC/USDT", iso(T0), iso(T0 + 100 * HOUR))
    exchange.fetch_funding_rate_history = FakeExchange(eight_hourly(20)).fetch_funding_rate_history
    assert len(manager.get("BTC/USDT", iso(T0), iso(T0 + 40 * HOUR))) == 6


def test_unreadable_metadata_means_everything_is_requested_again(tmp_path, monkeypatch):
    manager, exchange = manager_for(tmp_path, monkeypatch, eight_hourly(20))
    manager.get("BTC/USDT", iso(T0), iso(T0 + 40 * HOUR))
    (tmp_path / "BTC_USDT_funding_fake.feather.meta.json").write_text("{pas du json")
    exchange.calls.clear()
    assert len(manager.get("BTC/USDT", iso(T0), iso(T0 + 40 * HOUR))) == 6
    assert exchange.calls


def test_get_many_and_validation(tmp_path, monkeypatch):
    manager, _ = manager_for(tmp_path, monkeypatch, eight_hourly(20))
    frames = manager.get_many(["BTC/USDT"], iso(T0), iso(T0 + 40 * HOUR))
    assert list(frames) == ["BTC/USDT"] and len(frames["BTC/USDT"]) == 6
    with pytest.raises(ValueError, match="inconnu"):
        manager.get_many(["BTC/USDT", "DOGE/USDT"], iso(T0), iso(T0 + 40 * HOUR))
    with pytest.raises(ValueError, match="start doit etre < end"):
        manager.get("BTC/USDT", iso(T0 + HOUR), iso(T0))
