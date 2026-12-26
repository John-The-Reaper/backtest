from datetime import UTC, date, datetime
from typing import Any

import pytest
from data_manager.ibkr.models import (
    Instrument,
    MarketDataType,
    OptionChainSnapshot,
    OptionContract,
    OptionRight,
    OptionSnapshot,
    UnderlyingQuote,
)
from data_manager.options import (
    CBOEOptionsError,
    CBOEOptionsProvider,
    DataSource,
    fill_missing_from_external,
    map_to_cboe_symbol,
    standalone_cboe_chain,
)


@pytest.fixture(autouse=True)
def fixture_clock(monkeypatch):
    """Keep the October fixtures current independently of the execution date."""
    class FixtureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            instant = cls(2026, 10, 8, 16, tzinfo=UTC)
            return instant.astimezone(tz) if tz is not None else instant.replace(tzinfo=None)

    monkeypatch.setattr("data_manager.options.cboe.datetime", FixtureDatetime)


def _mock_payload(
    symbol: str = "AAPL",
    spot: float = 200.0,
    options: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if options is None:
        options = [
            {
                "option": f"{symbol}261016C00190000",
                "bid": 12.5,
                "ask": 12.8,
                "last_trade_price": 12.6,
                "last_trade_time": "2026-10-08T15:30:00",
                "volume": 500.0,
                "open_interest": 1200.0,
                "iv": 0.28,
                "delta": 0.75,
                "gamma": 0.02,
                "theta": -0.05,
                "vega": 0.15,
            },
            {
                "option": f"{symbol}261016P00190000",
                "bid": 2.1,
                "ask": 2.3,
                "last_trade_price": 2.2,
                "last_trade_time": "2026-10-08T15:31:00",
                "volume": 350.0,
                "open_interest": 800.0,
                "iv": 0.27,
                "delta": -0.25,
                "gamma": 0.02,
                "theta": -0.04,
                "vega": 0.15,
            },
            {
                "option": f"{symbol}261016C00210000",
                "bid": 1.5,
                "ask": 1.7,
                "last_trade_price": 1.6,
                "last_trade_time": "2026-10-08T15:32:00",
                "volume": 1200.0,
                "open_interest": 4500.0,
                "iv": 0.25,
                "delta": 0.30,
                "gamma": 0.03,
                "theta": -0.06,
                "vega": 0.18,
            },
            {
                "option": f"{symbol}261120C00200000",
                "bid": 8.0,
                "ask": 8.5,
                "last_trade_price": 8.2,
                "last_trade_time": "2026-10-08T15:33:00",
                "volume": 200.0,
                "open_interest": 600.0,
                "iv": 0.30,
                "delta": 0.52,
                "gamma": 0.015,
                "theta": -0.03,
                "vega": 0.22,
            },
        ]
    return {
        "timestamp": "2026-10-08T16:00:00",
        "data": {
            "symbol": symbol,
            "current_price": spot,
            "options": options,
        },
    }


def test_map_to_cboe_symbol() -> None:
    assert map_to_cboe_symbol("AAPL") == "AAPL"
    assert map_to_cboe_symbol("SPX") == "_SPX"
    assert map_to_cboe_symbol("^SPX") == "_SPX"
    assert map_to_cboe_symbol("_SPX") == "_SPX"
    assert map_to_cboe_symbol("VIX") == "_VIX"
    assert map_to_cboe_symbol("NDX") == "_NDX"
    assert map_to_cboe_symbol("RUT") == "_RUT"
    assert map_to_cboe_symbol("SPY") == "SPY"


def test_cboe_provider_snapshot_success() -> None:
    called_urls: list[str] = []

    def mock_fetcher(url: str) -> dict[str, Any]:
        called_urls.append(url)
        return _mock_payload("SPX", spot=5800.0)

    provider = CBOEOptionsProvider(request_json=mock_fetcher)
    snapshot = provider.snapshot("SPX")

    assert called_urls == ["https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"]
    assert snapshot.symbol == "SPX"
    assert snapshot.source == DataSource.CBOE
    assert snapshot.underlying_price == 5800.0
    assert len(snapshot.quotes) == 4

    call_190 = next(q for q in snapshot.quotes if q.strike == 190.0 and q.right == OptionRight.CALL)
    assert call_190.bid == 12.5
    assert call_190.ask == 12.8
    assert call_190.last == 12.6
    assert call_190.delta == 0.75
    assert call_190.gamma == 0.02
    assert call_190.theta == -0.05
    assert call_190.vega == 0.15
    assert call_190.source == DataSource.CBOE

    put_190 = next(q for q in snapshot.quotes if q.strike == 190.0 and q.right == OptionRight.PUT)
    assert put_190.delta == -0.25


def test_cboe_provider_filters_expiries_and_strikes() -> None:
    def mock_fetcher(_url: str) -> dict[str, Any]:
        return _mock_payload("AAPL", spot=200.0)

    provider = CBOEOptionsProvider(request_json=mock_fetcher)

    # Filter max_expiries=1
    single_exp = provider.snapshot("AAPL", max_expiries=1)
    expiries = {q.expiry for q in single_exp.quotes}
    assert len(expiries) == 1
    assert date(2026, 10, 16) in expiries

    # Filter strike_range_pct=0.03 around 200: min=194, max=206
    # Strikes 190 and 210 should be filtered out
    with pytest.raises(CBOEOptionsError, match="no matching quotes"):
        provider.snapshot("AAPL", max_expiries=1, strike_range_pct=0.03)


def test_cboe_provider_error_handling() -> None:
    def failing_fetcher(_url: str) -> dict[str, Any]:
        raise ConnectionResetError("Connection refused")

    provider = CBOEOptionsProvider(request_json=failing_fetcher)
    with pytest.raises(CBOEOptionsError, match="Failed to fetch"):
        provider.snapshot("NVDA")

    def empty_fetcher(_url: str) -> dict[str, Any]:
        return {"data": {"current_price": 100.0, "options": []}}

    provider2 = CBOEOptionsProvider(request_json=empty_fetcher)
    with pytest.raises(CBOEOptionsError, match="returned no options"):
        provider2.snapshot("NVDA")


def test_standalone_cboe_chain() -> None:
    def mock_fetcher(_url: str) -> dict[str, Any]:
        return _mock_payload("AAPL", spot=200.0)

    provider = CBOEOptionsProvider(request_json=mock_fetcher)
    external = provider.snapshot("AAPL")

    chain = standalone_cboe_chain(external, strike_range_pct=0.10)
    assert chain.symbol == "AAPL"
    assert chain.underlying.last == 200.0
    assert chain.underlying.instrument.exchange == "CBOE"
    assert chain.underlying.market_data_type == MarketDataType.DELAYED_FROZEN

    # Both 190 and 210 strikes are within 10% (180 to 220)
    assert len(chain.options) >= 3
    opt = chain.options[0]
    assert opt.contract.exchange == "CBOE"
    assert opt.contract.con_id < 0  # surrogate ID
    assert opt.field_sources["bid"] == "cboe"
    assert opt.field_sources["delta"] == "cboe"
    assert opt.delta is not None


def test_fill_missing_from_cboe() -> None:
    # Primary IBKR chain has missing greeks and OI
    now = datetime(2026, 10, 8, 16, tzinfo=UTC)
    instrument = Instrument(
        con_id=100, symbol="AAPL", security_type="STK", exchange="SMART", currency="USD"
    )
    contract = OptionContract(
        con_id=200,
        underlying_con_id=100,
        symbol="AAPL",
        expiry=date(2026, 10, 16),
        strike=190.0,
        right=OptionRight.CALL,
        exchange="SMART",
        currency="USD",
        trading_class="AAPL",
        multiplier=100,
    )
    ibkr_opt = OptionSnapshot(
        observed_at=now,
        contract=contract,
        underlying_price=200.0,
        bid=12.4,
        ask=12.9,
        last=None,
        volume=None,
        open_interest=None,
        implied_volatility=None,
        delta=None,
        gamma=None,
        market_data_type=MarketDataType.LIVE,
    )
    primary = OptionChainSnapshot(
        symbol="AAPL",
        started_at=now,
        completed_at=now,
        underlying=UnderlyingQuote(observed_at=now, instrument=instrument, last=200.0),
        options=(ibkr_opt,),
    )

    def mock_fetcher(_url: str) -> dict[str, Any]:
        return _mock_payload("AAPL", spot=200.0)

    cboe_snapshot = CBOEOptionsProvider(request_json=mock_fetcher).snapshot("AAPL")
    merged = fill_missing_from_external(primary, cboe_snapshot)

    opt = merged.options[0]
    # Primary bid & ask preserved
    assert opt.bid == 12.4
    assert opt.ask == 12.9
    assert opt.field_sources["bid"] == "ibkr"

    # Missing open_interest and delta filled from CBOE
    assert opt.open_interest == 1200.0
    assert opt.field_sources["open_interest"] == "cboe"
    assert opt.delta == 0.75
    assert opt.field_sources["delta"] == "cboe"


def test_response_receipt_clock_and_raw_provenance_do_not_invent_field_asof(monkeypatch):
    from datetime import timedelta
    first=datetime(2026,10,8,16,tzinfo=UTC)
    times=iter([first,first+timedelta(seconds=3)])
    class Clock(datetime):
        @classmethod
        def now(cls,tz=None):
            return next(times)
    monkeypatch.setattr("data_manager.options.cboe.datetime",Clock)
    payload=_mock_payload()
    payload["timestamp"]="2026-10-08 15:45:00"
    payload["data"]["seqno"]=123
    external=CBOEOptionsProvider(request_json=lambda _:payload).snapshot("AAPL")
    assert external.fetched_at==first+timedelta(seconds=3)
    assert external.provenance["response_timestamp_raw"]=="2026-10-08 15:45:00"
    snapshot=standalone_cboe_chain(external,strike_range_pct=.2)
    assert snapshot.provenance==external.provenance
    assert snapshot.options[0].observed_at==external.fetched_at
    assert "gamma" not in snapshot.options[0].field_observed_at
    assert "open_interest" not in snapshot.options[0].field_observed_at
