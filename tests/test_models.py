from datetime import UTC, date, datetime
from types import SimpleNamespace

from data_manager.ibkr.client import _option_snapshot_from_ticker
from data_manager.ibkr.models import (
    Instrument,
    MarketDataType,
    OptionChainSnapshot,
    OptionContract,
    OptionRight,
    UnderlyingQuote,
    finite_float,
    nonnegative_float,
)


def _contract(right: OptionRight = OptionRight.CALL) -> OptionContract:
    return OptionContract(
        con_id=2,
        underlying_con_id=1,
        symbol="NVDA",
        expiry=date(2026, 9, 18),
        strike=100,
        right=right,
        exchange="SMART",
        currency="USD",
        trading_class="NVDA",
        multiplier=100,
    )


def test_finite_float_normalizes_ib_sentinels() -> None:
    assert finite_float(float("nan")) is None
    assert finite_float(float("inf")) is None
    assert finite_float(1.7976931348623157e308) is None
    assert finite_float("12.5") == 12.5
    assert nonnegative_float(-1) is None
    assert nonnegative_float(0) == 0


def test_option_ticker_is_normalized() -> None:
    now = datetime(2026, 8, 31, 10, tzinfo=UTC)
    ticker = SimpleNamespace(
        time=now,
        bid=4.1,
        ask=4.2,
        last=4.15,
        bidSize=20,
        askSize=30,
        lastSize=2,
        volume=8000,
        callVolume=8412,
        callOpenInterest=1804,
        marketDataType=1,
        modelGreeks=SimpleNamespace(
            impliedVol=0.42,
            delta=0.55,
            gamma=0.03,
            theta=-0.08,
            vega=0.12,
            optPrice=4.16,
            undPrice=101.5,
        ),
    )

    snapshot = _option_snapshot_from_ticker(
        ticker,
        _contract(),
        observed_at=now,
        underlying_price=101.0,
        fallback_market_data_type=MarketDataType.DELAYED,
    )

    assert snapshot.open_interest == 1804
    assert snapshot.volume == 8000
    assert snapshot.implied_volatility == 0.42
    assert snapshot.underlying_price == 101.5
    assert snapshot.market_data_type is MarketDataType.LIVE
    assert snapshot.missing_fields == ()
    assert snapshot.observed_at == now
    assert snapshot.field_observed_at == {}


def test_chain_snapshot_reports_missing_field_coverage() -> None:
    now = datetime.now(UTC)
    instrument = Instrument(
        con_id=1,
        symbol="NVDA",
        security_type="STK",
        exchange="SMART",
        currency="USD",
    )
    underlying = UnderlyingQuote(observed_at=now, instrument=instrument, last=100)
    empty_ticker = SimpleNamespace(modelGreeks=None)
    option = _option_snapshot_from_ticker(
        empty_ticker,
        _contract(),
        observed_at=now,
        underlying_price=100,
        fallback_market_data_type=MarketDataType.DELAYED,
    )
    result = OptionChainSnapshot(
        symbol="NVDA",
        started_at=now,
        completed_at=now,
        underlying=underlying,
        options=(option,),
    )

    assert result.completeness["bid"] == 0
    assert result.completeness["gamma"] == 0
