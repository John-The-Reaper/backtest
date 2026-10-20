from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import ClassVar

import pandas as pd
from data_manager.ibkr.models import (
    Instrument,
    MarketDataType,
    OptionChainSnapshot,
    OptionContract,
    OptionRight,
    OptionSnapshot,
    UnderlyingQuote,
)
from data_manager.options import YFinanceOptionsProvider, fill_missing_from_external


class FakeTicker:
    options = ("2027-09-17",)
    fast_info: ClassVar[dict[str, float]] = {"last_price": 101.25}

    def option_chain(self, expiration: str):
        calls = pd.DataFrame(
            [
                {
                    "contractSymbol": "NVDA260918C00100000",
                    "lastTradeDate": pd.Timestamp("2026-08-31T19:59:00Z"),
                    "strike": 100.0,
                    "lastPrice": 4.15,
                    "bid": 4.1,
                    "ask": 4.2,
                    "volume": 800,
                    "openInterest": 1804,
                    "impliedVolatility": 0.42,
                    "currency": "USD",
                }
            ]
        )
        return SimpleNamespace(calls=calls, puts=pd.DataFrame())


class EmptyQuoteTicker(FakeTicker):
    def option_chain(self, expiration: str):
        calls = pd.DataFrame([{"strike": 100.0, "bid": 0, "ask": 0, "impliedVolatility": 0}])
        return SimpleNamespace(calls=calls, puts=pd.DataFrame())


def _ibkr_snapshot() -> OptionChainSnapshot:
    now = datetime(2026, 8, 31, 20, tzinfo=UTC)
    instrument = Instrument(
        con_id=1,
        symbol="NVDA",
        security_type="STK",
        exchange="SMART",
        currency="USD",
    )
    contract = OptionContract(
        con_id=2,
        underlying_con_id=1,
        symbol="NVDA",
        expiry=date(2027, 9, 17),
        strike=100,
        right=OptionRight.CALL,
        exchange="SMART",
        currency="USD",
        trading_class="NVDA",
        multiplier=100,
    )
    return OptionChainSnapshot(
        symbol="NVDA",
        started_at=now,
        completed_at=now,
        underlying=UnderlyingQuote(
            observed_at=now,
            instrument=instrument,
            last=101,
            market_data_type=MarketDataType.DELAYED,
        ),
        options=(
            OptionSnapshot(
                observed_at=now,
                contract=contract,
                bid=None,
                ask=4.25,
                open_interest=1800,
                gamma=0.03,
                field_sources={"ask": "ibkr", "open_interest": "ibkr", "gamma": "ibkr"},
            ),
        ),
    )


def test_yfinance_provider_normalizes_chain() -> None:
    provider = YFinanceOptionsProvider(ticker_factory=lambda symbol: FakeTicker())
    result = provider.snapshot("nvda", expirations=[date(2027, 9, 17)], max_expiries=1)

    assert result.symbol == "NVDA"
    assert result.underlying_price == 101.25
    assert len(result.quotes) == 1
    assert result.quotes[0].open_interest == 1804
    assert result.quotes[0].implied_volatility == 0.42


def test_merge_only_fills_missing_fields_and_tracks_source() -> None:
    provider = YFinanceOptionsProvider(ticker_factory=lambda symbol: FakeTicker())
    fallback = provider.snapshot("NVDA", max_expiries=1)
    merged = fill_missing_from_external(_ibkr_snapshot(), fallback)
    option = merged.options[0]

    assert option.bid == 4.1
    assert option.ask == 4.25
    assert option.open_interest == 1800
    assert option.implied_volatility == 0.42
    assert option.gamma == 0.03
    assert option.field_sources["bid"] == "yfinance"
    assert option.field_sources["ask"] == "ibkr"
    assert option.field_sources["implied_volatility"] == "yfinance"
    assert option.field_observed_at["last"] == datetime(2026, 8, 31, 19, 59, tzinfo=UTC)
    assert "bid" not in option.field_observed_at
    assert "open_interest" not in option.field_observed_at


def test_yfinance_zero_quote_and_zero_iv_are_missing() -> None:
    provider = YFinanceOptionsProvider(ticker_factory=lambda symbol: EmptyQuoteTicker())
    quote = provider.snapshot("NVDA", max_expiries=1).quotes[0]

    assert quote.bid is None
    assert quote.ask is None
    assert quote.implied_volatility is None
