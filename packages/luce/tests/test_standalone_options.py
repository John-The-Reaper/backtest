from datetime import UTC, date, datetime

import pytest
from data_manager.ibkr.models import MarketDataType, OptionRight
from data_manager.options import standalone_yfinance_chain
from data_manager.options.models import DataSource, ExternalOptionChainSnapshot, ExternalOptionQuote


def _quote(strike: float, right: OptionRight, *, root: str = "APP") -> ExternalOptionQuote:
    return ExternalOptionQuote(
        contract_symbol=f"{root}261002{right.ib_code}{int(strike * 1000):08d}",
        symbol="APP",
        expiry=date(2026, 10, 2),
        strike=strike,
        right=right,
        bid=2.0,
        ask=2.2,
        open_interest=100,
        implied_volatility=0.5,
        currency="USD",
        source=DataSource.YFINANCE,
    )


def test_standalone_chain_filters_standard_roots_and_records_provenance() -> None:
    source = ExternalOptionChainSnapshot(
        symbol="APP",
        fetched_at=datetime(2026, 9, 27, 12, tzinfo=UTC),
        underlying_price=300,
        source=DataSource.YFINANCE,
        quotes=(
            _quote(280, OptionRight.CALL),
            _quote(320, OptionRight.PUT),
            _quote(400, OptionRight.CALL),
            _quote(300, OptionRight.CALL, root="APP1"),
        ),
    )
    chain = standalone_yfinance_chain(source, strike_range_pct=0.25)

    assert len(chain.options) == 2
    assert chain.underlying.market_data_type is MarketDataType.DELAYED_FROZEN
    assert chain.underlying.instrument.con_id < 0
    assert all(row.contract.con_id < 0 for row in chain.options)
    assert all(row.field_sources["open_interest"] == "yfinance" for row in chain.options)
    assert all("open_interest" not in row.field_observed_at for row in chain.options)
    assert chain.options[0].contract.con_id == standalone_yfinance_chain(
        source, strike_range_pct=0.25,
    ).options[0].contract.con_id


def test_standalone_chain_rejects_missing_spot() -> None:
    source = ExternalOptionChainSnapshot(
        symbol="APP",
        fetched_at=datetime(2026, 9, 27, 12, tzinfo=UTC),
        underlying_price=None,
        source=DataSource.YFINANCE,
        quotes=(_quote(300, OptionRight.CALL),),
    )
    with pytest.raises(ValueError, match="underlying price"):
        standalone_yfinance_chain(source, strike_range_pct=0.25)
