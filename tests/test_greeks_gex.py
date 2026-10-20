from datetime import UTC, date, datetime

import pytest
from data_manager.ibkr.models import (
    Instrument,
    OptionChainSnapshot,
    OptionContract,
    OptionRight,
    OptionSnapshot,
    UnderlyingQuote,
)
from data_manager.options import calculate_gex, fill_missing_greeks
from data_manager.options.greeks import black_scholes, implied_volatility


def test_black_scholes_reference_values() -> None:
    result = black_scholes(
        spot=100,
        strike=100,
        time_to_expiry=1,
        volatility=0.2,
        risk_free_rate=0.05,
        dividend_yield=0,
        right=OptionRight.CALL,
    )

    assert result is not None
    assert result.price == pytest.approx(10.4506, abs=1e-4)
    assert result.delta == pytest.approx(0.6368, abs=1e-4)
    assert result.gamma == pytest.approx(0.01876, abs=1e-5)
    assert result.vega == pytest.approx(0.3752, abs=1e-4)


def test_implied_volatility_round_trip() -> None:
    volatility = implied_volatility(
        market_price=10.4506,
        spot=100,
        strike=100,
        time_to_expiry=1,
        risk_free_rate=0.05,
        dividend_yield=0,
        right=OptionRight.CALL,
    )

    assert volatility == pytest.approx(0.2, abs=1e-5)


def _chain() -> OptionChainSnapshot:
    observed = datetime(2026, 8, 31, 16, tzinfo=UTC)
    instrument = Instrument(
        con_id=1,
        symbol="NVDA",
        security_type="STK",
        exchange="SMART",
        currency="USD",
    )
    options = []
    for con_id, right, open_interest in (
        (2, OptionRight.CALL, 1000),
        (3, OptionRight.PUT, 800),
    ):
        contract = OptionContract(
            con_id=con_id,
            underlying_con_id=1,
            symbol="NVDA",
            expiry=date(2027, 8, 31),
            strike=100,
            right=right,
            exchange="SMART",
            currency="USD",
            trading_class="NVDA",
            multiplier=100,
        )
        options.append(
            OptionSnapshot(
                observed_at=observed,
                contract=contract,
                underlying_price=100,
                implied_volatility=0.2,
                open_interest=open_interest,
                field_sources={"implied_volatility": "yfinance", "open_interest": "ibkr"},
            )
        )
    return OptionChainSnapshot(
        symbol="NVDA",
        started_at=observed,
        completed_at=observed,
        underlying=UnderlyingQuote(observed_at=observed, instrument=instrument, last=100),
        options=tuple(options),
    )


def test_fill_greeks_preserves_inputs_and_marks_calculated_fields() -> None:
    chain = fill_missing_greeks(_chain(), calculated_at=datetime(2026, 8, 31, 16, tzinfo=UTC))
    option = chain.options[0]

    assert option.implied_volatility == 0.2
    assert option.gamma is not None
    assert option.field_sources["implied_volatility"] == "yfinance"
    assert option.field_sources["gamma"] == "calculated"


def test_gex_uses_call_positive_put_negative_convention() -> None:
    chain = fill_missing_greeks(_chain(), calculated_at=datetime(2026, 8, 31, 16, tzinfo=UTC))
    result = calculate_gex(chain)

    assert result.contracts_used == 2
    assert result.coverage == 1
    assert result.total_call_gex > 0
    assert result.total_put_gex < 0
    assert result.net_gex > 0
    assert result.call_wall == 100
    assert result.put_wall == 100
