from datetime import date
from types import SimpleNamespace

import pytest
from data_manager.ibkr.chain import select_chain_definition, select_contract_specs
from data_manager.ibkr.config import OptionChainSelection
from data_manager.ibkr.models import OptionRight


def test_prefers_smart_chain_and_filters_contracts() -> None:
    chains = [
        SimpleNamespace(
            exchange="CBOE",
            underlyingConId=42,
            tradingClass="NVDA",
            multiplier="100",
            expirations={"20260918"},
            strikes={80.0, 100.0, 120.0},
        ),
        SimpleNamespace(
            exchange="SMART",
            underlyingConId=42,
            tradingClass="NVDA",
            multiplier="100",
            expirations={"20260918", "20261016", "20261218"},
            strikes={80.0, 90.0, 100.0, 110.0, 120.0},
        ),
    ]

    chain = select_chain_definition(chains)
    specs = select_contract_specs(
        chain,
        spot=100.0,
        selection=OptionChainSelection(max_expiries=2, strike_range_pct=0.1),
        today=date(2026, 8, 31),
    )

    assert chain.exchange == "SMART"
    assert {spec.expiry for spec in specs} == {date(2026, 9, 18), date(2026, 10, 16)}
    assert {spec.strike for spec in specs} == {90.0, 100.0, 110.0}
    assert {spec.right for spec in specs} == {OptionRight.CALL, OptionRight.PUT}
    assert len(specs) == 12


def test_can_skip_same_day_expiration() -> None:
    chain = select_chain_definition(
        [
            SimpleNamespace(
                exchange="SMART",
                underlyingConId=42,
                tradingClass="NVDA",
                multiplier="100",
                expirations={"20260831", "20260904"},
                strikes={100.0},
            )
        ]
    )
    specs = select_contract_specs(
        chain,
        100,
        OptionChainSelection(max_expiries=1, min_days_to_expiry=1),
        today=date(2026, 8, 31),
    )

    assert {spec.expiry for spec in specs} == {date(2026, 9, 4)}


def test_event_aware_selection_adds_bracketing_expiries_without_all_intervening_weeks() -> None:
    chain = select_chain_definition([
        SimpleNamespace(
            exchange="SMART", underlyingConId=42, tradingClass="ASTS", multiplier="100",
            expirations={"20260925", "20261002", "20261009", "20261030", "20261106", "20261113", "20261120"},
            strikes={100.0},
        )
    ])
    specs = select_contract_specs(
        chain, 100,
        OptionChainSelection(max_expiries=3, target_event_date=date(2026, 11, 9)),
        today=date(2026, 9, 22),
    )
    assert {spec.expiry for spec in specs} == {
        date(2026, 9, 25), date(2026, 10, 2), date(2026, 10, 9),
        date(2026, 11, 6), date(2026, 11, 13), date(2026, 11, 20),
    }


def test_rejects_empty_chain() -> None:
    with pytest.raises(ValueError, match="no option-chain"):
        select_chain_definition([])


def test_rejects_non_positive_spot() -> None:
    chain = select_chain_definition(
        [
            SimpleNamespace(
                exchange="SMART",
                underlyingConId=42,
                tradingClass="NVDA",
                multiplier="100",
                expirations={"20260918"},
                strikes={100.0},
            )
        ]
    )
    with pytest.raises(ValueError, match="Spot must be positive"):
        select_contract_specs(chain, 0, OptionChainSelection())
