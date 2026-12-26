"""Pure option-chain selection and normalization helpers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

from .config import OptionChainSelection
from .models import OptionRight


class ChainLike(Protocol):
    exchange: str
    underlyingConId: int
    tradingClass: str
    multiplier: str
    expirations: Iterable[str]
    strikes: Iterable[float]


@dataclass(frozen=True, slots=True)
class OptionChainDefinition:
    exchange: str
    underlying_con_id: int
    trading_class: str
    multiplier: int
    expirations: tuple[date, ...]
    strikes: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class OptionContractSpec:
    expiry: date
    strike: float
    right: OptionRight


def select_chain_definition(
    chains: Iterable[ChainLike],
    *,
    preferred_exchange: str = "SMART",
) -> OptionChainDefinition:
    candidates = list(chains)
    if not candidates:
        raise ValueError("IBKR returned no option-chain definition")

    preferred = [chain for chain in candidates if chain.exchange == preferred_exchange]
    pool = preferred or candidates
    chain = max(pool, key=lambda item: len(item.expirations) * len(item.strikes))

    expirations = tuple(sorted({_parse_expiry(value) for value in chain.expirations}))
    strikes = tuple(sorted({float(value) for value in chain.strikes if float(value) > 0}))
    if not expirations or not strikes:
        raise ValueError("Selected option-chain definition is empty")

    try:
        multiplier = int(float(chain.multiplier))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid option multiplier: {chain.multiplier!r}") from exc

    return OptionChainDefinition(
        exchange=chain.exchange,
        underlying_con_id=int(chain.underlyingConId),
        trading_class=chain.tradingClass,
        multiplier=multiplier,
        expirations=expirations,
        strikes=strikes,
    )


def select_contract_specs(
    chain: OptionChainDefinition,
    spot: float,
    selection: OptionChainSelection,
    *,
    today: date | None = None,
) -> tuple[OptionContractSpec, ...]:
    if spot <= 0:
        raise ValueError("Spot must be positive")
    today = today or datetime.now(UTC).date()
    minimum_expiry = today + timedelta(days=selection.min_days_to_expiry)
    available = tuple(expiry for expiry in chain.expirations if expiry >= minimum_expiry)
    expirations = list(available[: selection.max_expiries])
    if selection.target_event_date is not None:
        # Keep the normal short-dated sample, then add the closest contracts
        # immediately before/after the catalyst when the exchange lists them.
        before = [expiry for expiry in available if expiry < selection.target_event_date]
        after = [expiry for expiry in available if expiry >= selection.target_event_date]
        # A listed post-event expiry can qualify only a handful of nearby
        # strikes; retain one additional expiry as a bounded coverage fallback.
        event_expiries = (before[-1:] + after[:2])
        for expiry in event_expiries:
            if expiry not in expirations:
                expirations.append(expiry)
    expirations.sort()
    lower = spot * (1 - selection.strike_range_pct)
    upper = spot * (1 + selection.strike_range_pct)
    strikes = tuple(strike for strike in chain.strikes if lower <= strike <= upper)

    return tuple(
        OptionContractSpec(expiry=expiry, strike=strike, right=right)
        for expiry in expirations
        for strike in strikes
        for right in selection.rights
    )


def _parse_expiry(value: str) -> date:
    return datetime.strptime(str(value).replace("-", ""), "%Y%m%d").date()
