"""Gamma-exposure estimates derived from normalized option snapshots."""

from __future__ import annotations

from dataclasses import dataclass

from ..ibkr.models import OptionChainSnapshot, OptionRight


@dataclass(frozen=True, slots=True)
class OptionGEX:
    con_id: int
    strike: float
    right: OptionRight
    expiry: str
    gex: float


@dataclass(frozen=True, slots=True)
class StrikeGEX:
    strike: float
    call_gex: float
    put_gex: float
    net_gex: float


@dataclass(frozen=True, slots=True)
class GEXSummary:
    total_call_gex: float
    total_put_gex: float
    net_gex: float
    call_wall: float | None
    put_wall: float | None
    contracts_used: int
    contracts_total: int
    by_contract: tuple[OptionGEX, ...]
    by_strike: tuple[StrikeGEX, ...]

    @property
    def coverage(self) -> float:
        return self.contracts_used / self.contracts_total if self.contracts_total else 0.0


def calculate_gex(chain: OptionChainSnapshot) -> GEXSummary:
    """Estimate dealer GEX for a 1% underlying move.

    Calls are assigned a positive sign and puts a negative sign. This is a
    conventional positioning assumption, not observed dealer inventory.
    """
    exposures: list[OptionGEX] = []
    strikes: dict[float, dict[OptionRight, float]] = {}

    for option in chain.options:
        spot = option.underlying_price or chain.underlying.reference_price
        if spot is None or option.gamma is None or option.open_interest is None:
            continue
        magnitude = (
            option.gamma * option.open_interest * option.contract.multiplier * spot**2 * 0.01
        )
        signed = magnitude if option.contract.right is OptionRight.CALL else -magnitude
        exposures.append(
            OptionGEX(
                con_id=option.contract.con_id,
                strike=option.contract.strike,
                right=option.contract.right,
                expiry=option.contract.expiry.isoformat(),
                gex=signed,
            )
        )
        bucket = strikes.setdefault(
            option.contract.strike,
            {OptionRight.CALL: 0.0, OptionRight.PUT: 0.0},
        )
        bucket[option.contract.right] += signed

    by_strike = tuple(
        StrikeGEX(
            strike=strike,
            call_gex=values[OptionRight.CALL],
            put_gex=values[OptionRight.PUT],
            net_gex=values[OptionRight.CALL] + values[OptionRight.PUT],
        )
        for strike, values in sorted(strikes.items())
    )
    total_call = sum(item.gex for item in exposures if item.right is OptionRight.CALL)
    total_put = sum(item.gex for item in exposures if item.right is OptionRight.PUT)
    call_rows = [row for row in by_strike if row.call_gex > 0]
    put_rows = [row for row in by_strike if row.put_gex < 0]

    return GEXSummary(
        total_call_gex=total_call,
        total_put_gex=total_put,
        net_gex=total_call + total_put,
        call_wall=max(call_rows, key=lambda row: row.call_gex).strike if call_rows else None,
        put_wall=min(put_rows, key=lambda row: row.put_gex).strike if put_rows else None,
        contracts_used=len(exposures),
        contracts_total=len(chain.options),
        by_contract=tuple(exposures),
        by_strike=by_strike,
    )
