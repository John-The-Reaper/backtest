"""Normalized public perpetual-futures market data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class PerpetualVenueSnapshot:
    exchange: str
    asset: str
    instrument: str
    observed_at: datetime
    mark_price: float
    open_interest_base: float | None
    open_interest_usd: float
    funding_rate: float
    funding_interval_hours: float
    funding_rate_8h: float
    next_funding_at: datetime | None


@dataclass(frozen=True, slots=True)
class PerpetualMarketSnapshot:
    asset: str
    observed_at: datetime
    total_open_interest_usd: float
    weighted_funding_rate_8h: float | None
    venues: tuple[PerpetualVenueSnapshot, ...]
    unavailable_exchanges: tuple[str, ...]
