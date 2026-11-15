"""Provider-neutral models for external option-chain observations."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..ibkr.models import OptionRight


class DataSource(StrEnum):
    IBKR = "ibkr"
    ALPACA_INDICATIVE = "alpaca_indicative"
    YFINANCE = "yfinance"
    CBOE = "cboe"
    CALCULATED = "calculated"


class ExternalOptionQuote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_symbol: str | None = None
    symbol: str
    expiry: date
    strike: float
    right: OptionRight
    last_trade_at: datetime | None = None
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    volume: float | None = None
    open_interest: float | None = None
    implied_volatility: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    currency: str | None = None
    source: DataSource

    @field_validator("last_trade_at", mode="before")
    @classmethod
    def normalize_datetime(cls, value: Any) -> Any:
        if value is None:
            return None
        timestamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        if timestamp.tzinfo is None:
            return timestamp.replace(tzinfo=UTC)
        return timestamp.astimezone(UTC)

    @property
    def key(self) -> tuple[date, float, OptionRight]:
        return self.expiry, round(self.strike, 8), self.right


class ExternalOptionChainSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    fetched_at: datetime
    underlying_price: float | None = None
    quotes: tuple[ExternalOptionQuote, ...]
    source: DataSource
    errors: tuple[str, ...] = ()
    provenance: dict[str, str | int | None] = Field(default_factory=dict)

    @field_validator("fetched_at", mode="before")
    @classmethod
    def normalize_fetched_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


def optional_number(value: Any, *, nonnegative: bool = True) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    if nonnegative and number < 0:
        return None
    return number
