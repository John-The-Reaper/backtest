"""Provider-independent equity trade and top-of-book models."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EquityTrade(FrozenModel):
    symbol: str
    trade_id: str
    observed_at: datetime
    exchange: str
    price: Decimal = Field(gt=0)
    size: int = Field(gt=0)
    conditions: tuple[str, ...] = ()
    tape: str | None = None
    feed: str

    @field_validator("observed_at", mode="before")
    @classmethod
    def normalize_time(cls, value: datetime | str) -> datetime:
        return _utc(value)


class EquityQuote(FrozenModel):
    symbol: str
    observed_at: datetime
    bid_exchange: str | None = None
    bid_price: Decimal = Field(ge=0)
    bid_size: int = Field(ge=0)
    ask_exchange: str | None = None
    ask_price: Decimal = Field(ge=0)
    ask_size: int = Field(ge=0)
    conditions: tuple[str, ...] = ()
    tape: str | None = None
    feed: str

    @field_validator("observed_at", mode="before")
    @classmethod
    def normalize_time(cls, value: datetime | str) -> datetime:
        return _utc(value)


EquityMarketEvent = EquityTrade | EquityQuote


def _utc(value: datetime | str) -> datetime:
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)
