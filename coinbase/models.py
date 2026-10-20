"""Provider-independent models for Coinbase Advanced Trade data."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CryptoTicker(FrozenModel):
    product_id: str
    observed_at: datetime
    price: Decimal = Field(gt=0)
    best_bid: Decimal | None = None
    best_ask: Decimal | None = None
    best_bid_quantity: Decimal | None = None
    best_ask_quantity: Decimal | None = None
    volume_24h: Decimal | None = None
    low_24h: Decimal | None = None
    high_24h: Decimal | None = None
    price_change_24h_percent: Decimal | None = None
    sequence_num: int

    @field_validator("observed_at", mode="before")
    @classmethod
    def normalize_time(cls, value: datetime | str) -> datetime:
        return _utc(value)


class CryptoTrade(FrozenModel):
    trade_id: str
    product_id: str
    observed_at: datetime
    price: Decimal = Field(gt=0)
    size: Decimal = Field(gt=0)
    maker_side: Literal["BUY", "SELL"]
    sequence_num: int

    @field_validator("observed_at", mode="before")
    @classmethod
    def normalize_time(cls, value: datetime | str) -> datetime:
        return _utc(value)


class CryptoCandle(FrozenModel):
    product_id: str
    start: datetime
    open: Decimal = Field(gt=0)
    high: Decimal = Field(gt=0)
    low: Decimal = Field(gt=0)
    close: Decimal = Field(gt=0)
    volume: Decimal = Field(ge=0)
    sequence_num: int

    @field_validator("start", mode="before")
    @classmethod
    def normalize_time(cls, value: datetime | str | int) -> datetime:
        if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
            return datetime.fromtimestamp(int(value), UTC)
        return _utc(value)


class CryptoOrderBookUpdate(FrozenModel):
    product_id: str
    observed_at: datetime
    side: Literal["bid", "offer"]
    price_level: Decimal = Field(gt=0)
    new_quantity: Decimal = Field(ge=0)
    is_snapshot: bool
    sequence_num: int

    @field_validator("observed_at", mode="before")
    @classmethod
    def normalize_time(cls, value: datetime | str) -> datetime:
        return _utc(value)


class CoinbaseAccount(FrozenModel):
    uuid: str
    name: str
    currency: str
    available_balance: Decimal
    hold: Decimal
    active: bool
    ready: bool
    account_type: str
    portfolio_id: str | None = None


CoinbaseMarketEvent = CryptoTicker | CryptoTrade | CryptoCandle | CryptoOrderBookUpdate


def _utc(value: datetime | str) -> datetime:
    parsed = (
        value
        if isinstance(value, datetime)
        else datetime.fromisoformat(value.replace("Z", "+00:00"))
    )
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)
