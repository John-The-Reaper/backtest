"""Provider-independent models returned by the IBKR acquisition layer."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OptionRight(StrEnum):
    CALL = "CALL"
    PUT = "PUT"

    @property
    def ib_code(self) -> str:
        return "C" if self is OptionRight.CALL else "P"

    @classmethod
    def from_ib(cls, value: str) -> OptionRight:
        normalized = value.strip().upper()
        if normalized in {"C", "CALL"}:
            return cls.CALL
        if normalized in {"P", "PUT"}:
            return cls.PUT
        raise ValueError(f"Unknown option right: {value!r}")


class MarketDataType(StrEnum):
    LIVE = "live"
    FROZEN = "frozen"
    DELAYED = "delayed"
    DELAYED_FROZEN = "delayed_frozen"
    UNKNOWN = "unknown"

    @classmethod
    def from_ib(cls, value: Any) -> MarketDataType:
        mapping = {1: cls.LIVE, 2: cls.FROZEN, 3: cls.DELAYED, 4: cls.DELAYED_FROZEN}
        try:
            return mapping.get(int(value), cls.UNKNOWN)
        except (TypeError, ValueError):
            return cls.UNKNOWN


class Instrument(FrozenModel):
    con_id: int
    symbol: str
    local_symbol: str | None = None
    security_type: str
    exchange: str
    primary_exchange: str | None = None
    currency: str
    trading_class: str | None = None


class OptionContract(FrozenModel):
    con_id: int
    underlying_con_id: int
    symbol: str
    local_symbol: str | None = None
    expiry: date
    strike: float = Field(gt=0)
    right: OptionRight
    exchange: str
    currency: str
    trading_class: str
    multiplier: int = Field(gt=0)

    @field_validator("expiry", mode="before")
    @classmethod
    def parse_expiry(cls, value: Any) -> Any:
        if isinstance(value, date):
            return value
        raw = str(value).replace("-", "")
        return date.fromisoformat(f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}")


class UnderlyingQuote(FrozenModel):
    observed_at: datetime
    instrument: Instrument
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    bid_size: float | None = None
    ask_size: float | None = None
    volume: float | None = None
    market_data_type: MarketDataType = MarketDataType.UNKNOWN

    @field_validator("observed_at", mode="before")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _as_utc(value)

    @property
    def reference_price(self) -> float | None:
        if self.bid is not None and self.ask is not None and self.ask >= self.bid:
            return (self.bid + self.ask) / 2
        return self.last


class HistoricalBar(FrozenModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    @field_validator("timestamp", mode="before")
    @classmethod
    def normalize_timestamp(cls, value: Any) -> datetime:
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=UTC)
        if isinstance(value, date):
            return datetime.combine(value, datetime.min.time(), UTC)
        parsed = datetime.fromisoformat(str(value))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class OptionSnapshot(FrozenModel):
    observed_at: datetime
    contract: OptionContract
    underlying_price: float | None = None
    bid: float | None = None
    ask: float | None = None
    last: float | None = None
    bid_size: float | None = None
    ask_size: float | None = None
    last_size: float | None = None
    volume: float | None = None
    open_interest: float | None = None
    implied_volatility: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    model_price: float | None = None
    market_data_type: MarketDataType = MarketDataType.UNKNOWN
    field_sources: dict[str, str] = Field(default_factory=dict)
    field_observed_at: dict[str, datetime] = Field(default_factory=dict)
    field_as_of_dates: dict[str, date] = Field(default_factory=dict)

    @field_validator("observed_at", mode="before")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _as_utc(value)

    @property
    def missing_fields(self) -> tuple[str, ...]:
        fields = (
            "bid",
            "ask",
            "volume",
            "open_interest",
            "implied_volatility",
            "delta",
            "gamma",
            "theta",
            "vega",
        )
        return tuple(name for name in fields if getattr(self, name) is None)


class OptionChainSnapshot(FrozenModel):
    symbol: str
    started_at: datetime
    completed_at: datetime
    underlying: UnderlyingQuote
    options: tuple[OptionSnapshot, ...]
    provenance: dict[str, str | int | None] = Field(default_factory=dict)

    @field_validator("started_at", "completed_at", mode="before")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        return _as_utc(value)

    @property
    def completeness(self) -> dict[str, float]:
        tracked = (
            "bid",
            "ask",
            "volume",
            "open_interest",
            "implied_volatility",
            "delta",
            "gamma",
            "theta",
            "vega",
        )
        total = len(self.options)
        if not total:
            return {field: 0.0 for field in tracked}
        return {
            field: sum(getattr(option, field) is not None for option in self.options) / total
            for field in tracked
        }


def finite_float(value: Any) -> float | None:
    """Normalize IBKR NaN/inf/sentinel values to None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number >= 1.7976931348623157e307:
        return None
    return number


def nonnegative_float(value: Any) -> float | None:
    """Normalize an unsigned metric, including IBKR's -1 sentinel."""
    number = finite_float(value)
    return number if number is not None and number >= 0 else None


def bounded_float(value: Any, lower: float, upper: float) -> float | None:
    """Normalize a finite metric constrained to an inclusive domain."""
    number = finite_float(value)
    return number if number is not None and lower <= number <= upper else None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
