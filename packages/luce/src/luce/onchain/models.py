"""Normalized on-chain observations: one dated value of one series from one source."""

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, field_validator


class OnchainPoint(BaseModel):
    """Raw source unit (USD, BTC); conversions belong to the analytics layer.

    `status`: `flash` or `reviewed` as published by CoinMetrics, `partial` for the current UTC
    day of a daily series that is still moving (DefiLlama), otherwise None.
    `label`: text the source attaches to the value (Fear & Greed classification), otherwise None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str
    series: str
    ts: datetime
    value: float
    status: str | None = None
    label: str | None = None
    fetched_at: datetime

    @field_validator("ts", "fetched_at")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return value.astimezone(UTC)
