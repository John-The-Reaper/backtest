"""Provider-neutral forward-estimate records."""

from __future__ import annotations

from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict, field_validator


class AnalystEstimateSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    period: str
    as_of_date: date
    eps_current: float | None = None
    eps_7d_ago: float | None = None
    eps_30d_ago: float | None = None
    eps_60d_ago: float | None = None
    eps_90d_ago: float | None = None
    eps_low: float | None = None
    eps_high: float | None = None
    eps_analysts: int | None = None
    revenue_current: float | None = None
    revenue_low: float | None = None
    revenue_high: float | None = None
    revenue_analysts: int | None = None
    revisions_up_7d: int | None = None
    revisions_down_7d: int | None = None
    revisions_up_30d: int | None = None
    revisions_down_30d: int | None = None
    source_url: str
    fetched_at: datetime

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("fetched_at")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("fetched_at must be timezone-aware")
        return value.astimezone(UTC)
