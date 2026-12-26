"""Normalized ETF flow models."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, field_validator


class ETFFlowDay(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    asset: str
    flow_date: date
    fund_flows_usd_millions: dict[str, Decimal | None]
    total_usd_millions: Decimal
    source: str
    source_url: str
    fetched_at: datetime

    @field_validator("fetched_at", mode="before")
    @classmethod
    def normalize_time(cls, value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
