"""Normalized FINRA market-transparency models."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, field_validator


class ShortSaleVolume(BaseModel):
    """One symbol from FINRA's consolidated daily NMS short-volume file."""

    model_config = ConfigDict(frozen=True)

    trade_date: date
    symbol: str
    short_volume: Decimal
    short_exempt_volume: Decimal
    total_volume: Decimal
    markets: tuple[str, ...]
    source: str = "FINRA Consolidated NMS"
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
