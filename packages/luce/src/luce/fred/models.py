"""Normalized FRED observations."""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, field_validator


class FredObservation(BaseModel):
    """One raw observation returned by FRED."""

    model_config = ConfigDict(frozen=True)

    series_id: str
    observation_date: date
    value: Decimal
    units: str
    frequency: str
    source: str = "FRED"
    source_url: str
    fetched_at: datetime

    @field_validator("series_id")
    @classmethod
    def normalize_series_id(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("fetched_at")
    @classmethod
    def require_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("fetched_at must be timezone-aware")
        return value.astimezone(UTC)
