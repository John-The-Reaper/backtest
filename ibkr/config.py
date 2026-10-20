"""Configuration for Interactive Brokers acquisition."""

from __future__ import annotations

import os
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .models import MarketDataType, OptionRight


class IBKRSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=4002, ge=1, le=65535)
    client_id: int = Field(default=31, ge=0)
    account: str | None = None
    connect_timeout: float = Field(default=15.0, gt=0)
    readonly: bool = True
    market_data_type: MarketDataType = MarketDataType.LIVE
    snapshot_wait: float = Field(default=2.0, gt=0, le=30)
    batch_size: int = Field(default=40, ge=1, le=100)
    qualification_batch_size: int = Field(default=100, ge=1, le=500)

    @classmethod
    def from_env(cls, prefix: str = "IBKR_") -> IBKRSettings:
        values: dict[str, object] = {}
        mapping = {
            "host": "HOST",
            "port": "PORT",
            "client_id": "CLIENT_ID",
            "account": "ACCOUNT",
            "connect_timeout": "CONNECT_TIMEOUT",
            "readonly": "READONLY",
            "market_data_type": "MARKET_DATA_TYPE",
            "snapshot_wait": "SNAPSHOT_WAIT",
            "batch_size": "BATCH_SIZE",
            "qualification_batch_size": "QUALIFICATION_BATCH_SIZE",
        }
        for field, suffix in mapping.items():
            raw = os.getenv(f"{prefix}{suffix}")
            if raw is not None:
                values[field] = raw
        return cls.model_validate(values)

    @field_validator("readonly", mode="before")
    @classmethod
    def parse_bool(cls, value: object) -> object:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        return value


class OptionChainSelection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_expiries: int = Field(default=6, ge=1, le=24)
    min_days_to_expiry: int = Field(default=0, ge=0, le=365)
    strike_range_pct: float = Field(default=0.25, gt=0, le=5)
    rights: tuple[OptionRight, ...] = (OptionRight.CALL, OptionRight.PUT)
    exchange: str = "SMART"
    target_event_date: date | None = None

    @field_validator("rights")
    @classmethod
    def rights_are_unique(cls, value: tuple[OptionRight, ...]) -> tuple[OptionRight, ...]:
        if not value:
            raise ValueError("At least one option right is required")
        return tuple(dict.fromkeys(value))
