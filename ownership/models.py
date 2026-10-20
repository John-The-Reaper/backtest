"""Provider-neutral ownership and short-positioning records."""

from __future__ import annotations

from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict, field_validator


class OwnershipModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    @field_validator("symbol", check_fields=False)
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("fetched_at", check_fields=False)
    @classmethod
    def normalize_fetched_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("fetched_at must be timezone-aware")
        return value.astimezone(UTC)


class InsiderTransaction(OwnershipModel):
    symbol: str
    accession_number: str
    transaction_index: int
    filing_date: date
    transaction_date: date
    owner_name: str
    owner_role: str
    security_title: str
    transaction_code: str
    acquired_disposed: str
    shares: float
    price_per_share: float | None = None
    transaction_value: float | None = None
    shares_owned_after: float | None = None
    direct_indirect: str | None = None
    is_10b5_1: bool | None = None
    source_url: str
    fetched_at: datetime


class OwnershipSnapshot(OwnershipModel):
    symbol: str
    as_of_date: date
    insiders_percent_held: float | None = None
    institutions_percent_held: float | None = None
    institutions_float_percent_held: float | None = None
    institutions_count: int | None = None
    source_url: str
    fetched_at: datetime


class InstitutionalHolding(OwnershipModel):
    symbol: str
    holder: str
    report_date: date
    shares: float | None = None
    value: float | None = None
    percent_held: float | None = None
    percent_change: float | None = None
    source_url: str
    fetched_at: datetime


class ShortInterestSnapshot(OwnershipModel):
    symbol: str
    settlement_date: date
    shares_short: float
    shares_short_prior_month: float | None = None
    short_percent_float: float | None = None
    shares_percent_outstanding: float | None = None
    days_to_cover: float | None = None
    float_shares: float | None = None
    shares_outstanding: float | None = None
    source_url: str
    fetched_at: datetime


class BorrowAvailability(OwnershipModel):
    symbol: str
    as_of_date: date
    shortable: bool
    borrow_status: str
    easy_to_borrow: bool | None = None
    marginable: bool | None = None
    tradable: bool | None = None
    source_url: str
    fetched_at: datetime
