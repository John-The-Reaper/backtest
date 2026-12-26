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
    # Forms 3/4/5 detail. Derivative rows (options, RSUs, collars) are never open-market
    # trades even when coded P or S; aggregate only ``table_kind == "non_derivative"``.
    form_type: str = "4"
    table_kind: str = "non_derivative"
    owner_cik: str | None = None
    co_owner_names: str | None = None
    accepted_at: datetime | None = None
    period_of_report: date | None = None
    equity_swap: bool | None = None
    exercise_price: float | None = None
    underlying_title: str | None = None
    underlying_shares: float | None = None
    expiration_date: date | None = None
    price_is_weighted_average: bool | None = None
    plan_adoption_date: date | None = None
    footnotes: str | None = None


class InsiderHolding(OwnershipModel):
    """Position reported without a transaction (Form 3 baseline, Forms 4/5 holdings)."""

    symbol: str
    accession_number: str
    holding_index: int
    table_kind: str
    form_type: str
    filing_date: date
    period_of_report: date | None = None
    owner_name: str
    owner_cik: str | None = None
    owner_role: str
    security_title: str
    shares_owned: float | None = None
    direct_indirect: str | None = None
    nature_of_ownership: str | None = None
    exercise_price: float | None = None
    underlying_title: str | None = None
    underlying_shares: float | None = None
    expiration_date: date | None = None
    footnotes: str | None = None
    source_url: str
    fetched_at: datetime


class InsiderFiling(OwnershipModel):
    """One Forms 3/4/5 ownership document; owners are joined with "; "."""

    symbol: str
    accession_number: str
    form_type: str
    issuer_cik: str
    filing_date: date
    accepted_at: datetime | None = None
    period_of_report: date | None = None
    owner_names: str
    owner_ciks: str | None = None
    owner_roles: str
    is_10b5_1: bool | None = None
    no_securities_owned: bool | None = None
    transaction_count: int
    holding_count: int
    source_url: str
    fetched_at: datetime


class Form144Notice(OwnershipModel):
    """Notice of proposed sale, filed before the sale it announces."""

    symbol: str
    accession_number: str
    form_type: str
    filing_date: date
    accepted_at: datetime | None = None
    seller_name: str
    relationships: str
    security_class: str
    broker_name: str | None = None
    shares_to_sell: float | None = None
    aggregate_market_value: float | None = None
    shares_outstanding: float | None = None
    approx_sale_date: date | None = None
    exchange: str | None = None
    acquisition_nature: str | None = None
    plan_adoption_date: date | None = None
    nothing_sold_past_3_months: bool | None = None
    source_url: str
    fetched_at: datetime


class MaterialEvent(OwnershipModel):
    """8-K current report used as the reference date for pre-announcement trades."""

    symbol: str
    accession_number: str
    form_type: str
    filing_date: date
    accepted_at: datetime | None = None
    report_date: date | None = None
    item_codes: str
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
