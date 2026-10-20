"""Normalized Financial Modeling Prep records."""

from __future__ import annotations

from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict, field_validator


class FMPEarningsEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    earnings_date: date
    eps_actual: float | None
    eps_estimated: float | None
    revenue_actual: float | None
    revenue_estimated: float | None
    last_updated: datetime | None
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


class FMPIncomeStatement(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    report_date: date
    fiscal_year: str
    period: str
    reported_currency: str
    revenue: float | None
    gross_profit: float | None
    cost_of_revenue: float | None = None
    research_and_development: float | None = None
    marketing_expense: float | None = None
    selling_general_and_administrative: float | None = None
    operating_expenses: float | None = None
    depreciation_and_amortization: float | None = None
    ebitda: float | None = None
    operating_income: float | None
    interest_expense: float | None = None
    income_before_tax: float | None = None
    income_tax_expense: float | None = None
    net_income: float | None
    eps: float | None
    eps_diluted: float | None
    diluted_shares: float | None = None
    filing_date: date | None
    accepted_at: datetime | None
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


class FMPCashFlowStatement(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    report_date: date
    fiscal_year: str
    period: str
    reported_currency: str
    operating_cash_flow: float | None
    net_income: float | None = None
    depreciation_and_amortization: float | None = None
    stock_based_compensation: float | None = None
    change_in_working_capital: float | None = None
    capital_expenditure: float | None
    free_cash_flow: float | None
    acquisitions: float | None = None
    investing_cash_flow: float | None = None
    financing_cash_flow: float | None = None
    debt_repayment: float | None = None
    dividends_paid: float | None = None
    share_repurchases: float | None = None
    net_change_in_cash: float | None
    filing_date: date | None
    accepted_at: datetime | None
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


class FMPBalanceSheetStatement(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    report_date: date
    fiscal_year: str
    period: str
    reported_currency: str
    cash_and_equivalents: float | None = None
    short_term_investments: float | None = None
    total_current_assets: float | None = None
    total_assets: float | None = None
    accounts_receivable: float | None = None
    inventory: float | None = None
    deferred_revenue: float | None = None
    goodwill: float | None = None
    total_current_liabilities: float | None = None
    short_term_debt: float | None = None
    long_term_debt: float | None = None
    total_debt: float | None = None
    total_liabilities: float | None = None
    stockholders_equity: float | None = None
    filing_date: date | None = None
    accepted_at: datetime | None = None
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


class FMPAnalystConsensus(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    strong_buy: int
    buy: int
    hold: int
    sell: int
    strong_sell: int
    consensus: str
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


class FMPAnalystGrade(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    grade_date: date
    grading_company: str
    previous_grade: str
    new_grade: str
    action: str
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


class FMPPriceTargetConsensus(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    target_high: float | None
    target_low: float | None
    target_consensus: float | None
    target_median: float | None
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
