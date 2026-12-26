"""Normalized SEC fundamental models."""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class SecIncomeStatement(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    report_date: date
    fiscal_year: str
    period: str
    reported_currency: str = "USD"
    revenue: float | None = None
    gross_profit: float | None = None
    cost_of_revenue: float | None = None
    research_and_development: float | None = None
    marketing_expense: float | None = None
    selling_general_and_administrative: float | None = None
    operating_expenses: float | None = None
    depreciation_and_amortization: float | None = None
    ebitda: float | None = None
    operating_income: float | None = None
    interest_expense: float | None = None
    income_before_tax: float | None = None
    income_tax_expense: float | None = None
    net_income: float | None = None
    eps: float | None = None
    eps_diluted: float | None = None
    diluted_shares: float | None = None
    filing_date: date | None = None
    accepted_at: datetime | None = None
    source_url: str
    fetched_at: datetime


class SecCashFlowStatement(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    report_date: date
    fiscal_year: str
    period: str
    reported_currency: str = "USD"
    operating_cash_flow: float | None = None
    net_income: float | None = None
    depreciation_and_amortization: float | None = None
    stock_based_compensation: float | None = None
    change_in_working_capital: float | None = None
    capital_expenditure: float | None = None
    free_cash_flow: float | None = None
    acquisitions: float | None = None
    investing_cash_flow: float | None = None
    financing_cash_flow: float | None = None
    debt_repayment: float | None = None
    dividends_paid: float | None = None
    share_repurchases: float | None = None
    net_change_in_cash: float | None = None
    filing_date: date | None = None
    accepted_at: datetime | None = None
    source_url: str
    fetched_at: datetime


class SecBalanceSheetStatement(BaseModel):
    model_config = ConfigDict(frozen=True)

    symbol: str
    report_date: date
    fiscal_year: str
    period: str
    reported_currency: str = "USD"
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
