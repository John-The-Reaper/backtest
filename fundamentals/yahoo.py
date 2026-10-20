"""Best-effort Yahoo earnings, recommendation and price-target adapter."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from math import isfinite
from typing import Any

from data_manager.fmp.models import (
    FMPAnalystConsensus,
    FMPBalanceSheetStatement,
    FMPCashFlowStatement,
    FMPEarningsEvent,
    FMPIncomeStatement,
    FMPPriceTargetConsensus,
)

from .models import AnalystEstimateSnapshot


class YahooFundamentalsClient:
    """Use public yfinance methods as a last-resort, explicitly labelled source."""

    def __init__(self, *, ticker_factory: Callable[[str], Any] | None = None) -> None:
        self._ticker_factory = ticker_factory

    async def fetch_earnings(self, symbol: str) -> list[FMPEarningsEvent]:
        return await asyncio.to_thread(self._fetch_earnings, symbol)

    async def fetch_company_statements(
        self,
        symbol: str,
        *,
        limit: int = 5,
        reported_currency: str | None = None,
    ) -> tuple[
        list[FMPIncomeStatement],
        list[FMPCashFlowStatement],
        list[FMPBalanceSheetStatement],
    ]:
        return await asyncio.to_thread(
            self._fetch_company_statements,
            symbol,
            limit,
            reported_currency,
        )

    async def fetch_statements_for_symbols(
        self,
        symbols: Iterable[str],
        *,
        limit: int = 5,
        currencies: dict[str, str] | None = None,
        concurrency: int = 4,
    ) -> tuple[
        list[FMPIncomeStatement],
        list[FMPCashFlowStatement],
        list[FMPBalanceSheetStatement],
    ]:
        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def fetch(symbol: str) -> object:
            async with semaphore:
                try:
                    return await self.fetch_company_statements(
                        symbol,
                        limit=limit,
                        reported_currency=(currencies or {}).get(symbol),
                    )
                except Exception:  # noqa: BLE001 - isolate best-effort symbol failures
                    return None

        batches = await asyncio.gather(*(fetch(symbol) for symbol in _tickers(symbols)))
        valid = [batch for batch in batches if isinstance(batch, tuple)]
        return (
            [row for batch in valid for row in batch[0]],
            [row for batch in valid for row in batch[1]],
            [row for batch in valid for row in batch[2]],
        )

    async def fetch_analyst_consensus(self, symbol: str) -> FMPAnalystConsensus | None:
        return await asyncio.to_thread(self._fetch_analyst_consensus, symbol)

    async def fetch_price_target_consensus(
        self, symbol: str
    ) -> FMPPriceTargetConsensus | None:
        return await asyncio.to_thread(self._fetch_price_target_consensus, symbol)

    async def fetch_company_research(
        self, symbols: Iterable[str]
    ) -> tuple[list[FMPAnalystConsensus], list[FMPPriceTargetConsensus]]:
        batches = await asyncio.gather(
            *(
                asyncio.gather(
                    self.fetch_analyst_consensus(symbol),
                    self.fetch_price_target_consensus(symbol),
                    return_exceptions=True,
                )
                for symbol in _tickers(symbols)
            )
        )
        return (
            [row for row, _ in batches if isinstance(row, FMPAnalystConsensus)],
            [row for _, row in batches if isinstance(row, FMPPriceTargetConsensus)],
        )

    async def fetch_estimate_snapshots(
        self, symbols: Iterable[str]
    ) -> list[AnalystEstimateSnapshot]:
        batches = await asyncio.gather(
            *(asyncio.to_thread(self._fetch_estimate_snapshots, symbol) for symbol in _tickers(symbols)),
            return_exceptions=True,
        )
        return [row for batch in batches if isinstance(batch, list) for row in batch]

    async def fetch_earnings_for_symbols(
        self, symbols: Iterable[str]
    ) -> list[FMPEarningsEvent]:
        batches = await asyncio.gather(
            *(self.fetch_earnings(symbol) for symbol in _tickers(symbols)),
            return_exceptions=True,
        )
        return [row for batch in batches if isinstance(batch, list) for row in batch]

    def _fetch_earnings(self, symbol: str) -> list[FMPEarningsEvent]:
        ticker = symbol.strip().upper()
        calendar = self._ticker(ticker).get_calendar() or {}
        raw_dates = calendar.get("Earnings Date") or []
        if not isinstance(raw_dates, (list, tuple)):
            raw_dates = [raw_dates]
        now = datetime.now(UTC)
        rows = []
        for raw_date in raw_dates:
            earnings_date = _date(raw_date)
            if earnings_date is None:
                continue
            rows.append(
                FMPEarningsEvent(
                    symbol=ticker,
                    earnings_date=earnings_date,
                    eps_actual=None,
                    eps_estimated=_number(calendar.get("Earnings Average")),
                    revenue_actual=None,
                    revenue_estimated=_number(calendar.get("Revenue Average")),
                    last_updated=None,
                    source_url=f"https://finance.yahoo.com/quote/{ticker}/analysis/",
                    fetched_at=now,
                )
            )
        return rows

    def _fetch_company_statements(
        self,
        symbol: str,
        limit: int,
        reported_currency: str | None,
    ) -> tuple[
        list[FMPIncomeStatement],
        list[FMPCashFlowStatement],
        list[FMPBalanceSheetStatement],
    ]:
        ticker = symbol.strip().upper()
        source = self._ticker(ticker)
        currency = (reported_currency or _ticker_currency(source) or "UNKNOWN").upper()
        now = datetime.now(UTC)
        url = f"https://finance.yahoo.com/quote/{ticker}/financials/"
        income = [
            FMPIncomeStatement(
                symbol=ticker,
                report_date=report_date,
                fiscal_year=str(report_date.year),
                period="Q",
                reported_currency=currency,
                revenue=_statement_number(values, "Total Revenue"),
                gross_profit=_statement_number(values, "Gross Profit"),
                cost_of_revenue=_statement_number(values, "Cost Of Revenue"),
                research_and_development=_statement_number(values, "Research And Development"),
                selling_general_and_administrative=_statement_number(
                    values, "Selling General And Administration"
                ),
                operating_expenses=_statement_number(values, "Operating Expense"),
                depreciation_and_amortization=_statement_number(
                    values, "Depreciation And Amortization In Income Statement"
                ),
                ebitda=_statement_number(values, "EBITDA", "Normalized EBITDA"),
                operating_income=_statement_number(values, "Operating Income"),
                interest_expense=_statement_number(
                    values, "Interest Expense Non Operating", "Interest Expense"
                ),
                income_before_tax=_statement_number(values, "Pretax Income"),
                income_tax_expense=_statement_number(values, "Tax Provision"),
                net_income=_statement_number(
                    values, "Net Income", "Net Income Common Stockholders"
                ),
                eps=_statement_number(values, "Basic EPS"),
                eps_diluted=_statement_number(values, "Diluted EPS"),
                diluted_shares=_statement_number(values, "Diluted Average Shares"),
                filing_date=None,
                accepted_at=None,
                source_url=url,
                fetched_at=now,
            )
            for report_date, values in _statement_records(source.quarterly_income_stmt, limit)
        ]
        cash_flow = [
            FMPCashFlowStatement(
                symbol=ticker,
                report_date=report_date,
                fiscal_year=str(report_date.year),
                period="Q",
                reported_currency=currency,
                operating_cash_flow=_statement_number(values, "Operating Cash Flow"),
                net_income=_statement_number(values, "Net Income"),
                depreciation_and_amortization=_statement_number(
                    values, "Depreciation And Amortization"
                ),
                stock_based_compensation=_statement_number(values, "Stock Based Compensation"),
                change_in_working_capital=_statement_number(values, "Change In Working Capital"),
                capital_expenditure=_absolute_statement_number(values, "Capital Expenditure"),
                free_cash_flow=_statement_number(values, "Free Cash Flow"),
                acquisitions=_absolute_statement_number(
                    values, "Net Business Purchases", "Purchase Of Business"
                ),
                investing_cash_flow=_statement_number(values, "Investing Cash Flow"),
                financing_cash_flow=_statement_number(values, "Financing Cash Flow"),
                debt_repayment=_absolute_statement_number(values, "Repayment Of Debt"),
                dividends_paid=_absolute_statement_number(values, "Cash Dividends Paid"),
                share_repurchases=_absolute_statement_number(
                    values, "Repurchase Of Capital Stock"
                ),
                net_change_in_cash=_statement_number(values, "Changes In Cash"),
                filing_date=None,
                accepted_at=None,
                source_url=url,
                fetched_at=now,
            )
            for report_date, values in _statement_records(source.quarterly_cashflow, limit)
        ]
        balance_sheet = [
            FMPBalanceSheetStatement(
                symbol=ticker,
                report_date=report_date,
                fiscal_year=str(report_date.year),
                period="Q",
                reported_currency=currency,
                cash_and_equivalents=_statement_number(
                    values, "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"
                ),
                short_term_investments=_statement_number(values, "Other Short Term Investments"),
                total_current_assets=_statement_number(values, "Current Assets"),
                total_assets=_statement_number(values, "Total Assets"),
                accounts_receivable=_statement_number(values, "Accounts Receivable"),
                inventory=_statement_number(values, "Inventory"),
                deferred_revenue=_statement_number(values, "Current Deferred Revenue"),
                goodwill=_statement_number(values, "Goodwill"),
                total_current_liabilities=_statement_number(values, "Current Liabilities"),
                short_term_debt=_statement_number(values, "Current Debt", "Current Debt And Capital Lease Obligation"),
                long_term_debt=_statement_number(values, "Long Term Debt", "Long Term Debt And Capital Lease Obligation"),
                total_debt=_statement_number(values, "Total Debt"),
                total_liabilities=_statement_number(
                    values, "Total Liabilities Net Minority Interest"
                ),
                stockholders_equity=_statement_number(values, "Stockholders Equity"),
                filing_date=None,
                accepted_at=None,
                source_url=url,
                fetched_at=now,
            )
            for report_date, values in _statement_records(source.quarterly_balance_sheet, limit)
        ]
        return income, cash_flow, balance_sheet

    def _fetch_analyst_consensus(self, symbol: str) -> FMPAnalystConsensus | None:
        ticker = symbol.strip().upper()
        payload = self._ticker(ticker).get_recommendations(as_dict=True) or {}
        current = _current_recommendation(payload)
        if current is None:
            return None
        counts = {
            "strong_buy": int(current.get("strongBuy") or 0),
            "buy": int(current.get("buy") or 0),
            "hold": int(current.get("hold") or 0),
            "sell": int(current.get("sell") or 0),
            "strong_sell": int(current.get("strongSell") or 0),
        }
        if not any(counts.values()):
            return None
        return FMPAnalystConsensus(
            symbol=ticker,
            **counts,
            consensus=_consensus_label(**counts),
            source_url=f"https://finance.yahoo.com/quote/{ticker}/analysis/",
            fetched_at=datetime.now(UTC),
        )

    def _fetch_price_target_consensus(
        self, symbol: str
    ) -> FMPPriceTargetConsensus | None:
        ticker = symbol.strip().upper()
        payload = self._ticker(ticker).get_analyst_price_targets() or {}
        if not isinstance(payload, dict) or not any(
            payload.get(field) is not None for field in ("high", "low", "mean", "median")
        ):
            return None
        return FMPPriceTargetConsensus(
            symbol=ticker,
            target_high=_number(payload.get("high")),
            target_low=_number(payload.get("low")),
            target_consensus=_number(payload.get("mean")),
            target_median=_number(payload.get("median")),
            source_url=f"https://finance.yahoo.com/quote/{ticker}/analysis/",
            fetched_at=datetime.now(UTC),
        )

    def _fetch_estimate_snapshots(self, symbol: str) -> list[AnalystEstimateSnapshot]:
        ticker = symbol.strip().upper()
        source = self._ticker(ticker)
        eps_trend = _frame_records(source.get_eps_trend())
        eps_estimate = _frame_records(source.get_earnings_estimate())
        revenue_estimate = _frame_records(source.get_revenue_estimate())
        revisions = _frame_records(source.get_eps_revisions())
        now = datetime.now(UTC)
        periods = tuple(
            dict.fromkeys((*eps_trend, *eps_estimate, *revenue_estimate, *revisions))
        )
        rows = []
        for period in periods:
            trend = eps_trend.get(period, {})
            eps = eps_estimate.get(period, {})
            revenue = revenue_estimate.get(period, {})
            revision = revisions.get(period, {})
            if not any((trend, eps, revenue, revision)):
                continue
            rows.append(
                AnalystEstimateSnapshot(
                    symbol=ticker,
                    period=period,
                    as_of_date=now.date(),
                    eps_current=_number(_first_not_none(trend.get("current"), eps.get("avg"))),
                    eps_7d_ago=_number(trend.get("7daysAgo")),
                    eps_30d_ago=_number(trend.get("30daysAgo")),
                    eps_60d_ago=_number(trend.get("60daysAgo")),
                    eps_90d_ago=_number(trend.get("90daysAgo")),
                    eps_low=_number(eps.get("low")),
                    eps_high=_number(eps.get("high")),
                    eps_analysts=_integer(eps.get("numberOfAnalysts")),
                    revenue_current=_number(revenue.get("avg")),
                    revenue_low=_number(revenue.get("low")),
                    revenue_high=_number(revenue.get("high")),
                    revenue_analysts=_integer(revenue.get("numberOfAnalysts")),
                    revisions_up_7d=_integer(revision.get("upLast7days")),
                    revisions_down_7d=_integer(revision.get("downLast7Days")),
                    revisions_up_30d=_integer(revision.get("upLast30days")),
                    revisions_down_30d=_integer(revision.get("downLast30days")),
                    source_url=f"https://finance.yahoo.com/quote/{ticker}/analysis/",
                    fetched_at=now,
                )
            )
        return rows

    def _ticker(self, symbol: str) -> Any:
        if self._ticker_factory is not None:
            return self._ticker_factory(symbol)
        import yfinance as yf

        return yf.Ticker(symbol)


def _tickers(symbols: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(symbol.strip().upper() for symbol in symbols))


def _current_recommendation(payload: dict[str, Any]) -> dict[str, Any] | None:
    periods = payload.get("period")
    if not isinstance(periods, dict):
        return None
    index = next((key for key, value in periods.items() if value == "0m"), None)
    if index is None and periods:
        index = next(iter(periods))
    if index is None:
        return None
    return {
        field: values.get(index)
        for field in ("strongBuy", "buy", "hold", "sell", "strongSell")
        if isinstance((values := payload.get(field)), dict)
    }


def _date(value: object) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _number(value: object) -> float | None:
    return float(value) if value is not None else None


def _integer(value: object) -> int | None:
    return int(value) if value is not None else None


def _first_not_none(*values: object) -> object | None:
    return next((value for value in values if value is not None), None)


def _frame_records(value: Any) -> dict[str, dict[str, Any]]:
    if value is None:
        return {}
    if isinstance(value, dict):
        # Accept both orient="index" records and yfinance's column-oriented dicts.
        if all(isinstance(row, dict) for row in value.values()):
            first = next(iter(value.values()), {})
            if first and any(key in first for key in ("current", "avg", "upLast7days")):
                return {str(period): dict(row) for period, row in value.items()}
        indexes = set().union(
            *(column.keys() for column in value.values() if isinstance(column, dict))
        )
        return {
            str(index): {
                column: values.get(index)
                for column, values in value.items()
                if isinstance(values, dict)
            }
            for index in indexes
        }
    converter = getattr(value, "to_dict", None)
    if converter is None:
        return {}
    return {
        str(period): dict(row)
        for period, row in converter(orient="index").items()
        if isinstance(row, dict)
    }


def _statement_records(value: Any, limit: int) -> list[tuple[date, dict[str, Any]]]:
    """Convert yfinance's line-items × report-dates frame into dated records."""

    if value is None or getattr(value, "empty", True):
        return []
    converter = getattr(value, "to_dict", None)
    if converter is None:
        return []
    records = []
    for raw_date, fields in converter().items():
        report_date = _date(raw_date)
        if report_date is not None and isinstance(fields, dict):
            records.append((report_date, {str(key): item for key, item in fields.items()}))
    return sorted(records, key=lambda item: item[0], reverse=True)[:limit]


def _statement_number(values: dict[str, Any], *fields: str) -> float | None:
    for field in fields:
        value = values.get(field)
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if isfinite(number):
            return number
    return None


def _absolute_statement_number(values: dict[str, Any], *fields: str) -> float | None:
    value = _statement_number(values, *fields)
    return abs(value) if value is not None else None


def _ticker_currency(source: Any) -> str | None:
    try:
        fast_info = source.fast_info
        if isinstance(fast_info, dict):
            value = fast_info.get("currency")
        else:
            value = getattr(fast_info, "currency", None)
        return str(value) if value else None
    except Exception:  # noqa: BLE001 - optional metadata must not block statements
        return None


def _consensus_label(
    *, strong_buy: int, buy: int, hold: int, sell: int, strong_sell: int
) -> str:
    positive = strong_buy + buy
    negative = sell + strong_sell
    if positive > hold and positive > negative:
        return "Buy"
    if negative > hold and negative > positive:
        return "Sell"
    return "Hold"
