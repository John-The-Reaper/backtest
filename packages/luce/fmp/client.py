"""Asynchronous client for the FMP stable fundamentals endpoints."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, date, datetime
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .models import (
    FMPAnalystConsensus,
    FMPAnalystGrade,
    FMPBalanceSheetStatement,
    FMPCashFlowStatement,
    FMPEarningsEvent,
    FMPIncomeStatement,
    FMPPriceTargetConsensus,
)

FMP_STABLE_URL = "https://financialmodelingprep.com/stable"


class FMPClient:
    def __init__(self, api_key: str, *, transport: Callable[[str], object] | None = None) -> None:
        if not api_key.strip():
            raise ValueError("FMP API key is required")
        self._api_key = api_key.strip()
        self._transport = transport or _fetch_json

    async def fetch_earnings(self, symbol: str) -> list[FMPEarningsEvent]:
        ticker = symbol.strip().upper()
        url = self._url("earnings", symbol=ticker)
        payload = await asyncio.to_thread(self._transport, url)
        if not isinstance(payload, list):
            raise TypeError("Unexpected FMP earnings response")
        now = datetime.now(UTC)
        rows = []
        for item in payload:
            try:
                rows.append(
                    FMPEarningsEvent(
                        symbol=ticker,
                        earnings_date=date.fromisoformat(item["date"]),
                        eps_actual=_number(item.get("epsActual")),
                        eps_estimated=_number(item.get("epsEstimated")),
                        revenue_actual=_number(item.get("revenueActual")),
                        revenue_estimated=_number(item.get("revenueEstimated")),
                        last_updated=_datetime(item.get("lastUpdated")),
                        source_url=f"https://financialmodelingprep.com/stable/earnings?symbol={ticker}",
                        fetched_at=now,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return rows

    async def fetch_analyst_consensus(self, symbol: str) -> FMPAnalystConsensus | None:
        ticker = symbol.strip().upper()
        payload = await asyncio.to_thread(
            self._transport, self._url("grades-consensus", symbol=ticker)
        )
        if not isinstance(payload, list) or not payload:
            return None
        item = payload[0]
        if not isinstance(item, dict):
            return None
        now = datetime.now(UTC)
        return FMPAnalystConsensus(
            symbol=ticker,
            strong_buy=int(item.get("strongBuy") or 0),
            buy=int(item.get("buy") or 0),
            hold=int(item.get("hold") or 0),
            sell=int(item.get("sell") or 0),
            strong_sell=int(item.get("strongSell") or 0),
            consensus=str(item.get("consensus") or "Unavailable"),
            source_url=f"{FMP_STABLE_URL}/grades-consensus?symbol={ticker}",
            fetched_at=now,
        )

    async def fetch_analyst_grades(
        self, symbol: str, *, limit: int = 100
    ) -> list[FMPAnalystGrade]:
        ticker = symbol.strip().upper()
        payload = await asyncio.to_thread(
            self._transport, self._url("grades", symbol=ticker, limit=limit)
        )
        if not isinstance(payload, list):
            raise TypeError("Unexpected FMP grades response")
        now = datetime.now(UTC)
        rows = []
        for item in payload[:limit]:
            try:
                rows.append(
                    FMPAnalystGrade(
                        symbol=ticker,
                        grade_date=date.fromisoformat(item["date"]),
                        grading_company=str(item.get("gradingCompany") or "Unknown"),
                        previous_grade=str(item.get("previousGrade") or ""),
                        new_grade=str(item.get("newGrade") or ""),
                        action=str(item.get("action") or "maintain").lower(),
                        source_url=f"{FMP_STABLE_URL}/grades?symbol={ticker}",
                        fetched_at=now,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return rows

    async def fetch_price_target_consensus(
        self, symbol: str
    ) -> FMPPriceTargetConsensus | None:
        ticker = symbol.strip().upper()
        payload = await asyncio.to_thread(
            self._transport, self._url("price-target-consensus", symbol=ticker)
        )
        if not isinstance(payload, list) or not payload:
            return None
        item = payload[0]
        if not isinstance(item, dict):
            return None
        now = datetime.now(UTC)
        return FMPPriceTargetConsensus(
            symbol=ticker,
            target_high=_number(item.get("targetHigh")),
            target_low=_number(item.get("targetLow")),
            target_consensus=_number(item.get("targetConsensus")),
            target_median=_number(item.get("targetMedian")),
            source_url=f"{FMP_STABLE_URL}/price-target-consensus?symbol={ticker}",
            fetched_at=now,
        )

    async def fetch_analyst_research(
        self, symbols: Iterable[str], *, grade_limit: int = 100
    ) -> tuple[
        list[FMPAnalystConsensus],
        list[FMPAnalystGrade],
        list[FMPPriceTargetConsensus],
    ]:
        tickers = tuple(dict.fromkeys(symbol.strip().upper() for symbol in symbols))
        batches = await asyncio.gather(
            *(
                asyncio.gather(
                    _optional_one(self.fetch_analyst_consensus(symbol)),
                    _optional(self.fetch_analyst_grades(symbol, limit=grade_limit)),
                    _optional_one(self.fetch_price_target_consensus(symbol)),
                )
                for symbol in tickers
            )
        )
        return (
            [batch[0] for batch in batches if batch[0] is not None],
            [row for batch in batches for row in batch[1]],
            [batch[2] for batch in batches if batch[2] is not None],
        )

    async def fetch_income_statements(
        self, symbol: str, *, limit: int = 5
    ) -> list[FMPIncomeStatement]:
        ticker = symbol.strip().upper()
        url = self._url("income-statement", symbol=ticker, period="quarter", limit=limit)
        payload = await asyncio.to_thread(self._transport, url)
        if not isinstance(payload, list):
            raise TypeError("Unexpected FMP income-statement response")
        now = datetime.now(UTC)
        rows = []
        for item in payload:
            try:
                rows.append(
                    FMPIncomeStatement(
                        symbol=ticker,
                        report_date=date.fromisoformat(item["date"]),
                        fiscal_year=str(item.get("fiscalYear") or ""),
                        period=str(item.get("period") or ""),
                        reported_currency=str(item.get("reportedCurrency") or "USD"),
                        revenue=_number(item.get("revenue")),
                        gross_profit=_number(item.get("grossProfit")),
                        cost_of_revenue=_number(item.get("costOfRevenue")),
                        research_and_development=_number(item.get("researchAndDevelopmentExpenses")),
                        marketing_expense=_number(item.get("sellingAndMarketingExpenses")),
                        selling_general_and_administrative=_number(item.get("sellingGeneralAndAdministrativeExpenses")),
                        operating_expenses=_number(item.get("operatingExpenses")),
                        depreciation_and_amortization=_number(item.get("depreciationAndAmortization")),
                        ebitda=_number(item.get("ebitda")),
                        operating_income=_number(item.get("operatingIncome")),
                        interest_expense=_number(item.get("interestExpense")),
                        income_before_tax=_number(item.get("incomeBeforeTax")),
                        income_tax_expense=_number(item.get("incomeTaxExpense")),
                        net_income=_number(item.get("netIncome")),
                        eps=_number(item.get("eps")),
                        eps_diluted=_number(item.get("epsDiluted")),
                        diluted_shares=_number(item.get("weightedAverageShsOutDil")),
                        filing_date=_date(item.get("filingDate")),
                        accepted_at=_datetime(item.get("acceptedDate")),
                        source_url=f"https://financialmodelingprep.com/stable/income-statement?symbol={ticker}",
                        fetched_at=now,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return rows

    async def fetch_cash_flow_statements(
        self, symbol: str, *, limit: int = 5
    ) -> list[FMPCashFlowStatement]:
        ticker = symbol.strip().upper()
        url = self._url("cash-flow-statement", symbol=ticker, period="quarter", limit=limit)
        payload = await asyncio.to_thread(self._transport, url)
        if not isinstance(payload, list):
            raise TypeError("Unexpected FMP cash-flow response")
        now = datetime.now(UTC)
        rows = []
        for item in payload:
            try:
                operating = _number(item.get("operatingCashFlow"))
                capex = _number(item.get("capitalExpenditure"))
                free = _number(item.get("freeCashFlow"))
                if free is None and operating is not None and capex is not None:
                    free = operating + capex if capex < 0 else operating - capex
                rows.append(
                    FMPCashFlowStatement(
                        symbol=ticker,
                        report_date=date.fromisoformat(item["date"]),
                        fiscal_year=str(item.get("fiscalYear") or ""),
                        period=str(item.get("period") or ""),
                        reported_currency=str(item.get("reportedCurrency") or "USD"),
                        operating_cash_flow=operating,
                        net_income=_number(item.get("netIncome")),
                        depreciation_and_amortization=_number(item.get("depreciationAndAmortization")),
                        stock_based_compensation=_number(item.get("stockBasedCompensation")),
                        change_in_working_capital=_number(item.get("changeInWorkingCapital")),
                        capital_expenditure=abs(capex) if capex is not None else None,
                        free_cash_flow=free,
                        acquisitions=_number(item.get("acquisitionsNet")),
                        investing_cash_flow=_number(item.get("netCashProvidedByInvestingActivities")),
                        financing_cash_flow=_number(item.get("netCashProvidedByFinancingActivities")),
                        debt_repayment=_number(item.get("debtRepayment")),
                        dividends_paid=_number(item.get("commonDividendsPaid")),
                        share_repurchases=_number(item.get("commonStockRepurchased")),
                        net_change_in_cash=_number(item.get("netChangeInCash")),
                        filing_date=_date(item.get("filingDate")),
                        accepted_at=_datetime(item.get("acceptedDate")),
                        source_url=f"https://financialmodelingprep.com/stable/cash-flow-statement?symbol={ticker}",
                        fetched_at=now,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return rows

    async def fetch_balance_sheet_statements(
        self, symbol: str, *, limit: int = 5
    ) -> list[FMPBalanceSheetStatement]:
        ticker = symbol.strip().upper()
        url = self._url("balance-sheet-statement", symbol=ticker, period="quarter", limit=limit)
        payload = await asyncio.to_thread(self._transport, url)
        if not isinstance(payload, list):
            raise TypeError("Unexpected FMP balance-sheet response")
        now = datetime.now(UTC)
        rows = []
        for item in payload:
            try:
                rows.append(
                    FMPBalanceSheetStatement(
                        symbol=ticker,
                        report_date=date.fromisoformat(item["date"]),
                        fiscal_year=str(item.get("fiscalYear") or ""),
                        period=str(item.get("period") or ""),
                        reported_currency=str(item.get("reportedCurrency") or "USD"),
                        cash_and_equivalents=_number(item.get("cashAndCashEquivalents")),
                        short_term_investments=_number(item.get("shortTermInvestments")),
                        total_current_assets=_number(item.get("totalCurrentAssets")),
                        total_assets=_number(item.get("totalAssets")),
                        accounts_receivable=_number(item.get("netReceivables")),
                        inventory=_number(item.get("inventory")),
                        deferred_revenue=_number(item.get("deferredRevenue")),
                        goodwill=_number(item.get("goodwill")),
                        total_current_liabilities=_number(item.get("totalCurrentLiabilities")),
                        short_term_debt=_number(item.get("shortTermDebt")),
                        long_term_debt=_number(item.get("longTermDebt")),
                        total_debt=_number(item.get("totalDebt")),
                        total_liabilities=_number(item.get("totalLiabilities")),
                        stockholders_equity=_number(item.get("totalStockholdersEquity")),
                        filing_date=_date(item.get("filingDate")),
                        accepted_at=_datetime(item.get("acceptedDate")),
                        source_url=f"https://financialmodelingprep.com/stable/balance-sheet-statement?symbol={ticker}",
                        fetched_at=now,
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return rows

    async def fetch_company_data(
        self, symbols: Iterable[str], *, statement_limit: int = 5
    ) -> tuple[
        list[FMPEarningsEvent],
        list[FMPIncomeStatement],
        list[FMPCashFlowStatement],
        list[FMPBalanceSheetStatement],
    ]:
        tickers = tuple(dict.fromkeys(symbol.strip().upper() for symbol in symbols))
        earnings_batches, statement_batches, cash_flow_batches, balance_sheet_batches = await asyncio.gather(
            asyncio.gather(*(_optional(self.fetch_earnings(symbol)) for symbol in tickers)),
            asyncio.gather(
                *(
                    _optional(self.fetch_income_statements(symbol, limit=statement_limit))
                    for symbol in tickers
                )
            ),
            asyncio.gather(
                *(
                    _optional(self.fetch_cash_flow_statements(symbol, limit=statement_limit))
                    for symbol in tickers
                )
            ),
            asyncio.gather(
                *(
                    _optional(self.fetch_balance_sheet_statements(symbol, limit=statement_limit))
                    for symbol in tickers
                )
            ),
        )
        return (
            [row for batch in earnings_batches for row in batch],
            [row for batch in statement_batches for row in batch],
            [row for batch in cash_flow_batches for row in batch],
            [row for batch in balance_sheet_batches for row in batch],
        )

    def _url(self, endpoint: str, **parameters: object) -> str:
        return f"{FMP_STABLE_URL}/{endpoint}?{urlencode({**parameters, 'apikey': self._api_key})}"


def _number(value: object) -> float | None:
    return float(value) if value is not None else None


def _date(value: object) -> date | None:
    return date.fromisoformat(str(value)) if value else None


def _datetime(value: object) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(str(value))
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def _fetch_json(url: str) -> object:
    request = Request(url, headers={"User-Agent": "ArgusMarketIntelligence/0.1"})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


async def _optional(request: Awaitable[list]) -> list:
    try:
        return await request
    except HTTPError as exc:
        if exc.code in {402, 403, 404, 429}:
            return []
        raise


async def _optional_one(request: Awaitable[object | None]) -> object | None:
    try:
        return await request
    except HTTPError as exc:
        if exc.code in {402, 403, 404, 429}:
            return None
        raise
