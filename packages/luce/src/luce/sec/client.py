"""Asynchronous SEC Company Facts client for reported quarterly fundamentals."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from http.client import IncompleteRead
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from .models import SecBalanceSheetStatement, SecCashFlowStatement, SecIncomeStatement

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_FILING_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"

_CONCEPTS = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "Revenues",
    ),
    "gross_profit": ("GrossProfit",),
    "cost_of_revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    "research_and_development": ("ResearchAndDevelopmentExpense",),
    "marketing_expense": ("MarketingExpense", "MarketingAndAdvertisingExpense"),
    "selling_general_and_administrative": (
        "SellingGeneralAndAdministrativeExpense",
        "GeneralAndAdministrativeExpense",
    ),
    "operating_expenses": ("OperatingExpenses",),
    "depreciation_and_amortization": (
        "DepreciationAndAmortization",
        "DepreciationDepletionAndAmortization",
        "DepreciationDepletionAndAmortizationPropertyPlantAndEquipment",
        "Depreciation",
    ),
    "ebitda": ("EarningsBeforeInterestTaxesDepreciationAndAmortization",),
    "operating_income": ("OperatingIncomeLoss",),
    "interest_expense": ("InterestExpenseNonOperating", "InterestExpense"),
    "income_before_tax": (
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ),
    "income_tax_expense": ("IncomeTaxExpenseBenefit",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "eps_diluted": ("EarningsPerShareDiluted",),
    "eps": ("EarningsPerShareBasic", "EarningsPerShareBasicAndDiluted"),
    "diluted_shares": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
}

_BALANCE_SHEET_CONCEPTS = {
    "cash_and_equivalents": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
    "short_term_investments": ("ShortTermInvestments", "MarketableSecuritiesCurrent"),
    "total_current_assets": ("AssetsCurrent",),
    "total_assets": ("Assets",),
    "accounts_receivable": (
        "AccountsReceivableNetCurrent",
        "AccountsNotesAndLoansReceivableNetCurrent",
    ),
    "inventory": ("InventoryNet",),
    "deferred_revenue": (
        "ContractWithCustomerLiabilityCurrent",
        "DeferredRevenueCurrent",
    ),
    "goodwill": ("Goodwill",),
    "total_current_liabilities": ("LiabilitiesCurrent",),
    "short_term_debt": (
        "ShortTermBorrowings",
        "ShortTermDebtCurrent",
        "LongTermDebtAndFinanceLeaseObligationsCurrent",
        "LongTermDebtCurrent",
    ),
    "long_term_debt": (
        "LongTermDebtAndFinanceLeaseObligationsNoncurrent",
        "LongTermDebtNoncurrent",
    ),
    "total_debt": ("LongTermDebtAndFinanceLeaseObligations", "LongTermDebt"),
    "total_liabilities": ("Liabilities",),
    "stockholders_equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
}

_CASH_FLOW_CONCEPTS = {
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "depreciation_and_amortization": (
        "DepreciationDepletionAndAmortization",
        "DepreciationDepletionAndAmortizationPropertyPlantAndEquipment",
    ),
    "stock_based_compensation": (
        "ShareBasedCompensation",
        "AllocatedShareBasedCompensationExpense",
    ),
    "change_in_working_capital": (
        "IncreaseDecreaseInOperatingCapital",
        "IncreaseDecreaseInOperatingAssetsAndLiabilities",
    ),
    "_accounts_receivable": ("IncreaseDecreaseInAccountsReceivable",),
    "_inventory": ("IncreaseDecreaseInInventories",),
    "_prepaids": ("IncreaseDecreaseInPrepaidDeferredExpenseAndOtherAssets",),
    "_accounts_payable": ("IncreaseDecreaseInAccountsPayable",),
    "_accrued_liabilities": ("IncreaseDecreaseInAccruedLiabilities",),
    "_other_operating_assets": ("IncreaseDecreaseInOtherOperatingAssets",),
    "_other_operating_liabilities": ("IncreaseDecreaseInOtherOperatingLiabilities",),
    "operating_cash_flow": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "capital_expenditure": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsForAdditionsToPropertyPlantAndEquipment",
        "PaymentsForProceedsFromProductiveAssets",
    ),
    "acquisitions": (
        "PaymentsToAcquireBusinessesNetOfCashAcquired",
        "PaymentsToAcquireBusinessesGross",
    ),
    "investing_cash_flow": ("NetCashProvidedByUsedInInvestingActivities",),
    "financing_cash_flow": ("NetCashProvidedByUsedInFinancingActivities",),
    "debt_repayment": ("RepaymentsOfDebt", "RepaymentsOfLongTermDebt"),
    "dividends_paid": ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
    "share_repurchases": ("PaymentsForRepurchaseOfCommonStock",),
    "net_change_in_cash": (
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
        "CashAndCashEquivalentsPeriodIncreaseDecrease",
    ),
}


class SecFundamentalsClient:
    """Read official, unauthenticated XBRL company facts from data.sec.gov."""

    def __init__(
        self,
        user_agent: str = "Argus personal dashboard contact@example.com",
        *,
        transport: Callable[[str], object] | None = None,
    ) -> None:
        self.user_agent = user_agent
        self._response_cache: dict[str, object] = {}
        self._transport = transport or self._get_json

    async def fetch_income_statements(
        self, symbols: Iterable[str], *, limit: int = 5
    ) -> list[SecIncomeStatement]:
        return await asyncio.to_thread(self._fetch_income_statements, symbols, limit)

    async def fetch_cash_flow_statements(
        self, symbols: Iterable[str], *, limit: int = 5
    ) -> list[SecCashFlowStatement]:
        return await asyncio.to_thread(self._fetch_cash_flow_statements, symbols, limit)

    async def fetch_balance_sheet_statements(
        self, symbols: Iterable[str], *, limit: int = 5
    ) -> list[SecBalanceSheetStatement]:
        return await asyncio.to_thread(self._fetch_balance_sheet_statements, symbols, limit)

    def _fetch_income_statements(
        self, symbols: Iterable[str], limit: int
    ) -> list[SecIncomeStatement]:
        ticker_payload = self._transport(_TICKERS_URL)
        if not isinstance(ticker_payload, dict):
            raise TypeError("Unexpected SEC company ticker response")
        by_symbol = {
            str(row["ticker"]).upper(): int(row["cik_str"])
            for row in ticker_payload.values()
            if isinstance(row, dict) and row.get("ticker") and row.get("cik_str")
        }
        statements: list[SecIncomeStatement] = []
        for symbol in dict.fromkeys(item.strip().upper() for item in symbols):
            cik = by_symbol.get(symbol)
            if cik is None:
                continue
            payload = self._transport(_COMPANY_FACTS_URL.format(cik=f"{cik:010d}"))
            if not isinstance(payload, dict):
                continue
            statements.extend(_normalize_company_facts(symbol, cik, payload, limit=limit))
        return statements

    def _fetch_cash_flow_statements(
        self, symbols: Iterable[str], limit: int
    ) -> list[SecCashFlowStatement]:
        ticker_payload = self._transport(_TICKERS_URL)
        if not isinstance(ticker_payload, dict):
            raise TypeError("Unexpected SEC company ticker response")
        by_symbol = {
            str(row["ticker"]).upper(): int(row["cik_str"])
            for row in ticker_payload.values()
            if isinstance(row, dict) and row.get("ticker") and row.get("cik_str")
        }
        statements: list[SecCashFlowStatement] = []
        for symbol in dict.fromkeys(item.strip().upper() for item in symbols):
            cik = by_symbol.get(symbol)
            if cik is None:
                continue
            payload = self._transport(_COMPANY_FACTS_URL.format(cik=f"{cik:010d}"))
            if isinstance(payload, dict):
                statements.extend(_normalize_cash_flow_facts(symbol, cik, payload, limit=limit))
        return statements

    def _fetch_balance_sheet_statements(
        self, symbols: Iterable[str], limit: int
    ) -> list[SecBalanceSheetStatement]:
        ticker_payload = self._transport(_TICKERS_URL)
        if not isinstance(ticker_payload, dict):
            raise TypeError("Unexpected SEC company ticker response")
        by_symbol = {
            str(row["ticker"]).upper(): int(row["cik_str"])
            for row in ticker_payload.values()
            if isinstance(row, dict) and row.get("ticker") and row.get("cik_str")
        }
        statements: list[SecBalanceSheetStatement] = []
        for symbol in dict.fromkeys(item.strip().upper() for item in symbols):
            cik = by_symbol.get(symbol)
            if cik is None:
                continue
            payload = self._transport(_COMPANY_FACTS_URL.format(cik=f"{cik:010d}"))
            if isinstance(payload, dict):
                statements.extend(_normalize_balance_sheet_facts(symbol, cik, payload, limit=limit))
        return statements

    def _get_json(self, url: str) -> object:
        if url in self._response_cache:
            return self._response_cache[url]
        request = Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
        )
        for attempt in range(3):
            try:
                with urlopen(request, timeout=45) as response:
                    payload = json.load(response)
                self._response_cache[url] = payload
                return payload
            except (IncompleteRead, TimeoutError, URLError):
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("SEC request retry loop exited unexpectedly")


def _normalize_company_facts(
    symbol: str, cik: int, payload: dict[str, Any], *, limit: int
) -> list[SecIncomeStatement]:
    facts = payload.get("facts", {}).get("us-gaap", {})
    observations: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    anchors: dict[tuple[str, str, str], dict[str, Any]] = {}
    for metric, concepts in _CONCEPTS.items():
        metric_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        unit = (
            "shares"
            if metric == "diluted_shares"
            else "USD/shares"
            if metric in {"eps", "eps_diluted"}
            else "USD"
        )
        for concept in concepts:
            concept_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
            rows = facts.get(concept, {}).get("units", {}).get(unit, ())
            for row in rows:
                if not _is_income_period(row):
                    continue
                key = (str(row.get("fy")), str(row.get("fp")), str(row["end"]))
                current = concept_rows.get(key)
                if current is None or str(row.get("filed", "")) > str(current.get("filed", "")):
                    concept_rows[key] = row
            for key, row in concept_rows.items():
                metric_rows.setdefault(key, row)
                anchor = anchors.get(key)
                if anchor is None or str(row.get("filed", "")) > str(anchor.get("filed", "")):
                    anchors[key] = row
        observations[metric] = metric_rows

    earliest_by_period: dict[str, tuple[tuple[str, str, str], dict[str, Any]]] = {}
    for key, row in anchors.items():
        current = earliest_by_period.get(key[2])
        if current is None or str(row.get("filed", "")) < str(current[1].get("filed", "")):
            earliest_by_period[key[2]] = (key, row)

    fetched_at = datetime.now(UTC)
    result = []
    ordered = sorted(earliest_by_period.values(), key=lambda item: item[0][2], reverse=True)[:limit]
    for key, anchor in ordered:
        values = {
            metric: _standalone_income_value(rows, key, weighted=metric == "diluted_shares")
            for metric, rows in observations.items()
        }
        accession = str(anchor["accn"]).replace("-", "")
        result.append(
            SecIncomeStatement(
                symbol=symbol,
                report_date=date.fromisoformat(key[2]),
                fiscal_year=str(anchor.get("fy") or key[2][:4]),
                period="Q4" if key[1] == "FY" else key[1],
                revenue=values["revenue"],
                gross_profit=values["gross_profit"],
                cost_of_revenue=values["cost_of_revenue"],
                research_and_development=values["research_and_development"],
                marketing_expense=values["marketing_expense"],
                selling_general_and_administrative=values["selling_general_and_administrative"],
                operating_expenses=values["operating_expenses"],
                depreciation_and_amortization=values["depreciation_and_amortization"],
                ebitda=values["ebitda"],
                operating_income=values["operating_income"],
                interest_expense=values["interest_expense"],
                income_before_tax=values["income_before_tax"],
                income_tax_expense=values["income_tax_expense"],
                net_income=values["net_income"],
                eps=(values["eps_diluted"] if values["eps_diluted"] is not None else values["eps"]),
                eps_diluted=values["eps_diluted"],
                diluted_shares=values["diluted_shares"],
                filing_date=date.fromisoformat(str(anchor["filed"])),
                source_url=_FILING_URL.format(cik=cik, accession=accession),
                fetched_at=fetched_at,
            )
        )
    return result


def _normalize_balance_sheet_facts(
    symbol: str, cik: int, payload: dict[str, Any], *, limit: int
) -> list[SecBalanceSheetStatement]:
    facts = payload.get("facts", {}).get("us-gaap", {})
    observations: dict[str, dict[str, dict[str, Any]]] = {}
    anchors: dict[str, dict[str, Any]] = {}
    for metric, concepts in _BALANCE_SHEET_CONCEPTS.items():
        metric_rows: dict[str, dict[str, Any]] = {}
        for concept in concepts:
            for row in facts.get(concept, {}).get("units", {}).get("USD", ()):
                if not _is_balance_sheet_instant(row):
                    continue
                key = str(row["end"])
                current = metric_rows.get(key)
                if current is None or str(row.get("filed", "")) < str(current.get("filed", "")):
                    metric_rows[key] = row
                anchor = anchors.get(key)
                if anchor is None or str(row.get("filed", "")) < str(anchor.get("filed", "")):
                    anchors[key] = row
        observations[metric] = metric_rows

    fetched_at = datetime.now(UTC)
    result = []
    for end, anchor in sorted(anchors.items(), reverse=True)[:limit]:
        values = {metric: _value(rows.get(end)) for metric, rows in observations.items()}
        cash = values["cash_and_equivalents"]
        investments = values["short_term_investments"]
        current_assets = values["total_current_assets"]
        if (
            cash is not None
            and investments is not None
            and current_assets is not None
            and cash + investments > current_assets * 1.005
        ):
            # Company Facts can tag cash-equivalent money-market funds as
            # ShortTermInvestments. They are already included in cash; adding
            # them would exceed all current assets and double-count liquidity.
            values["short_term_investments"] = None
        total_debt = values["total_debt"]
        if total_debt is None:
            debt_parts = [values["short_term_debt"], values["long_term_debt"]]
            available_debt = [value for value in debt_parts if value is not None]
            total_debt = sum(available_debt) if available_debt else None
        accession = str(anchor["accn"]).replace("-", "")
        result.append(
            SecBalanceSheetStatement(
                symbol=symbol,
                report_date=date.fromisoformat(end),
                fiscal_year=str(anchor.get("fy") or end[:4]),
                period=str(anchor.get("fp") or "FY"),
                cash_and_equivalents=values["cash_and_equivalents"],
                short_term_investments=values["short_term_investments"],
                total_current_assets=values["total_current_assets"],
                total_assets=values["total_assets"],
                accounts_receivable=values["accounts_receivable"],
                inventory=values["inventory"],
                deferred_revenue=values["deferred_revenue"],
                goodwill=values["goodwill"],
                total_current_liabilities=values["total_current_liabilities"],
                short_term_debt=values["short_term_debt"],
                long_term_debt=values["long_term_debt"],
                total_debt=total_debt,
                total_liabilities=values["total_liabilities"],
                stockholders_equity=values["stockholders_equity"],
                filing_date=date.fromisoformat(str(anchor["filed"])),
                source_url=_FILING_URL.format(cik=cik, accession=accession),
                fetched_at=fetched_at,
            )
        )
    return result


def _normalize_cash_flow_facts(
    symbol: str, cik: int, payload: dict[str, Any], *, limit: int
) -> list[SecCashFlowStatement]:
    facts = payload.get("facts", {}).get("us-gaap", {})
    observations: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    anchors: dict[tuple[str, str, str], dict[str, Any]] = {}
    for metric, concepts in _CASH_FLOW_CONCEPTS.items():
        metric_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        for concept in concepts:
            for row in facts.get(concept, {}).get("units", {}).get("USD", ()):
                if not _is_cash_flow_period(row):
                    continue
                key = (str(row.get("fy")), str(row.get("fp")), str(row["end"]))
                current = metric_rows.get(key)
                if current is None or str(row.get("filed", "")) > str(current.get("filed", "")):
                    metric_rows[key] = row
                anchor = anchors.get(key)
                if anchor is None or str(row.get("filed", "")) > str(anchor.get("filed", "")):
                    anchors[key] = row
        observations[metric] = metric_rows

    earliest_by_period: dict[str, tuple[tuple[str, str, str], dict[str, Any]]] = {}
    for key, row in anchors.items():
        current = earliest_by_period.get(key[2])
        if current is None or str(row.get("filed", "")) < str(current[1].get("filed", "")):
            earliest_by_period[key[2]] = (key, row)

    fetched_at = datetime.now(UTC)
    result = []
    ordered = sorted(earliest_by_period.values(), key=lambda item: item[0][2], reverse=True)[:limit]
    for key, anchor in ordered:
        values = {metric: _standalone_cash_flow(rows, key) for metric, rows in observations.items()}
        if values["change_in_working_capital"] is None:
            working_capital_components = (
                _negate(values["_accounts_receivable"]),
                _negate(values["_inventory"]),
                _negate(values["_prepaids"]),
                values["_accounts_payable"],
                values["_accrued_liabilities"],
                _negate(values["_other_operating_assets"]),
                values["_other_operating_liabilities"],
            )
            available_components = [
                value for value in working_capital_components if value is not None
            ]
            values["change_in_working_capital"] = (
                sum(available_components) if available_components else None
            )
        operating = values["operating_cash_flow"]
        capex = values["capital_expenditure"]
        accession = str(anchor["accn"]).replace("-", "")
        result.append(
            SecCashFlowStatement(
                symbol=symbol,
                report_date=date.fromisoformat(key[2]),
                fiscal_year=key[0],
                period="Q4" if key[1] == "FY" else key[1],
                operating_cash_flow=operating,
                net_income=values["net_income"],
                depreciation_and_amortization=values["depreciation_and_amortization"],
                stock_based_compensation=values["stock_based_compensation"],
                change_in_working_capital=values["change_in_working_capital"],
                capital_expenditure=abs(capex) if capex is not None else None,
                free_cash_flow=operating - abs(capex)
                if operating is not None and capex is not None
                else None,
                acquisitions=-abs(values["acquisitions"])
                if values["acquisitions"] is not None
                else None,
                investing_cash_flow=values["investing_cash_flow"],
                financing_cash_flow=values["financing_cash_flow"],
                debt_repayment=-abs(values["debt_repayment"])
                if values["debt_repayment"] is not None
                else None,
                dividends_paid=-abs(values["dividends_paid"])
                if values["dividends_paid"] is not None
                else None,
                share_repurchases=-abs(values["share_repurchases"])
                if values["share_repurchases"] is not None
                else None,
                net_change_in_cash=values["net_change_in_cash"],
                filing_date=date.fromisoformat(str(anchor["filed"])),
                source_url=_FILING_URL.format(cik=cik, accession=accession),
                fetched_at=fetched_at,
            )
        )
    return result


def _is_cash_flow_period(row: dict[str, Any]) -> bool:
    if not row.get("start") or not row.get("end") or row.get("fy") is None:
        return False
    duration = (date.fromisoformat(str(row["end"])) - date.fromisoformat(str(row["start"]))).days
    if row.get("form") == "10-Q" and str(row.get("fp")) in {"Q1", "Q2", "Q3"}:
        return 60 <= duration <= 300
    return row.get("form") == "10-K" and str(row.get("fp")) == "FY" and 300 <= duration <= 400


def _is_balance_sheet_instant(row: dict[str, Any]) -> bool:
    return (
        row.get("form") in {"10-Q", "10-K"}
        and bool(row.get("end"))
        and not row.get("start")
        and bool(row.get("accn"))
        and bool(row.get("filed"))
    )


def _standalone_cash_flow(
    rows: dict[tuple[str, str, str], dict[str, Any]],
    key: tuple[str, str, str],
) -> float | None:
    row = rows.get(key)
    if row is None:
        return None
    value = _value(row)
    if value is None:
        return None
    if key[1] == "FY":
        annual_start = date.fromisoformat(str(row["start"]))
        annual_end = date.fromisoformat(str(row["end"]))
        quarterly_values = [
            _standalone_cash_flow(rows, candidate_key)
            for candidate_key in rows
            if candidate_key[0] == key[0]
            and candidate_key[1] in {"Q1", "Q2", "Q3"}
            and annual_start < date.fromisoformat(candidate_key[2]) < annual_end
        ]
        if len(quarterly_values) < 3 or any(item is None for item in quarterly_values):
            return None
        return value - sum(item for item in quarterly_values if item is not None)
    start = date.fromisoformat(str(row["start"]))
    end = date.fromisoformat(str(row["end"]))
    if (end - start).days <= 120:
        return value
    predecessors = [
        candidate
        for candidate_key, candidate in rows.items()
        if candidate_key[0] == key[0]
        and date.fromisoformat(str(candidate["end"])) < end
        and str(candidate.get("start")) == str(row.get("start"))
    ]
    if not predecessors:
        return None
    predecessor = max(predecessors, key=lambda item: str(item["end"]))
    previous_value = _value(predecessor)
    return value - previous_value if previous_value is not None else None


def _is_standalone_quarter(row: dict[str, Any]) -> bool:
    if row.get("form") != "10-Q" or not row.get("start") or not row.get("end"):
        return False
    duration = (date.fromisoformat(str(row["end"])) - date.fromisoformat(str(row["start"]))).days
    return 60 <= duration <= 120 and str(row.get("fp")) in {"Q1", "Q2", "Q3"}


def _is_income_period(row: dict[str, Any]) -> bool:
    if _is_standalone_quarter(row):
        return True
    if row.get("form") != "10-K" or str(row.get("fp")) != "FY":
        return False
    if not row.get("start") or not row.get("end") or row.get("fy") is None:
        return False
    duration = (date.fromisoformat(str(row["end"])) - date.fromisoformat(str(row["start"]))).days
    return 300 <= duration <= 400


def _standalone_income_value(
    rows: dict[tuple[str, str, str], dict[str, Any]],
    key: tuple[str, str, str],
    *,
    weighted: bool,
) -> float | None:
    row = rows.get(key)
    value = _value(row)
    if row is None or value is None or key[1] != "FY" or weighted:
        return value
    annual_start = date.fromisoformat(str(row["start"]))
    annual_end = date.fromisoformat(str(row["end"]))
    quarters = [
        _value(candidate)
        for candidate_key, candidate in rows.items()
        if candidate_key[0] == key[0]
        and candidate_key[1] in {"Q1", "Q2", "Q3"}
        and annual_start < date.fromisoformat(candidate_key[2]) < annual_end
    ]
    if len(quarters) < 3 or any(item is None for item in quarters):
        return None
    return value - sum(item for item in quarters if item is not None)


def _value(row: dict[str, Any] | None) -> float | None:
    value = row.get("val") if row else None
    return float(value) if value is not None else None


def _negate(value: float | None) -> float | None:
    return -value if value is not None else None
