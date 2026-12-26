from datetime import date
from typing import ClassVar

import pandas as pd
from data_manager.fundamentals import YahooFundamentalsClient


class FakeTicker:
    fast_info: ClassVar[dict[str, str]] = {"currency": "USD"}

    def get_calendar(self) -> dict:
        return {
            "Earnings Date": [date(2026, 11, 4)],
            "Earnings Average": 4.35,
            "Revenue Average": 2_074_000_000,
        }

    def get_recommendations(self, *, as_dict: bool = False) -> dict:
        assert as_dict is True
        return {
            "period": {0: "0m", 1: "-1m"},
            "strongBuy": {0: 6, 1: 5},
            "buy": {0: 20, 1: 18},
            "hold": {0: 7, 1: 8},
            "sell": {0: 0, 1: 1},
            "strongSell": {0: 0, 1: 0},
        }

    def get_analyst_price_targets(self) -> dict:
        return {"high": 790, "low": 325, "mean": 514.48, "median": 515}

    def get_eps_trend(self) -> dict:
        return {"0q": {"current": 4.03, "7daysAgo": 4.04, "30daysAgo": 4.07}}

    def get_earnings_estimate(self) -> dict:
        return {"0q": {"avg": 4.03, "low": 3.76, "high": 4.52, "numberOfAnalysts": 19}}

    def get_revenue_estimate(self) -> dict:
        return {"0q": {"avg": 2_074_000_000, "low": 2_063_000_000, "high": 2_091_000_000, "numberOfAnalysts": 18}}

    def get_eps_revisions(self) -> dict:
        return {"0q": {"upLast7days": 1, "downLast7Days": 2, "upLast30days": 5, "downLast30days": 12}}

    @property
    def quarterly_income_stmt(self) -> pd.DataFrame:
        return pd.DataFrame(
            {pd.Timestamp("2026-06-30"): [1_000, 600, 250, 200, 1.5, 100]},
            index=[
                "Total Revenue",
                "Gross Profit",
                "Operating Income",
                "Net Income",
                "Diluted EPS",
                "Diluted Average Shares",
            ],
        )

    @property
    def quarterly_cashflow(self) -> pd.DataFrame:
        return pd.DataFrame(
            {pd.Timestamp("2026-06-30"): [300, -80, 220]},
            index=["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow"],
        )

    @property
    def quarterly_balance_sheet(self) -> pd.DataFrame:
        return pd.DataFrame(
            {pd.Timestamp("2026-06-30"): [2_000, 500, 300]},
            index=["Total Assets", "Cash And Cash Equivalents", "Total Debt"],
        )


async def test_yahoo_normalizes_fundamental_research() -> None:
    client = YahooFundamentalsClient(ticker_factory=lambda _: FakeTicker())

    earnings = await client.fetch_earnings("app")
    consensus = await client.fetch_analyst_consensus("app")
    target = await client.fetch_price_target_consensus("app")
    estimates = await client.fetch_estimate_snapshots(["app"])

    assert earnings[0].earnings_date == date(2026, 11, 4)
    assert earnings[0].eps_estimated == 4.35
    assert consensus is not None
    assert consensus.buy == 20
    assert consensus.consensus == "Buy"
    assert target is not None
    assert target.target_median == 515
    assert "finance.yahoo.com" in target.source_url
    assert estimates[0].period == "0q"
    assert estimates[0].eps_current == 4.03
    assert estimates[0].revisions_down_30d == 12


async def test_yahoo_normalizes_quarterly_statements_without_inventing_filing_dates() -> None:
    client = YahooFundamentalsClient(ticker_factory=lambda _: FakeTicker())

    income, cash_flow, balance_sheet = await client.fetch_company_statements("app")

    assert income[0].report_date == date(2026, 6, 30)
    assert income[0].revenue == 1_000
    assert income[0].diluted_shares == 100
    assert income[0].filing_date is None
    assert income[0].accepted_at is None
    assert cash_flow[0].capital_expenditure == 80
    assert cash_flow[0].free_cash_flow == 220
    assert balance_sheet[0].total_assets == 2_000
    assert balance_sheet[0].reported_currency == "USD"
