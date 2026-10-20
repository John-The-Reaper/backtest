from data_manager.fmp import FMPClient


async def test_fmp_client_normalizes_earnings() -> None:
    payload = [
        {
            "symbol": "NVDA",
            "date": "2026-11-18",
            "epsActual": None,
            "epsEstimated": 2.47,
            "revenueActual": None,
            "revenueEstimated": 108673200000,
            "lastUpdated": "2026-08-27",
        }
    ]
    client = FMPClient("test-key", transport=lambda _: payload)

    rows = await client.fetch_earnings("nvda")

    assert len(rows) == 1
    assert rows[0].symbol == "NVDA"
    assert rows[0].eps_estimated == 2.47
    assert rows[0].eps_actual is None


async def test_fmp_client_normalizes_cash_flow() -> None:
    payload = [
        {
            "date": "2026-07-26",
            "fiscalYear": "2027",
            "period": "Q2",
            "reportedCurrency": "USD",
            "operatingCashFlow": 15_400_000_000,
            "netIncome": 12_300_000_000,
            "depreciationAndAmortization": 410_000_000,
            "stockBasedCompensation": 920_000_000,
            "changeInWorkingCapital": -330_000_000,
            "capitalExpenditure": -1_250_000_000,
            "freeCashFlow": 14_150_000_000,
            "netChangeInCash": 2_100_000_000,
            "filingDate": "2026-08-28",
            "acceptedDate": "2026-08-28T16:10:00",
        }
    ]

    rows = await FMPClient("test-key", transport=lambda _: payload).fetch_cash_flow_statements(
        "nvda"
    )

    assert rows[0].symbol == "NVDA"
    assert rows[0].capital_expenditure == 1_250_000_000
    assert rows[0].free_cash_flow == 14_150_000_000
    assert rows[0].stock_based_compensation == 920_000_000
    assert rows[0].change_in_working_capital == -330_000_000


async def test_fmp_client_normalizes_balance_sheet() -> None:
    payload = [{
        "date": "2026-06-30",
        "fiscalYear": "2026",
        "period": "Q2",
        "reportedCurrency": "USD",
        "cashAndCashEquivalents": 10_000,
        "shortTermInvestments": 5_000,
        "totalCurrentAssets": 30_000,
        "totalAssets": 100_000,
        "netReceivables": 14_000,
        "inventory": 7_500,
        "deferredRevenue": 3_000,
        "totalCurrentLiabilities": 20_000,
        "totalDebt": 12_000,
        "totalLiabilities": 45_000,
        "totalStockholdersEquity": 55_000,
    }]

    rows = await FMPClient("test-key", transport=lambda _: payload).fetch_balance_sheet_statements("nvda")

    assert rows[0].symbol == "NVDA"
    assert rows[0].total_debt == 12_000
    assert rows[0].stockholders_equity == 55_000
    assert rows[0].accounts_receivable == 14_000
    assert rows[0].inventory == 7_500
    assert rows[0].deferred_revenue == 3_000


async def test_fmp_client_normalizes_analyst_research() -> None:
    payloads = {
        "grades-consensus": [{"symbol": "NVDA", "strongBuy": 2, "buy": 58, "hold": 16, "sell": 3, "strongSell": 0, "consensus": "Buy"}],
        "grades?": [{"symbol": "NVDA", "date": "2026-09-04", "gradingCompany": "Rosenblatt", "previousGrade": "Buy", "newGrade": "Buy", "action": "maintain"}],
        "price-target-consensus": [{"symbol": "NVDA", "targetHigh": 515, "targetLow": 270, "targetConsensus": 345.21, "targetMedian": 322.5}],
    }

    def transport(url: str) -> object:
        return next(value for key, value in payloads.items() if key in url)

    consensus, grades, targets = await FMPClient("test-key", transport=transport).fetch_analyst_research(["nvda"])

    assert consensus[0].buy == 58
    assert grades[0].grading_company == "Rosenblatt"
    assert targets[0].target_median == 322.5
