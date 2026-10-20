from data_manager.sec import SecFundamentalsClient


async def test_sec_company_facts_normalize_standalone_quarters() -> None:
    tickers = {"0": {"ticker": "ASTS", "cik_str": 1780312}}
    facts = {
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerIncludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2026-04-01",
                                "end": "2026-06-30",
                                "val": 31_520_000,
                                "accn": "0001193125-26-342550",
                                "fy": 2026,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2026-08-10",
                                "frame": "CY2026Q2",
                            },
                            {
                                "start": "2026-01-01",
                                "end": "2026-06-30",
                                "val": 46_000_000,
                                "accn": "0001193125-26-342550",
                                "fy": 2026,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2026-08-10",
                            },
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "start": "2026-04-01",
                                "end": "2026-06-30",
                                "val": -230_909_000,
                                "accn": "0001193125-26-342550",
                                "fy": 2026,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2026-08-10",
                                "frame": "CY2026Q2",
                            }
                        ]
                    }
                },
                "EarningsPerShareDiluted": {
                    "units": {
                        "USD/shares": [
                            {
                                "start": "2026-04-01",
                                "end": "2026-06-30",
                                "val": -1.23,
                                "accn": "0001193125-26-342550",
                                "fy": 2026,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2026-08-10",
                                "frame": "CY2026Q2",
                            }
                        ]
                    }
                },
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_income_statements(["asts"])

    assert len(rows) == 1
    assert rows[0].symbol == "ASTS"
    assert rows[0].period == "Q2"
    assert rows[0].revenue == 31_520_000
    assert rows[0].net_income == -230_909_000
    assert rows[0].eps == -1.23
    assert rows[0].source_url.endswith("000119312526342550/")


async def test_sec_company_facts_derives_fourth_quarter_income_from_annual() -> None:
    tickers = {"0": {"ticker": "TEST", "cik_str": 1}}

    def row(
        start: str, end: str, value: float, fp: str, form: str, frame: str
    ) -> dict[str, object]:
        return {
            "start": start,
            "end": end,
            "val": value,
            "accn": f"0000000001-26-{end.replace('-', '')}",
            "fy": 2025,
            "fp": fp,
            "form": form,
            "filed": "2026-02-01",
            "frame": frame,
        }

    revenue = [
        row("2025-01-01", "2025-03-31", 100, "Q1", "10-Q", "CY2025Q1"),
        row("2025-04-01", "2025-06-30", 120, "Q2", "10-Q", "CY2025Q2"),
        row("2025-07-01", "2025-09-30", 130, "Q3", "10-Q", "CY2025Q3"),
        row("2025-01-01", "2025-12-31", 500, "FY", "10-K", "CY2025"),
    ]
    facts = {
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": revenue}},
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_income_statements(["TEST"])
    fourth_quarter = next(item for item in rows if item.period == "Q4")

    assert fourth_quarter.report_date.isoformat() == "2025-12-31"
    assert fourth_quarter.revenue == 150


async def test_sec_company_facts_keeps_original_filing_for_comparative_period() -> None:
    tickers = {"0": {"ticker": "TEST", "cik_str": 1}}
    original = {
        "start": "2025-04-01",
        "end": "2025-06-30",
        "val": 120,
        "accn": "0000000001-25-000001",
        "fy": 2025,
        "fp": "Q2",
        "form": "10-Q",
        "filed": "2025-08-01",
        "frame": "CY2025Q2",
    }
    comparative = {
        **original,
        "accn": "0000000001-26-000001",
        "fy": 2026,
        "filed": "2026-08-01",
    }
    facts = {
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {"USD": [original, comparative]}
                }
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_income_statements(["TEST"])

    assert len(rows) == 1
    assert rows[0].fiscal_year == "2025"
    assert rows[0].filing_date.isoformat() == "2025-08-01"


async def test_sec_company_facts_normalize_cash_flow() -> None:
    tickers = {"0": {"ticker": "ASTS", "cik_str": 1780312}}
    common = {
        "start": "2026-04-01",
        "end": "2026-06-30",
        "accn": "0001193125-26-342550",
        "fy": 2026,
        "fp": "Q2",
        "form": "10-Q",
        "filed": "2026-08-10",
        "frame": "CY2026Q2",
    }
    facts = {
        "facts": {
            "us-gaap": {
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {"USD": [{**common, "val": 120_000_000}]}
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {"USD": [{**common, "val": 45_000_000}]}
                },
                "ShareBasedCompensation": {"units": {"USD": [{**common, "val": 12_000_000}]}},
                "IncreaseDecreaseInAccountsReceivable": {
                    "units": {"USD": [{**common, "val": 8_000_000}]}
                },
                "IncreaseDecreaseInAccountsPayable": {
                    "units": {"USD": [{**common, "val": 3_000_000}]}
                },
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_cash_flow_statements(["ASTS"])

    assert rows[0].operating_cash_flow == 120_000_000
    assert rows[0].capital_expenditure == 45_000_000
    assert rows[0].free_cash_flow == 75_000_000
    assert rows[0].stock_based_compensation == 12_000_000
    assert rows[0].change_in_working_capital == -5_000_000


async def test_sec_company_facts_derives_fourth_quarter_cash_flow_from_annual() -> None:
    tickers = {"0": {"ticker": "TEST", "cik_str": 1}}

    def row(start: str, end: str, value: float, fp: str, form: str) -> dict[str, object]:
        return {
            "start": start,
            "end": end,
            "val": value,
            "accn": f"0000000001-26-{end.replace('-', '')}",
            "fy": 2025,
            "fp": fp,
            "form": form,
            "filed": "2026-02-01",
        }

    operating = [
        row("2025-01-01", "2025-03-31", 100, "Q1", "10-Q"),
        row("2025-01-01", "2025-06-30", 250, "Q2", "10-Q"),
        row("2025-01-01", "2025-09-30", 450, "Q3", "10-Q"),
        row("2025-01-01", "2025-12-31", 700, "FY", "10-K"),
    ]
    capex = [
        row("2025-01-01", "2025-03-31", 10, "Q1", "10-Q"),
        row("2025-01-01", "2025-06-30", 25, "Q2", "10-Q"),
        row("2025-01-01", "2025-09-30", 45, "Q3", "10-Q"),
        row("2025-01-01", "2025-12-31", 70, "FY", "10-K"),
    ]
    facts = {
        "facts": {
            "us-gaap": {
                "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": operating}},
                "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": capex}},
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_cash_flow_statements(["TEST"])
    fourth_quarter = next(item for item in rows if item.period == "Q4")

    assert fourth_quarter.operating_cash_flow == 250
    assert fourth_quarter.capital_expenditure == 25
    assert fourth_quarter.free_cash_flow == 225


async def test_sec_company_facts_normalize_balance_sheet() -> None:
    tickers = {"0": {"ticker": "ASTS", "cik_str": 1780312}}
    common = {
        "end": "2026-06-30",
        "accn": "0001193125-26-342550",
        "fy": 2026,
        "fp": "Q2",
        "form": "10-Q",
        "filed": "2026-08-10",
    }
    facts = {
        "facts": {
            "us-gaap": {
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [{**common, "val": 800}]}
                },
                "AssetsCurrent": {"units": {"USD": [{**common, "val": 1_500}]}},
                "Assets": {"units": {"USD": [{**common, "val": 4_000}]}},
                "AccountsReceivableNetCurrent": {
                    "units": {"USD": [{**common, "val": 420}]}
                },
                "InventoryNet": {"units": {"USD": [{**common, "val": 125}]}},
                "ContractWithCustomerLiabilityCurrent": {
                    "units": {"USD": [{**common, "val": 210}]}
                },
                "LiabilitiesCurrent": {"units": {"USD": [{**common, "val": 500}]}},
                "LongTermDebtNoncurrent": {"units": {"USD": [{**common, "val": 600}]}},
                "StockholdersEquity": {"units": {"USD": [{**common, "val": 2_500}]}},
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_balance_sheet_statements(["ASTS"])

    assert rows[0].cash_and_equivalents == 800
    assert rows[0].total_debt == 600
    assert rows[0].stockholders_equity == 2_500
    assert rows[0].accounts_receivable == 420
    assert rows[0].inventory == 125
    assert rows[0].deferred_revenue == 210


async def test_sec_balance_sheet_does_not_double_count_cash_equivalents() -> None:
    tickers = {"0": {"ticker": "ASTS", "cik_str": 1780312}}
    common = {
        "end": "2026-06-30",
        "accn": "0001193125-26-342550",
        "fy": 2026,
        "fp": "Q2",
        "form": "10-Q",
        "filed": "2026-08-10",
    }
    facts = {
        "facts": {
            "us-gaap": {
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [{**common, "val": 2_288_253_000}]}
                },
                "ShortTermInvestments": {
                    "units": {"USD": [{**common, "val": 2_300_000_000}]}
                },
                "AssetsCurrent": {
                    "units": {"USD": [{**common, "val": 2_493_620_000}]}
                },
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_balance_sheet_statements(
        ["ASTS"]
    )

    assert rows[0].cash_and_equivalents == 2_288_253_000
    assert rows[0].short_term_investments is None


async def test_sec_balance_sheet_keeps_distinct_current_investments() -> None:
    tickers = {"0": {"ticker": "TEST", "cik_str": 1234567}}
    common = {
        "end": "2026-06-30",
        "accn": "0001193125-26-342550",
        "fy": 2026,
        "fp": "Q2",
        "form": "10-Q",
        "filed": "2026-08-10",
    }
    facts = {
        "facts": {
            "us-gaap": {
                "CashAndCashEquivalentsAtCarryingValue": {
                    "units": {"USD": [{**common, "val": 800}]}
                },
                "ShortTermInvestments": {"units": {"USD": [{**common, "val": 300}]}},
                "AssetsCurrent": {"units": {"USD": [{**common, "val": 1_500}]}},
            }
        }
    }

    def transport(url: str) -> object:
        return tickers if url.endswith("company_tickers.json") else facts

    rows = await SecFundamentalsClient(transport=transport).fetch_balance_sheet_statements(
        ["TEST"]
    )

    assert rows[0].short_term_investments == 300
