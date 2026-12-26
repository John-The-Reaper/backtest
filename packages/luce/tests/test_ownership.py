from datetime import date

import pandas as pd
from data_manager.ownership import YahooOwnershipClient
from data_manager.sec import parse_ownership_document


class FakeTicker:
    def get_major_holders(self):
        return pd.DataFrame({"Breakdown": ["insidersPercentHeld", "institutionsCount"], "Value": [0.12, 42]})

    def get_institutional_holders(self):
        return pd.DataFrame([{"Date Reported": date(2026, 6, 30), "Holder": "Alpha Capital", "pctHeld": 0.08, "Shares": 800, "Value": 1000, "pctChange": 0.1}])

    def get_info(self):
        return {"dateShortInterest": 1786665600, "sharesShort": 100, "sharesShortPriorMonth": 80, "shortPercentOfFloat": 0.2, "shortRatio": 2.5}


def test_yahoo_ownership_normalizes_all_sections() -> None:
    import asyncio

    ownership, institutions, short = asyncio.run(
        YahooOwnershipClient(ticker_factory=lambda _: FakeTicker()).fetch(("abc",))
    )
    assert ownership[0].symbol == "ABC"
    assert ownership[0].institutions_count == 42
    assert institutions[0].holder == "Alpha Capital"
    assert short[0].shares_short == 100
    assert short[0].days_to_cover == 2.5


def test_sec_form4_parser_keeps_transaction_semantics() -> None:
    xml = """<ownershipDocument><aff10b5One>true</aff10b5One><issuer><issuerTradingSymbol>ABC</issuerTradingSymbol></issuer><reportingOwner><reportingOwnerId><rptOwnerName>Jane Doe</rptOwnerName></reportingOwnerId><reportingOwnerRelationship><isDirector>true</isDirector><isOfficer>false</isOfficer><isTenPercentOwner>false</isTenPercentOwner><isOther>false</isOther></reportingOwnerRelationship></reportingOwner><nonDerivativeTable><nonDerivativeTransaction><securityTitle><value>Common stock</value></securityTitle><transactionDate><value>2026-09-01</value></transactionDate><transactionCoding><transactionCode>P</transactionCode></transactionCoding><transactionAmounts><transactionShares><value>100</value></transactionShares><transactionPricePerShare><value>12.5</value></transactionPricePerShare><transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode></transactionAmounts><postTransactionAmounts><sharesOwnedFollowingTransaction><value>500</value></sharesOwnedFollowingTransaction></postTransactionAmounts><ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature></nonDerivativeTransaction></nonDerivativeTable></ownershipDocument>"""
    parsed = parse_ownership_document(xml, symbol="ABC", accession="1", filing_date=date(2026, 9, 2), source_url="https://sec.test/1")
    assert parsed is not None
    _, rows, _ = parsed
    assert len(rows) == 1
    assert rows[0].owner_role == "Director"
    assert rows[0].transaction_code == "P"
    assert rows[0].transaction_value == 1250
    assert rows[0].is_10b5_1 is True
