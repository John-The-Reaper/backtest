from datetime import UTC, date, datetime
from types import SimpleNamespace

from data_manager.ibkr import IBKRDataClient, IBKRSettings, OptionChainSelection


class FakeIB:
    def __init__(self) -> None:
        self.cancelled = []
        self.next_con_id = 1000

    def isConnected(self) -> bool:
        return True

    async def qualifyContractsAsync(self, *contracts):
        results = []
        for contract in contracts:
            if contract.secType == "OPT" and contract.strike == 95 and contract.right == "C":
                results.append(None)
                continue
            if not contract.conId:
                self.next_con_id += 1
                contract.conId = self.next_con_id
            if getattr(contract, "secId", "") == "IE00B5BMR087":
                contract.symbol = "CSPX"
                contract.currency = "USD"
                contract.exchange = "SMART"
            contract.localSymbol = contract.localSymbol or f"{contract.symbol}-{contract.conId}"
            contract.tradingClass = contract.tradingClass or contract.symbol
            if contract.secType == "STK":
                contract.primaryExchange = "NASDAQ"
            results.append(contract)
        return results

    async def reqContractDetailsAsync(self, contract):
        if getattr(contract, "secId", "") != "IE00B5BMR087":
            return []
        resolved = SimpleNamespace(
            conId=76023663,
            symbol="CSPX",
            localSymbol="CSPX",
            secType="STK",
            exchange="SMART",
            primaryExchange="LSEETF",
            currency="USD",
            tradingClass="EUET",
        )
        return [SimpleNamespace(contract=resolved)]

    async def reqHistoricalDataAsync(self, contract, **kwargs):
        return [
            SimpleNamespace(
                date=date(2026, 8, 28),
                open=100.0,
                high=102.0,
                low=99.0,
                close=101.0,
                volume=1234,
            )
        ]

    async def reqSecDefOptParamsAsync(self, symbol, exchange, sec_type, con_id):
        return [
            SimpleNamespace(
                exchange="SMART",
                underlyingConId=con_id,
                tradingClass=symbol,
                multiplier="100",
                expirations={"20270917"},
                strikes={95.0, 100.0, 105.0},
            )
        ]

    def reqMktData(self, contract, generic_ticks, snapshot, regulatory_snapshot):
        common = {
            "time": datetime(2026, 8, 31, 10, tzinfo=UTC),
            "bid": 99.0 if contract.secType == "STK" else 4.1,
            "ask": 101.0 if contract.secType == "STK" else 4.2,
            "last": 100.0 if contract.secType == "STK" else 4.15,
            "bidSize": 10,
            "askSize": 11,
            "lastSize": 1,
            "volume": 500,
            "marketDataType": 1,
        }
        if contract.secType == "OPT":
            common.update(
                callVolume=80,
                putVolume=70,
                callOpenInterest=120,
                putOpenInterest=110,
                modelGreeks=SimpleNamespace(
                    impliedVol=0.4,
                    delta=0.5,
                    gamma=0.02,
                    theta=-0.1,
                    vega=0.15,
                    optPrice=4.16,
                    undPrice=100.0,
                ),
            )
        return SimpleNamespace(**common)

    def cancelMktData(self, contract) -> None:
        self.cancelled.append(contract)


async def test_collect_option_chain_end_to_end_with_fake_ib() -> None:
    fake = FakeIB()
    settings = IBKRSettings(snapshot_wait=0.001, batch_size=4)
    client = IBKRDataClient(settings, ib=fake)

    result = await client.collect_option_chain(
        "NVDA",
        selection=OptionChainSelection(max_expiries=1, strike_range_pct=0.05),
    )

    assert result.symbol == "NVDA"
    assert result.underlying.reference_price == 100
    assert len(result.options) == 5
    assert result.completeness["gamma"] == 1
    assert result.completeness["open_interest"] == 1
    assert len(fake.cancelled) == 6


async def test_resolve_isin_and_load_daily_history() -> None:
    client = IBKRDataClient(IBKRSettings(snapshot_wait=0.001), ib=FakeIB())

    instrument = await client.resolve_isin("IE00B5BMR087", preferred_symbol="CSPX")
    bars = await client.get_historical_bars(instrument)

    assert instrument.symbol == "CSPX"
    assert instrument.con_id > 0
    assert bars[0].timestamp == datetime(2026, 8, 28, tzinfo=UTC)
    assert bars[0].close == 101


async def test_snapshot_underlyings_batches_one_wait_window() -> None:
    fake = FakeIB()
    client = IBKRDataClient(
        IBKRSettings(snapshot_wait=0.001, batch_size=10),
        ib=fake,
    )
    first = await client.resolve_stock("NVDA")
    second = await client.resolve_stock("MSFT")

    quotes = await client.snapshot_underlyings((first, second))

    assert [quote.instrument.symbol for quote in quotes] == ["NVDA", "MSFT"]
    assert all(quote.reference_price == 100 for quote in quotes)
    assert len(fake.cancelled) == 2
