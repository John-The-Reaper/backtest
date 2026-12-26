from datetime import UTC, datetime

from data_manager.quotes import YahooGlobalQuoteClient


class FakeTicker:
    def get_info(self) -> dict[str, object]:
        return {
            "bid": 99.5,
            "ask": 100.0,
            "bidSize": 12,
            "askSize": 8,
            "exchange": "NMS",
            "regularMarketTime": 1_788_278_400,
        }


class EmptyTicker:
    def get_info(self) -> dict[str, object]:
        return {"bid": 0, "ask": 0, "regularMarketTime": 1_788_278_400}


async def test_yahoo_global_quote_keeps_provider_timestamp() -> None:
    client = YahooGlobalQuoteClient(ticker_factory=lambda _: FakeTicker())
    quote = await client.fetch("nvda")

    assert quote is not None
    assert quote.symbol == "NVDA"
    assert quote.bid == 99.5
    assert quote.ask == 100
    assert quote.observed_at == datetime.fromtimestamp(1_788_278_400, UTC)


async def test_yahoo_global_quote_rejects_zero_market() -> None:
    client = YahooGlobalQuoteClient(ticker_factory=lambda _: EmptyTicker())

    assert await client.fetch("NVDA") is None
