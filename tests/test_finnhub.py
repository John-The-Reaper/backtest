from data_manager.finnhub import FinnhubClient


async def test_finnhub_normalizes_calendar_and_recommendations() -> None:
    def transport(url: str) -> object:
        if "calendar/earnings" in url:
            return {
                "earningsCalendar": [
                    {
                        "date": "2026-11-09",
                        "epsActual": None,
                        "epsEstimate": -0.44,
                        "revenueActual": None,
                        "revenueEstimate": 46_500_000,
                    }
                ]
            }
        return [
            {
                "period": "2026-09-01",
                "strongBuy": 1,
                "buy": 4,
                "hold": 7,
                "sell": 1,
                "strongSell": 1,
            }
        ]

    client = FinnhubClient("test-key", transport=transport)

    earnings = await client.fetch_earnings("asts")
    consensus = await client.fetch_analyst_consensus("asts")

    assert earnings[0].symbol == "ASTS"
    assert earnings[0].eps_estimated == -0.44
    assert "finnhub.io" in earnings[0].source_url
    assert consensus is not None
    assert consensus.hold == 7
    assert consensus.consensus == "Hold"
