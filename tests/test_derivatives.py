import pytest
from data_manager.derivatives import PerpetualMarketDataClient


def payload(url: str):
    if "binance.com/fapi/v1/premiumIndex" in url:
        return {
            "markPrice": "100",
            "lastFundingRate": "0.0001",
            "nextFundingTime": 1_800_000_000_000,
            "time": 1_799_999_000_000,
        }
    if "binance.com/fapi/v1/openInterest" in url:
        return {"openInterest": "10"}
    if "bybit.com" in url:
        return {
            "time": 1_799_999_000_000,
            "result": {
                "list": [{
                    "markPrice": "100",
                    "openInterest": "20",
                    "openInterestValue": "2000",
                    "fundingRate": "0.0002",
                    "fundingIntervalHour": "4",
                    "nextFundingTime": "1800000000000",
                }]
            },
        }
    if "open-interest" in url:
        return {"data": [{"oiCcy": "30", "oiUsd": "3000", "ts": "1799999000000"}]}
    if "funding-rate" in url:
        return {"data": [{
            "fundingRate": "-0.0001",
            "fundingTime": "1800000000000",
            "nextFundingTime": "1800028800000",
        }]}
    if "mark-price" in url:
        return {"data": [{"markPx": "100"}]}
    raise AssertionError(url)


@pytest.mark.asyncio
async def test_normalizes_and_weights_perpetual_venues() -> None:
    snapshot = await PerpetualMarketDataClient(fetcher=payload).fetch("btc")

    assert snapshot.asset == "BTC"
    assert snapshot.total_open_interest_usd == 6000
    assert [row.exchange for row in snapshot.venues] == ["Binance", "Bybit", "OKX"]
    assert snapshot.venues[0].funding_rate_8h == pytest.approx(0.0001)
    assert snapshot.venues[1].funding_rate_8h == pytest.approx(0.0004)
    assert snapshot.venues[2].funding_rate_8h == pytest.approx(-0.0001)
    assert snapshot.weighted_funding_rate_8h == pytest.approx(0.0001)
    assert snapshot.unavailable_exchanges == ()


@pytest.mark.asyncio
async def test_keeps_available_venues_when_one_exchange_fails() -> None:
    def partly_unavailable(url: str):
        if "bybit.com" in url:
            raise TimeoutError("venue unavailable")
        return payload(url)

    snapshot = await PerpetualMarketDataClient(fetcher=partly_unavailable).fetch("ETH")

    assert [row.exchange for row in snapshot.venues] == ["Binance", "OKX"]
    assert snapshot.unavailable_exchanges == ("Bybit",)
