from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from data_manager.quote_comparison import (
    BidAskQuote,
    coinbase_quote,
    compare_quotes,
    etoro_quote,
    sample_quotes,
)

NOW = datetime(2026, 10, 10, 12, tzinfo=UTC)


def quote(venue, bid, ask, *, age=0, currency="USD"):
    return BidAskQuote(
        venue, "BTC", currency, Decimal(bid), Decimal(ask), NOW - timedelta(seconds=age), NOW
    )


def test_both_directions_and_fees_can_reverse_positive_gross():
    result = compare_quotes(
        quote("etoro", "99", "100"),
        quote("coinbase", "101", "102"),
        now=NOW,
        etoro_fee_bps=Decimal(100),
        coinbase_fee_bps=Decimal(60),
    )
    a, b = result["routes"]
    assert Decimal(a["gross_bps"]) == 100
    expected = (Decimal("100.394") / Decimal(101) - 1) * 10000
    assert Decimal(a["net_bps"]) == expected
    assert Decimal(b["gross_bps"]) < 0
    assert not a["positive_net_estimate"]
    assert result["executable"] is False


def test_unknown_fees_not_silently_zero():
    result = compare_quotes(quote("etoro", "99", "100"), quote("coinbase", "101", "102"), now=NOW)
    assert result["routes"][0]["net_bps"] is None
    assert not result["routes"][0]["positive_net_estimate"]


@pytest.mark.parametrize(
    "age,issue", [(10, "stale"), (3, "timestamp_skew"), (-3, "future_timestamp")]
)
def test_invalid_timing_never_yields_positive_estimate(age, issue):
    result = compare_quotes(
        quote("etoro", "99", "100", age=age),
        quote("coinbase", "101", "102"),
        now=NOW,
        etoro_fee_bps=Decimal(0),
        coinbase_fee_bps=Decimal(0),
    )
    assert issue in result["issues"]
    assert result["status"] == "invalid"
    assert not result["routes"][0]["positive_net_estimate"]


def test_currency_mismatch_rejected():
    with pytest.raises(ValueError, match="same asset"):
        compare_quotes(
            quote("etoro", "99", "100"), quote("coinbase", "101", "102", currency="USDC"), now=NOW
        )


@pytest.mark.parametrize(
    "bid,ask", [("NaN", "100"), ("0", "100"), ("101", "100"), ("99", "Infinity")]
)
def test_invalid_prices_rejected(bid, ask):
    with pytest.raises(ValueError):
        quote("etoro", bid, ask)


def test_source_timestamp_required_and_etoro_fx_rejected():
    row = {"bid": 99, "ask": 100, "conversionRateBid": 1, "conversionRateAsk": 1}
    with pytest.raises(ValueError, match="timestamp"):
        etoro_quote("BTC", row, NOW)
    row.update(date=NOW.isoformat(), conversionRateBid=2)
    with pytest.raises(ValueError, match="currency conversion"):
        etoro_quote("BTC", row, NOW)


def test_coinbase_product_depth_and_best_prices():
    payload = {
        "pricebook": {
            "product_id": "BTC-USD",
            "time": NOW.isoformat(),
            "bids": [{"price": "98", "size": "1"}, {"price": "99", "size": "2"}],
            "asks": [{"price": "102", "size": "3"}, {"price": "100", "size": "4"}],
        }
    }
    result = coinbase_quote("BTC", payload, NOW)
    assert (result.bid, result.ask, result.bid_size, result.ask_size) == (99, 100, 2, 4)
    with pytest.raises(ValueError, match="mismatch"):
        coinbase_quote("ETH", payload, NOW)
    payload["pricebook"]["bids"] = []
    with pytest.raises(ValueError, match="Invalid Coinbase"):
        coinbase_quote("BTC", payload, NOW)


async def test_remote_error_is_explicit_not_empty_success():
    class Provider:
        def get_rates(self, symbols):
            raise RuntimeError("remote failure")

    class Client:
        async def fetch_product_book(self, product):
            return {}

    results = await sample_quotes(Provider(), Client())
    assert len(results) == 2
    assert all(row["status"] == "error" and "eToro" in row["error"] for row in results)
