from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest
from data_manager.options.crypto import CryptoOptionsError, DeribitOptionsClient
from data_manager.options.crypto_microstructure import (
    DeribitOptionsMicrostructureClient,
    normalize_book,
    normalize_trades,
)
from test_crypto_options import metadata

NOW = datetime(2026, 10, 22, 10, tzinfo=UTC)


def contract():
    return DeribitOptionsClient(
        fetcher=lambda _: {"jsonrpc": "2.0", "result": [metadata()]}, clock=lambda: NOW
    ).discover("BTC")[0]


def trade():
    return {
        "instrument_name": metadata()["instrument_name"],
        "trade_id": "1",
        "trade_seq": 1,
        "timestamp": int(NOW.timestamp() * 1000),
        "direction": "sell",
        "amount": 0.1,
        "price": 0.02,
        "index_price": 80000,
        "iv": 50,
    }


def book():
    return {
        "instrument_name": metadata()["instrument_name"],
        "timestamp": int(NOW.timestamp() * 1000),
        "change_id": 10,
        "bids": [[0.01, 1], [0.009, 2]],
        "asks": [[0.02, 1], [0.021, 2]],
    }


def test_taker_units_iv_timestamps_and_dedup_not_dealer_gex():
    raw = trade()
    out = normalize_trades(
        contract(), {"trades": [raw, deepcopy(raw)], "has_more": True}, fetched_at=NOW, count=2
    )
    assert len(out["trades"]) == 1 and out["duplicate_count"] == 1
    t = out["trades"][0]
    assert t["amount_base"] == 0.1 and t["price_native"] == 0.02 and t["iv"] == 0.5
    assert t["taker_direction"] == "sell" and t["premium_currency"] == "BTC"
    assert out["has_more"] is True and out["gex_order_flow"] is None
    assert out["coverage"] != "complete"


@pytest.mark.parametrize(
    "change",
    [
        {"direction": "unknown"},
        {"amount": float("nan")},
        {"price": -1},
        {"instrument_name": "BTC-PERPETUAL"},
        {"trade_seq": True},
        {"timestamp": int((NOW + timedelta(seconds=30)).timestamp() * 1000)},
    ],
)
def test_invalid_trade_does_not_become_zero_or_unknown_aggressor(change):
    with pytest.raises(CryptoOptionsError):
        normalize_trades(
            contract(), {"trades": [trade() | change], "has_more": False}, fetched_at=NOW, count=1
        )


def test_conflicting_id_or_sequence_and_truncation_are_errors():
    raw = trade()
    for other in [raw | {"amount": 2}, raw | {"trade_id": "2"}]:
        with pytest.raises(CryptoOptionsError):
            normalize_trades(
                contract(), {"trades": [raw, other], "has_more": False}, fetched_at=NOW, count=2
            )
    with pytest.raises(CryptoOptionsError):
        normalize_trades(
            contract(), {"trades": [raw, raw], "has_more": False}, fetched_at=NOW, count=1
        )


def test_book_snapshot_depth_identity_ordering_and_staleness():
    out = normalize_book(contract(), book(), fetched_at=NOW, depth=5)
    assert out["snapshot_only"] and out["amount_unit"] == "BTC" and out["price_currency"] == "BTC"
    assert out["change_id"] == 10 and out["quality"] == "current"
    assert (
        normalize_book(contract(), book(), fetched_at=NOW + timedelta(minutes=3), depth=5)[
            "quality"
        ]
        == "stale"
    )
    empty = book() | {"bids": [], "asks": []}
    assert normalize_book(contract(), empty, fetched_at=NOW, depth=5)["bids"] == []
    for changes in [
        {"bids": [[0.009, 1], [0.01, 2]]},
        {"bids": [[0.01, 0]]},
        {"change_id": True},
        {"instrument_name": "ETH-PERPETUAL"},
    ]:
        with pytest.raises(CryptoOptionsError):
            normalize_book(contract(), book() | changes, fetched_at=NOW, depth=5)
    crossed = normalize_book(contract(), book() | {"bids": [[0.03, 1]]}, fetched_at=NOW, depth=5)
    assert crossed["quality"] == "crossed"


def test_client_is_bounded_and_uses_existing_public_transport():
    calls = []

    def fetch(url):
        calls.append(url)
        return {
            "jsonrpc": "2.0",
            "result": {"trades": [], "has_more": False} if "trades" in url else book(),
        }

    client = DeribitOptionsMicrostructureClient(fetcher=fetch, clock=lambda: NOW)
    c = contract()
    assert client.trades(c, count=10)["trades"] == []
    assert client.book(c, depth=5)["change_id"] == 10
    assert len(calls) == 2 and all("/api/v2/public/" in url for url in calls)
    for kwargs in [{"count": 0}, {"count": 1001}]:
        with pytest.raises(ValueError):
            client.trades(c, **kwargs)
    with pytest.raises(ValueError):
        client.book(c, depth=1000)
