from decimal import Decimal

import pytest
from data_manager.coinbase import (
    CoinbaseAccountClient,
    CoinbaseMarketDataClient,
    CryptoOrderBookUpdate,
    parse_websocket_message,
)


async def test_public_product_book_uses_no_credentials_and_preserves_source_time(monkeypatch):
    import json
    from io import BytesIO
    from urllib.parse import parse_qs, urlparse

    payload = {
        "pricebook": {
            "product_id": "BTC-USD",
            "time": "2026-10-10T10:00:00Z",
            "bids": [],
            "asks": [],
        }
    }
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        assert timeout == 15
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr("data_manager.coinbase.client.urlopen", urlopen)
    result = await CoinbaseMarketDataClient().fetch_product_book("btc-usd")
    assert result == payload
    assert parse_qs(urlparse(calls[0].full_url).query) == {
        "product_id": ["BTC-USD"],
        "limit": ["1"],
    }
    assert not any(
        "key" in name.lower() or "authorization" in name.lower() for name in calls[0].headers
    )


def test_parses_ticker_and_level2_messages() -> None:
    ticker = parse_websocket_message(
        {
            "channel": "ticker",
            "timestamp": "2026-09-01T12:00:00Z",
            "sequence_num": 4,
            "events": [
                {
                    "tickers": [
                        {
                            "product_id": "BTC-USD",
                            "price": "60000",
                            "best_bid": "59999",
                            "best_ask": "60001",
                        }
                    ]
                }
            ],
        }
    )[0]
    assert ticker.product_id == "BTC-USD"
    assert ticker.price == Decimal(60000)

    update = parse_websocket_message(
        {
            "channel": "l2_data",
            "timestamp": "2026-09-01T12:00:00Z",
            "sequence_num": 5,
            "events": [
                {
                    "type": "snapshot",
                    "product_id": "BTC-USD",
                    "updates": [
                        {
                            "side": "bid",
                            "event_time": "1970-01-01T00:00:00Z",
                            "price_level": "59999",
                            "new_quantity": "1.2",
                        }
                    ],
                }
            ],
        }
    )[0]
    assert isinstance(update, CryptoOrderBookUpdate)
    assert update.is_snapshot is True
    assert update.new_quantity == Decimal("1.2")


async def test_account_client_normalizes_sdk_response() -> None:
    class Response:
        def to_dict(self):
            return {
                "accounts": [
                    {
                        "uuid": "1",
                        "name": "BTC Wallet",
                        "currency": "BTC",
                        "available_balance": {"value": "0.5"},
                        "hold": {"value": "0.1"},
                        "active": True,
                        "ready": True,
                        "type": "CRYPTO",
                        "retail_portfolio_id": "p1",
                    }
                ]
            }

    class Client:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get_accounts(self, **kwargs):
            return Response()

    client = CoinbaseAccountClient("name", "private\\nkey", client_factory=Client)
    accounts = await client.list_accounts()
    assert accounts[0].currency == "BTC"
    assert accounts[0].available_balance == Decimal("0.5")


def test_account_client_rejects_non_ecdsa_key_for_official_sdk() -> None:
    with pytest.raises(ValueError, match="requires an ECDSA key"):
        CoinbaseAccountClient("organizations/example/apiKeys/example", "base64-ed25519-key")
