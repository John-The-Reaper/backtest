"""Binance hors ligne : les réponses de l'API passent par le vrai décodage de ccxt."""

from __future__ import annotations

import ccxt
import pytest
from noxa.broker.brokers.binance_broker import BinanceBroker
from noxa.broker.exceptions import (
    AuthError,
    BrokerConnectionError,
    BrokerError,
    InsufficientFunds,
    InvalidOrder,
    OrderNotFound,
    RateLimited,
    SymbolNotFound,
)
from noxa.broker.models import OrderSide, OrderStatus, OrderType

SYMBOL = "BTC/USDT"
RAW = {
    "symbol": "BTCUSDT",
    "orderId": 7,
    "clientOrderId": "ref",
    "price": "90",
    "origQty": "2",
    "executedQty": "0",
    "cummulativeQuoteQty": "0",
    "status": "NEW",
    "timeInForce": "GTC",
    "type": "LIMIT",
    "side": "BUY",
    "time": 1_700_000_000_000,
    "updateTime": 1_700_000_000_000,
}


@pytest.fixture
def broker():
    broker = BinanceBroker("cle", "secret")
    market = broker._exchange.safe_market_structure(
        {"id": "BTCUSDT", "symbol": SYMBOL, "base": "BTC", "quote": "USDT", "spot": True}
        | {"type": "spot", "active": True, "contract": False}
    )
    broker._exchange.set_markets([market])
    return broker


def reply(broker, method, **changes):
    order = broker._exchange.parse_order({**RAW, **changes}, broker._exchange.market(SYMBOL))
    setattr(broker._exchange, method, lambda *args, **kwargs: order)


def test_paper_mode_uses_the_test_network():
    paper, real = BinanceBroker("cle", "secret"), BinanceBroker("cle", "secret", paper=False)
    assert "testnet" in paper._exchange.urls["api"]["private"]
    assert "testnet" not in real._exchange.urls["api"]["private"]


@pytest.mark.parametrize(
    ("changes", "status", "filled"),
    [
        ({}, OrderStatus.NEW, 0.0),
        ({"status": "FILLED", "executedQty": "2"}, OrderStatus.FILLED, 2.0),
        ({"status": "CANCELED", "executedQty": "0.5"}, OrderStatus.CANCELED, 0.5),
        ({"status": "REJECTED"}, OrderStatus.REJECTED, 0.0),
        ({"status": "EXPIRED", "executedQty": "1"}, OrderStatus.EXPIRED, 1.0),
    ],
)
def test_order_states(broker, changes, status, filled):
    reply(broker, "fetch_order", **changes)
    order = broker.get_order("7", SYMBOL)
    assert (order.status, order.filled_quantity) == (status, filled)
    assert (order.id, order.client_order_id, order.symbol) == ("7", "ref", SYMBOL)


def test_a_stop_order_placed_by_hand_is_read(broker):
    order = {**RAW, "type": "STOP_LOSS_LIMIT", "side": "SELL", "stopPrice": "91"}
    parsed = broker._exchange.parse_order(order, broker._exchange.market(SYMBOL))
    broker._exchange.fetch_open_orders = lambda symbol: [parsed]
    (found,) = broker.get_open_orders(SYMBOL)
    assert (found.side, found.type) == (OrderSide.SELL, OrderType.LIMIT)


def test_order_is_sent_with_its_client_id(broker):
    sent = []
    parsed = broker._exchange.parse_order(RAW, broker._exchange.market(SYMBOL))
    broker._exchange.create_order = lambda *args: sent.append(args) or parsed
    broker.place_order(SYMBOL, OrderSide.BUY, 2, OrderType.LIMIT, 90, client_order_id="ref")
    assert sent == [(SYMBOL, "limit", "buy", 2, 90, {"newClientOrderId": "ref"})]
    with pytest.raises(InvalidOrder):
        broker.place_order(SYMBOL, OrderSide.BUY, 2, OrderType.LIMIT)
    assert len(sent) == 1


def test_position_and_balance(broker):
    broker._exchange.fetch_balance = lambda: {
        "free": {"BTC": 1.0, "USDT": 5.0, "ETH": 0.0},
        "used": {"BTC": 0.5},
        "total": {"BTC": 1.5, "USDT": 5.0, "ETH": 0.0},
    }
    assert broker.get_position(SYMBOL).quantity == 1.5
    assert broker.get_position("ETH/USDT").quantity == 0.0
    assert [(b.currency, b.total) for b in broker.get_balance()] == [("BTC", 1.5), ("USDT", 5.0)]


@pytest.mark.parametrize(
    ("native", "expected"),
    [
        (ccxt.AuthenticationError, AuthError),
        (ccxt.InsufficientFunds, InsufficientFunds),
        (ccxt.OrderNotFound, OrderNotFound),
        (ccxt.BadSymbol, SymbolNotFound),
        (ccxt.InvalidOrder, InvalidOrder),
        (ccxt.RateLimitExceeded, RateLimited),
        # l'ordre est peut-être arrivé : surtout pas un refus
        (ccxt.RequestTimeout, BrokerConnectionError),
        (ccxt.ExchangeNotAvailable, BrokerConnectionError),
        (ccxt.ExchangeError, BrokerError),
    ],
)
def test_errors_keep_their_meaning(broker, native, expected):
    def fail(*args):
        raise native("x")

    broker._exchange.create_order = fail
    with pytest.raises(BrokerError) as caught:
        broker.place_order(SYMBOL, OrderSide.BUY, 1)
    assert type(caught.value) is expected
