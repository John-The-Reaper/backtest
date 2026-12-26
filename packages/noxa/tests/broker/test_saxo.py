"""Saxo hors ligne : la session HTTP est remplacée par des réponses écrites ici."""

from __future__ import annotations

import json

import pytest
import requests
from noxa.broker.brokers.saxo_broker import SaxoBroker
from noxa.broker.exceptions import BrokerConnectionError, BrokerError, InvalidOrder, SymbolNotFound
from noxa.broker.models import OrderSide, OrderStatus

TESLA = {"Identifier": 111, "Symbol": "TSLA:xnas"}
ATT = {"Identifier": 222, "Symbol": "T:xnys"}


def saxo(answer):
    """Broker dont chaque requête reçoit `answer(method, path) -> (statut, corps)`."""
    broker = SaxoBroker("jeton", "compte")
    broker.calls = []

    def request(method, url, **kwargs):
        path = url.split("/openapi")[1]
        broker.calls.append((method, path))
        response = requests.Response()
        response.status_code, body = answer(method, path)
        response._content = json.dumps(body).encode()
        return response

    broker._session.request = request
    return broker


def listing(*rows):
    return saxo(lambda method, path: (200, {"Data": list(rows)}))


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_server_error_leaves_the_order_uncertain(status):
    broker = saxo(lambda method, path: (status, {}) if method == "POST" else (200, {"Data": [ATT]}))
    with pytest.raises(BrokerConnectionError):
        broker.place_order("T", OrderSide.BUY, 1)


def test_client_error_is_still_a_refusal():
    broker = saxo(
        lambda method, path: (400, {"Message": "x"}) if method == "POST" else (200, {"Data": [ATT]})
    )
    with pytest.raises(InvalidOrder):
        broker.place_order("T", OrderSide.BUY, 1)


def test_only_the_exact_symbol_is_resolved():
    assert listing(TESLA, ATT)._resolve_uic("T") == 222
    assert listing(TESLA, ATT)._resolve_uic("t:XNYS") == 222
    with pytest.raises(SymbolNotFound):
        listing(TESLA)._resolve_uic("T")


def test_symbol_listed_on_several_exchanges_must_be_precise():
    rows = (ATT, {"Identifier": 333, "Symbol": "T:xtse"})
    with pytest.raises(SymbolNotFound, match="ambigu.*T:xnys"):
        listing(*rows)._resolve_uic("T")
    assert listing(*rows)._resolve_uic("T:xtse") == 333


def test_smart_buy_sends_nothing_when_the_canceled_order_cannot_be_read(monkeypatch):
    monkeypatch.setattr(SaxoBroker, "_CONFIRM_S", 0.02, raising=False)

    def answer(method, path):
        if "instruments" in path:
            return 200, {"Data": [ATT]}
        if "infoprices" in path:
            return 200, {"Quote": {"Bid": 9.99, "Ask": 10.01}}
        return 200, {"OrderId": "1"} if method == "POST" else {"Data": []}

    broker = saxo(answer)
    with pytest.raises(BrokerError, match="inconnu"):
        broker.smart_buy("T", 10, max_wait_s=0.02, steps=1, poll_interval_s=0.005)
    assert [method for method, _ in broker.calls].count("POST") == 1


def test_order_position_and_cancel_go_through_the_instrument_number():
    working = {"OrderId": "9", "Uic": 222, "BuySell": "Sell", "OrderType": "Limit", "Amount": 5}
    held = {"NetPositionBase": {"Uic": 222, "Amount": -5.0}}

    def answer(method, path):
        if "instruments" in path:
            return 200, {"Data": [TESLA, ATT]}
        if "netpositions" in path:
            return 200, {"Data": [{"NetPositionBase": {"Uic": 111, "Amount": 8.0}}, held]}
        if method == "POST":
            return 200, {"OrderId": "9"}
        return 200, {"Data": [{**working, "FilledAmount": 2}]}

    broker = saxo(answer)
    assert broker.place_order("T", OrderSide.SELL, 5).id == "9"
    assert broker.get_position("T").quantity == -5.0
    (order,) = broker.get_open_orders("T")
    assert (order.side, order.filled_quantity) == (OrderSide.SELL, 2.0)
    assert order.status == OrderStatus.PARTIALLY_FILLED
    assert broker.get_open_orders("TSLA") == []
    canceled = broker.cancel_order("9", "T")
    assert (canceled.status, canceled.filled_quantity) == (OrderStatus.CANCELED, 2.0)
