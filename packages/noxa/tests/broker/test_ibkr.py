"""IBKR hors ligne : un faux `IB` dont les statuts n'avancent que pendant `ib.sleep`."""

from __future__ import annotations

import pytest

pytest.importorskip("ib_insync")

from ib_insync import IB, AccountValue, LimitOrder, Position, Stock, Trade
from ib_insync import OrderStatus as IBStatus
from noxa.broker.brokers.ibkr_broker import IBKRBroker
from noxa.broker.exceptions import BrokerError, OrderNotFound
from noxa.broker.models import OrderSide, OrderStatus, OrderType

ENTRIES = {"midprice": {}, "climb": {"outside_rth": True, "steps": 1}}


class FakeIB(IB):
    """Comme le vrai client : sans `sleep`, aucun événement du broker n'est traité."""

    def __init__(self, on_sleep=None, on_cancel=None):
        super().__init__()
        self.sent: list[Trade] = []
        self.on_sleep, self.on_cancel = on_sleep, on_cancel
        self.canceled = False

    def isConnected(self):
        return True

    def qualifyContracts(self, *contracts):
        return list(contracts)

    def reqTickers(self, *contracts):
        class Ticker:
            bid, ask, time = 9.99, 10.01, None

        return [Ticker()]

    def placeOrder(self, contract, order):
        order.orderId, order.clientId = len(self.sent) + 1, 1
        self.sent.append(Trade(contract, order, IBStatus(status="Submitted")))
        return self.sent[-1]

    def cancelOrder(self, order, manualCancelOrderTime=""):
        self.canceled = True

    def reqAllOpenOrders(self):
        return self.sent

    def openTrades(self):
        return self.sent

    def sleep(self, seconds=0.02):
        state = self.sent[0].orderStatus
        update = self.on_cancel if self.canceled else self.on_sleep
        if update is not None:
            state.status, state.filled = update
        return True


@pytest.fixture
def broker(monkeypatch):
    monkeypatch.setenv("IBKR_PORT", "7497")
    monkeypatch.setattr(IBKRBroker, "_CONFIRM_S", 0.02, raising=False)
    return IBKRBroker(client_id=1)


def smart_buy(broker, ib, mode):
    broker._ib = ib
    return broker.smart_buy("AAPL", 10, max_wait_s=0.03, poll_interval_s=0.005, **ENTRIES[mode])


@pytest.mark.parametrize("mode", ENTRIES)
def test_smart_buy_sees_the_fill_and_sends_nothing_more(broker, mode):
    ib = FakeIB(on_sleep=("Filled", 10.0))
    assert smart_buy(broker, ib, mode).filled_quantity == 10
    assert [t.order.totalQuantity for t in ib.sent] == [10]


@pytest.mark.parametrize("mode", ENTRIES)
def test_smart_buy_counts_what_fills_during_the_cancel(broker, mode):
    ib = FakeIB(on_cancel=("Cancelled", 6.0))
    smart_buy(broker, ib, mode)
    assert [t.order.totalQuantity for t in ib.sent] == [10, 4]


@pytest.mark.parametrize("mode", ENTRIES)
def test_smart_buy_stops_when_the_cancel_is_not_confirmed(broker, mode):
    ib = FakeIB(on_cancel=("PendingCancel", 0.0))
    with pytest.raises(BrokerError, match="inconnu"):
        smart_buy(broker, ib, mode)
    assert len(ib.sent) == 1


@pytest.mark.parametrize(
    ("port", "paper"), [("7496", True), ("4001", True), ("7497", False), ("4002", False)]
)
def test_port_of_the_other_kind_of_account_is_refused(monkeypatch, port, paper):
    monkeypatch.setenv("IBKR_PORT", port)
    with pytest.raises(ValueError, match=port):
        IBKRBroker(paper=paper)
    with pytest.raises(ValueError, match=port):
        IBKRBroker(paper=paper, port=int(port))
    assert IBKRBroker(paper=not paper).port == int(port)
    assert IBKRBroker(paper=paper, port=5000).port == 5000  # port personnalisé : rien à vérifier


def foreign_trade(client, order_id, perm):
    """Ordre ouvert par un autre client : même numéro possible, client différent."""
    order = LimitOrder("SELL", 5, 20.0, orderId=order_id, clientId=client, permId=perm)
    return Trade(Stock("MSFT", "SMART", "USD"), order, IBStatus(status="Submitted"))


def test_order_ids_do_not_mix_clients(broker):
    """Après un redémarrage, le numéro 1 peut désigner l'ordre d'un autre client."""
    ib = broker._ib = FakeIB()
    ib.sent.append(foreign_trade(client=77, order_id=2, perm=900))
    mine = broker.place_order("AAPL", OrderSide.BUY, 10, client_order_id="ref")
    assert mine.id == "1-2" and mine.raw["orderRef"] == "ref"
    broker._orders.clear()
    assert broker.get_order("1-2").symbol == "AAPL"
    assert broker.get_order("77-2").symbol == "MSFT"
    with pytest.raises(OrderNotFound):
        broker.get_order("5-2")
    with pytest.raises(BrokerError, match="client 77"):
        broker.cancel_order("77-2")
    assert not ib.canceled
    broker.cancel_order("1-2")
    assert ib.canceled
    ib.sent.append(foreign_trade(client=0, order_id=0, perm=901))
    assert broker.get_open_orders("MSFT")[-1].id == "perm-901"


def test_orders_positions_and_balances_are_normalized(broker):
    ib = broker._ib = FakeIB()
    limit = broker.place_order("AAPL", OrderSide.SELL, 3, OrderType.LIMIT, price=12.5)
    assert (limit.side, limit.type, limit.price) == (OrderSide.SELL, OrderType.LIMIT, 12.5)
    market = broker.place_order("AAPL", OrderSide.BUY, 3)
    assert (market.type, market.price, market.status) == (OrderType.MARKET, None, OrderStatus.NEW)
    ib.sent[1].orderStatus.filled = 1.0
    assert broker.get_order(market.id).status == OrderStatus.PARTIALLY_FILLED
    ib.positions = lambda: [Position("U1", Stock("AAPL", "SMART", "USD"), -4.0, 11.0)]
    assert broker.get_position("AAPL").quantity == -4.0
    assert broker.get_position("MSFT").quantity == 0.0
    ib.accountSummary = lambda: [
        AccountValue("U1", "TotalCashValue", "100", "USD", ""),
        AccountValue("U1", "AvailableFunds", "60", "USD", ""),
    ]
    (balance,) = broker.get_balance()
    assert (balance.currency, balance.total, balance.free) == ("USD", 100.0, 60.0)
