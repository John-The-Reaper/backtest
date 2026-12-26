"""Broker papier : l'interface de `broker.Broker`, exécutée en mémoire sur des barres.

Il sert à faire tourner une stratégie exactement comme en réel (`LiveRunner` ne voit que
l'interface `Broker`) sans rien envoyer à une plateforme. Un ordre placé à la clôture
d'une barre est servi à la barre suivante, quand `on_bar` lui donne ses prix :

- au marché : à l'ouverture, glissement défavorable et frais proportionnels ;
- limite : à l'ouverture si elle est déjà au-delà du prix, sinon au prix limite si la
  barre le touche (frais proportionnels, sans glissement).

Un achat est rogné au cash disponible, frais compris. La vente à découvert est permise
si `allow_short`. Les frais sont débités du cash et notés dans `Order.raw["fee"]`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from noxa.broker.base import Broker
from noxa.broker.exceptions import InvalidOrder, OrderNotFound
from noxa.broker.models import Balance, Order, OrderSide, OrderStatus, OrderType, Position, Quote

_OPEN = (OrderStatus.NEW, OrderStatus.PARTIALLY_FILLED)


@dataclass
class _Bar:
    time_ms: int
    open: float
    high: float
    low: float
    close: float


class PaperBroker(Broker):
    """Broker simulé en mémoire, alimenté barre par barre par `on_bar`."""

    name = "paper"
    paper = True

    def __init__(
        self,
        cash: float,
        *,
        fees: float = 0.001,
        slippage: float = 0.0005,
        currency: str = "USD",
        allow_short: bool = True,
    ) -> None:
        if cash <= 0:
            raise ValueError("cash doit être > 0")
        self.cash = float(cash)
        self.fees = float(fees)
        self.slippage = float(slippage)
        self.currency = currency
        self.allow_short = allow_short
        self.positions: dict[str, float] = {}
        self.entry: dict[str, float] = {}
        self.orders: dict[str, Order] = {}
        self.fills: list[dict] = []
        self._last: dict[str, _Bar] = {}
        self._ids = itertools.count(1)

    # ---- marché ---------------------------------------------------------------
    def on_bar(self, time_ms: int, bars: dict[str, tuple[float, float, float, float]]) -> None:
        """Nouvelle barre `(open, high, low, close)` par symbole : sert les ordres ouverts.

        Les ventes passent avant les achats, pour que le cash qu'elles libèrent serve.
        """
        quoted = {}
        for symbol, (open_, high, low, close) in bars.items():
            if not np.isfinite(close):
                continue
            bar = _Bar(time_ms, float(open_), float(high), float(low), float(close))
            if not np.isfinite(bar.open):
                bar.open = bar.close
            if not np.isfinite(bar.high):
                bar.high = max(bar.open, bar.close)
            if not np.isfinite(bar.low):
                bar.low = min(bar.open, bar.close)
            quoted[symbol] = bar
        waiting = [o for o in self.get_open_orders() if o.symbol in quoted]
        for order in sorted(waiting, key=lambda o: o.side == OrderSide.BUY):
            self._try_fill(order, quoted[order.symbol])
        self._last.update(quoted)

    def _try_fill(self, order: Order, bar: _Bar) -> None:
        buy = order.side == OrderSide.BUY
        if order.type == OrderType.MARKET:
            price = bar.open * (1 + self.slippage) if buy else bar.open * (1 - self.slippage)
        elif order.type == OrderType.LIMIT:
            limit = float(order.price)
            if buy and bar.open <= limit or not buy and bar.open >= limit:
                price = bar.open
            elif buy and bar.low <= limit or not buy and bar.high >= limit:
                price = limit
            else:
                return
        else:
            raise InvalidOrder(f"type d'ordre non simulé : {order.type}")
        quantity = order.quantity - order.filled_quantity
        held = self.positions.get(order.symbol, 0.0)
        if buy:
            covered = max(-held, 0.0)  # rachat d'un short : toujours possible
            room = max(self.cash, 0.0) / (price * (1 + self.fees))
            quantity = min(quantity, covered + room)
        elif not self.allow_short:
            quantity = min(quantity, max(held, 0.0))
        if quantity <= 1e-12:
            order.status = OrderStatus.CANCELED
            return
        fee = quantity * price * self.fees
        sign = 1.0 if buy else -1.0
        self.cash -= sign * quantity * price + fee
        self._move(order.symbol, sign * quantity, price)
        done = order.filled_quantity + quantity
        order.avg_fill_price = (
            (order.avg_fill_price or 0.0) * order.filled_quantity + price * quantity
        ) / done
        order.filled_quantity = done
        order.raw["fee"] = order.raw.get("fee", 0.0) + fee
        order.raw["filled_at"] = bar.time_ms
        order.status = (
            OrderStatus.FILLED if done >= order.quantity - 1e-12 else OrderStatus.CANCELED
        )
        self.fills.append(
            {
                "time": bar.time_ms,
                "order_id": order.id,
                "symbol": order.symbol,
                "quantity": sign * quantity,
                "price": price,
                "fee": fee,
            }
        )

    def _move(self, symbol: str, delta: float, price: float) -> None:
        held = self.positions.get(symbol, 0.0)
        after = held + delta
        if abs(after) < 1e-12:
            self.positions.pop(symbol, None)
            self.entry.pop(symbol, None)
            return
        if held == 0.0 or (held > 0) != (after > 0):
            self.entry[symbol] = price
        elif abs(after) > abs(held):
            self.entry[symbol] = (abs(held) * self.entry[symbol] + abs(delta) * price) / abs(after)
        self.positions[symbol] = after

    def equity(self) -> float:
        """Cash plus positions valorisées à la dernière clôture."""
        return self.cash + sum(q * self._last[s].close for s, q in self.positions.items())

    # ---- interface Broker -----------------------------------------------------
    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        client_order_id: str | None = None,
        outside_rth: bool = False,
    ) -> Order:
        if quantity <= 0:
            raise InvalidOrder("quantity doit être > 0")
        if order_type == OrderType.LIMIT and price is None:
            raise InvalidOrder("un ordre limite demande un prix")
        order = Order(
            id=str(next(self._ids)),
            symbol=symbol,
            side=OrderSide(side),
            type=OrderType(order_type),
            quantity=float(quantity),
            filled_quantity=0.0,
            price=price,
            avg_fill_price=None,
            status=OrderStatus.NEW,
            created_at=self._last[symbol].time_ms if symbol in self._last else 0,
            client_order_id=client_order_id,
        )
        self.orders[order.id] = order
        return order

    def cancel_order(self, order_id: str, symbol: str | None = None) -> Order:
        order = self.get_order(order_id)
        if order.status in _OPEN:
            order.status = OrderStatus.CANCELED
        return order

    def get_order(self, order_id: str, symbol: str | None = None) -> Order:
        try:
            return self.orders[order_id]
        except KeyError:
            raise OrderNotFound(order_id) from None

    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        return [
            o
            for o in self.orders.values()
            if o.status in _OPEN and (symbol is None or o.symbol == symbol)
        ]

    def get_position(self, symbol: str) -> Position:
        return Position(symbol, self.positions.get(symbol, 0.0), self.entry.get(symbol))

    def get_balance(self) -> list[Balance]:
        return [Balance(self.currency, self.cash, 0.0, self.cash)]

    def get_quote(self, symbol: str) -> Quote:
        bar = self._last[symbol]
        return Quote(symbol, bar.close, bar.close, bar.time_ms)
