"""Pont entre une stratégie et un broker : le même code en simulation, en papier et en réel.

`LiveRunner.step(data)` reçoit l'historique jusqu'à la dernière barre CLÔTURÉE, appelle
`strategy.generate` comme le fait `run_backtest`, lit la dernière ligne (ce qui est connu
à cette clôture) et en déduit les ordres au marché qui amènent les positions du broker
vers la cible. Les ordres partent à la clôture et sont servis à la barre suivante : c'est
l'hypothèse `execution="next_open"` du moteur, la seule que le runner accepte.

Règles de dimensionnement, les mêmes que le moteur :

- `Signals`, `portfolio="independent"` : un sous-compte virtuel de `init_cash` par actif,
  tenu par le runner à partir des exécutions ; une entrée engage tout son cash, une
  position du même sens n'est pas rééquilibrée ;
- `Signals` en compte partagé et `Weights` : poids cible en fraction du capital du compte,
  émis seulement quand il change (comme `kernel.target_orders`).

`Orders` et `OrderRule` ne sont pas pris en charge. Par défaut `send=False` : le runner
calcule et journalise les ordres sans les placer. Avec un broker réel, `send=True` envoie
de vrais ordres : c'est une décision à prendre explicitement, hors de ce module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from broker.base import Broker
from broker.models import OrderSide, OrderStatus

from ..data import MarketData
from ..simulation.engine import BacktestConfig
from ..strategy import Signals, Strategy, Weights, signals_to_positions


@dataclass
class PlannedOrder:
    """Ordre décidé à la clôture d'une barre."""

    time: pd.Timestamp
    symbol: str
    side: OrderSide
    quantity: float
    reference_price: float
    target: float
    sent: bool = False
    order_id: str | None = None


@dataclass
class _Account:
    cash: float
    units: float = 0.0


@dataclass
class LiveRunner:
    """Fait tourner `strategy` barre par barre contre un `Broker` (papier ou réel)."""

    strategy: Strategy
    broker: Broker
    config: BacktestConfig = field(default_factory=BacktestConfig)
    send: bool = False
    min_quantity: float = 1e-8
    quote_currency: str | None = None
    journal: list[PlannedOrder] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.config.execution != "next_open":
            raise ValueError(
                "LiveRunner : un ordre décidé à la clôture est servi à la barre suivante,"
                " seule l'hypothèse execution='next_open' est reproductible"
            )
        self._accounts: dict[str, _Account] = {}
        self._emitted: dict[str, float] = {}
        self._pending: dict[str, PlannedOrder] = {}

    # ------------------------------------------------------------------------- #
    def step(self, data: MarketData) -> list[PlannedOrder]:
        """Décide les ordres à la clôture de la dernière barre de `data`."""
        self._settle()
        if len(data) <= self.strategy.warmup:
            return []
        output = self.strategy.generate(data)
        untraded = set(self.strategy.untraded_symbols())
        symbols = [s for s in data.symbols if s not in untraded]
        close = data.close.iloc[-1]
        time = data.index[-1]
        if isinstance(output, Signals) and self.config.portfolio == "independent":
            targets = self._independent_targets(output, symbols, close)
        elif isinstance(output, Signals | Weights):
            targets = self._shared_targets(output, data, symbols, close)
        else:
            raise TypeError(
                f"LiveRunner ne prend pas en charge {type(output).__name__} :"
                " seulement Signals et Weights"
            )
        planned = []
        for symbol, target in targets.items():
            price = float(close[symbol])
            held = self.broker.get_position(symbol).quantity
            delta = target - held
            if not math.isfinite(price) or abs(delta) < self.min_quantity:
                continue
            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            order = PlannedOrder(time, symbol, side, abs(delta), price, target)
            if self.send:
                placed = self.broker.place_order(symbol, side, abs(delta))
                order.sent = True
                order.order_id = placed.id
                self._pending[placed.id] = order
            planned.append(order)
        self.journal.extend(planned)
        return planned

    # ------------------------------------------------------------------------- #
    def _independent_targets(
        self, output: Signals, symbols: list[str], close: pd.Series
    ) -> dict[str, float]:
        state = signals_to_positions(
            output.entries, output.exits, output.short_entries, output.short_exits
        ).iloc[-1]
        costs = 1.0 + self.config.fees
        targets = {}
        for symbol in symbols:
            account = self._accounts.setdefault(symbol, _Account(float(self.config.init_cash)))
            wanted = float(state.get(symbol, 0.0))
            units = account.units
            if wanted == 0.0:
                targets[symbol] = 0.0
            elif np.sign(units) == wanted:
                targets[symbol] = units  # pas de rééquilibrage, comme le moteur
            else:
                price = float(close[symbol]) * (1.0 + self.config.slippage)
                equity = account.cash + units * float(close[symbol])
                spend = max(equity - self.config.fixed_fees, 0.0)
                targets[symbol] = wanted * spend / (price * costs)
        return targets

    def _shared_targets(
        self, output: Signals | Weights, data: MarketData, symbols: list[str], close: pd.Series
    ) -> dict[str, float]:
        if isinstance(output, Signals):
            frames = [output.entries, output.exits, output.short_entries, output.short_exits]
            tradable = output.entries.astype(bool).any() | output.exits.astype(bool).any()
            if output.has_shorts:
                tradable |= output.short_entries.astype(bool).any()
            scale = self.config.position_size or 1.0 / max(int(tradable.sum()), 1)
            weights = signals_to_positions(*frames).iloc[-1] * scale
        else:
            weights = output.weights.reindex(columns=data.close.columns).iloc[-1]
        equity = self._equity(close)
        targets = {}
        for symbol in symbols:
            wanted = float(weights.get(symbol, np.nan))
            if math.isnan(wanted) or wanted == self._emitted.get(symbol, 0.0):
                continue
            self._emitted[symbol] = wanted
            targets[symbol] = wanted * equity / float(close[symbol])
        return targets

    def _equity(self, close: pd.Series) -> float:
        balances = self.broker.get_balance()
        currency = self.quote_currency or (balances[0].currency if balances else None)
        cash = sum(b.total for b in balances if b.currency == currency)
        held = 0.0
        for symbol in close.index:
            quantity = self.broker.get_position(symbol).quantity
            if quantity:
                held += quantity * float(close[symbol])
        return cash + held

    def _settle(self) -> None:
        """Reporte dans les sous-comptes les exécutions des ordres envoyés."""
        for order_id, planned in list(self._pending.items()):
            order = self.broker.get_order(order_id, planned.symbol)
            if order.status in (OrderStatus.NEW, OrderStatus.PARTIALLY_FILLED):
                continue
            del self._pending[order_id]
            if not order.filled_quantity:
                continue
            sign = 1.0 if order.side == OrderSide.BUY else -1.0
            fee = order.raw.get(
                "fee",
                order.filled_quantity * order.avg_fill_price * self.config.fees
                + self.config.fixed_fees,
            )
            account = self._accounts.get(planned.symbol)
            if account is not None:
                account.cash -= sign * order.filled_quantity * order.avg_fill_price + fee
                account.units += sign * order.filled_quantity
