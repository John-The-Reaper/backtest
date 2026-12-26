"""Broker qui prend ses frais dans l'actif acheté (Binance spot) : la position est un peu
plus petite que la quantité exécutée, sans que cela déclenche d'ordre."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest
from conftest import make_frames
from test_recovery import FaultyBroker, WeightPlan, feed

from backtest_lib import BacktestConfig, MarketData
from backtest_lib.live import LiveRunner, PaperBroker
from backtest_lib.strategy import Signals, Strategy

RATE = 0.001


class BaseFeeBroker(PaperBroker):
    """Frais d'achat en jetons, absents de la réponse comme avec `fetch_order` de ccxt."""

    def __init__(self, cash):
        super().__init__(cash, fees=0.0, slippage=0.0)

    def on_bar(self, time_ms, bars):
        done = len(self.fills)
        super().on_bar(time_ms, bars)
        for fill in self.fills[done:]:
            if fill["quantity"] > 0:
                self.positions[fill["symbol"]] -= RATE * fill["quantity"]

    def get_order(self, order_id, symbol=None):
        order = super().get_order(order_id, symbol)
        order.raw.pop("fee", None)
        return order


@dataclass(frozen=True)
class InAndOut(Strategy):
    def generate(self, data: MarketData) -> Signals:
        blank = pd.DataFrame(False, data.close.index, data.close.columns)
        entries, exits = blank.copy(), blank.copy()
        entries.iloc[[b for b in (1, 20) if b < len(data)]] = True
        exits.iloc[[b for b in (10,) if b < len(data)]] = True
        return Signals(entries, exits)


@pytest.fixture(scope="module")
def data():
    return MarketData.from_frames(make_frames(n_bars=30, n_assets=1, seed=5), "1h", source="t")


def test_no_order_is_sent_for_the_fee_and_accounts_match_the_broker(data):
    broker = BaseFeeBroker(1100.0)
    config = BacktestConfig(init_cash=1000.0, fees=RATE, slippage=0.0, benchmark=None)
    runner = LiveRunner(InAndOut(), broker, config, send=True)
    for t in range(len(data)):
        feed(broker, data, t)
        runner.step(data.bars(0, t + 1))
    sides = [order.side.value for order in broker.orders.values()]
    assert sides == ["buy", "sell", "buy"]
    first, _, again = broker.orders.values()
    assert again.quantity > 0.5 * first.quantity  # le sous-compte rachète en entier
    (symbol,) = data.symbols
    assert runner._accounts[symbol].units == pytest.approx(broker.positions[symbol])


def test_an_order_whose_id_changed_is_found_again(data):
    """Identifiant devenu inconnu, ordre encore ouvert : il est retrouvé, pas renvoyé."""
    broker = FaultyBroker(1000.0, delay=3)
    config = BacktestConfig(init_cash=1000.0, fees=0.0, slippage=0.0, benchmark=None)
    runner = LiveRunner(WeightPlan(), broker, config, send=True)
    for t in range(12):
        feed(broker, data, t)
        for planned in runner._pending.values():
            planned.order_id = "ancien"
        runner.step(data.bars(0, t + 1))
    assert len(broker.orders) == 1 and not runner._pending
    (order,) = broker.orders.values()
    assert broker.positions[order.symbol] == pytest.approx(order.quantity)
