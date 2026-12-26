"""Un ordre encore ouvert chez le broker ne doit jamais être envoyé une deuxième fois."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from backtest_lib import BacktestConfig, MarketData
from backtest_lib.live import LiveRunner, PaperBroker
from backtest_lib.strategy import Signals, Strategy, Weights
from broker.models import OrderSide, OrderStatus

SYMBOL = "A/USDT"


class SlowBroker(PaperBroker):
    """Sert chaque ordre en parts égales, sur `parts` barres, après `delay` barres d'attente."""

    def __init__(self, cash: float, *, delay: int = 0, parts: int = 1) -> None:
        super().__init__(cash, fees=0.0, slippage=0.0)
        self.delay, self.parts = delay, parts
        self.ages: dict[str, int] = {}

    def _try_fill(self, order, bar) -> None:
        age = self.ages[order.id] = self.ages.get(order.id, 0) + 1
        if age <= self.delay:
            return
        quantity = order.quantity / self.parts
        sign = 1.0 if order.side == OrderSide.BUY else -1.0
        self.cash -= sign * quantity * bar.open
        self._move(order.symbol, sign * quantity, bar.open)
        order.filled_quantity += quantity
        order.avg_fill_price = bar.open
        done = age == self.delay + self.parts
        order.status = OrderStatus.FILLED if done else OrderStatus.PARTIALLY_FILLED


@dataclass(frozen=True)
class SignalPlan(Strategy):
    entry: int = 1
    exit: int = 99

    def generate(self, data: MarketData) -> Signals:
        bars = np.arange(len(data))[:, None]
        frame = data.close
        return Signals(
            pd.DataFrame(bars == self.entry, frame.index, frame.columns),
            pd.DataFrame(bars == self.exit, frame.index, frame.columns),
        )


@dataclass(frozen=True)
class WeightPlan(Strategy):
    """Une consigne aux barres données, NaN (pas de consigne) ailleurs."""

    plan: tuple[tuple[int, float], ...] = ((1, 0.5),)

    def generate(self, data: MarketData) -> Weights:
        weights = pd.DataFrame(np.nan, data.close.index, data.close.columns)
        for bar, weight in self.plan:
            if bar < len(data):
                weights.iloc[bar] = weight
        return Weights(weights)


@pytest.fixture
def data() -> MarketData:
    index = pd.date_range("2024-01-01", periods=16, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1e6}, index=index
    )
    return MarketData.from_frames({SYMBOL: frame}, "1h", source="test")


def runner_for(strategy: Strategy, broker: PaperBroker) -> LiveRunner:
    config = BacktestConfig(init_cash=1000.0, fees=0.0, slippage=0.0, benchmark=None)
    return LiveRunner(strategy, broker, config, send=True)


def play(data, runner, broker, first: int = 0, last: int | None = None) -> None:
    for t in range(first, len(data) if last is None else last):
        broker.on_bar(int(data.index[t].value // 1_000_000), {SYMBOL: (10.0, 10.0, 10.0, 10.0)})
        runner.step(data.bars(0, t + 1))


def sent(broker) -> list[tuple[str, float]]:
    return [(o.side.value, round(o.quantity, 6)) for o in broker.orders.values()]


SLOW = [{"delay": 3}, {"parts": 4}, {"delay": 2, "parts": 3}]


@pytest.mark.parametrize("slow", SLOW)
def test_open_entry_is_not_sent_twice(data, slow):
    broker = SlowBroker(10_000.0, **slow)
    play(data, runner_for(SignalPlan(), broker), broker)
    assert sent(broker) == [("buy", 100.0)]
    assert broker.positions[SYMBOL] == pytest.approx(100.0)


@pytest.mark.parametrize("slow", SLOW)
def test_open_exit_is_not_sent_twice(data, slow):
    broker = SlowBroker(10_000.0, **slow)
    play(data, runner_for(SignalPlan(entry=1, exit=8), broker), broker)
    assert sent(broker) == [("buy", 100.0), ("sell", 100.0)]
    assert SYMBOL not in broker.positions


@pytest.mark.parametrize("slow", SLOW)
def test_exit_during_an_open_entry_waits_then_closes(data, slow):
    broker = SlowBroker(10_000.0, **slow)
    play(data, runner_for(SignalPlan(entry=1, exit=3), broker), broker)
    assert sent(broker) == [("buy", 100.0), ("sell", 100.0)]
    assert SYMBOL not in broker.positions


@pytest.mark.parametrize("slow", SLOW)
@pytest.mark.parametrize("second", [0.0, 0.2, 0.8])
def test_weight_given_during_an_open_order_is_kept_for_later(data, slow, second):
    # la consigne n'est donnée qu'à la barre 2 : reportée, elle ne doit être ni doublée ni perdue
    broker = SlowBroker(1000.0, **slow)
    play(data, runner_for(WeightPlan(plan=((1, 0.5), (2, second))), broker), broker)
    side = "buy" if second > 0.5 else "sell"
    assert sent(broker) == [("buy", 50.0), (side, round(abs(second - 0.5) * 100, 6))]
    assert broker.positions.get(SYMBOL, 0.0) == pytest.approx(second * 100.0)


def test_weight_back_to_the_order_in_progress_cancels_the_deferred_one(data):
    broker = SlowBroker(1000.0, delay=4)
    plan = ((1, 0.5), (2, 0.8), (3, 0.5))
    play(data, runner_for(WeightPlan(plan=plan), broker), broker)
    assert sent(broker) == [("buy", 50.0)]


@pytest.mark.parametrize("strategy", [SignalPlan(), WeightPlan(plan=((1, 0.5), (3, 0.5)))])
def test_restarted_runner_sees_the_order_left_open(data, strategy):
    broker = SlowBroker(1000.0, delay=4)
    play(data, runner_for(strategy, broker), broker, last=3)
    play(data, runner_for(strategy, broker), broker, first=3)  # nouveau processus, sans mémoire
    assert len(broker.orders) == 1
