"""Ce que le runner refuse plutôt que de trader autrement que la simulation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest
from conftest import make_frames
from test_recovery import WeightPlan, feed

from backtest_lib import BacktestConfig, MarketData, run_backtest
from backtest_lib.live import LiveRunner, PaperBroker, RiskLimits
from backtest_lib.strategy import Signals, Strategy
from broker.models import Balance

FREE = {"init_cash": 1000.0, "fees": 0.0, "slippage": 0.0, "benchmark": None}


@dataclass(frozen=True)
class Staggered(Strategy):
    """Le premier actif entre à la barre 1, le deuxième à la barre 20, le dernier jamais."""

    def generate(self, data: MarketData) -> Signals:
        entries = pd.DataFrame(False, data.close.index, data.close.columns)
        for bar, col in ((1, 0), (20, 1)):
            if bar < len(data):
                entries.iloc[bar, col] = True
        return Signals(entries, entries & False)


@pytest.fixture(scope="module")
def data():
    return MarketData.from_frames(make_frames(n_bars=40, n_assets=3, seed=5), "1h", source="t")


@pytest.mark.parametrize(
    "option",
    [
        {"sl_stop": 0.05},
        {"tp_stop": 0.05},
        {"trail_stop": 0.05},
        {"leverage": 2.0},
        {"allow_short": False},
        {"rebalance_tolerance": 0.01},
        {"max_participation": 0.1},
        {"asset_fees": {"A0/USD": 0.1}},
        {"asset_slippage": {"A0/USD": 0.1}},
    ],
    ids=lambda option: next(iter(option)),
)
def test_setting_the_runner_cannot_apply_is_refused(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        LiveRunner(Staggered(), PaperBroker(1000.0), BacktestConfig(**option))


def test_market_assumptions_are_accepted():
    config = BacktestConfig(market_impact=0.1, borrow_rate=0.02, maker_fees=0.0)
    LiveRunner(Staggered(), PaperBroker(1000.0), config)


def test_sliding_history_is_refused_even_after_a_restart(data, tmp_path):
    broker = PaperBroker(3000.0, fees=0.0, slippage=0.0)

    def start():
        return LiveRunner(
            Staggered(), broker, BacktestConfig(**FREE), send=True, state_path=tmp_path / "s.json"
        )

    runner = start()
    for t in range(10):
        feed(broker, data, t)
        runner.step(data.bars(0, t + 1))
    held = dict(broker.positions)
    assert any(held.values())
    for candidate in (runner, start()):
        with pytest.raises(ValueError, match="historique"):
            candidate.step(data.bars(5, 11))
    assert broker.positions == held and len(broker.orders) == 1
    start().step(data.bars(0, 11))


def test_kill_switch_still_works_with_a_wrong_history(data, tmp_path):
    broker = PaperBroker(3000.0, fees=0.0, slippage=0.0)
    limits = RiskLimits(kill_file=tmp_path / "STOP", on_halt="flatten")
    runner = LiveRunner(Staggered(), broker, BacktestConfig(**FREE), send=True, limits=limits)
    for t in range(5):
        feed(broker, data, t)
        runner.step(data.bars(0, t + 1))
    (tmp_path / "STOP").touch()
    assert [order.target for order in runner.step(data.bars(3, 5))] == [0.0]


class Wallet(PaperBroker):
    """Compte à plusieurs soldes, les jetons détenus en tête."""

    others: tuple[str, ...] = ("A0", "BNB")

    def get_balance(self):
        extra = [Balance(name, 2.0, 0.0, 2.0) for name in self.others]
        return [*extra, *super().get_balance()]


def test_capital_is_counted_in_the_quote_currency(data):
    def first_order(broker, **options):
        runner = LiveRunner(WeightPlan(), broker, BacktestConfig(**FREE), **options)
        return next(o for t in (1, 2) for o in runner.step(data.bars(0, t + 1)))

    expected = first_order(PaperBroker(1000.0)).quantity
    # déduite des symboles « A0/USD », ou donnée
    assert first_order(Wallet(1000.0)).quantity == pytest.approx(expected)
    explicit = first_order(Wallet(1000.0, currency="EUR"), quote_currency="EUR")
    assert explicit.quantity == pytest.approx(expected)
    with pytest.raises(ValueError, match="quote_currency"):
        first_order(Wallet(1000.0, currency="EUR"))


def test_shared_signals_have_the_same_size_live_and_in_the_engine(data):
    config = BacktestConfig(**FREE, portfolio="shared")
    broker = PaperBroker(1000.0, fees=0.0, slippage=0.0)
    runner = LiveRunner(Staggered(), broker, config, send=True)
    for t in range(len(data)):
        feed(broker, data, t)
        runner.step(data.bars(0, t + 1))
    orders = run_backtest(data, Staggered(), config).orders
    live = [(order.symbol, order.side.value) for order in broker.orders.values()]
    assert live == list(zip(orders["symbol"], orders["side"], strict=True))
    assert len(live) == 2
