"""Garde-fous : perte maximale, taille maximale par ordre, arrêt d'urgence."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_recovery import FaultyBroker, WeightPlan, feed

from backtest_lib import BacktestConfig, MarketData
from backtest_lib.live import LiveRunner, RiskLimits
from backtest_lib.strategies import ZScoreReversion
from backtest_lib.strategy import Signals, Strategy
from broker.exceptions import BrokerConnectionError
from broker.models import OrderStatus

CONFIG = BacktestConfig(init_cash=1000.0, fees=0.0, slippage=0.0, benchmark=None)


class Plan(Strategy):
    """Signaux donnés barre par barre : `entries`, `exits` et `shorts` sont des indices."""

    def __init__(self, entries=(1,), exits=(), shorts=()):
        self.bars = entries, exits, shorts

    def generate(self, data):
        def at(bars):
            hit = np.isin(np.arange(len(data)), bars)[:, None]
            return pd.DataFrame(
                np.repeat(hit, len(data.symbols), 1), data.index, data.close.columns
            )

        entries, exits, shorts = map(at, self.bars)
        return Signals(entries, exits, shorts, at(()))


def market(*prices, symbols=("A",)):
    index = pd.date_range("2024-01-01", periods=len(prices), freq="1h", tz="UTC")
    values = np.asarray(prices, dtype=float)
    frame = pd.DataFrame(
        {"open": values, "high": values, "low": values, "close": values, "volume": 1e6}, index=index
    )
    return MarketData.from_frames(dict.fromkeys(symbols, frame), "1h", source="t")


def play(data, runner, first=0, last=None):
    for t in range(first, len(data) if last is None else last):
        feed(runner.broker, data, t)
        runner.step(data.bars(0, t + 1))


def sent(broker):
    return [(o.side.value, round(o.quantity, 6)) for o in broker.orders.values()]


def make(strategy, limits, broker=None, **options):
    broker = broker or FaultyBroker(1000.0)
    return LiveRunner(strategy, broker, CONFIG, send=True, limits=limits, **options)


# entrée à 10 (100 unités), puis chute
FALL = (10, 10, 10, 9.5, 8.9, 8, 7, 6)


@pytest.mark.parametrize("strategy", [Plan(), WeightPlan(((1, 1.0),))])
def test_max_loss_flattens_once_and_stays_out(strategy):
    runner = make(strategy, RiskLimits(max_loss=0.10, on_halt="flatten"))
    play(market(*FALL), runner)
    # -5 % à la barre 3 : rien ; -11 % à la barre 4 : vente, servie à la barre 5
    assert sent(runner.broker) == [("buy", 100.0), ("sell", 100.0)]
    assert runner.broker.fills[-1]["price"] == 8.0
    assert not runner.broker.positions
    assert "11.00%" in runner.halted


def test_max_loss_reduce_only_lets_the_strategy_exit_but_not_reenter():
    runner = make(Plan(entries=(1, 7), exits=(5,)), RiskLimits(max_loss=0.10))
    play(market(*FALL, 6, 6), runner)
    assert sent(runner.broker) == [("buy", 100.0), ("sell", 100.0)]
    assert runner.broker.fills[-1]["price"] == 7.0  # sortie de la stratégie, pas de l'arrêt
    assert "arrêté" in runner.journal[-1].error and not runner.journal[-1].sent


def test_no_limit_changes_nothing():
    runner = make(Plan(), RiskLimits())
    play(market(*FALL), runner)
    assert sent(runner.broker) == [("buy", 100.0)] and runner.halted is None


@pytest.mark.parametrize("strategy", [Plan(), WeightPlan(((1, 1.0),))])
def test_an_oversized_opening_is_refused_whole(strategy):
    runner = make(strategy, RiskLimits(max_order_value=999.0))
    play(market(*[10] * 5), runner)
    assert not runner.broker.orders and runner.halted is None
    assert "au-dessus de la limite" in runner.journal[0].error
    runner = make(strategy, RiskLimits(max_order_value=1000.0))
    play(market(*[10] * 5), runner)
    assert sent(runner.broker) == [("buy", 100.0)]


def test_an_exit_larger_than_the_limit_is_never_blocked():
    # la position vaut 3000 à la sortie, pour une limite de 1000 à l'ouverture
    runner = make(Plan(exits=(4,)), RiskLimits(max_order_value=1000.0))
    play(market(10, 10, 10, 30, 30, 30, 30), runner)
    assert sent(runner.broker) == [("buy", 100.0), ("sell", 100.0)]


@pytest.mark.parametrize(
    "strategy", [Plan(entries=(1,), shorts=(4,)), WeightPlan(((1, 1.0), (4, -1.0)))]
)
@pytest.mark.parametrize("stop", ["taille", "arrêt"])
def test_a_blocked_reversal_still_closes_the_position(tmp_path, strategy, stop):
    kill = tmp_path / "STOP"
    limit = 1000.0 if stop == "taille" else None
    runner = make(strategy, RiskLimits(max_order_value=limit, kill_file=kill))
    data = market(10, 10, 10, 30, 30, 30, 30, 30)
    play(data, runner, last=4)
    if stop == "arrêt":
        kill.touch()
    play(data, runner, first=4)
    assert sent(runner.broker) == [("buy", 100.0), ("sell", 100.0)]
    assert not runner.broker.positions


def test_kill_file_acts_between_two_bars_and_survives_restart(tmp_path):
    kill = tmp_path / "STOP"
    limits = RiskLimits(kill_file=kill, on_halt="flatten")
    broker = FaultyBroker(1000.0)
    options = {"broker": broker, "state_path": tmp_path / "etat.json"}
    runner = make(WeightPlan(((1, 0.5),)), limits, **options)
    data = market(*[10] * 10)
    play(data, runner, last=4)
    assert runner.guard(data.bars(0, 4)) == []
    kill.touch()
    assert [o.side.value for o in runner.guard(data.bars(0, 4))] == ["sell"]
    assert runner.guard(data.bars(0, 4)) == []  # fermeture en cours : pas de doublon
    kill.unlink()
    runner = make(WeightPlan(((1, 0.5),)), limits, **options)
    assert "STOP" in runner.halted
    play(data, runner, first=4, last=7)
    assert sent(broker) == [("buy", 50.0), ("sell", 50.0)]
    runner.resume()  # la dernière consigne de la stratégie est reprise
    runner = make(WeightPlan(((1, 0.5),)), limits, **options)
    play(data, runner, first=7)
    assert sent(broker) == [("buy", 50.0), ("sell", 50.0), ("buy", 50.0)]


def test_resume_counts_the_loss_from_the_new_capital():
    runner = make(Plan(), RiskLimits(max_loss=0.10))
    data = market(10, 10, 10, 8.5, 8.5, 8.5, 8, 7.5)
    play(data, runner, last=5)
    assert runner.halted
    runner.resume()
    play(data, runner, first=5, last=7)
    assert runner.halted is None  # 8 contre 8,5 : -5,9 %
    play(data, runner, first=7)
    assert runner.halted


@pytest.mark.parametrize("strategy", [Plan(), WeightPlan(((1, 0.5),))])
def test_halt_cancels_our_open_entry_but_not_an_open_exit(strategy):
    broker = FaultyBroker(1000.0, delay=99)
    runner = make(strategy, RiskLimits(on_halt="flatten"), broker=broker)
    data = market(*[10] * 8)
    play(data, runner, last=3)
    runner.halt("essai")
    play(data, runner, first=3, last=5)
    assert [o.status for o in broker.orders.values()] == [OrderStatus.CANCELED]
    broker.delay = 0
    runner.resume()
    play(data, runner, first=5, last=7)
    assert len(broker.orders) == 2 and broker.positions
    broker.delay = 99
    runner.halt("essai")
    play(data, runner, first=7)
    runner.guard(data)
    assert [o.status for o in broker.orders.values()][2:] == [OrderStatus.NEW]


def test_one_failing_symbol_does_not_keep_the_others_open():
    class Flaky(FaultyBroker):
        down = False

        def get_position(self, symbol):
            if self.down and symbol == "A":
                raise BrokerConnectionError("coupure")
            return super().get_position(symbol)

    broker = Flaky(2000.0)
    runner = make(Plan(), RiskLimits(on_halt="flatten"), broker=broker)
    data = market(*[10] * 8, symbols=("A", "B"))
    play(data, runner, last=4)
    broker.down = True
    runner.halt("essai")
    play(data, runner, first=4, last=6)
    assert set(broker.positions) == {"A"}
    broker.down = False
    play(data, runner, first=6)
    assert not broker.positions


def test_flatten_does_not_need_the_strategy():
    class Broken(Plan):
        def generate(self, data):
            if len(data) > 4:
                raise RuntimeError("stratégie en panne")
            return super().generate(data)

    runner = make(Broken(), RiskLimits(max_loss=0.10, on_halt="flatten"))
    play(market(10, 10, 10, 10, 8, 8), runner)
    assert not runner.broker.positions


@pytest.mark.parametrize(
    "bad", [{"max_loss": 0.0}, {"max_loss": 10}, {"max_order_value": 0}, {"on_halt": "rien"}]
)
def test_invalid_limits(bad):
    with pytest.raises(ValueError):
        RiskLimits(**bad)


def test_dry_run_reports_blocked_orders_without_sending():
    broker = FaultyBroker(1000.0)
    limits = RiskLimits(max_order_value=1.0)
    runner = LiveRunner(ZScoreReversion(window=3, entry=0.5), broker, CONFIG, limits=limits)
    play(market(10, 10, 10, 9, 8, 7), runner)
    assert runner.journal and all(p.error for p in runner.journal) and not broker.orders


@pytest.mark.parametrize("strategy", [Plan(), WeightPlan(((1, 0.5),))])
def test_an_entry_canceled_by_the_halt_is_sent_again_after_resume(strategy):
    broker = FaultyBroker(1000.0, delay=99)
    runner = make(strategy, RiskLimits(), broker=broker)
    data = market(*[10] * 8)
    play(data, runner, last=3)
    runner.halt("essai")
    play(data, runner, first=3, last=5)
    assert [o.status for o in broker.orders.values()] == [OrderStatus.CANCELED]
    broker.delay = 0
    runner.resume()
    play(data, runner, first=5)
    assert len(broker.orders) == 2 and broker.positions
