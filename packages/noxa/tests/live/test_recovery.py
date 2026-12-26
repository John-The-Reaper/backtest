"""Reprise après arrêt et envois en erreur : ni ordre doublé, ni consigne perdue."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import BacktestConfig, MarketData
from backtest_lib.live import LiveRunner, PaperBroker
from backtest_lib.strategies import CrossSectionalMomentum, ZScoreReversion
from backtest_lib.strategy import Strategy, Weights
from broker.exceptions import BrokerConnectionError, InsufficientFunds, OrderNotFound
from broker.models import OrderStatus


@dataclass(frozen=True)
class WeightPlan(Strategy):
    """Même poids pour tous les actifs aux barres données, NaN ailleurs."""

    plan: tuple[tuple[int, float], ...] = ((1, 0.3),)

    def generate(self, data: MarketData) -> Weights:
        weights = pd.DataFrame(np.nan, data.close.index, data.close.columns)
        for bar, weight in self.plan:
            if bar < len(data):
                weights.iloc[bar] = weight
        return Weights(weights)


class FaultyBroker(PaperBroker):
    """Lève `faults[n]` au n-ième envoi ; `accepted` : l'ordre est tout de même arrivé."""

    def __init__(self, cash, faults=None, accepted=False, delay=0, forget=False):
        super().__init__(cash, fees=0.0, slippage=0.0)
        self.faults, self.accepted = faults or {}, accepted
        self.delay, self.forget = delay, forget
        self.calls = 0
        self.ages: dict[str, int] = {}

    def place_order(self, *args, **kwargs):
        self.calls += 1
        fault = self.faults.get(self.calls)
        if fault is None or self.accepted:
            order = super().place_order(*args, **kwargs)
        if fault is not None:
            raise fault
        return order

    def _try_fill(self, order, bar):
        self.ages[order.id] = self.ages.get(order.id, 0) + 1
        if self.ages[order.id] > self.delay:
            super()._try_fill(order, bar)

    def get_order(self, order_id, symbol=None):
        order = super().get_order(order_id, symbol)
        if self.forget and order.status == OrderStatus.FILLED:
            raise OrderNotFound(order_id)  # comme IBKR après un redémarrage
        return order


def feed(broker, data, t):
    bar = data.bars(t, t + 1)
    rows = {
        s: tuple(float(getattr(bar, f)[s].iloc[0]) for f in ("open", "high", "low", "close"))
        for s in data.symbols
    }
    broker.on_bar(int(data.index[t].value // 1_000_000), rows)


def play(data, broker, make_runner, *, restart=(), skip=()):
    """Rejoue le panel ; nouveau runner aux barres `restart`, à l'arrêt aux barres `skip`."""
    runner = make_runner()
    for t in range(len(data)):
        if t in restart:
            runner = make_runner()
        feed(broker, data, t)
        if t not in skip:
            runner.step(data.bars(0, t + 1))
    return runner


def orders_of(broker):
    return [
        (o.created_at, o.symbol, o.side.value, o.quantity, o.status) for o in broker.orders.values()
    ]


@pytest.fixture(scope="module")
def panel():
    return MarketData.from_frames(make_frames(n_bars=160, n_assets=3, seed=5), "1h", source="t")


@pytest.fixture(scope="module")
def flat():
    index = pd.date_range("2024-01-01", periods=12, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1e6}, index=index
    )
    return MarketData.from_frames({"A": frame, "B": frame, "C": frame}, "1h", source="t")


CONFIG = BacktestConfig(init_cash=1000.0, fees=0.0, slippage=0.0, benchmark=None)
MOMENTUM = CrossSectionalMomentum(lookback=24, top=0.34, rebalance_every=12, long_short=False)


def maker(strategy, broker, path=None, config=CONFIG, send=True):
    return lambda: LiveRunner(strategy, broker, config, send=send, state_path=path)


@pytest.mark.parametrize("strategy", [ZScoreReversion(window=12, entry=1.2), MOMENTUM])
@pytest.mark.parametrize("slow", [{}, {"delay": 2}, {"forget": True}])
def test_restart_at_every_bar_changes_nothing(panel, tmp_path, strategy, slow):
    reference = FaultyBroker(3000.0, **{**slow, "forget": False})
    play(panel, reference, maker(strategy, reference))
    broker = FaultyBroker(3000.0, **slow)
    play(
        panel, broker, maker(strategy, broker, tmp_path / "etat.json"), restart=range(1, len(panel))
    )
    assert len(reference.orders) > 5
    got, expected = orders_of(broker), orders_of(reference)
    assert [o[:3] for o in got] == [o[:3] for o in expected]
    # un ordre oublié par le broker est valorisé au prix de décision, faute de mieux
    rel = 0.05 if slow.get("forget") else 1e-12
    assert [o[3] for o in got] == pytest.approx([o[3] for o in expected], rel=rel)


def test_weight_given_while_stopped_is_applied_at_restart(flat, tmp_path):
    broker = FaultyBroker(1000.0)
    make = maker(WeightPlan(((1, 0.3), (5, 0.1))), broker, tmp_path / "etat.json")
    play(flat, broker, make, restart=[7], skip=[4, 5, 6])
    assert broker.positions == pytest.approx({"A": 10.0, "B": 10.0, "C": 10.0})


@pytest.mark.parametrize("strategy", [WeightPlan(), ZScoreReversion(window=3, entry=0.5)])
def test_a_refused_order_does_not_stop_the_others_and_is_retried(flat, strategy):
    data = flat
    if isinstance(strategy, ZScoreReversion):
        dip = {
            s: pd.DataFrame(
                {
                    f: np.r_[np.full(5, 10.0), np.linspace(9, 5, 7)]
                    for f in ("open", "high", "low", "close")
                }
                | {"volume": 1e6},
                index=flat.index,
            )
            for s in flat.symbols
        }
        data = MarketData.from_frames(dip, "1h", source="t")
    broker = FaultyBroker(3000.0, faults={1: InsufficientFunds("non")})
    runner = play(data, broker, maker(strategy, broker))
    assert broker.calls == 4
    assert [o.symbol for o in broker.orders.values()] == ["B", "C", "A"]
    assert set(broker.positions) == {"A", "B", "C"}
    failed = [p for p in runner.journal if p.error]
    assert [p.symbol for p in failed] == ["A"] and "non" in failed[0].error


@pytest.mark.parametrize("restart", [(), (2,)])
@pytest.mark.parametrize("delay", [0, 3])
@pytest.mark.parametrize("accepted", [False, True])
def test_a_timeout_neither_doubles_nor_loses_the_order(flat, tmp_path, accepted, delay, restart):
    fault = {1: BrokerConnectionError("délai dépassé")}
    broker = FaultyBroker(1000.0, faults=fault, accepted=accepted, delay=delay)
    play(flat, broker, maker(WeightPlan(), broker, tmp_path / "etat.json"), restart=restart)
    assert sorted(o.symbol for o in broker.orders.values()) == ["A", "B", "C"]
    assert broker.positions == pytest.approx({"A": 30.0, "B": 30.0, "C": 30.0})


class OrderRefBroker(FaultyBroker):
    """Rend l'identifiant client dans `raw["orderRef"]` seulement, comme IBKR."""

    def place_order(self, *args, client_order_id=None, **kwargs):
        before = set(self.orders)
        try:
            return super().place_order(*args, **kwargs)
        finally:
            for order_id in set(self.orders) - before:
                self.orders[order_id].raw["orderRef"] = client_order_id


@pytest.mark.parametrize("kind", [FaultyBroker, OrderRefBroker])
@pytest.mark.parametrize("delay", [0, 3])
@pytest.mark.parametrize("accepted", [False, True])
def test_a_timeout_keeps_the_virtual_account_right(panel, accepted, delay, kind):
    strategy = ZScoreReversion(window=12, entry=1.2)
    fault = {1: BrokerConnectionError("coupure")}
    broker = kind(3000.0, faults=fault, accepted=accepted, delay=delay)
    runner = play(panel, broker, maker(strategy, broker))
    assert len(broker.orders) > 5
    assert not any(p.error for p in runner._pending.values())
    first = next(iter(broker.orders.values()))
    if accepted and delay:  # retrouvé ouvert, donc suivi jusqu'à son vrai prix d'exécution
        assert runner.journal[0].order_id == first.id
    for symbol, account in runner._accounts.items():
        pending = any(p.symbol == symbol for p in runner._pending.values())
        assert pending or account.units == pytest.approx(broker.positions.get(symbol, 0.0))


@pytest.mark.parametrize("accepted", [False, True])
def test_a_crash_between_two_orders_loses_nothing(flat, tmp_path, accepted):
    broker = FaultyBroker(1000.0, faults={2: KeyboardInterrupt()}, accepted=accepted)
    make = maker(WeightPlan(), broker, tmp_path / "etat.json")
    runner = make()
    feed(broker, flat, 0)
    runner.step(flat.bars(0, 1))
    feed(broker, flat, 1)
    with pytest.raises(KeyboardInterrupt):
        runner.step(flat.bars(0, 2))
    runner = make()
    for t in range(2, len(flat)):
        feed(broker, flat, t)
        runner.step(flat.bars(0, t + 1))
    assert sorted(o.symbol for o in broker.orders.values()) == ["A", "B", "C"]
    assert broker.positions == pytest.approx({"A": 30.0, "B": 30.0, "C": 30.0})


def test_a_rejection_after_acceptance_is_retried(flat):
    broker = FaultyBroker(1000.0)
    runner = maker(WeightPlan(), broker)()
    for t in range(6):
        if t == 2:
            next(iter(broker.orders.values())).status = OrderStatus.REJECTED
        feed(broker, flat, t)
        runner.step(flat.bars(0, t + 1))
    assert [o.symbol for o in broker.orders.values()] == ["A", "B", "C", "A"]
    assert broker.positions == pytest.approx({"A": 30.0, "B": 30.0, "C": 30.0})


def test_state_of_another_run_is_refused(flat, tmp_path):
    path = tmp_path / "etat.json"
    broker = FaultyBroker(1000.0)
    play(flat, broker, maker(WeightPlan(), broker, path))
    maker(WeightPlan(), broker, path)()
    with pytest.raises(ValueError, match="autre"):
        maker(WeightPlan(((1, 0.2),)), broker, path)()
    with pytest.raises(ValueError, match="autre"):
        maker(WeightPlan(), broker, path, BacktestConfig(init_cash=5.0, benchmark=None))()
    path.write_text(path.read_text()[:40])
    with pytest.raises(ValueError, match="illisible"):
        maker(WeightPlan(), broker, path)()


def test_dry_run_reads_but_never_writes_the_state(flat, tmp_path):
    path = tmp_path / "etat.json"
    broker = FaultyBroker(1000.0)
    play(flat, broker, maker(WeightPlan(), broker, path, send=False))
    assert not path.exists()
    play(flat, broker, maker(WeightPlan(), broker, path))
    before = path.read_text()
    json.loads(before)
    play(flat, broker, maker(WeightPlan(), broker, path, send=False))
    assert path.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["etat.json"]
