"""Règles sur mesure : mémoire entre les barres, sorties déplacées, gain réalisé."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from numba import njit

from backtest_lib import BacktestConfig, MarketData, OrderRule, Strategy, run_backtest
from backtest_lib import indicators as ind
from backtest_lib import order_engine as oe

FREE = BacktestConfig(init_cash=1000.0, fees=0.0, slippage=0.0, benchmark=None)
BOTH = pytest.mark.parametrize("portfolio", ["independent", "shared"])


@dataclass(frozen=True)
class Rule(Strategy):
    output: OrderRule = None

    def generate(self, data):
        return self.output


def bars(rows):
    index = pd.date_range("2024-01-01", periods=len(rows), freq="1h", tz="UTC")
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)
    return MarketData.from_frames({"A": frame.assign(volume=1.0)}, "1h")


def fills(rows, rule, *args, config=FREE, **options):
    result = run_backtest(bars(rows), Rule(OrderRule(rule, args, **options)), config)
    sim = result.sim
    signed = np.where(sim.order_side == 0, sim.order_size, -sim.order_size)
    return [
        (int(i), float(s), round(float(p), 6))
        for i, s, p in zip(sim.order_idx, signed, sim.order_price, strict=True)
    ]


# --------------------------------------------------------------------------- #
# Sorties déplacées
# --------------------------------------------------------------------------- #
@njit
def exits_at_bar(i, col, position, cash, equity, entry, held, o, h, low, c, side, bar, sl, tp, tr):
    """Entre à la barre 0 avec un stop à 10 %, puis change ses sorties à la barre `bar`."""
    if i == 0:
        return oe.market(side, sl=0.10)
    return oe.set_exits(sl, tp, tr) if i == bar else oe.no_order()


NAN, INF = float("nan"), float("inf")
CALM = [(100, 100, 100, 100)] * 3


@pytest.mark.parametrize(
    ("side", "sl", "tp", "trail", "after", "expected"),
    [
        # stop remonté à 99 : touché, alors que celui d'entrée était à 90
        (1.0, 99.0, NAN, NAN, [(100, 100, 98, 98)], (3, -1.0, 99.0)),
        (-1.0, 101.0, NAN, NAN, [(100, 102, 100, 102)], (3, 1.0, 101.0)),
        # objectif posé après coup, le stop d'entrée reste
        (1.0, NAN, 103.0, NAN, [(100, 104, 100, 104)], (3, -1.0, 103.0)),
        (1.0, NAN, 103.0, NAN, [(100, 100, 85, 85)], (3, -1.0, 90.0)),
        # prix déjà franchi : sortie à l'ouverture suivante, pas au prix demandé
        (1.0, 105.0, NAN, NAN, [(100, 100, 100, 100)], (3, -1.0, 100.0)),
        # stop suiveur de 5 % : plus haut à 120, sortie à 114
        (1.0, NAN, NAN, 0.05, [(100, 120, 118, 120), (120, 120, 110, 110)], (4, -1.0, 114.0)),
        # stop retiré : la chute ne sort plus
        (1.0, INF, NAN, NAN, [(100, 100, 50, 50)], None),
    ],
)
@BOTH
def test_set_exits(portfolio, side, sl, tp, trail, after, expected):
    config = BacktestConfig(1000.0, 0.0, slippage=0.0, benchmark=None, portfolio=portfolio)
    out = fills([*CALM, *after], exits_at_bar, side, 2, sl, tp, trail, config=config)
    assert out[0] == (1, side, 100.0)
    assert out[1:] == ([] if expected is None else [expected])


def test_set_exits_never_acts_on_the_bar_that_decides():
    # la barre 2 est descendue à 95 avant sa clôture : le stop posé à 97 à cette clôture l'ignore
    rows = [*CALM[:2], (100, 100, 95, 100), (100, 100, 98, 98), (98, 98, 96, 96)]
    assert fills(rows, exits_at_bar, 1.0, 2, 97.0, NAN, NAN)[1:] == [(4, -1.0, 97.0)]


def test_set_exits_without_a_position_does_nothing():
    @njit
    def rule(i, col, position, cash, equity, entry, held, o, h, low, c):
        if i == 0:
            return oe.set_exits(99.0, 101.0, 0.01)
        return oe.market(1.0) if i == 1 else oe.no_order()

    rows = [*CALM, (100, 150, 50, 100)]
    assert fills(rows, rule) == [(2, 1.0, 100.0)]


@BOTH
def test_moving_the_stop_by_hand_equals_the_attached_trailing_stop(data, portfolio):
    """Un stop suiveur recalculé par la règle donne les ordres du stop suiveur du moteur."""

    @njit
    def attached(i, col, position, cash, equity, entry, held, o, h, low, c, z):
        if position == 0.0 and z[i, col] < -2.0:
            return oe.market(0.1, oe.PERCENT, trail=0.03)
        return oe.no_order()

    @njit
    def by_hand(i, col, position, cash, equity, entry, held, o, h, low, c, realized, memory, z):
        if position == 0.0:
            if z[i, col] < -2.0:
                return oe.market(0.1, oe.PERCENT, sl=0.03)
            return oe.no_order()
        # le moteur ne compte pas le haut de la barre d'entrée, dont l'ordre est inconnu
        best = entry if held == 0 else max(memory[col, 0], h[i, col])
        memory[col, 0] = best
        return oe.set_exits(sl=best * 0.97)

    z = ind.zscore(data.close, 20)
    config = BacktestConfig(portfolio=portfolio, benchmark=None)
    one = run_backtest(data, Rule(OrderRule(attached, (z,))), config).sim
    two = run_backtest(data, Rule(OrderRule(by_hand, (z,), memory=1)), config).sim
    assert len(one.order_idx) > 50
    np.testing.assert_array_equal(one.order_idx, two.order_idx)
    np.testing.assert_allclose(one.order_price, two.order_price, rtol=1e-12)
    np.testing.assert_allclose(one.position, two.position, rtol=1e-12)


# --------------------------------------------------------------------------- #
# Mémoire et gain réalisé
# --------------------------------------------------------------------------- #
@njit
def spy(i, col, position, cash, equity, entry, held, o, h, low, c, realized, memory, seen, z):
    """Note ce que la règle reçoit, et ouvre puis ferme des positions avec stop."""
    at = i * o.shape[1] + col
    seen[at] = realized
    memory[col, 0] += 1.0
    if memory[col, 0] != i + 1 or memory[col, 1] != 0.0:
        seen[at] = np.nan  # une case a été perdue ou écrasée
    if position == 0.0:
        return oe.market(0.2, oe.PERCENT, sl=0.02) if z[i, col] < -1.0 else oe.no_order()
    if z[i, col] < -2.0:
        return oe.market(0.1, oe.PERCENT)  # renfort
    return oe.close_position() if z[i, col] > 1.0 else oe.no_order()


@BOTH
def test_realized_is_the_profit_of_the_closed_trades(data, portfolio):
    # à une dimension : le moteur le passe tel quel, sans le recopier dans un autre ordre
    seen = np.full(data.close.size, -1.0)
    config = BacktestConfig(portfolio=portfolio, benchmark=None)
    rule = OrderRule(spy, (seen, ind.zscore(data.close, 20)), memory=2)
    result = run_backtest(data, Rule(rule), config)
    trades = result.trades
    closed = trades[trades["status"] == "closed"]
    assert len(closed) > 100 and np.isfinite(seen).all()
    seen = seen.reshape(data.close.shape)
    flat = result.sim.position == 0.0
    for c, symbol in enumerate(data.symbols):
        mine = closed[closed["symbol"] == symbol]
        done = data.index.searchsorted(pd.DatetimeIndex(mine["exit_time"]))
        gained = np.bincount(done, mine["pnl"], minlength=len(data)).cumsum()
        np.testing.assert_allclose(seen[flat[:, c], c], gained[flat[:, c]], atol=1e-6)


def test_pause_after_a_loss():
    """Cas d'usage : trois barres sans entrer après une perte, aucune après un gain."""

    @njit
    def rule(i, col, position, cash, equity, entry, held, o, h, low, c, realized, memory, pause):
        if realized < memory[col, 0]:
            memory[col, 1] = i + pause
        memory[col, 0] = realized
        if position != 0.0 or i < memory[col, 1]:
            return oe.no_order()
        return oe.market(1.0, sl=0.05, tp=0.05)

    rows = [*CALM[:2], (100, 100, 90, 100), *CALM, *CALM[:1], (100, 110, 100, 100), *CALM]
    out = fills(rows, rule, 3, memory=2)
    # entrée 1, perte 2 ; pause jusqu'à la clôture de 5, entrée 6 ; gain 7, entrée 8 aussitôt
    assert [(i, s) for i, s, _ in out] == [(1, 1.0), (2, -1.0), (6, 1.0), (7, -1.0), (8, 1.0)]


@njit
def at_most(i, col, position, cash, equity, entry, held, o, h, low, c, realized, memory, z, most):
    """Au plus `most` positions ouvertes ou demandées dans le compte."""
    memory[col, 0] = position != 0.0
    if position != 0.0:
        return oe.close_position() if z[i, col] > 0.0 else oe.no_order()
    if z[i, col] < -1.0 and memory[:, 0].sum() < most:
        memory[col, 0] = 1.0
        return oe.market(1.0 / most, oe.PERCENT)
    return oe.no_order()


def test_shared_memory_limits_the_number_of_positions(data):
    rule = OrderRule(at_most, (ind.zscore(data.close, 20), 2), memory=1)
    shared = run_backtest(data, Rule(rule), BacktestConfig(portfolio="shared", benchmark=None))
    assert (shared.sim.position != 0.0).sum(axis=1).max() == 2
    # comptes séparés : chaque actif ne voit que lui, la limite ne joue pas
    alone = run_backtest(data, Rule(rule), BacktestConfig(benchmark=None))
    assert (alone.sim.position != 0.0).sum(axis=1).max() == 4


# --------------------------------------------------------------------------- #
# Garde-fous
# --------------------------------------------------------------------------- #
@njit
def everything(i, col, position, cash, equity, entry, held, o, h, low, c, realized, memory, z):
    if realized < memory[col, 0]:
        memory[col, 1] = i + 5
    memory[col, 0] = realized
    if position != 0.0:
        return (oe.set_exits(sl=max(entry * 0.98, low[i, col] * 0.99)), oe.no_order())
    if i < memory[col, 1] or z[i, col] > -1.0:
        return (oe.no_order(), oe.no_order())
    return (
        oe.limit(0.2, c[i, col] * 0.999, oe.PERCENT, 3, sl=0.03, slot=0, oco=1),
        oe.stop(0.2, c[i, col] * 1.002, oe.PERCENT, 3, sl=0.03, slot=1, oco=1),
    )


@BOTH
def test_custom_rules_do_not_depend_on_future_bars(data, portfolio):
    config = BacktestConfig(portfolio=portfolio, benchmark=None)

    def simulate(panel):
        z = ind.zscore(panel.close, 20)
        rule = OrderRule(everything, (z,), orders_per_bar=2, memory=2)
        return run_backtest(panel, Rule(rule), config).sim

    full, part = simulate(data), simulate(data.bars(0, 900))
    assert len(part.order_idx) > 100
    np.testing.assert_array_equal(full.position[:900], part.position)
    np.testing.assert_array_equal(full.cash_cum[:900], part.cash_cum)


def test_memory_starts_again_when_the_order_buffer_overflows(monkeypatch):
    from backtest_lib import engine

    @njit
    def alternate(i, col, position, cash, equity, entry, held, o, h, low, c, realized, memory):
        memory[col, 0] += 1.0
        return oe.market(1.0 if memory[col, 0] % 2 == 1 else -1.0)

    monkeypatch.setattr(engine, "_ORDER_GUESS", 16)
    out = fills([(100, 100, 100, 100)] * 300, alternate, memory=1)
    assert len(out) == 299 and [s for _, s, _ in out[:4]] == [1.0, -1.0, 1.0, -1.0]


def test_memory_must_be_positive():
    with pytest.raises(ValueError, match="memory"):
        OrderRule(spy, memory=-1)
