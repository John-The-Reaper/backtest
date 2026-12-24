"""Moteur d'ordres général : égalité avec le noyau rapide, puis une règle par scénario.

Les scénarios sont construits à la main sur un seul actif, sans frais ni glissement
sauf mention, pour que chaque exécution se vérifie de tête.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from numba import njit

from backtest_lib import BacktestConfig, MarketData, run_backtest
from backtest_lib import order_engine as oe
from backtest_lib.strategies import CrossSectionalMomentum, ZScoreReversion
from backtest_lib.strategy import OrderRule, Orders, OrderSlots, Strategy, Weights

FREE = {"init_cash": 1000.0, "fees": 0.0, "slippage": 0.0, "benchmark": None}


def bars(rows, symbol="A"):
    """Panel d'un actif depuis des lignes `(open, high, low, close)`."""
    index = pd.date_range("2024-01-01", periods=len(rows), freq="1h", tz="UTC")
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)
    frame["volume"] = 1.0
    return MarketData.from_frames({symbol: frame}, "1h", source="test")


def flat(n, price=100.0):
    return [(price, price, price, price)] * n


@dataclass(frozen=True)
class Scripted(Strategy):
    """Ordres donnés barre par barre : `{barre: taille}`, plus les champs d'`Orders`."""

    sizes: tuple = ()
    limits: tuple = ()
    stops: tuple = ()
    cancels: tuple = ()
    options: tuple = ()

    def generate(self, data):
        def frame(pairs, fill=np.nan, dtype="float64"):
            out = pd.DataFrame(fill, index=data.index, columns=data.close.columns, dtype=dtype)
            for bar, value in pairs:
                out.iloc[bar, 0] = value
            return out

        return Orders(
            size=frame(self.sizes),
            limit=frame(self.limits) if self.limits else None,
            stop=frame(self.stops) if self.stops else None,
            cancel=frame([(bar, True) for bar in self.cancels], False, bool)
            if self.cancels
            else None,
            **dict(self.options),
        )


def run(rows, sizes, config=None, **fields):
    options = tuple(
        (key, fields.pop(key))
        for key in ("size_type", "valid_for", "sl_stop", "tp_stop", "trail_stop")
        if key in fields
    )
    strategy = Scripted(
        sizes=tuple(sizes),
        limits=tuple(fields.pop("limits", ())),
        stops=tuple(fields.pop("stops", ())),
        cancels=tuple(fields.pop("cancels", ())),
        options=options,
    )
    assert not fields, fields
    data = rows if isinstance(rows, MarketData) else bars(rows)
    return run_backtest(data, strategy, BacktestConfig(**{**FREE, **(config or {})}))


def fills(result):
    orders = result.sim
    return [
        (int(i), round(float(s) * (1 if side == 0 else -1), 9), round(float(p), 9))
        for i, s, p, side in zip(
            orders.order_idx, orders.order_size, orders.order_price, orders.order_side, strict=True
        )
    ]


# --------------------------------------------------------------------------- #
# Égalité avec le noyau rapide (lui-même égal à vectorbt)
# --------------------------------------------------------------------------- #
def assert_same_simulation(fast, general, rtol=1e-9):
    assert general.sim.engine == "orders"
    assert fast.sim.engine == "native"
    np.testing.assert_array_equal(fast.sim.order_col, general.sim.order_col)
    np.testing.assert_array_equal(fast.sim.order_idx, general.sim.order_idx)
    np.testing.assert_array_equal(fast.sim.order_side, general.sim.order_side)
    np.testing.assert_allclose(fast.sim.order_size, general.sim.order_size, rtol=rtol)
    np.testing.assert_allclose(fast.sim.order_price, general.sim.order_price, rtol=rtol)
    np.testing.assert_allclose(fast.sim.order_fees, general.sim.order_fees, rtol=rtol, atol=1e-12)
    np.testing.assert_allclose(fast.sim.equity, general.sim.equity, rtol=rtol)


@pytest.mark.parametrize("execution", ["next_open", "next_close", "same_close"])
@pytest.mark.parametrize("allow_short", [False, True])
def test_signals_match_fast_kernel(data, execution, allow_short):
    strategy = ZScoreReversion(window=12, entry=1.2, allow_short=allow_short)
    config = BacktestConfig(
        init_cash=100.0, fees=0.001, fixed_fees=0.01, slippage=0.0005, execution=execution
    )
    fast = run_backtest(data, strategy, config)
    general = run_backtest(data, strategy, dataclasses.replace(config, engine="orders"))
    assert len(fast.sim.order_idx) > 100
    assert_same_simulation(fast, general)


@pytest.mark.parametrize("execution", ["next_open", "same_close"])
@pytest.mark.parametrize(
    ("strategy", "leverage"),
    [
        # sans vente à découvert, « exposition <= capital » et « achats <= cash » se confondent
        (CrossSectionalMomentum(lookback=48, top=0.25, long_short=False, gross=0.9), 1.0),
        # avec des shorts, le noyau rapide finance les achats par le produit des ventes :
        # l'égalité demande un levier qui ne rogne rien
        (CrossSectionalMomentum(lookback=48, top=0.25), 50.0),
        (ZScoreReversion(window=12, entry=1.2, allow_short=True), 50.0),
    ],
)
def test_shared_account_matches_fast_kernel(data, strategy, leverage, execution):
    config = BacktestConfig(
        init_cash=1000.0, fees=0.001, slippage=0.0005, execution=execution, portfolio="shared"
    )
    fast = run_backtest(data, strategy, config)
    general = run_backtest(
        data, strategy, dataclasses.replace(config, engine="orders", leverage=leverage)
    )
    assert len(fast.sim.order_idx) > 50
    assert_same_simulation(fast, general)


def test_leverage_one_caps_gross_exposure_of_long_short_weights(data):
    """À levier 1, un portefeuille long/short ne dépasse jamais 100 % d'exposition brute."""
    strategy = CrossSectionalMomentum(lookback=48, top=0.25)
    config = BacktestConfig(init_cash=1000.0, portfolio="shared", engine="orders")
    result = run_backtest(data, strategy, config)
    exposure = np.abs(result.sim.asset_value).sum(axis=1) / result.sim.equity
    # mesurée à la clôture, l'exposition dérive avec les prix : on la borne à l'entrée
    traded = np.unique(result.sim.order_idx)
    assert exposure[traded].max() < 1.05
    assert exposure.max() > 0.9


# --------------------------------------------------------------------------- #
# Types d'ordres
# --------------------------------------------------------------------------- #
def test_market_order_in_units_fills_at_next_open():
    result = run([(100, 100, 100, 100), (101, 103, 99, 102), (102, 102, 102, 102)], [(0, 2.0)])
    assert fills(result) == [(1, 2.0, 101.0)]
    np.testing.assert_allclose(result.sim.position[:, 0], [0.0, 2.0, 2.0])
    np.testing.assert_allclose(result.sim.equity, [1000.0, 1000.0 + 2 * (102 - 101), 1002.0])


def test_limit_buy_waits_for_its_price_and_gets_the_open_on_a_gap():
    rows = [
        (100, 100, 100, 100),
        (99, 99, 96, 98),  # bas 96 > 95 : rien
        (99, 99, 95, 97),  # touche 95 : servi à 95
        (97, 97, 97, 97),
    ]
    assert fills(run(rows, [(0, 1.0)], limits=[(0, 95.0)])) == [(2, 1.0, 95.0)]
    gap = [(100, 100, 100, 100), (93, 94, 92, 93), (93, 93, 93, 93)]
    assert fills(run(gap, [(0, 1.0)], limits=[(0, 95.0)])) == [(1, 1.0, 93.0)]


def test_limit_fill_through_requires_the_bar_to_cross_the_price():
    rows = [(100, 100, 100, 100), (99, 99, 95, 97), (97, 97, 94, 96), (96, 96, 96, 96)]
    touch = run(rows, [(0, 1.0)], limits=[(0, 95.0)])
    through = run(rows, [(0, 1.0)], {"limit_fill": "through"}, limits=[(0, 95.0)])
    assert fills(touch) == [(1, 1.0, 95.0)]
    assert fills(through) == [(2, 1.0, 95.0)]


def test_limit_sell_is_symmetric():
    rows = [(100, 100, 100, 100), (100, 104, 100, 103), (103, 106, 103, 105), (105, 105, 105, 105)]
    result = run(rows, [(0, -1.0)], limits=[(0, 105.0)])
    assert fills(result) == [(2, -1.0, 105.0)]


def test_valid_for_expires_a_resting_order():
    rows = [(100, 100, 100, 100), (99, 99, 96, 98), (98, 98, 94, 95), (95, 95, 95, 95)]
    assert fills(run(rows, [(0, 1.0)], limits=[(0, 95.0)], valid_for=1)) == []
    assert fills(run(rows, [(0, 1.0)], limits=[(0, 95.0)], valid_for=2)) == [(2, 1.0, 95.0)]


def test_stop_order_triggers_then_pays_slippage():
    rows = [
        (100, 100, 100, 100),
        (101, 104, 100, 103),  # haut 104 < 105 : rien
        (103, 106, 102, 105),  # franchit 105 : servi à 105 plus glissement
        (105, 105, 105, 105),
    ]
    result = run(rows, [(0, 1.0)], {"slippage": 0.01}, stops=[(0, 105.0)])
    assert fills(result) == [(2, 1.0, round(105.0 * 1.01, 9))]
    gap = [(100, 100, 100, 100), (107, 108, 106, 107), (107, 107, 107, 107)]
    result = run(gap, [(0, 1.0)], {"slippage": 0.01}, stops=[(0, 105.0)])
    assert fills(result) == [(1, 1.0, round(107.0 * 1.01, 9))]


def test_stop_limit_becomes_a_limit_the_bar_after_its_trigger():
    rows = [
        (100, 100, 100, 100),
        (101, 106, 101, 105),  # déclenché ici (105), limite à 103 active ensuite
        (105, 105, 104, 104),  # bas 104 > 103 : rien
        (104, 104, 102, 103),  # servi à 103
        (103, 103, 103, 103),
    ]
    result = run(rows, [(0, 1.0)], stops=[(0, 105.0)], limits=[(0, 103.0)])
    assert fills(result) == [(3, 1.0, 103.0)]


def test_new_order_replaces_the_pending_one_and_cancel_removes_it():
    rows = [*flat(2), (100, 100, 90, 95), (95, 95, 80, 85), (85, 85, 85, 85)]
    replaced = run(rows, [(0, 1.0), (1, 3.0)], limits=[(0, 92.0), (1, 82.0)])
    assert fills(replaced) == [(3, 3.0, 82.0)]
    cancelled = run(rows, [(0, 1.0)], limits=[(0, 92.0)], cancels=[1])
    assert fills(cancelled) == []


# --------------------------------------------------------------------------- #
# Tailles
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("size_type", "size", "expected"),
    [
        ("units", 3.0, 3.0),
        ("value", 500.0, 5.0),
        ("percent", 0.25, 2.5),
        ("target_units", 4.0, 4.0),
        ("target_value", 300.0, 3.0),
        ("target_percent", 0.5, 5.0),
        ("target_percent", -0.5, -5.0),
    ],
)
def test_size_types_from_a_flat_account(size_type, size, expected):
    result = run(flat(3), [(0, size)], size_type=size_type)
    assert fills(result) == [(1, expected, 100.0)]


def test_target_sizes_trade_the_difference():
    result = run(flat(5), [(0, 0.5), (1, 0.2), (2, -0.3)], size_type="target_percent")
    assert fills(result) == [(1, 5.0, 100.0), (2, -3.0, 100.0), (3, -5.0, 100.0)]
    np.testing.assert_allclose(result.sim.position[:, 0], [0, 5, 2, -3, -3])


def test_buy_is_trimmed_to_available_cash_fees_included():
    result = run(flat(3), [(0, 1.0)], {"fees": 0.01}, size_type="target_percent")
    size = 1000.0 / (100.0 * 1.01)
    np.testing.assert_allclose(result.sim.order_size, [size])
    np.testing.assert_allclose(result.sim.order_fees, [size * 100.0 * 0.01])
    np.testing.assert_allclose(result.sim.cash_cum[-1, 0], -1000.0)


def test_leverage_allows_more_than_the_cash():
    plain = run(flat(3), [(0, 3.0)], size_type="target_percent")
    levered = run(flat(3), [(0, 3.0)], {"leverage": 2.0}, size_type="target_percent")
    assert fills(plain) == [(1, 10.0, 100.0)]
    assert fills(levered) == [(1, 20.0, 100.0)]
    assert levered.sim.cash_cum[-1, 0] == -2000.0


def test_allow_short_false_only_sells_what_is_held():
    result = run(flat(5), [(0, 2.0), (1, -5.0), (2, -1.0)], {"allow_short": False})
    assert fills(result) == [(1, 2.0, 100.0), (2, -2.0, 100.0)]
    assert result.sim.position[-1, 0] == 0.0


# --------------------------------------------------------------------------- #
# Sorties attachées
# --------------------------------------------------------------------------- #
def test_stop_loss_pays_slippage_and_taker_fees():
    rows = [*flat(2), (100, 101, 89, 95), (95, 95, 95, 95)]
    result = run(
        rows,
        [(0, 1.0)],
        {"fees": 0.002, "maker_fees": 0.0, "slippage": 0.01},
        sl_stop=0.1,
        tp_stop=0.2,
    )
    entry = 100.0 * 1.01
    level = entry * 0.9
    exit_price = level * 0.99
    np.testing.assert_allclose(result.sim.order_price, [entry, exit_price])
    np.testing.assert_allclose(result.sim.order_fees, [entry * 0.002, exit_price * 0.002])
    assert list(result.sim.order_idx) == [1, 2]


def test_take_profit_fills_at_its_level_with_maker_fees():
    rows = [*flat(2), (100, 121, 100, 118), (118, 118, 118, 118)]
    result = run(rows, [(0, 1.0)], {"fees": 0.002, "maker_fees": 0.0005}, sl_stop=0.1, tp_stop=0.2)
    np.testing.assert_allclose(result.sim.order_price, [100.0, 120.0])
    np.testing.assert_allclose(result.sim.order_fees, [100.0 * 0.002, 120.0 * 0.0005])


def test_stop_is_tested_before_target_and_a_gap_fills_at_the_open():
    both = [*flat(2), (100, 125, 85, 100), (100, 100, 100, 100)]
    assert fills(run(both, [(0, 1.0)], sl_stop=0.1, tp_stop=0.2))[-1] == (2, -1.0, 90.0)
    gap = [*flat(2), (85, 86, 84, 85), (85, 85, 85, 85)]
    assert fills(run(gap, [(0, 1.0)], sl_stop=0.1))[-1] == (2, -1.0, 85.0)
    up = [*flat(2), (130, 131, 129, 130), (130, 130, 130, 130)]
    assert fills(run(up, [(0, 1.0)], tp_stop=0.2))[-1] == (2, -1.0, 130.0)


def test_short_brackets_are_mirrored():
    stopped = [*flat(2), (100, 111, 100, 105), (105, 105, 105, 105)]
    assert fills(run(stopped, [(0, -1.0)], sl_stop=0.1, tp_stop=0.2))[-1] == (2, 1.0, 110.0)
    target = [*flat(2), (100, 100, 79, 85), (85, 85, 85, 85)]
    assert fills(run(target, [(0, -1.0)], sl_stop=0.1, tp_stop=0.2))[-1] == (2, 1.0, 80.0)


def test_trailing_stop_follows_the_best_price_of_previous_bars():
    rows = [
        *flat(2),  # entrée à 100 sur la barre 1 : stop à 90
        (100, 110, 100, 108),  # plus haut 110 : stop à 99 pour les barres suivantes
        (108, 109, 100, 105),  # bas 100 > 99 : tenu
        (105, 105, 98, 99),  # touche 99
        (99, 99, 99, 99),
    ]
    result = run(rows, [(0, 1.0)], trail_stop=0.1)
    assert fills(result) == [(1, 1.0, 100.0), (4, -1.0, 99.0)]


def test_config_stops_apply_when_orders_carry_none():
    rows = [*flat(2), (100, 100, 89, 95), (95, 95, 95, 95)]
    result = run(rows, [(0, 1.0)], {"sl_stop": 0.1})
    assert fills(result) == [(1, 1.0, 100.0), (2, -1.0, 90.0)]


# --------------------------------------------------------------------------- #
# Coûts
# --------------------------------------------------------------------------- #
def test_limit_orders_pay_maker_fees_and_market_orders_taker_fees():
    rows = [*flat(2), (100, 100, 95, 97), (97, 97, 97, 97), (97, 97, 97, 97)]
    result = run(
        rows,
        [(0, 1.0), (2, -1.0)],
        {"fees": 0.002, "maker_fees": 0.0005},
        limits=[(0, 95.0)],
    )
    np.testing.assert_allclose(result.sim.order_price, [95.0, 97.0])
    np.testing.assert_allclose(result.sim.order_fees, [95.0 * 0.0005, 97.0 * 0.002])


def test_asset_fees_and_slippage_override_the_defaults():
    index = pd.date_range("2024-01-01", periods=3, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=index
    )
    data = MarketData.from_frames({"A": frame, "B": frame}, "1h", source="test")

    @dataclass(frozen=True)
    class BuyBoth(Strategy):
        def generate(self, data):
            size = pd.DataFrame(np.nan, index=data.index, columns=data.close.columns)
            size.iloc[0] = 1.0
            return Orders(size=size)

    config = BacktestConfig(
        **{**FREE, "fees": 0.001, "slippage": 0.0},
        asset_fees={"B": 0.01},
        asset_slippage={"B": 0.02},
    )
    result = run_backtest(data, BuyBoth(), config)
    np.testing.assert_allclose(result.sim.order_price, [100.0, 102.0])
    np.testing.assert_allclose(result.sim.order_fees, [0.1, 1.02])
    assert result.assumptions()["frais propres à un symbole"] == {"B": 0.01}


def test_borrow_rate_is_charged_on_short_notional_every_bar():
    rows = [(100, 100, 100, 100), (100, 100, 100, 100), (110, 110, 110, 110), (120, 120, 120, 120)]
    rate = 0.0876  # 1e-5 par barre horaire, 8 760 barres par an
    result = run(rows, [(0, -2.0)], {"borrow_rate": rate})
    per_bar = rate / 8760.0
    # barre 2 : 2 x clôture précédente (100) ; barre 3 : 2 x 110
    expected = 200.0 - 200.0 * per_bar - 220.0 * per_bar
    np.testing.assert_allclose(result.sim.cash_cum[-1, 0], expected)
    long = run(rows, [(0, 2.0)], {"borrow_rate": rate})
    np.testing.assert_allclose(long.sim.cash_cum[-1, 0], -200.0)


def test_funding_is_paid_by_longs_and_received_by_shorts():
    data = bars(flat(4))
    funding = pd.DataFrame(0.001, index=data.index, columns=data.close.columns)
    funded = data.with_funding(funding)
    long = run(funded, [(0, 2.0)])
    short = run(funded, [(0, -2.0)])
    # position prise sur la barre 1, financée sur les barres 2 et 3
    np.testing.assert_allclose(long.sim.cash_cum[-1, 0], -200.0 - 2 * 200.0 * 0.001)
    np.testing.assert_allclose(short.sim.cash_cum[-1, 0], 200.0 + 2 * 200.0 * 0.001)
    assert long.sim.engine == "orders"
    assert funded.fingerprint() != data.fingerprint()


def test_account_is_liquidated_when_its_equity_is_gone():
    rows = [*flat(2), (100, 100, 70, 70), (70, 70, 70, 70), (70, 70, 70, 70)]
    result = run(rows, [(0, 5.0), (3, 1.0)], {"leverage": 5.0}, size_type="target_percent")
    # 50 unités à 100 avec 1 000 de capital : le capital tombe à zéro à 80, dans la barre,
    # avant le bas à 70 ; le compte ne négocie plus ensuite
    assert fills(result) == [(1, 50.0, 100.0), (2, -50.0, 80.0)]
    assert result.sim.position[-1, 0] == 0.0
    assert result.sim.equity[-1] == pytest.approx(0.0, abs=1e-9)


def test_maintenance_margin_liquidates_before_equity_is_gone():
    rows = [*flat(2), (100, 100, 70, 70), (70, 70, 70, 70)]
    config = {"leverage": 5.0, "maintenance_margin": 0.05, "liquidation_fee": 0.01}
    result = run(rows, [(0, 5.0)], config, size_type="target_percent")
    # cash -4 000, 50 unités : -4 000 + 50 P = 0,05 x 50 P  =>  P = 4 000 / 47,5
    level = 4000.0 / 47.5
    assert fills(result)[-1] == (2, -50.0, pytest.approx(level))
    np.testing.assert_allclose(result.sim.order_fees[-1], 50.0 * level * 0.01)
    # le compte garde la marge restante, moins les frais de liquidation
    assert result.sim.equity[-1] == pytest.approx((0.05 - 0.01) * 50.0 * level)


def test_liquidation_at_the_open_after_a_gap_and_before_a_farther_stop():
    gap = [*flat(2), (60, 65, 55, 60), (60, 60, 60, 60)]
    result = run(gap, [(0, 5.0)], {"leverage": 5.0}, size_type="target_percent")
    assert fills(result)[-1] == (2, -50.0, 60.0)
    rows = [*flat(2), (100, 100, 70, 70), (70, 70, 70, 70)]
    # stop à 75, sous le seuil de liquidation (80) : la liquidation vient d'abord
    late = run(rows, [(0, 5.0)], {"leverage": 5.0}, size_type="target_percent", sl_stop=0.25)
    assert fills(late)[-1] == (2, -50.0, 80.0)
    # stop à 85, au-dessus : le stop vient d'abord et le compte survit
    early = run(rows, [(0, 5.0)], {"leverage": 5.0}, size_type="target_percent", sl_stop=0.15)
    assert fills(early)[-1] == (2, -50.0, 85.0)
    assert early.sim.equity[-1] == pytest.approx(250.0)


def test_stop_loss_is_tested_on_the_rest_of_the_entry_bar():
    # entrée à l'ouverture de la barre 1 (100), qui descend à 89 : stop à 90 sur cette barre
    rows = [flat(1)[0], (100, 101, 89, 95), (95, 95, 95, 95)]
    result = run(rows, [(0, 1.0)], {"slippage": 0.01}, sl_stop=0.1, tp_stop=0.005)
    entry = 101.0
    assert fills(result) == [(1, 1.0, entry), (1, -1.0, pytest.approx(entry * 0.9 * 0.99))]
    # le take-profit n'est pas testé sur la barre d'entrée (ordre inconnu dans la barre)
    up = [flat(1)[0], (100, 102, 100, 101), (101, 101, 101, 101)]
    assert fills(run(up, [(0, 1.0)], tp_stop=0.01)) == [(1, 1.0, 100.0), (2, -1.0, 101.0)]
    # exécution à la clôture : il ne reste rien de la barre d'entrée
    closing = run(rows, [(1, 1.0)], {"execution": "same_close"}, sl_stop=0.1)
    assert fills(closing) == [(1, 1.0, 95.0)]


def test_position_is_closed_at_the_last_quote_of_a_delisted_asset():
    rows = [*flat(3), (100, 100, 80, 80), *[(np.nan,) * 4] * 3]
    held = run(rows, [(0, 1.0)], {"delisting": "hold"})
    assert fills(held) == [(1, 1.0, 100.0)]
    assert held.sim.position[-1, 0] == 1.0
    # la fin n'est connue qu'à la première barre sans cotation (4), au dernier prix (80)
    closed = run(rows, [(0, 1.0), (4, 1.0)], {"fees": 0.001})
    assert fills(closed) == [(1, 1.0, 100.0), (4, -1.0, 80.0)]
    np.testing.assert_allclose(closed.sim.order_fees, [0.1, 0.08])
    assert closed.sim.position[-1, 0] == 0.0
    assert "fermées" in closed.assumptions()["actifs qui cessent d'être cotés"]
    lost = run(rows, [(0, 1.0)], {"delisting_loss": 0.5})
    assert fills(lost)[-1] == (4, -1.0, 40.0)


def test_shared_account_frees_the_capital_of_a_delisted_asset():
    index = pd.date_range("2024-01-01", periods=6, freq="1h", tz="UTC")
    alive = pd.DataFrame(100.0, index=index, columns=["open", "high", "low", "close"])
    ended = alive.copy()
    ended.iloc[3:] = np.nan
    alive["volume"] = ended["volume"] = 1.0
    data = MarketData.from_frames({"A": alive, "B": ended}, "1h", source="test")

    @dataclass(frozen=True)
    class Hold(Strategy):
        def generate(self, data):
            weights = pd.DataFrame(np.nan, index=data.index, columns=data.close.columns)
            weights.iloc[0] = [0.5, 0.5]
            weights.iloc[4] = [1.0, np.nan]  # A reprend le capital libéré par B
            return Weights(weights)

    result = run_backtest(data, Hold(), BacktestConfig(**FREE))
    assert result.sim.engine == "orders"
    assert result.sim.position[-1].tolist() == [10.0, 0.0]


# --------------------------------------------------------------------------- #
# Compte partagé
# --------------------------------------------------------------------------- #
def test_shared_account_sells_before_it_buys():
    index = pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 1.0}, index=index
    )
    # B avant A dans le panel : l'achat de B précède la vente de A dans l'ordre des colonnes
    data = MarketData.from_frames({"B": frame, "A": frame}, "1h", source="test")

    @dataclass(frozen=True)
    class Rotate(Strategy):
        def generate(self, data):
            size = pd.DataFrame(np.nan, index=data.index, columns=data.close.columns)
            size.loc[data.index[0], "A"] = 1.0
            size.loc[data.index[1], "A"] = 0.0
            size.loc[data.index[1], "B"] = 1.0
            return Orders(size=size, size_type="target_percent")

    result = run_backtest(data, Rotate(), BacktestConfig(**FREE, portfolio="shared"))
    orders = result.orders
    assert len(orders) == 3
    np.testing.assert_allclose(result.sim.position[-1], [10.0, 0.0])


# --------------------------------------------------------------------------- #
# Règles compilées
# --------------------------------------------------------------------------- #
@njit
def hold_three_bars(i, col, position, cash, equity, entry, held, open_, high, low, close, trigger):
    """Entre quand `trigger` est vrai et sort après trois barres de détention."""
    if position == 0.0:
        if trigger[i, col]:
            return oe.market(0.5, oe.TARGET_PERCENT)
        return oe.no_order()
    if held >= 3:
        return oe.close_position()
    return oe.no_order()


@dataclass(frozen=True)
class HoldThree(Strategy):
    every: int = 7

    def generate(self, data):
        trigger = pd.DataFrame(False, index=data.index, columns=data.close.columns)
        trigger.iloc[:: self.every] = True
        return OrderRule(hold_three_bars, (trigger,))


@pytest.mark.parametrize("portfolio", ["independent", "shared"])
def test_order_rule_sees_the_state_of_the_position(data, portfolio):
    config = BacktestConfig(init_cash=1000.0, fees=0.0005, portfolio=portfolio, leverage=4.0)
    result = run_backtest(data, HoldThree(), config)
    trades = result.trades
    assert len(trades) > 100
    held = (trades["exit_time"] - trades["entry_time"]) / pd.Timedelta(hours=1)
    # entrée exécutée une barre après le signal ; la sortie est émise quand la position a
    # trois barres, et exécutée la barre suivante
    assert set(held[trades["status"] == "closed"]) == {4.0}


@njit
def scale_in(i, col, position, cash, equity, entry, held, open_, high, low, close):
    """Achète une unité à chaque baisse sous le prix moyen, tout vendu 5 % au-dessus."""
    price = close[i, col]
    if position == 0.0:
        return oe.market(1.0)
    if price > entry * 1.05:
        return oe.close_position()
    if price < entry * 0.97 and position < 4.0:
        return oe.market(1.0)
    return oe.no_order()


def test_order_rule_can_pyramid_with_average_entry_price():
    rows = [
        (100, 100, 100, 100),
        (100, 100, 100, 100),  # achat 1 à 100
        (96, 96, 96, 96),  # 96 < 97 : renfort émis
        (96, 96, 96, 96),  # achat 2 à 96, prix moyen 98
        (104, 104, 104, 104),  # 104 > 98 x 1,05 = 102,9 : sortie émise
        (104, 104, 104, 104),  # vente de 2 à 104
        (104, 104, 104, 104),
    ]

    @dataclass(frozen=True)
    class Pyramid(Strategy):
        def generate(self, data):
            return OrderRule(scale_in)

    result = run_backtest(bars(rows), Pyramid(), BacktestConfig(**FREE))
    assert fills(result)[:3] == [(1, 1.0, 100.0), (3, 1.0, 96.0), (5, -2.0, 104.0)]


# --------------------------------------------------------------------------- #
# Garde-fous
# --------------------------------------------------------------------------- #
def test_orders_do_not_depend_on_future_bars(data):
    """Tronquer le panel ne change aucun ordre déjà passé."""
    strategy = HoldThree()
    config = BacktestConfig(init_cash=1000.0, sl_stop=0.01, trail_stop=0.02)
    full = run_backtest(data, strategy, config)
    cut = 900
    part = run_backtest(data.bars(0, cut), strategy, config)
    np.testing.assert_array_equal(full.sim.position[:cut], part.sim.position)
    np.testing.assert_array_equal(full.sim.cash_cum[:cut], part.sim.cash_cum)


@njit
def flip_every_bar(i, col, position, cash, equity, entry, held, open_, high, low, close):
    return oe.market(1.0 if position <= 0.0 else -1.0)


def test_more_orders_than_the_first_capacity_are_all_recorded(monkeypatch):
    """Une règle compilée n'annonce pas ses ordres : le tampon déborde, la simulation repart."""
    from backtest_lib import engine

    @dataclass(frozen=True)
    class Flip(Strategy):
        def generate(self, data):
            return OrderRule(flip_every_bar)

    monkeypatch.setattr(engine, "_ORDER_GUESS", 16)
    n = 300
    result = run_backtest(bars(flat(n)), Flip(), BacktestConfig(**FREE))
    assert len(result.sim.order_idx) == n - 1
    assert list(result.sim.order_idx[:3]) == [1, 2, 3]
    np.testing.assert_allclose(result.sim.position[1:6, 0], [1, 0, 1, 0, 1])


def test_orders_known_in_advance_size_their_buffers_exactly():
    n = 6000
    result = run(flat(n), [(bar, 1.0 if bar % 2 == 0 else -1.0) for bar in range(n - 1)])
    assert len(result.sim.order_idx) == n - 1
    assert result.sim.position[-1, 0] == 1.0


def test_reference_engine_refuses_what_only_the_order_engine_models(data):
    with pytest.raises(ValueError, match="moteur d'ordres"):
        run_backtest(data, HoldThree(), BacktestConfig(engine="vectorbt", portfolio="independent"))
    with pytest.raises(ValueError, match="moteur d'ordres"):
        run_backtest(data, ZScoreReversion(), BacktestConfig(engine="vectorbt", trail_stop=0.1))


@pytest.mark.parametrize(
    "bad",
    [
        {"limit_fill": "maybe"},
        {"leverage": 0.0},
        {"borrow_rate": -0.1},
        {"trail_stop": -0.1},
        {"asset_fees": {"A": -0.01}},
    ],
)
def test_config_validation(bad):
    with pytest.raises(ValueError):
        BacktestConfig(**bad)


def test_orders_validation(data):
    size = pd.DataFrame(np.nan, index=data.index, columns=data.close.columns)
    with pytest.raises(ValueError, match="size_type"):
        Orders(size=size, size_type="lots")
    with pytest.raises(ValueError, match="valid_for"):
        Orders(size=size, valid_for=-1)


def test_assumptions_describe_the_order_engine(data):
    config = BacktestConfig(borrow_rate=0.05, trail_stop=0.03, leverage=2.0)
    result = run_backtest(data, ZScoreReversion(allow_short=True), config)
    notes = result.assumptions()
    assert notes["moteur"] == "orders"
    assert "0.05" in notes["coût d'emprunt des ventes à découvert"]
    assert "stop suiveur" in notes["stops"]
    assert notes["levier maximal"] == 2.0
    assert np.isfinite(result.summary()["total_return"])


# --------------------------------------------------------------------------- #
# Plusieurs ordres en attente
# --------------------------------------------------------------------------- #
def column(data, pairs):
    out = pd.DataFrame(np.nan, index=data.index, columns=data.close.columns)
    for bar, value in pairs:
        out.iloc[bar, 0] = value
    return out


@dataclass(frozen=True)
class Slotted(Strategy):
    """Ordres par emplacement : `legs` = ((tailles, limites, stops), ...)."""

    legs: tuple = ()
    oco: tuple = ()
    valid_for: int = 0

    def generate(self, data):
        slots = tuple(
            Orders(
                size=column(data, sizes),
                limit=column(data, limits) if limits else None,
                stop=column(data, stops) if stops else None,
                valid_for=self.valid_for,
            )
            for sizes, limits, stops in self.legs
        )
        return OrderSlots(slots, self.oco)


def test_oco_breakout_entry_cancels_the_other_side():
    rows = [*flat(2), (100, 106, 99, 105), (105, 105, 90, 92), (92, 92, 92, 92)]
    up = (((0, 1.0),), (), ((0, 105.0),))
    down = (((0, -1.0),), (), ((0, 95.0),))
    data = bars(rows)
    both = run_backtest(data, Slotted(legs=(up, down), oco=(1, 1)), BacktestConfig(**FREE))
    # le stop d'achat à 105 part sur la barre 2 ; celui de vente à 95 est annulé
    assert fills(both) == [(2, 1.0, 105.0)]
    free = run_backtest(data, Slotted(legs=(up, down)), BacktestConfig(**FREE))
    # sans OCO, la vente à 95 reste en attente et retourne... à plat la position
    assert fills(free) == [(2, 1.0, 105.0), (3, -1.0, 95.0)]


def test_limit_ladder_fills_in_the_order_the_bar_reaches_it():
    rows = [*flat(2), (100, 100, 90, 95), (95, 95, 95, 95)]
    legs = (
        (((0, 1.0),), ((0, 92.0),), ()),
        (((0, 1.0),), ((0, 98.0),), ()),
        (((0, 1.0),), ((0, 80.0),), ()),
    )
    result = run_backtest(bars(rows), Slotted(legs=legs), BacktestConfig(**FREE))
    assert fills(result) == [(2, 1.0, 98.0), (2, 1.0, 92.0)]
    assert result.sim.position[-1, 0] == 2.0


def test_cancel_of_one_slot_leaves_the_others():
    rows = [*flat(3), (100, 100, 90, 95)]
    data = bars(rows)

    @dataclass(frozen=True)
    class CancelOne(Strategy):
        def generate(self, data):
            keep = Orders(size=column(data, [(0, 1.0)]), limit=column(data, [(0, 92.0)]))
            dropped = Orders(
                size=column(data, [(0, 1.0)]),
                limit=column(data, [(0, 98.0)]),
                cancel=column(data, [(1, 1.0)]).notna(),
            )
            return OrderSlots((keep, dropped))

    assert fills(run_backtest(data, CancelOne(), BacktestConfig(**FREE))) == [(3, 1.0, 92.0)]


def test_rule_with_several_orders_per_bar_places_a_bracket():
    @njit
    def bracket(i, col, position, cash, equity, entry, held, open_, high, low, close):
        if i == 0:
            return (
                oe.limit(1.0, 95.0, slot=0, oco=1),
                oe.limit(-1.0, 105.0, slot=1, oco=1),
            )
        return (oe.no_order(), oe.no_order())

    @dataclass(frozen=True)
    class Bracket(Strategy):
        def generate(self, data):
            return OrderRule(bracket, orders_per_bar=2)

    rows = [*flat(2), (100, 101, 94, 96), (96, 106, 96, 104)]
    result = run_backtest(bars(rows), Bracket(), BacktestConfig(**FREE))
    # l'achat à 95 part, la vente à 105 du même groupe est annulée
    assert fills(result) == [(2, 1.0, 95.0)]
    with pytest.raises(ValueError, match="orders_per_bar"):
        OrderRule(bracket, orders_per_bar=5)
