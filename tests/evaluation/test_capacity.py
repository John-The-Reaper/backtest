"""Capacité du moteur d'ordres : plafond de participation, exécution partielle, impact.

Les scénarios sont construits à la main sur un actif, sans frais ni glissement sauf
mention, pour que chaque exécution se vérifie de tête ; les propriétés générales sont
ensuite vérifiées sur le panel aléatoire commun.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from backtest_lib import BacktestConfig, MarketData, run_backtest
from backtest_lib.evaluation.capacity import capacity_curve, order_participation, participation
from backtest_lib.strategies import CrossSectionalMomentum, ZScoreReversion
from backtest_lib.strategy import Orders, Strategy

FREE = {"init_cash": 100_000.0, "fees": 0.0, "slippage": 0.0, "benchmark": None}
QUARTER = {"max_participation": 0.25}


def panel(rows, volume=20.0, symbol="A"):
    """Panel d'un actif depuis des lignes `(open, high, low, close)` et un volume par barre."""
    index = pd.date_range("2024-01-01", periods=len(rows), freq="1h", tz="UTC")
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index, dtype=float)
    frame["volume"] = volume
    return MarketData.from_frames({symbol: frame}, "1h", source="test")


def flat(n, price=100.0):
    return [(price, price, price, price)] * n


@dataclass(frozen=True)
class Scripted(Strategy):
    """Ordres donnés barre par barre : `((barre, taille), ...)` et les champs d'`Orders`."""

    sizes: tuple = ()
    limits: tuple = ()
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
            cancel=frame([(bar, True) for bar in self.cancels], False, bool)
            if self.cancels
            else None,
            **dict(self.options),
        )


def run(data, sizes, config=None, *, limits=(), cancels=(), **options):
    strategy = Scripted(tuple(sizes), tuple(limits), tuple(cancels), tuple(options.items()))
    return run_backtest(data, strategy, BacktestConfig(**{**FREE, **(config or {})}))


def fills(result):
    sim = result.sim
    return [
        (int(i), round(float(s) * (1 if side == 0 else -1), 9), round(float(p), 9))
        for i, s, p, side in zip(
            sim.order_idx, sim.order_size, sim.order_price, sim.order_side, strict=True
        )
    ]


# --------------------------------------------------------------------------- #
# Plafond de participation et sort du reste
# --------------------------------------------------------------------------- #
def test_an_order_larger_than_the_cap_is_served_over_several_bars():
    result = run(panel(flat(6)), [(0, 12.0)], QUARTER)
    # 25 % de 20 = 5 unités par barre : 5, 5, puis les 2 qui restent
    assert fills(result) == [(1, 5.0, 100.0), (2, 5.0, 100.0), (3, 2.0, 100.0)]
    np.testing.assert_allclose(result.sim.position[:, 0], [0, 5, 10, 12, 12, 12])


def test_unfilled_cancel_drops_what_the_bar_could_not_serve():
    result = run(panel(flat(6)), [(0, 12.0)], {**QUARTER, "unfilled": "cancel"})
    assert fills(result) == [(1, 5.0, 100.0)]


def test_without_a_cap_the_whole_order_is_served_whatever_the_volume():
    result = run(panel(flat(4)), [(0, 12.0)])
    assert fills(result) == [(1, 12.0, 100.0)]
    assert result.sim.engine == "orders"


def test_the_rest_of_a_value_order_is_carried_in_units_not_in_value():
    rows = [(100, 100, 100, 100), (100, 200, 100, 200), (200, 200, 200, 200), *flat(2, 200.0)]
    result = run(panel(rows), [(0, 1000.0)], QUARTER, size_type="value")
    # 1 000 à 100 = 10 unités ; le prix double, il reste 5 unités à acheter, pas 500 de valeur
    assert fills(result) == [(1, 5.0, 100.0), (2, 5.0, 200.0)]


def test_a_carried_target_is_read_again_and_a_new_order_replaces_it():
    result = run(panel(flat(6)), [(0, 12.0), (1, 0.0)], QUARTER, size_type="target_units")
    # la cible de 12 n'a servi que 5 unités quand la cible 0 la remplace
    assert fills(result) == [(1, 5.0, 100.0), (2, -5.0, 100.0)]


def test_cancel_removes_a_carried_order():
    result = run(panel(flat(6)), [(0, 12.0)], QUARTER, cancels=[1])
    assert fills(result) == [(1, 5.0, 100.0)]


@pytest.mark.parametrize("config", [QUARTER, {"market_impact": 0.1}])
def test_a_bar_without_volume_serves_nothing_and_the_order_waits(config):
    data = panel(flat(6), volume=[20.0, 0.0, np.nan, 20.0, 20.0, 20.0])
    result = run(data, [(0, 2.0)], config)
    assert [(i, size) for i, size, _ in fills(result)] == [(3, 2.0)]


def test_a_limit_order_keeps_its_price_and_its_lifetime_while_partly_served():
    rows = [
        (100, 100, 100, 100),
        (100, 100, 94, 96),  # touche 95 : 5 unités
        (96, 97, 96, 96),  # ne touche pas
        (96, 96, 95, 95),  # touche 95 : 5 unités, dernière barre de validité
        (95, 95, 94, 94),  # ordre expiré
        (94, 94, 94, 94),
    ]
    result = run(panel(rows), [(0, 12.0)], QUARTER, limits=[(0, 95.0)], valid_for=3)
    assert fills(result) == [(1, 5.0, 95.0), (3, 5.0, 95.0)]


def test_the_cap_is_shared_by_every_fill_of_the_bar():
    # `same_close` : le reste reporté passe à la clôture de la barre 1, où un nouvel ordre
    # arrive ; les deux ne peuvent pas prendre plus de 5 unités à eux deux
    config = {**QUARTER, "execution": "same_close"}
    result = run(panel(flat(5)), [(0, 12.0), (1, 12.0)], config)
    per_bar = pd.Series(dict.fromkeys(range(5), 0.0))
    for bar, size, _ in fills(result):
        per_bar[bar] += abs(size)
    assert per_bar.max() <= 5.0 + 1e-9
    assert per_bar[0] == 5.0
    assert per_bar[1] == 5.0


# --------------------------------------------------------------------------- #
# Sorties attachées
# --------------------------------------------------------------------------- #
STOPPED = [
    (100, 100, 100, 100),
    (100, 100, 100, 100),  # entrée de 10 unités à 100
    (100, 100, 89, 95),  # stop à 90 franchi : 5 unités seulement
    (96, 97, 96, 96),  # le prix est repassé au-dessus du stop
    (96, 96, 96, 96),
    (89, 89, 89, 89),
]
VOLUMES = [1000.0, 1000.0, 20.0, 20.0, 20.0, 20.0]


def test_a_stop_loss_served_in_part_sends_the_rest_at_market():
    result = run(panel(STOPPED, VOLUMES), [(0, 10.0)], QUARTER, sl_stop=0.1)
    # le stop est déclenché : le reste part à l'ouverture suivante, même au-dessus du niveau
    assert fills(result) == [(1, 10.0, 100.0), (2, -5.0, 90.0), (3, -5.0, 96.0)]


def test_with_unfilled_cancel_a_stop_loss_waits_for_its_level_again():
    config = {**QUARTER, "unfilled": "cancel"}
    result = run(panel(STOPPED, VOLUMES), [(0, 10.0)], config, sl_stop=0.1)
    assert fills(result) == [(1, 10.0, 100.0), (2, -5.0, 90.0), (5, -5.0, 89.0)]


def test_a_take_profit_served_in_part_waits_for_its_level_again():
    rows = [
        (100, 100, 100, 100),
        (100, 100, 100, 100),
        (100, 111, 100, 105),  # objectif 110 touché : 5 unités
        (105, 106, 104, 105),
        (105, 112, 105, 110),  # touché de nouveau : le reste
        (110, 110, 110, 110),
    ]
    result = run(panel(rows, VOLUMES), [(0, 10.0)], QUARTER, tp_stop=0.1)
    assert fills(result) == [(1, 10.0, 100.0), (2, -5.0, 110.0), (4, -5.0, 110.0)]


# --------------------------------------------------------------------------- #
# Impact de marché
# --------------------------------------------------------------------------- #
def test_market_orders_pay_a_square_root_impact_on_both_sides():
    data = panel(flat(5), volume=16.0)
    result = run(data, [(0, 4.0), (2, 0.0)], {"market_impact": 0.1}, size_type="target_units")
    # sqrt(4 / 16) = 0,5 ; m = 0,1 x 0,5 = 5 % : achat à 100 x 1,05, vente à 100 / 1,05
    assert fills(result) == [(1, 4.0, 105.0), (3, -4.0, round(100.0 / 1.05, 9))]


def test_impact_comes_on_top_of_slippage():
    data = panel(flat(3), volume=16.0)
    result = run(data, [(0, 4.0)], {"market_impact": 0.1, "slippage": 0.01})
    np.testing.assert_allclose(result.sim.order_price, [100.0 * 1.01 * 1.05])


def test_impact_is_computed_on_what_the_bar_serves():
    data = panel(flat(4), volume=16.0)
    result = run(data, [(0, 6.0)], {"market_impact": 0.1, **QUARTER})
    # 4 unités puis 2 : sqrt(4 / 16) = 0,5 puis sqrt(2 / 16)
    expected = [100.0 * 1.05, 100.0 * (1 + 0.1 * np.sqrt(2 / 16))]
    np.testing.assert_allclose(result.sim.order_price, expected)
    np.testing.assert_allclose(result.sim.order_size, [4.0, 2.0])


def test_limit_orders_and_take_profits_pay_no_impact_but_stop_losses_do():
    rows = [
        (100, 100, 100, 100),
        (100, 100, 94, 96),  # limite à 95 servie
        (96, 106, 96, 100),  # objectif 104,5 servi
        (100, 100, 100, 100),
        (100, 100, 100, 100),  # second achat limite à 100 (touché)
        (100, 100, 89, 90),  # stop à 90 : impact
    ]
    data = panel(rows, volume=16.0)
    config = {"market_impact": 0.1}
    result = run(data, [(0, 4.0), (3, 4.0)], config, limits=[(0, 95.0), (3, 100.0)], tp_stop=0.1)
    assert fills(result)[:3] == [(1, 4.0, 95.0), (2, -4.0, 104.5), (4, 4.0, 100.0)]
    stopped = run(data, [(3, 4.0)], config, limits=[(3, 100.0)], sl_stop=0.1)
    assert fills(stopped) == [(4, 4.0, 100.0), (5, -4.0, round(90.0 / 1.05, 9))]


def test_impact_window_scales_by_the_volatility_known_at_the_previous_close():
    rng = np.random.default_rng(3)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, 60)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    rows = list(zip(open_, np.maximum(open_, close), np.minimum(open_, close), close, strict=True))
    data = panel(rows, volume=4.0)
    config = {"market_impact": 2.0, "impact_window": 10}
    result = run(data, [(3, 1.0), (40, 1.0)], config)
    sigma = pd.Series(close).pct_change().rolling(10).std()
    # barre 4 : fenêtre pas encore pleine, pas d'impact ; barre 41 : sigma de la barre 40
    expected = [open_[4], open_[41] * (1 + 2.0 * sigma[40] * np.sqrt(1 / 4))]
    np.testing.assert_allclose(result.sim.order_price, expected, rtol=1e-12)
    assert sigma[40] > 0


# --------------------------------------------------------------------------- #
# Propriétés sur un panel aléatoire
# --------------------------------------------------------------------------- #
def taken_per_bar(result):
    sim = result.sim
    taken = np.zeros(sim.close.shape)
    np.add.at(taken, (sim.order_idx, sim.order_col), sim.order_size)
    return taken


@pytest.mark.parametrize("portfolio", ["independent", "shared"])
@pytest.mark.parametrize("execution", ["next_open", "same_close"])
@pytest.mark.parametrize("unfilled", ["carry", "cancel"])
def test_fills_never_take_more_than_the_cap(data, portfolio, execution, unfilled):
    config = BacktestConfig(
        init_cash=50_000.0,
        portfolio=portfolio,
        execution=execution,
        max_participation=0.1,
        unfilled=unfilled,
        market_impact=0.05,
        sl_stop=0.03,
        tp_stop=0.05,
    )
    result = run_backtest(data, ZScoreReversion(allow_short=True), config)
    free = run_backtest(
        data,
        ZScoreReversion(allow_short=True),
        BacktestConfig(
            init_cash=50_000.0,
            portfolio=portfolio,
            execution=execution,
            sl_stop=0.03,
            tp_stop=0.05,
            engine="orders",
        ),
    )
    volume = data.volume.to_numpy()
    taken = taken_per_bar(result)
    assert (result.sim.equity > 0).all()  # pas de liquidation, seule exécution hors plafond
    assert (taken <= 0.1 * volume * (1 + 1e-9)).all()
    assert (taken >= 0.1 * volume * (1 - 1e-9)).any()  # le plafond a bien mordu
    assert (taken_per_bar(free) > 0.1 * volume).any()
    assert np.isfinite(result.summary()["total_return"])


def test_weights_are_capped_in_the_shared_account(data):
    config = BacktestConfig(init_cash=200_000.0, portfolio="shared", max_participation=0.05)
    result = run_backtest(data, CrossSectionalMomentum(lookback=24), config)
    assert result.sim.engine == "orders"
    assert len(result.sim.order_idx) > 0
    assert (taken_per_bar(result) <= 0.05 * data.volume.to_numpy() * (1 + 1e-9)).all()


def test_a_cap_that_never_binds_changes_nothing(data):
    strategy = ZScoreReversion(allow_short=True)
    base = BacktestConfig(engine="orders", sl_stop=0.03)
    loose = BacktestConfig(max_participation=1.0, sl_stop=0.03)
    plain = run_backtest(data, strategy, base)
    # même panel, volumes multipliés : le plafond ne mord jamais
    scaled = MarketData.from_frames(
        {
            symbol: pd.DataFrame(
                {
                    "open": data.open[symbol],
                    "high": data.high[symbol],
                    "low": data.low[symbol],
                    "close": data.close[symbol],
                    "volume": data.volume[symbol] * 1e9,
                }
            )
            for symbol in data.symbols
        },
        "1h",
        source="synthetic",
    )
    capped = run_backtest(scaled, strategy, loose)
    np.testing.assert_array_equal(plain.sim.order_idx, capped.sim.order_idx)
    np.testing.assert_array_equal(plain.sim.order_size, capped.sim.order_size)
    np.testing.assert_array_equal(plain.sim.order_price, capped.sim.order_price)
    np.testing.assert_array_equal(plain.sim.equity, capped.sim.equity)


def test_capacity_does_not_depend_on_future_bars(data):
    config = BacktestConfig(
        init_cash=50_000.0, max_participation=0.1, market_impact=1.0, impact_window=24
    )
    strategy = ZScoreReversion(allow_short=True)
    cut = 900
    whole = run_backtest(data, strategy, config).sim
    part = run_backtest(data.bars(0, cut), strategy, config).sim
    known = whole.order_idx < cut
    assert known.sum() > 50
    np.testing.assert_array_equal(whole.order_idx[known], part.order_idx)
    np.testing.assert_array_equal(whole.order_col[known], part.order_col)
    np.testing.assert_array_equal(whole.order_size[known], part.order_size)
    np.testing.assert_array_equal(whole.order_price[known], part.order_price)


def test_impact_costs_more_as_capital_grows(data):
    config = BacktestConfig(market_impact=0.02, fees=0.0, slippage=0.0)
    capitals = [100.0, 1000.0, 10_000.0, 100_000.0]
    curve = capacity_curve(data, ZScoreReversion(), config, capitals)
    assert list(curve.index) == capitals
    assert curve["total_return"].is_monotonic_decreasing
    assert curve["total_return"].iloc[0] - curve["total_return"].iloc[-1] > 0.05
    assert curve["median_participation"].is_monotonic_increasing
    assert curve["orders"].nunique() == 1  # sans plafond, les mêmes ordres à toute taille


def test_a_cap_leaves_a_large_capital_uninvested(data):
    config = BacktestConfig(max_participation=0.2, fees=0.0, slippage=0.0)
    curve = capacity_curve(data, ZScoreReversion(), config, [100.0, 1_000_000.0])
    assert curve["max_participation"].max() <= 0.2 * (1 + 1e-9)
    exposure = curve["mean_gross_exposure"]
    assert exposure.iloc[0] > 0.2
    assert exposure.iloc[1] < 0.5 * exposure.iloc[0]


def test_capacity_curve_refuses_a_config_without_capacity(data):
    with pytest.raises(ValueError, match="max_participation ou market_impact"):
        capacity_curve(data, ZScoreReversion(), BacktestConfig(), [1000.0])
    with pytest.raises(ValueError, match="capitals"):
        capacity_curve(data, ZScoreReversion(), BacktestConfig(market_impact=0.1), [])


def test_participation_reports_what_orders_took_of_the_volume():
    data = panel(flat(6), volume=[20.0, 20.0, 10.0, 0.0, 20.0, 20.0])
    result = run(data, [(0, 2.0), (1, 1.0), (2, -3.0)])
    # 2 sur 20, 1 sur 10, puis 3 sur une barre sans volume (pas de plafond : servi)
    np.testing.assert_allclose(order_participation(result), [0.1, 0.1, np.nan])
    table = participation(result, levels=(0.05, 0.5))
    assert list(table.index) == ["A", "ALL"]
    row = table.loc["ALL"]
    assert row["orders"] == 3
    assert row["no_volume"] == 1
    np.testing.assert_allclose(row[["mean", "median", "max"]], 0.1)
    assert row["above_0.05"] == 1.0
    assert row["above_0.5"] == 0.0


# --------------------------------------------------------------------------- #
# Configuration et compte rendu
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bad",
    [
        {"max_participation": 0.0},
        {"max_participation": 1.5},
        {"unfilled": "later"},
        {"market_impact": -0.1},
        {"impact_window": 1},
    ],
)
def test_config_validation(bad):
    with pytest.raises(ValueError):
        BacktestConfig(**bad)


@pytest.mark.parametrize("config", [QUARTER, {"market_impact": 0.1}])
def test_capacity_needs_a_panel_with_volume(config):
    with pytest.raises(ValueError, match="volume"):
        run(panel(flat(4), volume=np.nan), [(0, 1.0)], config)


def test_capacity_routes_to_the_order_engine_and_shows_in_the_assumptions(data):
    assert not BacktestConfig().needs_orders
    assert BacktestConfig(max_participation=0.1).needs_orders
    assert BacktestConfig(market_impact=0.5).needs_orders
    plain = run_backtest(data, ZScoreReversion(), BacktestConfig(engine="orders")).assumptions()
    assert "aucune limite" in plain["capacité"]
    assert "non modélisé" in plain["impact de marché"]
    config = BacktestConfig(max_participation=0.1, market_impact=0.8, impact_window=48)
    notes = run_backtest(data, ZScoreReversion(), config).assumptions()
    assert notes["moteur"] == "orders"
    assert "0.1 du volume" in notes["capacité"]
    assert "attend" in notes["capacité"]
    assert "0.8" in notes["impact de marché"]
    assert "48 barres" in notes["impact de marché"]
    assert "hors plafond" in notes["liquidation"]
