"""Le noyau numba doit donner les mêmes ordres, le même capital et les mêmes trades
que vectorbt, moteur de référence, et les voies rapides les mêmes chiffres que les
fonctions publiques qu'elles remplacent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import BacktestConfig, MarketData, kernel, metrics, run_backtest, run_sweep
from backtest_lib.research.stats import zscore
from backtest_lib.simulation.engine import _target_matrix, simulate, simulate_returns
from backtest_lib.strategies import REGISTRY, ZScoreReversion
from backtest_lib.strategy import Signals, Strategy, Weights

STRATEGY_KWARGS = {
    "PairsSpread": {"pairs": (("A1/USD", "A2/USD"),), "hedge_window": 100},
    "LeadSpreadReversion": {"lead": "A0/USD", "lead_filter_window": 24},
    "CrossSectionalMomentum": {"lookback": 48, "top": 0.25},
    "PortfolioStrategy": {
        "base": REGISTRY["CrossSectionalMomentum"](lookback=48, top=0.25),
        "target_vol": 0.5,
        "neutral": "beta",
        "risk_window": 48,
        "max_gross": 1.0,
    },
}


def gappy_data(seed: int = 3) -> MarketData:
    """Panel avec cotations manquantes et un actif listé tardivement."""
    frames = make_frames(n_bars=900, n_assets=5, seed=seed)
    rng = np.random.default_rng(seed)
    for position, frame in enumerate(frames.values()):
        missing = rng.random(len(frame)) < 0.03
        missing[-1] = False  # coté jusqu'au bout : un actif qui disparaît change de moteur
        frame.loc[frame.index[missing], ["open", "high", "low", "close"]] = np.nan
        if position == 4:
            frame.iloc[:200] = np.nan
    return MarketData.from_frames(frames, "1h", source="synthetic")


def assert_same_simulation(native, reference) -> None:
    assert native.sim.engine == "native" and reference.sim.engine == "vectorbt"
    for name in ("order_col", "order_idx", "order_side"):
        np.testing.assert_array_equal(getattr(native.sim, name), getattr(reference.sim, name))
    for name in ("order_size", "order_price", "order_fees"):
        np.testing.assert_allclose(
            getattr(native.sim, name), getattr(reference.sim, name), rtol=1e-10, atol=1e-10
        )
    # le capital vient des tableaux du noyau d'un côté, de vectorbt lui-même de l'autre
    value = reference.portfolio.value()
    total = value if isinstance(value, pd.Series) else value.sum(axis=1)
    np.testing.assert_allclose(native.equity.to_numpy(), total.to_numpy(), rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(
        native.asset_value.to_numpy(),
        reference.portfolio.asset_value(group_by=False).to_numpy(),
        rtol=1e-9,
        atol=1e-7,
    )
    records = reference.portfolio.trades.records_arr
    mine = native.sim.trade_records
    assert len(mine) == len(records)
    # vectorbt laisse NaN un trade ouvert sur un actif sans dernière cotation ; le noyau
    # le valorise au dernier prix connu, comme le capital
    for column, name in (
        (1, "size"),
        (3, "entry_price"),
        (6, "exit_price"),
        (8, "pnl"),
        (9, "return"),
    ):
        known = np.isfinite(records[name])
        assert known[records["status"] == 1].all() and np.isfinite(mine[:, column]).all()
        np.testing.assert_allclose(mine[known, column], records[name][known], rtol=1e-8, atol=1e-8)
    for column, name in ((2, "entry_idx"), (5, "exit_idx"), (10, "direction"), (11, "status")):
        np.testing.assert_array_equal(mine[:, column].astype(int), records[name])
    pd.testing.assert_series_equal(native.summary(), reference.summary(), rtol=1e-7, atol=1e-9)
    pd.testing.assert_frame_equal(native.per_asset(), reference.per_asset(), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("portfolio", ["independent", "shared"])
@pytest.mark.parametrize("execution", ["next_open", "same_close"])
def test_native_engine_matches_vectorbt_for_every_strategy(data, name, portfolio, execution):
    strategy = REGISTRY[name](**STRATEGY_KWARGS.get(name, {}))
    output = strategy.generate(data)
    if isinstance(output, Weights) and portfolio == "independent":
        pytest.skip("les poids cibles exigent un compte partagé")
    costs = {"fees": 0.001, "fixed_fees": 0.25, "slippage": 0.0005, "execution": execution}
    native = run_backtest(data, strategy, BacktestConfig(portfolio=portfolio, **costs))
    reference = run_backtest(
        data, strategy, BacktestConfig(portfolio=portfolio, engine="vectorbt", **costs)
    )
    assert len(native.orders) > 0
    assert_same_simulation(native, reference)


@dataclass(frozen=True)
class RandomSignals(Strategy):
    """Signaux tirés au hasard, shorts compris : couvre les conflits et les retournements."""

    seed: int = 0
    shorts: bool = True

    def generate(self, data: MarketData) -> Signals:
        rng = np.random.default_rng(self.seed)
        shape = data.close.shape
        frames = [
            pd.DataFrame(rng.random(shape) < p, index=data.index, columns=data.close.columns)
            for p in (0.08, 0.08, 0.06, 0.06)
        ]
        return Signals(*frames) if self.shorts else Signals(frames[0], frames[1])


@dataclass(frozen=True)
class RandomWeights(Strategy):
    seed: int = 0

    def generate(self, data: MarketData) -> Weights:
        rng = np.random.default_rng(self.seed)
        shape = data.close.shape
        weights = rng.dirichlet(np.ones(shape[1]), shape[0]) * rng.choice([-1.0, 1.0], shape)
        weights[rng.random(shape) < 0.6] = np.nan
        weights[rng.random(shape) < 0.03] = 0.0
        return Weights(pd.DataFrame(weights, index=data.index, columns=data.close.columns))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("shorts", [False, True])
def test_native_engine_matches_vectorbt_on_random_signals_with_gaps(seed, shorts):
    data = gappy_data(seed)
    costs = {"init_cash": 500.0, "fees": 0.002 * (seed % 2), "fixed_fees": 0.5 * (seed % 3 == 0)}
    for portfolio in ("independent", "shared"):
        strategy = RandomSignals(seed=seed, shorts=shorts)
        native = run_backtest(data, strategy, BacktestConfig(portfolio=portfolio, **costs))
        reference = run_backtest(
            data, strategy, BacktestConfig(portfolio=portfolio, engine="vectorbt", **costs)
        )
        assert_same_simulation(native, reference)


@pytest.mark.parametrize("seed", range(6))
def test_native_engine_matches_vectorbt_on_random_weights_with_gaps(seed):
    data = gappy_data(seed)
    config = {"portfolio": "shared", "fees": 0.001, "rebalance_tolerance": 0.02 * (seed % 2)}
    native = run_backtest(data, RandomWeights(seed), BacktestConfig(**config))
    reference = run_backtest(data, RandomWeights(seed), BacktestConfig(engine="vectorbt", **config))
    assert_same_simulation(native, reference)


def reference_targets(data, output, config, trade_from=None) -> pd.DataFrame:
    """Consignes du compte partagé recalculées en pandas, sans le noyau (oracle du test)."""
    price = data.open if config.execution == "next_open" else data.close
    align = lambda frame: frame.reindex(index=data.index, columns=data.close.columns)
    if isinstance(output, Signals):
        entries, exits = align(output.entries).fillna(False), align(output.exits).fillna(False)
        tradable = (entries | exits).any()
        if output.has_shorts:
            tradable |= align(output.short_entries).fillna(False).any()
        size = config.position_size
        size = size if size is not None else 1.0 / max(int(tradable.sum()), 1)
        target = align(output.positions()) * size
    else:
        target = align(output.weights)
    target = target.astype("float64")
    if trade_from is not None:
        target = target.where(
            pd.Series(target.index >= trade_from, index=target.index), 0.0, axis=0
        )
    values = target.shift(config.delay).to_numpy()
    out = np.full(values.shape, np.nan)
    tolerance = config.rebalance_tolerance
    for col in range(values.shape[1]):
        last = 0.0
        for t in range(values.shape[0]):
            wanted = values[t, col]
            if np.isnan(wanted):
                continue
            if tolerance <= 0:
                emit, last = wanted != last, wanted
            else:
                # un retour à zéro est toujours exécuté : on ne garde pas de reliquat
                emit = abs(wanted - last) > tolerance or (wanted == 0.0 and last != 0.0)
                last = wanted if emit else last
            if emit:
                out[t, col] = wanted
    orders = pd.DataFrame(out, index=data.index, columns=data.close.columns)
    # aucun ordre possible sur une barre sans prix
    return orders.where(price.notna() & data.close.notna())


@pytest.mark.parametrize("name", ["ZScoreReversion", "CrossSectionalMomentum", "PairsSpread"])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"execution": "same_close"},
        {"rebalance_tolerance": 0.02},
        {"execution": "next_close", "position_size": 0.1},
    ],
    ids=str,
)
@pytest.mark.parametrize("unaligned", [False, True])
def test_shared_targets_match_the_pandas_reference(name, options, unaligned):
    """Les consignes du noyau égalent leur définition en pandas, sortie alignée ou non."""
    # les paires ne prennent aucune position sur un spread troué : panel complet pour elles
    data = gappy_data()
    if name == "PairsSpread":
        data = MarketData.from_frames(make_frames(n_bars=900, n_assets=5), "1h")
    strategy = REGISTRY[name](**STRATEGY_KWARGS.get(name, {}))
    if name == "ZScoreReversion":
        strategy = strategy.replace(allow_short=True)
    config = BacktestConfig(portfolio="shared", **options)
    output = strategy.generate(data)
    if unaligned:
        # colonnes renversées, une colonne hors panel, les premières barres absentes
        def shuffle(frame):
            extra = frame.iloc[:, [0]].set_axis(["ZZZ/USD"], axis=1)
            return pd.concat([frame.iloc[:, ::-1], extra], axis=1).iloc[5:]

        if isinstance(output, Signals):
            frames = [output.entries, output.exits, output.short_entries, output.short_exits]
            output = Signals(*[None if f is None else shuffle(f) for f in frames])
        else:
            output = Weights(shuffle(output.weights))
    for trade_from in (None, data.index[300]):
        expected = reference_targets(data, output, config, trade_from)
        got = _target_matrix(data, output, config, trade_from)
        assert np.isfinite(got).sum() > 10
        np.testing.assert_allclose(got, expected.to_numpy(), rtol=0, atol=1e-15)


def test_a_return_to_zero_is_always_ordered_under_tolerance(data):
    """Sous la tolérance, un petit reliquat n'est pas gardé : la mise à plat est ordonnée."""
    weights = pd.DataFrame(0.0, index=data.index, columns=data.close.columns)
    weights.iloc[10:20, 0] = 1.0
    weights.iloc[20:30, 0] = 0.3  # écart 0,7 > tolérance : ordonné
    weights.iloc[30:40, 0] = 0.6  # écart 0,3 : ignoré
    weights.iloc[40:, 0] = 0.0  # écart 0,3 avec le dernier ordre, mais retour à plat
    config = BacktestConfig(portfolio="shared", rebalance_tolerance=0.5)
    for output in (Weights(weights), Weights(weights.iloc[:, ::-1])):
        got = _target_matrix(data, output, config, None)
        orders = pd.Series(got[:, 0]).dropna()
        assert orders.to_dict() == {11: 1.0, 21: 0.3, 41: 0.0}
        np.testing.assert_array_equal(got, reference_targets(data, output, config).to_numpy())
        assert np.isnan(got[:, 1:]).all()


def test_a_signal_on_a_symbol_outside_the_panel_does_not_resize_positions(data):
    output = ZScoreReversion(window=12, entry=1.0).generate(data)
    extra = lambda frame: frame.assign(**{"ZZZ/USD": True})
    widened = Signals(extra(output.entries), extra(output.exits))
    config = BacktestConfig(portfolio="shared")
    np.testing.assert_array_equal(
        simulate(data, widened, config).equity, simulate(data, output, config).equity
    )
    reference = simulate(data, widened, BacktestConfig(portfolio="shared", engine="vectorbt"))
    np.testing.assert_allclose(simulate(data, widened, config).equity, reference.equity)


def test_dust_orders_are_rejected_like_vectorbt():
    """Sous 1e-8 unité, un ordre est rejeté : visible quand le capital est minuscule."""
    data = gappy_data(1)
    costs = {"init_cash": 1e-4, "fees": 0.002}
    runs = {}
    for portfolio, strategy in (("shared", RandomWeights(2)), ("independent", RandomSignals(2))):
        native = run_backtest(data, strategy, BacktestConfig(portfolio=portfolio, **costs))
        reference = run_backtest(
            data, strategy, BacktestConfig(portfolio=portfolio, engine="vectorbt", **costs)
        )
        np.testing.assert_array_equal(native.sim.order_idx, reference.sim.order_idx)
        np.testing.assert_array_equal(native.sim.order_col, reference.sim.order_col)
        np.testing.assert_allclose(native.sim.order_size, reference.sim.order_size, rtol=1e-9)
        np.testing.assert_allclose(native.equity, reference.equity, rtol=1e-9)
        runs[portfolio] = native
    sizes = runs["shared"].sim.order_size
    assert len(sizes) > 0 and sizes.min() >= kernel.MIN_SIZE * (1 - 1e-9)
    # le même compte avec un capital normal passe bien plus d'ordres : des ordres ont été rejetés
    normal = run_backtest(data, RandomWeights(2), BacktestConfig(portfolio="shared", fees=0.002))
    assert len(normal.orders) > len(sizes)


@dataclass(frozen=True)
class FullyInvested(Strategy):
    """Poids longs dont la somme atteint ou dépasse 1 : le cash manque à chaque rééquilibrage."""

    seed: int = 0
    gross: float = 1.0
    every: int = 5

    def generate(self, data: MarketData) -> Weights:
        rng = np.random.default_rng(self.seed)
        shape = data.close.shape
        weights = rng.dirichlet(np.ones(shape[1]), shape[0]) * self.gross
        weights[np.arange(shape[0]) % self.every != 0] = np.nan
        return Weights(pd.DataFrame(weights, index=data.index, columns=data.close.columns))


@pytest.mark.parametrize("n_assets", [3, 33, 70])
@pytest.mark.parametrize("gross", [1.0, 1.4])
def test_shared_account_matches_vectorbt_when_cash_runs_out(n_assets, gross):
    """Achats servis du plus petit au plus gros, le dernier partiellement, même sur un univers large."""
    frames = make_frames(n_bars=400, n_assets=n_assets, seed=n_assets)
    data = MarketData.from_frames(frames, "1h", source="synthetic")
    config = {"portfolio": "shared", "fees": 0.002, "fixed_fees": 0.01, "slippage": 0.001}
    strategy = FullyInvested(seed=n_assets, gross=gross)
    native = run_backtest(data, strategy, BacktestConfig(**config))
    reference = run_backtest(data, strategy, BacktestConfig(engine="vectorbt", **config))
    assert_same_simulation(native, reference)
    # le cash a bien manqué : le compte finit chaque rééquilibrage sans trésorerie
    cash = native.sim.init_cash + native.sim.cash_cum.sum(axis=1)
    assert (np.abs(cash[5::5]) < 1e-6 * native.sim.init_cash).mean() > 0.9


def test_stable_sort_matches_numpy():
    rng = np.random.default_rng(0)
    for n in [0, 1, 2, 5, 31, 32, 33, 64, 65, 100, 257]:
        for ties in (False, True):
            keys = rng.integers(0, 6, n).astype(float) if ties else rng.normal(size=n)
            items = rng.permutation(n).astype(np.int64)
            expected = items[np.argsort(keys, kind="stable")]
            sorted_keys = keys.copy()
            kernel._stable_sort(sorted_keys, items, n, np.empty(n), np.empty(n, dtype=np.int64))
            np.testing.assert_array_equal(items, expected)
            np.testing.assert_array_equal(sorted_keys, np.sort(keys))


def test_trade_from_is_identical_in_both_engines(data):
    start = data.index[700]
    for portfolio in ("independent", "shared"):
        runs = [
            run_backtest(
                data,
                RandomSignals(seed=4),
                BacktestConfig(portfolio=portfolio, engine=engine),
                trade_from=start,
            )
            for engine in ("native", "vectorbt")
        ]
        assert runs[0].orders["time"].min() > start
        assert_same_simulation(*runs)


STOPS = [
    {"sl_stop": 0.01},
    {"tp_stop": 0.015},
    {"sl_stop": 0.01, "tp_stop": 0.015},
    {"sl_stop": 0.0},
    {"sl_stop": 0.004, "tp_stop": 0.004},
]


@pytest.mark.parametrize("stops", STOPS, ids=str)
@pytest.mark.parametrize("shorts", [False, True])
@pytest.mark.parametrize("execution", ["next_open", "same_close"])
def test_native_stops_match_vectorbt(stops, shorts, execution):
    for seed in range(3):
        data = gappy_data(seed)
        strategy = RandomSignals(seed=seed, shorts=shorts)
        config = {
            "init_cash": 500.0,
            "fees": 0.001,
            "slippage": 0.0005,
            "execution": execution,
            "stop_model": "vectorbt",
        }
        native = run_backtest(data, strategy, BacktestConfig(**config, **stops))
        reference = run_backtest(
            data, strategy, BacktestConfig(engine="vectorbt", **config, **stops)
        )
        plain = run_backtest(data, strategy, BacktestConfig(**config))
        assert len(native.orders) != len(plain.orders)  # des stops ont bien été touchés
        assert_same_simulation(native, reference)


def test_stop_levels_and_execution_price():
    """Stop-loss franchi dans la barre, puis take-profit franchi dès l'ouverture."""
    index = pd.date_range("2024-01-01", periods=8, freq="1h", tz="UTC")
    bars = pd.DataFrame(
        {
            "open": [100, 100, 101, 100, 100, 100, 112, 100],
            "high": [101, 101, 102, 101, 101, 101, 113, 101],
            "low": [99, 99, 100, 94, 99, 99, 111, 99],
            "close": [100, 100, 101, 96, 100, 100, 112, 100],
            "volume": 1.0,
        },
        index=index,
        dtype=float,
    )
    data = MarketData.from_frames({"A": bars}, "1h", source="synthetic")

    @dataclass(frozen=True)
    class Enter(Strategy):
        def generate(self, data: MarketData) -> Signals:
            entries = pd.DataFrame(False, index=data.index, columns=data.close.columns)
            entries.iloc[[0, 3]] = True  # exécutées à l'ouverture des barres 1 et 4
            return Signals(entries, entries & False)

    config = BacktestConfig(
        init_cash=1000.0, fees=0.0, slippage=0.01, sl_stop=0.05, tp_stop=0.1, stop_model="vectorbt"
    )
    result = run_backtest(data, Enter(), config)
    orders = result.orders
    assert orders["side"].tolist() == ["buy", "sell", "buy", "sell"]
    assert orders["time"].tolist() == [index[1], index[3], index[4], index[6]]
    # entrée à l'ouverture avec glissement ; stop au niveau exact, sans glissement
    assert orders["price"].tolist() == pytest.approx([101.0, 95.0, 101.0, 112.0])
    assert result.sim.engine == "native" and result.assumptions()["moteur"] == "native"


def test_engine_and_stop_validation(data):
    with pytest.raises(ValueError, match="engine"):
        BacktestConfig(engine="autre")
    with pytest.raises(ValueError, match="sl_stop"):
        BacktestConfig(sl_stop=-0.01)
    with pytest.raises(ValueError, match="independent"):
        run_backtest(
            data,
            ZScoreReversion(),
            BacktestConfig(portfolio="shared", tp_stop=0.02, stop_model="vectorbt"),
        )


def test_sweep_fast_path_matches_full_simulation(data):
    for strategy in (ZScoreReversion(window=12, entry=1.0, allow_short=True), RandomSignals(1)):
        for config in (
            BacktestConfig(),
            BacktestConfig(execution="same_close", fixed_fees=0.1),
            BacktestConfig(sl_stop=0.01, tp_stop=0.02),
        ):
            output = strategy.generate(data)
            for trade_from in (None, data.index[400]):
                fast = simulate_returns(data, output, config, trade_from=trade_from)
                full = simulate(data, output, config, trade_from=trade_from).returns
                np.testing.assert_allclose(fast, full, rtol=1e-12, atol=1e-14)
    sweep = run_sweep(data, ZScoreReversion(), {"window": [12, 48], "entry": [1.0, 2.0]})
    for trial, row in sweep.table.iterrows():
        result = run_backtest(data, ZScoreReversion(window=row["window"], entry=row["entry"]))
        np.testing.assert_allclose(sweep.returns[trial].to_numpy(), result.returns.to_numpy())
        assert row["sharpe"] == pytest.approx(result.summary()["sharpe"], rel=1e-9)


def test_summary_matches_the_public_metric_functions():
    rng = np.random.default_rng(5)
    index = pd.date_range("2024-01-01", periods=4000, freq="1h", tz="UTC")
    returns = pd.DataFrame(rng.standard_t(4, (4000, 3)) * 0.004, index=index, columns=list("abc"))
    returns.iloc[:50, 1] = np.nan
    returns["flat"] = 0.0
    returns["up"] = 0.001
    benchmark = pd.Series(rng.normal(0, 0.003, 3990), index=index[10:])
    ppy, rf = 8760.0, 0.03
    table = metrics.summary(returns, ppy, benchmark=benchmark, risk_free=rf)
    expected = {
        "total_return": metrics.total_return(returns),
        "cagr": metrics.cagr(returns, ppy),
        "volatility": metrics.volatility(returns, ppy),
        "sharpe": metrics.sharpe(returns, ppy, rf),
        "sortino": metrics.sortino(returns, ppy, rf),
        "calmar": metrics.calmar(returns, ppy),
        "max_drawdown": metrics.max_drawdown(returns),
        "max_drawdown_duration": metrics.max_drawdown_duration(returns),
        "skew": metrics.skewness(returns),
        "excess_kurtosis": metrics.excess_kurtosis(returns),
        "var_5": metrics.value_at_risk(returns, 0.05),
        "cvar_5": metrics.conditional_value_at_risk(returns, 0.05),
        "tail_ratio": metrics.tail_ratio(returns),
        "hit_rate": metrics.hit_rate(returns),
        "profit_factor": metrics.profit_factor(returns),
        "psr": metrics.probabilistic_sharpe_ratio(returns, ppy),
        "beta": metrics.beta(returns, benchmark),
        "alpha": metrics.alpha(returns, benchmark, ppy, rf),
        "information_ratio": metrics.information_ratio(returns, benchmark, ppy),
        "tracking_error": metrics.tracking_error(returns, benchmark, ppy),
    }
    for name, series in expected.items():
        pd.testing.assert_series_equal(
            table[name], series.astype(float), check_names=False, rtol=1e-9, atol=1e-12
        )
    assert table["n_bars"].tolist() == [4000, 3950, 4000, 4000, 4000]
    single = metrics.summary(returns["a"], ppy, benchmark=benchmark, risk_free=rf)
    pd.testing.assert_series_equal(single, table.loc["a"], check_names=False)
    assert metrics.summary(pd.Series(dtype=float), ppy).drop("n_bars").isna().all()


def test_rolling_zscore_matches_pandas():
    rng = np.random.default_rng(2)
    values = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (4000, 4)), axis=0)) * [1, 10, 1e3, 1e5]
    values[rng.random(values.shape) < 0.01] = np.nan
    values[1000:1060, 0] = 7.0  # palier constant : écart-type nul
    values[2000, 1] = np.inf
    frame = pd.DataFrame(values, columns=list("abcd"))
    for window in (2, 12, 96, 700):
        fast = zscore(frame, window)
        roll = frame.replace(np.inf, np.nan).rolling(window)
        std = roll.std(ddof=0)
        slow = (frame - roll.mean()) / std.where(std > 0)
        constant = (roll.max() == roll.min()).to_numpy()
        assert np.isnan(fast.to_numpy()[constant]).all()
        assert constant.any() == (window <= 60)
        keep = ~constant & np.isfinite(frame.to_numpy())
        np.testing.assert_allclose(
            fast.to_numpy()[keep], slow.to_numpy()[keep], rtol=1e-6, atol=1e-6, equal_nan=True
        )
    series = zscore(frame["a"], 12)
    assert isinstance(series, pd.Series) and series.name == "a"
    pd.testing.assert_series_equal(series, zscore(frame, 12)["a"])
    assert zscore(frame.iloc[:5], 12).isna().all().all()


def test_fill_prices_and_benchmark_helpers():
    prices = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, 3.0], [4.0, np.nan]])
    filled = kernel.fill_prices(prices)
    np.testing.assert_array_equal(filled, [[2.0, 1.0], [2.0, 1.0], [2.0, 3.0], [4.0, 3.0]])
    # un actif compte de sa première à sa dernière clôture : tenu à prix constant dans
    # un trou, puis tout le mouvement du trou à la barre de reprise
    np.testing.assert_allclose(kernel.mean_returns(prices, filled), [0.0, 0.0, 1.0, 1.0])


def test_benchmark_counts_the_move_across_a_missing_bar():
    close = np.array(
        [
            [100.0, np.nan, 50.0],
            [100.0, np.nan, 50.0],
            [np.nan, 10.0, 55.0],
            [120.0, 11.0, np.nan],
            [120.0, 11.0, np.nan],
        ],
        order="F",
    )
    bench = kernel.mean_returns(close, kernel.fill_prices(close))
    # barre 2 : A dans un trou (0), B vient d'être coté (hors moyenne), C +10 %
    # barre 3 : A reprend à +20 %, B +10 %, C n'a plus de cotation (hors moyenne)
    np.testing.assert_allclose(bench, [0.0, 0.0, 0.05, 0.15, 0.0])
    np.testing.assert_allclose(kernel.mean_returns.serial(close, kernel.fill_prices(close)), bench)
    # sans trou : la moyenne des rendements simples, comme avant
    full = np.asfortranarray(np.random.default_rng(0).uniform(1.0, 2.0, (50, 4)))
    expected = pd.DataFrame(full).pct_change().mean(axis=1).fillna(0.0)
    np.testing.assert_allclose(kernel.mean_returns(full, full), expected.to_numpy())
    empty = np.full((4, 2), np.nan, order="F")
    np.testing.assert_array_equal(kernel.mean_returns(empty, empty), np.zeros(4))
