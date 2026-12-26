"""Moteur : moment d'exécution, comptabilité, absence de biais d'anticipation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import (
    BacktestConfig,
    MarketData,
    Signals,
    Strategy,
    Weights,
    metrics,
    run_backtest,
    run_sweep,
)
from backtest_lib.strategies import REGISTRY, LeadSpreadReversion, PairsSpread, ZScoreReversion
from backtest_lib.strategy import signals_to_positions


@dataclass(frozen=True)
class Scripted(Strategy):
    """Stratégie de test : achète à la barre `buy`, vend à la barre `sell`."""

    buy: int = 10
    sell: int = 20

    def generate(self, data: MarketData) -> Signals:
        entries = pd.DataFrame(False, index=data.index, columns=data.close.columns)
        exits = entries.copy()
        entries.iloc[self.buy] = True
        exits.iloc[self.sell] = True
        return Signals(entries, exits)


@dataclass(frozen=True)
class FixedWeights(Strategy):
    """Poids constants à partir de la barre `start`."""

    weights: tuple[float, ...] = (0.5, -0.5)
    start: int = 5

    def generate(self, data: MarketData) -> Weights:
        frame = pd.DataFrame(0.0, index=data.index, columns=data.close.columns)
        frame.iloc[self.start :, : len(self.weights)] = self.weights
        return Weights(frame)


def test_next_open_fills_one_bar_later_at_the_open(data):
    symbol = data.symbols[0]
    config = BacktestConfig(init_cash=1000.0, fees=0.0, slippage=0.0, execution="next_open")
    trade = run_backtest(data, Scripted(), config).trades.query("symbol == @symbol").iloc[0]
    assert trade["entry_time"] == data.index[11] and trade["exit_time"] == data.index[21]
    assert trade["entry_price"] == pytest.approx(data.open[symbol].iloc[11])
    assert trade["exit_price"] == pytest.approx(data.open[symbol].iloc[21])


@pytest.mark.parametrize(
    ("execution", "offset", "field"),
    [
        ("next_close", 1, "close"),
        ("same_close", 0, "close"),
    ],
)
def test_other_execution_modes(data, execution, offset, field):
    symbol = data.symbols[0]
    config = BacktestConfig(fees=0.0, slippage=0.0, execution=execution)
    trade = run_backtest(data, Scripted(), config).trades.query("symbol == @symbol").iloc[0]
    assert trade["entry_time"] == data.index[10 + offset]
    assert trade["entry_price"] == pytest.approx(getattr(data, field)[symbol].iloc[10 + offset])


def test_round_trip_accounting_with_costs(data):
    """Capital final recalculé à la main : frais et glissement payés à l'achat et à la vente."""
    symbol = data.symbols[0]
    fees, slippage, cash = 0.002, 0.001, 1000.0
    config = BacktestConfig(init_cash=cash, fees=fees, slippage=slippage, execution="next_open")
    result = run_backtest(data, Scripted(), config)
    buy = data.open[symbol].iloc[11] * (1 + slippage)
    sell = data.open[symbol].iloc[21] * (1 - slippage)
    size = cash / (buy * (1 + fees))
    expected = size * sell * (1 - fees)
    assert result.asset_equity[symbol].iloc[-1] == pytest.approx(expected, rel=1e-9)
    # un compte par actif : le capital total est la somme des comptes
    assert result.equity.iloc[0] == pytest.approx(cash * len(data.symbols))
    assert result.equity.iloc[-1] == pytest.approx(result.asset_equity.iloc[-1].sum())


def test_the_lead_of_a_spread_strategy_opens_no_account(frames):
    """Le lead sert au signal mais n'est pas négocié : pas de capital oisif qui diluerait le rendement."""
    lead = "A0/USD"
    data = MarketData.from_frames(frames, "1h")
    config = BacktestConfig(init_cash=100.0, fees=0.001, slippage=0.0005)
    strategy = LeadSpreadReversion(lead=lead, window=12, entry=1.5, exit=0.0, lead_filter_window=24)
    result = run_backtest(data, strategy, config)
    assert result.untraded == [lead]
    assert lead not in result.asset_equity.columns and lead not in result.per_asset().index
    assert result.equity.iloc[0] == pytest.approx(300.0)
    assert len(result.trades) > 0 and lead not in set(result.trades["symbol"])


def test_delay_costs_something_versus_same_bar(data):
    """Garde-fou : exécuter sur la barre du signal n'est pas la même simulation."""
    strategy = ZScoreReversion(window=12, entry=1.5)
    costs = {"fees": 0.0, "slippage": 0.0}
    same = run_backtest(data, strategy, BacktestConfig(execution="same_close", **costs))
    delayed = run_backtest(data, strategy, BacktestConfig(execution="next_open", **costs))
    assert same.summary()["total_return"] != pytest.approx(delayed.summary()["total_return"])


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_strategy_outputs_do_not_depend_on_future_bars(data, name):
    """Tronquer le futur ne doit changer aucune sortie passée (pas d'anticipation)."""
    cls = REGISTRY[name]
    kwargs = {}
    if name == "PairsSpread":
        kwargs = {
            "pairs": (("A1/USD", "A2/USD"),),
            "hedge_window": 100,
            "min_beta": -9,
            "max_beta": 9,
        }
    if name == "LeadSpreadReversion":
        kwargs = {"lead": "A0/USD", "lead_filter_window": 24}
    if name == "CrossSectionalMomentum":
        kwargs = {"lookback": 48, "top": 0.25}
    if name == "PortfolioStrategy":
        kwargs = {
            "base": REGISTRY["CrossSectionalMomentum"](lookback=48, top=0.25),
            "target_vol": 0.5,
            "neutral": "beta",
            "risk_window": 48,
            "max_gross": 1.0,
        }
    strategy = cls(**kwargs)
    cut = 1000
    full, past = strategy.generate(data), strategy.generate(data.bars(0, cut))
    frames = (
        {"weights": full.weights}
        if isinstance(full, Weights)
        else {k: getattr(full, k) for k in ("entries", "exits", "short_entries", "short_exits")}
    )
    assert any(f is not None and f.iloc[:cut].fillna(0).to_numpy().any() for f in frames.values())
    for key, frame in frames.items():
        if frame is None:
            continue
        other = past.weights if key == "weights" else getattr(past, key)
        pd.testing.assert_frame_equal(frame.iloc[:cut], other, check_freq=False)


@pytest.mark.parametrize("hedge", ["rolling", "kalman", "static"])
def test_pairs_hedge_modes_do_not_look_ahead(cointegrated, hedge):
    strategy = PairsSpread(pairs=(("Y", "X"),), hedge=hedge, hedge_window=200, window=48)
    full = strategy.generate(cointegrated).weights
    past = strategy.generate(cointegrated.bars(0, 2000)).weights
    pd.testing.assert_frame_equal(full.iloc[:2000], past, check_freq=False)
    assert (full.iloc[:200] == 0).all().all()  # rien avant la fin de l'estimation


def test_late_listed_asset_is_not_traded_before_it_exists(frames):
    late = {**frames, "A3/USD": frames["A3/USD"].iloc[600:]}
    data = MarketData.from_frames(late, "1h")
    result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), BacktestConfig())
    trades = result.trades.query("symbol == 'A3/USD'")
    assert len(trades) > 0 and trades["entry_time"].min() > data.index[600]
    assert result.equity.notna().all()


def test_shared_portfolio_holds_target_weights(data):
    config = BacktestConfig(init_cash=10_000.0, fees=0.0, slippage=0.0, portfolio="shared")
    result = run_backtest(data, FixedWeights(), config)
    assert result.asset_equity is None and result.equity.iloc[0] == pytest.approx(10_000.0)
    value = result.asset_value
    # la consigne connue à la barre 5 est exécutée à l'ouverture de la barre 6
    assert (value.iloc[5] == 0).all()
    weights = value.iloc[6] / result.equity.iloc[6]
    assert weights.iloc[0] == pytest.approx(0.5, abs=0.02)
    assert weights.iloc[1] == pytest.approx(-0.5, abs=0.02)
    assert (value.iloc[:, 2:] == 0).all().all()
    # un seul ordre par jambe : des poids constants ne sont pas rééquilibrés à chaque barre
    assert len(result.orders) == 2
    # la somme des contributions par actif redonne le rendement du portefeuille
    gap = (result.asset_returns.sum(axis=1) - result.returns).abs().max()
    assert gap < 1e-12


def test_pairs_spread_trades_both_legs_and_profits_on_cointegration(cointegrated):
    strategy = PairsSpread(pairs=(("Y", "X"),), window=48, entry=1.5, hedge_window=240)
    config = BacktestConfig(fees=0.0002, slippage=0.0001, portfolio="shared")
    result = run_backtest(cointegrated, strategy, config)
    traded = set(result.trades["symbol"])
    assert traded == {"Y", "X"}
    by_entry = result.trades.groupby("entry_time")["direction"].agg(set)
    assert (by_entry == {"long", "short"}).all()  # chaque entrée ouvre une jambe de chaque côté
    assert result.summary()["total_return"] > 0
    assert result.exposure.max() < 1.3
    with pytest.raises(KeyError, match="absents du panel"):
        run_backtest(cointegrated, strategy.replace(pairs=(("Y", "NOPE"),)), config)


def test_trade_from_blocks_earlier_trades(data):
    start = data.index[700]
    for config in (BacktestConfig(), BacktestConfig(portfolio="shared")):
        result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), config, trade_from=start)
        assert len(result.trades) > 0 and result.trades["entry_time"].min() > start
        assert (result.returns.loc[:start] == 0).all()


@pytest.mark.parametrize(
    "config",
    [BacktestConfig(), BacktestConfig(portfolio="shared"), BacktestConfig(engine="orders")],
)
def test_trade_from_metrics_skip_the_warm_up_bars(data, config):
    """Les barres d'avant `trade_from` ne diluent ni le Sharpe ni le rendement annualisé."""
    strategy = ZScoreReversion(window=12, entry=1.0)
    start = data.index[700]
    result = run_backtest(data, strategy, config, trade_from=start)
    summary = result.summary()
    swept = run_sweep(data, strategy, {"window": [12]}, config, trade_from=start).table.iloc[0]
    for key in ("total_return", "cagr", "volatility", "sharpe", "max_drawdown"):
        assert summary[key] == pytest.approx(swept[key], rel=1e-12), key
    # mêmes barres que la même simulation lancée sur le panel coupé à `trade_from`
    tail = slice(700, None)
    exposure = result.exposure.to_numpy()[tail]
    assert summary["mean_gross_exposure"] == pytest.approx(exposure.mean())
    assert summary["time_in_market"] == pytest.approx((exposure > 0).mean())
    traded = float((result.orders["size"] * result.orders["price"]).sum())
    years = (len(data) - 700) / result.ppy
    assert summary["turnover"] == pytest.approx(
        traded / result.equity.to_numpy()[tail].mean() / years
    )
    bench = result.benchmark_returns.to_numpy()[tail]
    assert summary["benchmark_total_return"] == pytest.approx(np.prod(1.0 + bench) - 1.0)
    per_asset = result.per_asset()
    expected = metrics.summary(result.asset_returns.iloc[tail], result.ppy)
    assert per_asset["sharpe"].notna().any()
    for key in ("total_return", "cagr", "volatility", "sharpe"):
        np.testing.assert_allclose(per_asset[key], expected[key], rtol=1e-12, err_msg=key)
    # les séries gardent tout l'historique
    assert len(result.returns) == len(data)
    # une date au-delà du panel : aucune barre comptée, aucun plantage
    late = run_backtest(data, strategy, config, trade_from=data.index[-1] + pd.Timedelta("1h"))
    assert late.summary()["n_trades"] == 0 and len(late.per_asset()) == len(data.symbols)


def test_metrics_without_trade_from_cover_every_bar(data):
    result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), BacktestConfig())
    same = run_backtest(
        data, ZScoreReversion(window=12, entry=1.0), BacktestConfig(), trade_from=data.index[0]
    )
    pd.testing.assert_series_equal(result.summary(), same.summary())
    pd.testing.assert_frame_equal(result.per_asset(), same.per_asset())


def test_benchmark_follows_the_price_across_a_missing_bar(frames):
    """Achat-conservation d'un seul actif : la stratégie et son benchmark gagnent autant."""
    frame = frames["A0/USD"].iloc[:200].copy()
    frame.iloc[50:53] = np.nan
    gapped = MarketData.from_frames({"A0/USD": frame}, "1h")

    @dataclass(frozen=True)
    class Hold(Strategy):
        def generate(self, data: MarketData) -> Signals:
            entries = pd.DataFrame(False, index=data.index, columns=data.close.columns)
            entries.iloc[0] = True
            return Signals(entries, entries & False)

    config = BacktestConfig(fees=0.0, slippage=0.0, execution="same_close")
    summary = run_backtest(gapped, Hold(), config).summary()
    close = frame["close"]
    assert summary["benchmark_total_return"] == pytest.approx(close.iloc[-1] / close.iloc[0] - 1)
    assert summary["total_return"] == pytest.approx(summary["benchmark_total_return"])


def test_allow_short_does_not_change_the_long_exit():
    """`exit` fixe la sortie longue ; la vente à découvert en est le miroir."""
    from backtest_lib.strategies.mean_reversion import _zscore_signals

    z = pd.DataFrame({"a": [-2.5, -1.0, -0.3, 0.2, 0.6, 2.5, 1.0, 0.3, -0.2, -0.6]})
    for exit_level in (0.5, 0.0, -0.5):
        long_only = _zscore_signals(z, 2.0, exit_level, 0.0, allow_short=False)
        both = _zscore_signals(z, 2.0, exit_level, 0.0, allow_short=True)
        pd.testing.assert_frame_equal(both.exits, long_only.exits)
        pd.testing.assert_frame_equal(both.entries, long_only.entries)
        # miroir : la jambe vendue sur -z se comporte comme la jambe longue sur z
        mirror = _zscore_signals(-z, 2.0, exit_level, 0.0, allow_short=False)
        pd.testing.assert_frame_equal(both.short_entries, mirror.entries)
        pd.testing.assert_frame_equal(both.short_exits, mirror.exits)
    both = _zscore_signals(z, 2.0, 0.5, 0.0, allow_short=True)
    assert both.positions()["a"].tolist() == [1, 1, 1, 1, 0, -1, -1, -1, -1, 0]


def test_native_shared_account_says_its_gross_exposure_is_not_capped(data):
    momentum = REGISTRY["CrossSectionalMomentum"](lookback=48, top=0.25)
    shared = run_backtest(data, momentum, BacktestConfig(portfolio="shared")).assumptions()
    assert "non plafonné" in shared["levier maximal"]
    capped = run_backtest(
        data, momentum, BacktestConfig(portfolio="shared", engine="orders")
    ).assumptions()
    assert capped["levier maximal"] == 1.0
    independent = run_backtest(data, ZScoreReversion(), BacktestConfig()).assumptions()
    assert "levier maximal" not in independent


def test_rebalance_tolerance_reduces_orders(data):
    @dataclass(frozen=True)
    class Drifting(Strategy):
        def generate(self, data: MarketData) -> Weights:
            wobble = 0.5 + 0.01 * np.sin(np.arange(len(data)))
            frame = pd.DataFrame(0.0, index=data.index, columns=data.close.columns)
            frame.iloc[:, 0] = wobble
            return Weights(frame)

    def n_orders(tolerance):
        config = BacktestConfig(portfolio="shared", rebalance_tolerance=tolerance)
        return len(run_backtest(data, Drifting(), config).orders)

    assert n_orders(0.05) == 1 < n_orders(0.0)


def test_signals_to_positions_rules():
    index = pd.RangeIndex(8)
    frame = lambda bits: pd.DataFrame({"a": np.array(bits, dtype=bool)}, index=index)
    long_only = signals_to_positions(
        frame([0, 1, 0, 0, 1, 0, 1, 0]), frame([0, 0, 0, 1, 1, 0, 0, 1])
    )
    # barre 4 : entrée et sortie simultanées = pas de changement
    assert long_only["a"].tolist() == [0, 1, 1, 0, 0, 0, 1, 0]
    both = signals_to_positions(
        frame([0, 1, 0, 0, 0, 0, 0, 0]),
        frame([0, 0, 0, 0, 0, 0, 0, 0]),
        frame([0, 0, 0, 1, 0, 0, 0, 0]),
        frame([0, 0, 1, 0, 0, 0, 1, 0]),
    )
    # une sortie de short ne ferme pas un long ; une entrée opposée retourne la position
    assert both["a"].tolist() == [0, 1, 1, -1, -1, -1, 0, 0]


def test_summary_and_per_asset_shapes(data):
    result = run_backtest(data, ZScoreReversion(window=12, entry=1.0), BacktestConfig())
    summary = result.summary()
    assert summary.index.is_unique
    for key in ("sharpe", "max_drawdown", "n_trades", "turnover", "total_fees", "beta", "psr"):
        assert key in summary.index
    assert summary["n_trades"] == (result.trades["status"] == "closed").sum()
    per_asset = result.per_asset()
    assert list(per_asset.index) == data.symbols
    assert per_asset["n_trades"].sum() == summary["n_trades"]
    assumptions = result.assumptions()
    assert "t+1" in assumptions["exécution"] and assumptions["frais par ordre"] == 0.001


def test_invalid_configuration_is_rejected(data):
    with pytest.raises(ValueError, match="execution"):
        BacktestConfig(execution="instant")
    with pytest.raises(ValueError, match="independent"):
        run_backtest(
            data,
            ZScoreReversion(),
            BacktestConfig(portfolio="shared", sl_stop=0.05, stop_model="vectorbt"),
        )
    with pytest.raises(ValueError, match="stop_model"):
        BacktestConfig(stop_model="autre")
    with pytest.raises(KeyError, match="Benchmark"):
        _ = run_backtest(
            data, ZScoreReversion(), BacktestConfig(benchmark="NOPE")
        ).benchmark_returns


def test_stop_loss_cuts_losing_trades(data):
    base = BacktestConfig(fees=0.0, slippage=0.0)
    free = run_backtest(data, Scripted(buy=10, sell=1400), base)
    stopped = run_backtest(
        data, Scripted(buy=10, sell=1400), BacktestConfig(fees=0.0, slippage=0.0, sl_stop=0.02)
    )
    worst_free = free.trades["return"].min()
    assert worst_free < -0.03
    assert stopped.trades["return"].min() > -0.03


@pytest.mark.parametrize("engine", ["native", "orders", "vectorbt"])
def test_shared_signal_size_does_not_depend_on_later_signals(engine):
    """La taille vaut 1 / actifs négociés : un signal tardif d'un autre actif n'y change rien."""

    class Late(Strategy):
        def generate(self, data):
            entries = pd.DataFrame(False, data.close.index, data.close.columns)
            entries.iloc[1, 0] = True
            if len(data) > 60:
                entries.iloc[60, 1] = True
            return Signals(entries, entries & False)

        def untraded_symbols(self):
            return ["A3/USD"]

    data = MarketData.from_frames(make_frames(n_bars=80, n_assets=4), "1h")
    config = BacktestConfig(portfolio="shared", engine=engine, fees=0.0, slippage=0.0)
    full = run_backtest(data, Late(), config).sim
    cut = run_backtest(data.bars(0, 50), Late(), config).sim
    np.testing.assert_allclose(full.position[:50], cut.position)
    invested = full.position[2, 0] * data.open.iloc[2, 0] / config.init_cash
    assert invested == pytest.approx(1 / 3)


@pytest.mark.parametrize("engine", ["native", "orders"])
def test_fees_per_asset_include_open_positions(engine):
    data = MarketData.from_frames(make_frames(n_bars=80, n_assets=2), "1h")
    result = run_backtest(data, Scripted(buy=10, sell=79), BacktestConfig(engine=engine))
    fees = result.per_asset()["fees"]
    assert (fees > 0).all() and result.summary()["n_trades"] == 0
    assert fees.sum() == pytest.approx(result.summary()["total_fees"])
