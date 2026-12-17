"""Construction de portefeuille : causalité, propriétés des transformations, enveloppe."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from backtest_lib import BacktestConfig, MarketData, Strategy, Weights, run_backtest, run_sweep
from backtest_lib.evaluation.sweep import sweep_workers
from backtest_lib.evaluation.walkforward import walk_forward
from backtest_lib.portfolio import (
    PortfolioStrategy,
    asset_betas,
    asset_returns,
    asset_volatility,
    beta_neutral,
    cap_gross,
    cap_net,
    cap_weights,
    dollar_neutral,
    held_weights,
    inverse_volatility,
    portfolio_volatility,
    signals_to_weights,
    smooth_weights,
    target_volatility,
)
from backtest_lib.runs.experiment import Experiment, run_experiment
from backtest_lib.strategies import CrossSectionalMomentum, LeadSpreadReversion, ZScoreReversion

PPY = 24 * 365.0
LATE = "A5/USD"
LISTED_AT = 700


def regime_frames(n_bars: int = 3000, n_assets: int = 6, seed: int = 5) -> dict[str, pd.DataFrame]:
    """Facteur commun à volatilité changeante (x4 tous les 500 barres), bêtas 0,5 à 1,5.

    `A5/USD` n'est coté qu'à partir de la barre 700 ; `A1/USD` a 2 % de barres manquantes.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n_bars, freq="1h", tz="UTC")
    regime = (np.arange(n_bars) // 500) % 2
    market = rng.normal(0.0, 1.0, n_bars) * np.where(regime == 0, 0.004, 0.016)
    betas = np.linspace(0.5, 1.5, n_assets)
    frames = {}
    for asset in range(n_assets):
        ret = betas[asset] * market + rng.normal(0.0, 0.003, n_bars)
        close = 100.0 * (asset + 1) * np.exp(np.cumsum(ret))
        open_ = np.concatenate([[close[0]], close[:-1]])
        frame = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close),
                "low": np.minimum(open_, close),
                "close": close,
                "volume": 1.0,
            },
            index=index,
        )
        if asset == 1:
            frame = frame[rng.random(n_bars) >= 0.02]
        if asset == n_assets - 1:
            frame = frame.iloc[LISTED_AT:]
        frames[f"A{asset}/USD"] = frame
    return frames


@pytest.fixture(scope="module")
def panel() -> MarketData:
    return MarketData.from_frames(regime_frames(), "1h", source="synthetic")


@pytest.fixture(scope="module")
def returns(panel) -> pd.DataFrame:
    return asset_returns(panel.close)


@pytest.fixture(scope="module")
def raw_weights(panel) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.normal(0.0, 0.4, panel.close.shape), index=panel.index, columns=panel.close.columns
    )


@dataclass(frozen=True)
class EqualLong(Strategy):
    """Poids égaux longs sur tous les actifs, consigne à chaque barre."""

    weight: float = 0.25

    def generate(self, data: MarketData) -> Weights:
        frame = pd.DataFrame(self.weight, index=data.index, columns=data.close.columns)
        return Weights(frame)


@dataclass(frozen=True)
class Unsafe(Strategy):
    """Base qui se déclare dangereuse dans des threads."""

    thread_safe = False
    window: int = 5

    def generate(self, data: MarketData) -> Weights:
        return Weights(pd.DataFrame(0.1, index=data.index, columns=data.close.columns))


# --------------------------------------------------------------------------- #
# Causalité
# --------------------------------------------------------------------------- #

TRANSFORMS = {
    "vol_full_ewma": lambda w, r: target_volatility(w, r, 0.01, window=48, max_leverage=3.0),
    "vol_full_rolling": lambda w, r: target_volatility(w, r, 0.01, window=48, method="rolling"),
    "vol_diagonal": lambda w, r: target_volatility(w, r, 0.01, window=48, covariance="diagonal"),
    "vol_band": lambda w, r: target_volatility(w, r, 0.01, window=48, band=0.25, max_leverage=3),
    "portfolio_vol": lambda w, r: portfolio_volatility(w, r, 48).to_frame(),
    "asset_vol": lambda w, r: asset_volatility(r, 48, "rolling"),
    "inverse_vol": lambda w, r: inverse_volatility(r, 48, weights=w),
    "risk_parity": lambda w, r: inverse_volatility(r, 48, "rolling"),
    "dollar": lambda w, r: dollar_neutral(w),
    "betas": lambda w, r: asset_betas(r, 48),
    "beta_projection": lambda w, r: beta_neutral(w, r, 48),
    "beta_reference": lambda w, r: beta_neutral(w, r, 48, market=r["A0/USD"], hedge="A0/USD"),
    "caps": lambda w, r: cap_gross(cap_net(cap_weights(w, 0.3), 0.1), 1.0),
    "smooth": lambda w, r: smooth_weights(w, 12),
}


@pytest.mark.parametrize("name", sorted(TRANSFORMS))
def test_transforms_do_not_depend_on_future_bars(panel, raw_weights, name):
    """Tronquer après `cut` ne change aucune ligne avant `cut`."""
    cut = 1700
    transform = TRANSFORMS[name]
    full = transform(raw_weights, asset_returns(panel.close))
    past = transform(raw_weights.iloc[:cut], asset_returns(panel.close.iloc[:cut]))
    assert np.abs(full.iloc[:cut].fillna(0.0).to_numpy()).sum() > 0
    pd.testing.assert_frame_equal(full.iloc[:cut], past, check_freq=False)


WRAPPERS = {
    "vol_beta_caps": {
        "target_vol": 0.5,
        "neutral": "beta",
        "max_leverage": 2.0,
        "max_weight": 0.5,
        "max_net": 0.1,
        "max_gross": 1.5,
        "risk_window": 48,
    },
    "inverse_vol_dollar_smooth": {
        "asset_weighting": "inverse_vol",
        "neutral": "dollar",
        "smooth": 6,
        "risk_method": "rolling",
    },
    "beta_reference_every_bar": {
        "neutral": "beta",
        "beta_reference": "A0/USD",
        "beta_hedge": "reference",
        "target_vol": 0.4,
        "vol_band": 0.2,
        "covariance": "diagonal",
        "rebalance": "every_bar",
        "risk_window": 48,
    },
}


@pytest.mark.parametrize("name", sorted(WRAPPERS))
@pytest.mark.parametrize("base", ["weights", "signals"])
def test_wrapper_does_not_depend_on_future_bars(panel, name, base):
    inner = (
        CrossSectionalMomentum(lookback=48, top=0.34)
        if base == "weights"
        else ZScoreReversion(window=24, entry=1.5, allow_short=True)
    )
    strategy = PortfolioStrategy(inner, **WRAPPERS[name])
    cut = 1800
    full = strategy.generate(panel).weights
    past = strategy.generate(panel.bars(0, cut)).weights
    assert full.iloc[:cut].fillna(0.0).abs().to_numpy().sum() > 0
    pd.testing.assert_frame_equal(full.iloc[:cut], past, check_freq=False)


# --------------------------------------------------------------------------- #
# Estimation du risque
# --------------------------------------------------------------------------- #


def test_full_covariance_matches_direct_computation(returns, raw_weights):
    window = 48
    w = raw_weights.where(asset_volatility(returns, window, "rolling").notna(), 0.0)
    vol = portfolio_volatility(w, returns, window, "rolling")
    r = returns.to_numpy()
    for t in (60, 400, 1200, 2999):
        sample = r[t - window + 1 : t + 1]
        cov = sample.T @ np.nan_to_num(sample) / window
        valid = ~np.isnan(sample).any(axis=0)
        wt = np.where(valid, w.iloc[t].to_numpy(), 0.0)
        cov = np.where(np.outer(valid, valid), np.nan_to_num(cov), 0.0)
        assert vol.iloc[t] == pytest.approx(np.sqrt(wt @ cov @ wt), rel=1e-9)
    # EWMA : produits croisés moyennés comme `ewm(span, adjust=False)`
    a, b = returns["A0/USD"], returns["A2/USD"]
    pair = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    pair["A0/USD"], pair["A2/USD"] = 0.7, -0.4
    ewm = lambda x: x.ewm(span=window, adjust=False).mean()
    variance = 0.49 * ewm(a * a) + 0.16 * ewm(b * b) - 2 * 0.28 * ewm(a * b)
    expected = np.sqrt(variance).iloc[window + 1 :]
    got = portfolio_volatility(pair, returns, window, "ewma").iloc[window + 1 :]
    np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=1e-9)


def test_diagonal_is_the_full_estimate_without_correlations(returns):
    one = pd.DataFrame(0.0, index=returns.index, columns=returns.columns)
    one["A3/USD"] = -2.0
    for method in ("ewma", "rolling"):
        full = portfolio_volatility(one, returns, 48, method)
        diag = portfolio_volatility(one, returns, 48, method, "diagonal")
        own = 2.0 * asset_volatility(returns, 48, method)["A3/USD"].fillna(0.0)
        np.testing.assert_allclose(full.to_numpy(), own.to_numpy(), rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(diag.to_numpy(), own.to_numpy(), rtol=1e-9, atol=1e-15)


def _realized(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Rendement du livre tenu de t à t+1 (poids connus à la clôture de t)."""
    return (weights.shift(1) * returns.fillna(0.0)).sum(axis=1)


@pytest.mark.parametrize("covariance", ["full", "diagonal"])
@pytest.mark.parametrize("method", ["ewma", "rolling"])
def test_target_volatility_tracks_target_across_regimes(panel, returns, method, covariance):
    """Sur un facteur dont la volatilité est multipliée par 4, le livre ciblé reste à la cible.

    Avec la covariance complète, la volatilité réalisée est à 15 % près la cible dans
    chaque régime ; la diagonale garde un risque stable mais trop élevé (corrélations
    ignorées), comme documenté.
    """
    target = 0.6
    equal = pd.DataFrame(1.0 / 6, index=panel.index, columns=panel.close.columns)
    equal = equal.where(panel.close.ffill().notna(), 0.0)
    scaled = target_volatility(
        equal,
        returns,
        target,
        window=48,
        method=method,
        covariance=covariance,
        max_leverage=5.0,
        periods_per_year=PPY,
    )
    raw_pnl, pnl = _realized(equal, returns), _realized(scaled, returns)
    regime = (np.arange(len(panel)) // 500) % 2
    settled = (np.arange(len(panel)) % 500) >= 150  # la fenêtre a oublié le régime précédent
    raw_vol, vol = {}, {}
    for state in (0, 1):
        rows = settled & (regime == state)
        raw_vol[state] = raw_pnl[rows].std() * np.sqrt(PPY)
        vol[state] = pnl[rows].std() * np.sqrt(PPY)
        if covariance == "full":
            assert vol[state] == pytest.approx(target, rel=0.15)
        else:
            # approximation diagonale : un livre long d'actifs corrélés est sous-estimé
            assert vol[state] > 1.5 * target
    assert raw_vol[1] / raw_vol[0] > 3.0  # sans ciblage, le risque suit le régime
    assert vol[1] / vol[0] == pytest.approx(1.0, abs=0.2)
    gross = scaled.abs().sum(axis=1)
    assert gross.max() <= 5.0 + 1e-12 and gross.iloc[:48].eq(0).all()


def test_volatility_band_reduces_rescaling_and_respects_leverage(returns, panel):
    equal = pd.DataFrame(0.2, index=panel.index, columns=panel.close.columns)
    kwargs = {"window": 48, "max_leverage": 1.2, "periods_per_year": PPY}
    free = target_volatility(equal, returns, 0.5, **kwargs)
    banded = target_volatility(equal, returns, 0.5, band=0.3, **kwargs)
    changes = lambda w: int((w.diff().abs().sum(axis=1) > 1e-12).sum())
    assert changes(banded) < changes(free) / 3
    assert banded.abs().sum(axis=1).max() <= 1.2 + 1e-12


def test_inverse_volatility_equalizes_risk(returns):
    weights = inverse_volatility(returns, 96, "rolling")
    vol = asset_volatility(returns, 96, "rolling")
    ready = vol.notna().all(axis=1)
    assert ready.sum() > 1000
    np.testing.assert_allclose(weights[ready].sum(axis=1), 1.0, rtol=1e-12)
    contribution = (weights * vol)[ready]
    spread = contribution.max(axis=1) / contribution.min(axis=1)
    np.testing.assert_allclose(spread, 1.0, rtol=1e-9)
    # avant que son risque soit estimable, l'actif tardif n'a aucun poids
    assert (weights[LATE].iloc[: LISTED_AT + 96] == 0).all()
    assert (weights[LATE].iloc[LISTED_AT + 97 :] > 0).all()


def test_inverse_volatility_reweights_and_keeps_gross(returns, raw_weights):
    out = inverse_volatility(returns, 48, weights=raw_weights)
    ready = asset_volatility(returns, 48).notna().all(axis=1)
    np.testing.assert_allclose(
        out[ready].abs().sum(axis=1), raw_weights[ready].abs().sum(axis=1), rtol=1e-12
    )
    assert (np.sign(out[ready]) == np.sign(raw_weights[ready])).all().all()


# --------------------------------------------------------------------------- #
# Neutralité et plafonds
# --------------------------------------------------------------------------- #


def test_dollar_neutral_zeroes_net_exposure_inside_the_universe(raw_weights, panel):
    universe = panel.close.ffill().notna()
    out = dollar_neutral(raw_weights, universe)
    np.testing.assert_allclose(out.sum(axis=1), 0.0, atol=1e-12)
    assert (out[LATE].iloc[:LISTED_AT] == 0).all()
    assert raw_weights.sum(axis=1).abs().mean() > 0.3


@pytest.mark.parametrize("reference", [None, "A0/USD"])
def test_beta_neutral_zeroes_ex_ante_beta(returns, raw_weights, reference):
    market = None if reference is None else returns[reference]
    betas = asset_betas(returns, 96, market)
    before = (raw_weights * betas).sum(axis=1)
    out = beta_neutral(raw_weights, returns, 96, market=market, hedge=reference)
    after = (out * betas.fillna(0.0)).sum(axis=1)
    assert before.abs().mean() > 0.2
    np.testing.assert_allclose(after, 0.0, atol=1e-10)
    # aucun poids sur un actif dont le bêta n'est pas connu
    assert (out.where(betas.isna(), 0.0) == 0).all().all()
    if reference is not None:
        known = betas.notna().all(axis=1)
        others = [c for c in out.columns if c != reference]
        pd.testing.assert_frame_equal(out.loc[known, others], raw_weights.loc[known, others])


def test_caps_hold_at_every_bar_and_only_shrink(raw_weights):
    wild = raw_weights * 3.0
    out = cap_gross(cap_net(cap_weights(wild, 0.5), 0.2), 1.5)
    assert out.abs().max().max() <= 0.5 + 1e-12
    assert out.sum(axis=1).abs().max() <= 0.2 + 1e-12
    assert out.abs().sum(axis=1).max() <= 1.5 + 1e-12
    assert (out.abs() <= wild.abs() + 1e-15).all().all()
    assert (np.sign(out) * np.sign(wild) >= 0).all().all()
    # une ligne déjà dans les clous n'est pas touchée
    calm = raw_weights * 0.01
    pd.testing.assert_frame_equal(cap_gross(cap_net(cap_weights(calm, 0.5), 0.2), 1.5), calm)


def test_cap_net_scales_only_the_dominant_side():
    weights = pd.DataFrame({"a": [0.6, -0.1], "b": [0.4, -0.5], "c": [-0.2, 0.2]})
    out = cap_net(weights, 0.1)
    assert out["c"].iloc[0] == -0.2 and out["c"].iloc[1] == 0.2
    np.testing.assert_allclose(out.sum(axis=1), [0.1, -0.1])


def test_smoothing_is_an_ema_of_weights(raw_weights):
    out = smooth_weights(raw_weights, 10)
    expected = raw_weights.ewm(span=10, adjust=False).mean()
    np.testing.assert_allclose(out.iloc[9:], expected.iloc[9:], rtol=1e-10)
    assert (out.iloc[:9] == 0).all().all()


def test_signals_to_weights_and_held_weights(panel):
    signals = ZScoreReversion(window=24, entry=1.5, allow_short=True).generate(panel)
    weights = signals_to_weights(signals, 0.2)
    pd.testing.assert_frame_equal(weights, signals.positions() * 0.2)
    default = signals_to_weights(signals)
    pd.testing.assert_frame_equal(default, signals.positions() / panel.close.shape[1])
    sparse = pd.DataFrame({"a": [np.nan, 0.5, np.nan, 0.0, np.nan]})
    assert held_weights(sparse)["a"].tolist() == [0.0, 0.5, 0.5, 0.0, 0.0]


def test_invalid_inputs_are_rejected(returns, raw_weights):
    with pytest.raises(ValueError, match="window"):
        target_volatility(raw_weights, returns, 0.1, window=1)
    with pytest.raises(ValueError, match="method"):
        portfolio_volatility(raw_weights, returns, 48, method="garch")
    with pytest.raises(ValueError, match="index et colonnes"):
        target_volatility(raw_weights.iloc[:10], returns, 0.1)
    with pytest.raises(ValueError, match="max_weight"):
        cap_weights(raw_weights, -1.0)
    with pytest.raises(KeyError, match="couverture"):
        beta_neutral(raw_weights, returns, hedge="NOPE")


# --------------------------------------------------------------------------- #
# Enveloppe
# --------------------------------------------------------------------------- #


def test_wrapper_caps_and_neutrality_hold_on_emitted_rows(panel):
    strategy = PortfolioStrategy(
        CrossSectionalMomentum(lookback=48, top=0.34, rebalance_every=1),
        neutral="beta",
        target_vol=0.8,
        max_leverage=3.0,
        risk_window=96,
        neutral_universe="held",
    )
    emitted = strategy.generate(panel).weights.dropna(how="all")
    assert len(emitted) > 2000
    gross = emitted.abs().sum(axis=1)
    assert gross.max() <= 3.0 + 1e-12 and gross.max() > 1.0
    traded = asset_returns(panel.close)
    betas = asset_betas(traded, 96).reindex(emitted.index)
    np.testing.assert_allclose((emitted * betas.fillna(0.0)).sum(axis=1), 0.0, atol=1e-10)

    capped = strategy.replace(max_weight=0.4, max_net=0.05, max_gross=1.2)
    emitted = capped.generate(panel).weights.dropna(how="all")
    assert emitted.abs().max().max() <= 0.4 + 1e-12
    assert emitted.sum(axis=1).abs().max() <= 0.05 + 1e-12
    assert emitted.abs().sum(axis=1).max() <= 1.2 + 1e-12


def test_wrapper_warmup_and_missing_quotes(panel):
    strategy = PortfolioStrategy(EqualLong(), target_vol=0.5, risk_window=96, smooth=5)
    assert strategy.warmup == 97 + 5
    weights = strategy.generate(panel).weights
    assert weights.notna().all().all()  # la base émet à chaque barre
    assert (weights.iloc[:96] == 0).all().all()  # pas de poids sans risque estimable
    late = weights[LATE]
    assert (late.iloc[: LISTED_AT + 96] == 0).all() and (late.iloc[LISTED_AT + 110 :] > 0).all()
    # un actif sans aucune cotation ne casse rien et ne reçoit rien
    ghost = dataclasses.replace(
        panel,
        **{
            name: getattr(panel, name).assign(**{"GHOST/USD": np.nan})
            for name in ("open", "high", "low", "close", "volume")
        },
    )
    weights = strategy.generate(ghost).weights
    assert (weights["GHOST/USD"] == 0).all() and np.isfinite(weights.to_numpy()).all()
    result = run_backtest(ghost, strategy, BacktestConfig(portfolio="shared"))
    assert result.equity.notna().all() and "GHOST/USD" not in set(result.trades["symbol"])


def test_wrapper_without_steps_reproduces_the_base(panel):
    config = BacktestConfig(portfolio="shared", fees=0.001, slippage=0.0005)
    base = CrossSectionalMomentum(lookback=48, top=0.34)
    plain = run_backtest(panel, base, config)
    wrapped = run_backtest(panel, PortfolioStrategy(base), config)
    pd.testing.assert_frame_equal(plain.orders, wrapped.orders)
    signals = ZScoreReversion(window=24, entry=1.5, allow_short=True)
    sized = dataclasses.replace(config, position_size=0.2)
    plain = run_backtest(panel, signals, sized)
    for rebalance in ("base", "every_bar"):
        wrapped = PortfolioStrategy(signals, signal_size=0.2, rebalance=rebalance)
        pd.testing.assert_frame_equal(plain.orders, run_backtest(panel, wrapped, config).orders)


def test_wrapper_params_replace_and_inheritance():
    base = CrossSectionalMomentum(lookback=48)
    strategy = PortfolioStrategy(base, target_vol=0.3)
    params = strategy.params()
    assert params["base"] == "CrossSectionalMomentum" and params["base__lookback"] == 48
    assert params["target_vol"] == 0.3 and "risk_window" in params
    changed = strategy.replace(base__lookback=24, target_vol=0.5)
    assert changed.base.lookback == 24 and changed.target_vol == 0.5 and base.lookback == 48
    assert strategy.name == "Portfolio-CrossSectionalMomentum"
    assert strategy.warmup == max(base.warmup, strategy.risk_window + 1)
    assert PortfolioStrategy(base).warmup == base.warmup
    with pytest.raises(KeyError, match="inconnus"):
        strategy.replace(nope=1)
    with pytest.raises(KeyError, match="inconnus"):
        strategy.replace(base__nope=1)
    with pytest.raises(ValueError, match="neutral"):
        strategy.replace(neutral="sector")
    with pytest.raises(ValueError, match="beta_reference"):
        PortfolioStrategy(base, neutral="beta", beta_hedge="reference")
    lead = PortfolioStrategy(LeadSpreadReversion(lead="A0/USD"))
    assert lead.untraded_symbols() == ["A0/USD"]
    assert lead.thread_safe and not PortfolioStrategy(Unsafe()).thread_safe
    assert sweep_workers(PortfolioStrategy(Unsafe()), BacktestConfig(), workers=4) == 1
    # enveloppe d'enveloppe : préfixes imbriqués
    nested = PortfolioStrategy(strategy, max_gross=1.0)
    assert nested.params()["base__base__lookback"] == 48
    assert nested.replace(base__base__lookback=12).base.base.lookback == 12


def test_untraded_symbols_get_no_weight(panel):
    strategy = PortfolioStrategy(
        LeadSpreadReversion(lead="A0/USD", window=24, entry=1.0),
        target_vol=0.5,
        neutral="dollar",
        risk_window=48,
    )
    weights = strategy.generate(panel).weights
    assert (weights["A0/USD"].fillna(0.0) == 0).all()
    assert weights.drop(columns="A0/USD").fillna(0.0).abs().to_numpy().sum() > 0


def test_sweep_and_walk_forward_over_base_and_construction(panel):
    strategy = PortfolioStrategy(
        CrossSectionalMomentum(lookback=48, top=0.34), target_vol=0.4, risk_window=48
    )
    grid = {"base__lookback": [24, 72], "target_vol": [0.2, 0.6], "risk_window": [1, 48]}
    sweep = run_sweep(panel, strategy, grid, BacktestConfig(portfolio="shared"))
    assert sweep.n_trials == 8 and len(sweep.errors) == 4
    assert all("risk_window" in message for message in sweep.errors.values())
    valid = sweep.table[sweep.table["error"].isna()]
    assert valid["sharpe"].notna().all() and valid["volatility"].nunique() == 4
    assert set(sweep.best_params()) == set(grid)
    result = walk_forward(
        panel.bars(0, 2000),
        strategy,
        {"base__lookback": [24, 72]},
        BacktestConfig(portfolio="shared"),
        train_bars=800,
        test_bars=400,
    )
    assert len(result.folds) == 3
    assert all("base__lookback" in params for params in result.folds["params"])


def test_leverage_is_only_simulated_with_config_leverage(panel):
    """Le noyau rapide rogne un livre long au-delà de 1 ; `leverage` le fait passer par le
    moteur d'ordres, qui l'exécute."""
    strategy = PortfolioStrategy(
        EqualLong(), target_vol=1.5, max_leverage=2.0, risk_window=48, vol_band=0.2
    )
    target = strategy.generate(panel).weights.abs().sum(axis=1)
    assert target.max() == pytest.approx(2.0)
    costs = {"fees": 0.0005, "slippage": 0.0002, "portfolio": "shared"}
    native = run_backtest(panel, strategy, BacktestConfig(**costs))
    levered = run_backtest(panel, strategy, BacktestConfig(leverage=2.5, **costs))
    assert native.sim.engine == "native" and levered.sim.engine == "orders"
    assert native.exposure.max() <= 1.0 + 1e-6
    assert levered.exposure.max() > 1.8 and levered.exposure.max() <= 2.5 + 1e-6


def test_experiment_file_with_wrapped_strategy(tmp_path, panel):
    raw = {
        "name": "wrapped",
        "data": {"provider": "files", "symbols": panel.symbols, "timeframe": "1h"},
        "strategy": {
            "name": "PortfolioStrategy",
            "params": {"target_vol": 0.4, "neutral": "dollar", "risk_window": 48},
            "base": {"name": "CrossSectionalMomentum", "params": {"lookback": 48, "top": 0.34}},
        },
        "backtest": {
            "init_cash": 1000.0,
            "fees": 0.001,
            "slippage": 0.0005,
            "execution": "next_open",
            "portfolio": "shared",
        },
        "sweep": {"grid": {"base__lookback": [24, 48], "target_vol": [0.3, 0.5]}},
        "output": {"root": str(tmp_path / "runs")},
    }
    experiment = Experiment.from_dict(raw)
    assert isinstance(experiment.strategy, PortfolioStrategy)
    assert experiment.strategy.base == CrossSectionalMomentum(lookback=48, top=0.34)
    output = run_experiment(experiment, data=panel, tearsheet=False)
    manifest = (output.outdir / "manifest.json").read_text(encoding="utf-8")
    assert '"base__lookback": 48' in manifest and '"target_vol": 0.4' in manifest
    assert output.sweep is not None and output.sweep.n_trials == 4 and not output.sweep.errors
    with pytest.raises(ValueError, match="inconnues"):
        Experiment.from_dict({**raw, "strategy": {**raw["strategy"], "bsae": {}}})
