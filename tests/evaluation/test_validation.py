"""Outils contre le surapprentissage : PBO, validation croisée purgée, bootstrap, réalité.

Données synthétiques, graines fixées, aucun réseau. Chaque test vérifie une propriété
statistique ou une absence de fuite, pas seulement que le code tourne.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import BacktestConfig, MarketData, metrics, run_backtest, run_sweep
from backtest_lib.evaluation.validation import (
    bootstrap_backtest,
    bootstrap_metrics,
    combinatorial_purged_splits,
    cpcv_paths,
    probability_of_backtest_overfitting,
    purged_cross_validation,
    purged_cv_returns,
    purged_kfold,
    reality_check,
    stationary_bootstrap_indices,
)
from backtest_lib.strategies import ZScoreReversion
from backtest_lib.threads import serial_kernels

GRID = {"window": [8, 16, 32], "entry": [1.0, 2.0]}
CONFIG = BacktestConfig(fees=0.0005, slippage=0.0002)


def _noise(n_bars=2000, n_trials=40, seed=0, scale=0.01) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0, scale, (n_bars, n_trials)))


# --------------------------------------------------------------------------- #
# Matrice de rendements d'un balayage
# --------------------------------------------------------------------------- #


def test_sweep_keeps_per_bar_returns_of_every_combination(data):
    sweep = run_sweep(data, ZScoreReversion(), GRID, CONFIG, trade_from=data.index[32])
    assert sweep.returns.shape == (len(data) - 32, 6)
    assert sweep.returns.index.equals(data.index[32:])
    params = sweep.best_params()
    alone = run_backtest(data, ZScoreReversion(**params), CONFIG, trade_from=data.index[32])
    pd.testing.assert_series_equal(
        sweep.returns[sweep.best_id()], alone.returns.loc[data.index[32] :], check_names=False
    )
    # un SweepResult s'utilise directement (annualisation comprise)
    result = probability_of_backtest_overfitting(sweep, n_blocks=8)
    assert result.n_trials == 6 and result.n_splits == math.comb(8, 4)


# --------------------------------------------------------------------------- #
# PBO (CSCV)
# --------------------------------------------------------------------------- #


def test_pbo_is_about_one_half_on_pure_noise_and_low_with_a_real_edge():
    noise = [probability_of_backtest_overfitting(_noise(seed=s), 10).pbo for s in range(12)]
    assert 0.35 < np.mean(noise) < 0.65
    edged = []
    for s in range(12):
        frame = _noise(seed=s)
        frame[0] += 0.001  # Sharpe par barre 0,1 : environ 2,2 écarts-types sur 1000 barres
        edged.append(probability_of_backtest_overfitting(frame, 10))
    assert np.mean([r.pbo for r in edged]) < 0.1
    assert np.mean([np.mean(r.best == 0) for r in edged]) > 0.8
    assert np.mean([r.prob_oos_loss for r in edged]) < 0.1


def test_pbo_selects_in_sample_and_ranks_out_of_sample():
    """Colonne 0 la meilleure sur la 1re moitié, la pire sur la 2nde : PBO du découpage = 1."""
    frame = _noise(n_bars=800, n_trials=5, seed=3)
    frame.iloc[:400, 0] += 0.01
    frame.iloc[400:, 0] -= 0.01
    result = probability_of_backtest_overfitting(frame, 4)
    # 1er découpage (itertools) : blocs 0 et 1 en échantillon
    assert result.best[0] == 0 and result.logits[0] == pytest.approx(math.log((1 / 6) / (5 / 6)))
    assert result.oos_performance[0] < 0 < result.is_performance[0]
    # découpage symétrique : blocs 2 et 3 en échantillon, la colonne 0 n'y est pas retenue
    assert result.best[-1] != 0


def test_pbo_fast_sharpe_matches_metrics_sharpe():
    frame = _noise(n_bars=600, n_trials=6, seed=5)
    frame.iloc[:, 1] += 0.0005

    def slow_sharpe(values):
        keys, out = metrics.summary_arrays(values, 252.0)
        return out[:, keys.index("sharpe")]

    fast = probability_of_backtest_overfitting(frame, 6, ppy=252.0)
    slow = probability_of_backtest_overfitting(frame, 6, ppy=252.0, metric=slow_sharpe)
    np.testing.assert_array_equal(fast.best, slow.best)
    np.testing.assert_allclose(fast.is_performance, slow.is_performance, rtol=1e-9)
    np.testing.assert_allclose(fast.logits, slow.logits)
    assert fast.pbo == slow.pbo and np.isfinite(fast.slope)


def test_pbo_samples_splits_when_too_many_and_validates_inputs():
    frame = _noise(n_bars=400, n_trials=4)
    sampled = probability_of_backtest_overfitting(frame, 12, max_splits=200, seed=1)
    assert sampled.n_splits == 200
    again = probability_of_backtest_overfitting(frame, 12, max_splits=200, seed=1)
    np.testing.assert_array_equal(sampled.logits, again.logits)
    with pytest.raises(ValueError, match="pair"):
        probability_of_backtest_overfitting(frame, 5)
    with pytest.raises(ValueError, match="deux combinaisons"):
        probability_of_backtest_overfitting(frame[[0]], 4)
    with pytest.raises(KeyError, match="Métrique inconnue"):
        probability_of_backtest_overfitting(frame, 4, metric="nope")


def test_pbo_flat_combination_counts_as_worst():
    frame = _noise(n_bars=400, n_trials=4, seed=2)
    frame[3] = 0.0  # jamais de trade : Sharpe indéfini
    result = probability_of_backtest_overfitting(frame, 4)
    assert 3 not in set(result.best) and result.n_splits == 6


# --------------------------------------------------------------------------- #
# Découpages purgés
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "n_groups,n_test,purge,embargo", [(5, 1, 7, 0), (6, 2, 5, 9), (8, 3, 0, 0)]
)
def test_purged_splits_keep_purge_distance_and_cover_everything(n_groups, n_test, purge, embargo):
    n_bars = 503
    splits = combinatorial_purged_splits(n_bars, n_groups, n_test, purge=purge, embargo=embargo)
    assert len(splits) == math.comb(n_groups, n_test)
    for split in splits:
        assert np.intersect1d(split.train, split.test).size == 0
        gaps = np.abs(split.train[:, None] - split.test[None, :])
        assert gaps.min() > purge
        # après un test, l'embargo s'ajoute à la purge
        after = split.train[split.train > split.test.min()]
        for t in after:
            last_test_before = split.test[split.test < t].max()
            assert t - last_test_before > purge + embargo
        # seules les barres proches d'un test sont retirées
        removed = np.setdiff1d(np.arange(n_bars), np.concatenate([split.train, split.test]))
        assert removed.size <= 2 * n_test * (2 * purge + embargo)
    # chaque barre est testée le même nombre de fois
    counts = np.bincount(np.concatenate([s.test for s in splits]), minlength=n_bars)
    assert (counts == math.comb(n_groups - 1, n_test - 1)).all()


def test_purged_kfold_tests_partition_the_bars():
    folds = purged_kfold(100, 4, purge=3, embargo=2)
    assert [f.test_groups for f in folds] == [(0,), (1,), (2,), (3,)]
    np.testing.assert_array_equal(np.concatenate([f.test for f in folds]), np.arange(100))
    np.testing.assert_array_equal(folds[1].train, np.r_[0:22, 55:100])
    with pytest.raises(ValueError, match="aucune barre"):
        purged_kfold(10, 2, purge=20)


def test_cpcv_paths_test_each_group_once_per_path():
    splits = combinatorial_purged_splits(60, 6, 2)
    paths = cpcv_paths(6, 2)
    assert paths.shape == (5, 6)
    for path in paths:
        for group, split in enumerate(path):
            assert group in splits[split].test_groups
    # chaque découpage sert exactement n_test_groups fois au total
    assert (np.bincount(paths.ravel()) == 2).all()


# --------------------------------------------------------------------------- #
# Validation croisée purgée
# --------------------------------------------------------------------------- #


def test_purged_cv_selects_on_train_bars_only():
    frame = _noise(n_bars=600, n_trials=8, seed=4)
    reference = purged_cv_returns(frame, purge=5, n_groups=6, n_test_groups=2)
    split = combinatorial_purged_splits(600, 6, 2, purge=5)[3]
    shocked = frame.copy()
    shocked.iloc[split.test, :] = np.random.default_rng(9).normal(0.05, 0.01, (split.test.size, 8))
    altered = purged_cv_returns(shocked, purge=5, n_groups=6, n_test_groups=2)
    assert altered.splits.loc[3, "best"] == reference.splits.loc[3, "best"]
    assert altered.splits.loc[3, "train_metric"] == reference.splits.loc[3, "train_metric"]
    assert altered.splits.loc[3, "test_metric"] != reference.splits.loc[3, "test_metric"]
    # les chemins recollent les rendements de test de la combinaison retenue
    for path, assignment in enumerate(cpcv_paths(6, 2)):
        for group, s in enumerate(assignment):
            lo, hi = group * 100, (group + 1) * 100
            best = reference.splits.loc[s, "best"]
            np.testing.assert_array_equal(
                reference.paths.iloc[lo:hi, path].to_numpy(), frame.iloc[lo:hi][best].to_numpy()
            )


def test_purged_cv_finds_a_real_edge():
    frame = _noise(n_bars=1200, n_trials=20, seed=6)
    frame[7] += 0.002
    cv = purged_cv_returns(frame, purge=10, n_groups=6, n_test_groups=2, ppy=252)
    assert (cv.splits["best"] == 7).all()
    summary = cv.summary()
    assert summary["n_paths"] == 5 and summary["mean_path_sharpe"] > 2


def test_purged_cross_validation_respects_warmup_and_future(data, frames):
    cv = purged_cross_validation(
        data, ZScoreReversion(), GRID, CONFIG, purge=24, n_groups=5, n_test_groups=1
    )
    warmup = 32
    assert cv.embargo == warmup and cv.paths.shape == (len(data) - warmup, 1)
    assert cv.paths.index.equals(data.index[warmup:])
    assert all(set(p) == set(GRID) for p in cv.splits["params"])
    # un pli se recalcule : métrique de test = Sharpe de la combinaison retenue sur ses barres
    last = cv.splits.iloc[-1]
    test = cv.sweep.returns[last["best"]].iloc[-last["n_test"] :]
    assert last["test_metric"] == pytest.approx(metrics.sharpe(test, cv.ppy))

    # dernier pli : tout l'entraînement précède le test ; choquer le test ne change rien
    shocked = {k: v.copy() for k, v in make_frames().items()}
    n_eff = len(data) - warmup
    start = warmup + (4 * n_eff) // 5
    for frame in shocked.values():
        frame.iloc[start:, :4] *= np.linspace(1.0, 1.6, len(frame) - start)[:, None]
    altered = purged_cross_validation(
        MarketData.from_frames(shocked, "1h"),
        ZScoreReversion(),
        GRID,
        CONFIG,
        purge=24,
        n_groups=5,
        n_test_groups=1,
    )
    assert altered.splits.iloc[-1]["params"] == last["params"]
    assert altered.splits.iloc[-1]["train_metric"] == last["train_metric"]
    assert altered.splits.iloc[-1]["test_metric"] != last["test_metric"]


# --------------------------------------------------------------------------- #
# Bootstrap stationnaire
# --------------------------------------------------------------------------- #


def test_bootstrap_interval_covers_true_values():
    mu, sigma, ppy, n = 0.002, 0.02, 252.0, 500
    true_sharpe = mu / sigma * math.sqrt(ppy)
    true_vol = sigma * math.sqrt(ppy)
    hits = {"sharpe": 0, "volatility": 0}
    sims = 200
    rng = np.random.default_rng(123)
    for s in range(sims):
        x = rng.normal(mu, sigma, n)
        table = bootstrap_metrics(x, ppy, n_boot=400, seed=s).table
        hits["sharpe"] += table.at["sharpe", "lower"] <= true_sharpe <= table.at["sharpe", "upper"]
        hits["volatility"] += (
            table.at["volatility", "lower"] <= true_vol <= table.at["volatility", "upper"]
        )
    assert 0.89 <= hits["sharpe"] / sims <= 0.99
    assert 0.85 <= hits["volatility"] / sims <= 0.99


def test_bootstrap_estimates_match_metrics_and_are_reproducible():
    x = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 800))
    result = bootstrap_metrics(x, 365.0, risk_free=0.02, n_boot=300, seed=4, level=0.9)
    table = result.table
    assert table.at["sharpe", "estimate"] == pytest.approx(metrics.sharpe(x, 365.0, 0.02))
    assert table.at["cagr", "estimate"] == pytest.approx(metrics.cagr(x, 365.0))
    assert table.at["max_drawdown", "estimate"] == pytest.approx(metrics.max_drawdown(x))
    assert table.at["total_return", "estimate"] == pytest.approx(metrics.total_return(x))
    assert (table["lower"] <= table["upper"]).all() and (table["std_error"] > 0).all()
    again = bootstrap_metrics(x, 365.0, risk_free=0.02, n_boot=300, seed=4, level=0.9)
    pd.testing.assert_frame_equal(result.samples, again.samples)
    # même résultat dans un thread de balayage (variante série du noyau)
    with serial_kernels():
        serial = bootstrap_metrics(x, 365.0, risk_free=0.02, n_boot=300, seed=4, level=0.9)
    pd.testing.assert_frame_equal(result.samples, serial.samples)
    other = bootstrap_metrics(x, 365.0, n_boot=300, seed=5)
    assert not other.samples.equals(result.samples)


def test_stationary_indices_follow_blocks_of_mean_length():
    idx = stationary_bootstrap_indices(1000, 50, block_length=20.0, seed=0)
    assert idx.shape == (50, 1000) and idx.min() >= 0 and idx.max() < 1000
    continues = (np.diff(idx, axis=1) % 1000) == 1
    # une barre sur 20 ouvre un nouveau bloc
    assert 1 - continues.mean() == pytest.approx(1 / 20, abs=0.01)


def test_bootstrap_backtest_uses_run_assumptions(data):
    config = BacktestConfig(fees=0.0005, risk_free=0.03)
    result = run_backtest(data, ZScoreReversion(), config, trade_from=data.index[100])
    boot = bootstrap_backtest(result, n_boot=200)
    assert boot.n_bars == len(data) - 100
    expected = metrics.sharpe(result.returns.loc[data.index[100] :], result.ppy, 0.03)
    assert boot.table.at["sharpe", "estimate"] == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# Test de réalité et SPA
# --------------------------------------------------------------------------- #


def _null_pvalues(method: str, n_sims: int = 400) -> np.ndarray:
    """p-valeurs sous H0 la moins favorable : 5 combinaisons d'espérance nulle."""
    return np.array(
        [
            reality_check(
                _noise(n_bars=400, n_trials=5, seed=s), method=method, n_boot=300, seed=s
            ).p_value
            for s in range(n_sims)
        ]
    )


def test_reality_check_pvalues_uniform_under_null():
    pvalues = _null_pvalues("white")
    grid = np.linspace(0.05, 0.95, 19)
    ks = np.max(np.abs(np.array([(pvalues <= g).mean() for g in grid]) - grid))
    assert ks < 0.1
    assert 0.02 <= (pvalues <= 0.05).mean() <= 0.09


def test_spa_has_its_nominal_size_under_null():
    # la statistique SPA est tronquée à 0 : masse en p = 1, pas d'uniformité exacte
    pvalues = _null_pvalues("spa")
    assert 0.02 <= (pvalues <= 0.05).mean() <= 0.09
    assert 0.05 <= (pvalues <= 0.10).mean() <= 0.16


@pytest.mark.parametrize("method", ["white", "spa"])
def test_reality_check_detects_a_real_edge(method):
    frame = _noise(n_bars=1000, n_trials=30, seed=8)
    frame[12] += 0.0015
    result = reality_check(frame, method=method, n_boot=500)
    assert result.p_value < 0.01 and result.best == 12
    # contre un benchmark qui rapporte autant, l'avantage disparaît
    beaten = reality_check(frame, benchmark=0.0015, method=method, n_boot=500)
    assert beaten.p_value > 0.1


def test_spa_is_not_diluted_by_poor_combinations():
    """Ajouter des combinaisons nettement perdantes noie White, pas le SPA (recentrage)."""
    rng = np.random.default_rng(10)
    good = pd.DataFrame(rng.normal(0.0, 0.01, (1000, 3)))
    good -= good.mean()
    good[0] += 0.0007  # t de Student observé ~2,2
    poor = pd.DataFrame(rng.normal(-0.003, 0.01, (1000, 40)), columns=range(3, 43))
    both = pd.concat([good, poor], axis=1)
    assert reality_check(good, method="spa").p_value < 0.05
    assert reality_check(both, method="spa").p_value == reality_check(good, method="spa").p_value
    assert reality_check(both, method="white").p_value > 0.2


def test_purged_cv_split_without_valid_combination_stays_flat(data):
    never = {"entry": [50.0, 60.0]}  # jamais de signal : Sharpe indéfini partout
    cv = purged_cross_validation(data, ZScoreReversion(), never, CONFIG, purge=10, n_groups=4)
    assert cv.splits["best"].isna().all() and cv.splits["params"].isna().all()
    assert (cv.paths == 0).all().all() and cv.summary()["n_splits_without_params"] == 6
