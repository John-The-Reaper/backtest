"""Balayage de paramètres et validation walk-forward."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import BacktestConfig, MarketData, run_backtest, run_sweep, walk_forward
from backtest_lib.evaluation.sweep import parameter_grid
from backtest_lib.evaluation.walkforward import make_folds
from backtest_lib.strategies import MovingAverageCross, ZScoreReversion

GRID = {"window": [8, 16, 32], "entry": [1.0, 2.0]}
CONFIG = BacktestConfig(fees=0.0005, slippage=0.0002)


def test_parameter_grid_is_cartesian():
    combos = parameter_grid(GRID)
    assert len(combos) == 6 and combos[0] == {"window": 8, "entry": 1.0}
    with pytest.raises(ValueError):
        parameter_grid({})


def test_sweep_rows_match_standalone_backtests(data):
    result = run_sweep(data, ZScoreReversion(), GRID, CONFIG)
    assert result.n_trials == 6 and list(result.returns.columns) == list(range(6))
    for trial in (0, 5):
        params = {k: result.table.loc[trial, k].item() for k in GRID}
        alone = run_backtest(data, ZScoreReversion(**params), CONFIG).summary()
        assert result.table.loc[trial, "sharpe"] == pytest.approx(alone["sharpe"])
        assert result.table.loc[trial, "total_return"] == pytest.approx(alone["total_return"])
    best = result.best_params()
    assert set(best) == set(GRID) and isinstance(best["window"], int)
    assert result.table.loc[result.best_id(), "sharpe"] == result.table["sharpe"].max()
    assert 0.0 <= result.deflated_sharpe() <= 1.0


def test_sweep_keeps_invalid_combinations_visible(data):
    result = run_sweep(data, MovingAverageCross(), {"fast": [10, 60], "slow": [50]}, CONFIG)
    assert result.n_trials == 2 and list(result.errors) == [1]
    assert "fast doit être < slow" in result.table.loc[1, "error"]
    assert np.isnan(result.table.loc[1, "sharpe"]) and result.best_params()["fast"] == 10
    with pytest.raises(KeyError, match="Paramètres inconnus"):
        run_sweep(data, ZScoreReversion(), {"nope": [1]}, CONFIG)


def test_make_folds_rolling_and_anchored():
    rolling = make_folds(1000, train_bars=400, test_bars=200)
    assert [(f.train_start, f.test_start, f.test_stop) for f in rolling] == [
        (0, 400, 600),
        (200, 600, 800),
        (400, 800, 1000),
    ]
    anchored = make_folds(1000, train_bars=400, test_bars=200, anchored=True)
    assert [f.train_start for f in anchored] == [0, 0, 0]
    assert len(make_folds(1100, 400, 200)) == 3  # reliquat de 100 barres ignoré
    with pytest.raises(ValueError, match="trop court"):
        make_folds(500, 400, 200)


def test_walk_forward_is_out_of_sample(data):
    wf = walk_forward(data, ZScoreReversion(), GRID, CONFIG, train_bars=600, test_bars=300)
    assert len(wf.folds) == 3
    # les rendements hors échantillon couvrent exactement les tests, sans recouvrement
    assert wf.returns.index.equals(data.index[600:1500]) and wf.returns.index.is_unique
    for _, fold in wf.folds.iterrows():
        assert fold["train_end"] < fold["test_start"] and set(fold["params"]) == set(GRID)

    # un pli se recalcule à la main : meilleurs paramètres du train, appliqués au test
    fold = wf.folds.iloc[1]
    train = data.between(fold["train_start"], fold["train_end"])
    assert run_sweep(train, ZScoreReversion(), GRID, CONFIG).best_params() == fold["params"]
    best = ZScoreReversion(**fold["params"])
    start = data.index.get_loc(fold["test_start"]) - best.warmup
    manual = run_backtest(data.bars(start, 1200), best, CONFIG, trade_from=fold["test_start"])
    pd.testing.assert_series_equal(
        manual.returns.loc[fold["test_start"] :],
        wf.returns.loc[fold["test_start"] : fold["test_end"]],
    )
    summary = wf.summary()
    assert summary["n_folds"] == 3 and summary["n_bars"] == 900
    assert "mean_train_sharpe" in summary.index and "mean_test_sharpe" in summary.index


def test_walk_forward_selection_ignores_test_data(frames):
    """Modifier les données de test ne change pas les paramètres retenus sur le train."""
    base = MarketData.from_frames(frames, "1h")
    shocked = {k: v.copy() for k, v in make_frames().items()}
    for frame in shocked.values():
        frame.iloc[900:1200, :4] *= 1.5
    kwargs = {"train_bars": 900, "test_bars": 300}
    reference = walk_forward(base, ZScoreReversion(), GRID, CONFIG, **kwargs)
    altered = walk_forward(
        MarketData.from_frames(shocked, "1h"), ZScoreReversion(), GRID, CONFIG, **kwargs
    )
    assert reference.folds.loc[0, "params"] == altered.folds.loc[0, "params"]
    assert reference.folds.loc[0, "train_metric"] == altered.folds.loc[0, "train_metric"]
    assert reference.folds.loc[0, "test_return"] != altered.folds.loc[0, "test_return"]


def test_walk_forward_fold_without_valid_params_stays_flat(data):
    never = {"entry": [50.0]}  # jamais de signal : aucune métrique définie sur le train
    wf = walk_forward(data, ZScoreReversion(), never, CONFIG, train_bars=600, test_bars=300)
    assert wf.folds["params"].isna().all() and (wf.returns == 0).all()
    assert wf.summary()["n_folds_without_params"] == 3
