"""Noyaux à deux variantes et balayage en threads : mêmes résultats, sans accès concurrent."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from numba import njit, prange

from backtest_lib import BacktestConfig, indicators, kernel, run_backtest, run_sweep, threads
from backtest_lib.evaluation.sweep import sweep_workers
from backtest_lib.strategies import (
    BollingerRocReversion,
    CrossSectionalMomentum,
    MovingAverageCross,
    PairsSpread,
    PortfolioStrategy,
    ZScoreReversion,
)
from backtest_lib.strategy import Signals, Strategy


def test_both_variants_of_a_kernel_agree(data):
    values = data.close_values
    parallel = kernel.rolling_zscore.parallel(values, 20)
    serial = kernel.rolling_zscore.serial(values, 20)
    np.testing.assert_array_equal(parallel, serial)
    assert kernel.rolling_zscore.serial is not kernel.rolling_zscore.parallel
    assert kernel.rolling_zscore.__name__ == "rolling_zscore"


def test_kernels_take_the_serial_variant_only_inside_the_context(data):
    assert not threads.in_worker()
    with threads.serial_kernels():
        assert threads.in_worker()
        inside = indicators.sma(data.close, 10)
        with threads.serial_kernels():
            assert threads.in_worker()
        assert threads.in_worker()
    assert not threads.in_worker()
    pd.testing.assert_frame_equal(inside, indicators.sma(data.close, 10))


def test_map_tasks_keeps_order_and_runs_workers_in_serial_mode():
    seen = []

    def task(item):
        seen.append((threading.current_thread().name, threads.in_worker()))
        return item * item

    assert threads.map_tasks(task, range(40), workers=4) == [i * i for i in range(40)]
    assert all(serial for _, serial in seen)
    assert len({name for name, _ in seen}) > 1
    assert not threads.in_worker()


def test_map_tasks_stays_in_the_caller_with_one_worker_or_one_task():
    names = []

    def task(item):
        names.append((threading.current_thread().name, threads.in_worker()))
        return item

    here = threading.current_thread().name
    assert threads.map_tasks(task, [1, 2, 3], workers=1) == [1, 2, 3]
    assert threads.map_tasks(task, [7], workers=8) == [7]
    assert names == [(here, False)] * 4
    assert threads.map_tasks(task, [], workers=8) == []
    with pytest.raises(ValueError, match="workers"):
        threads.map_tasks(task, [1, 2], workers=0)


def test_map_tasks_propagates_errors():
    def task(item):
        if item == 5:
            raise RuntimeError("combinaison 5")
        return item

    with pytest.raises(RuntimeError, match="combinaison 5"):
        threads.map_tasks(task, range(10), workers=3)
    assert not threads.in_worker()


@pytest.mark.parametrize(
    ("strategy", "grid", "config"),
    [
        (
            ZScoreReversion(allow_short=True),
            {"window": [8, 12, 20, 30], "entry": [1.0, 1.5, 2.0]},
            BacktestConfig(fees=0.001, slippage=0.0005, sl_stop=0.02, tp_stop=0.03),
        ),
        (
            BollingerRocReversion(),
            {"sma_window": [10, 20, 30], "band_mult": [1.0, 2.0], "atr_window": [5, 14]},
            BacktestConfig(fees=0.001),
        ),
        (
            CrossSectionalMomentum(top=0.25),
            {"lookback": [24, 48, 96], "rebalance_every": [12, 24]},
            BacktestConfig(fees=0.001, portfolio="shared"),
        ),
        (
            ZScoreReversion(allow_short=True),
            {"window": [8, 12, 20], "entry": [1.0, 2.0]},
            BacktestConfig(fees=0.001, maker_fees=0.0002, trail_stop=0.02, borrow_rate=0.05),
        ),
        # les trois cas suivants passent par le noyau des positions (`_position_state`)
        (
            ZScoreReversion(allow_short=True),
            {"window": [8, 12, 20, 30], "entry": [1.0, 1.5, 2.0]},
            BacktestConfig(fees=0.001, portfolio="shared"),
        ),
        (
            PairsSpread(pairs=(("A0/USD", "A1/USD"), ("A2/USD", "A3/USD"))),
            {"window": [24, 48, 72], "entry": [1.0, 1.5, 2.0]},
            BacktestConfig(fees=0.001, portfolio="shared"),
        ),
        (
            PortfolioStrategy(ZScoreReversion(), neutral="dollar"),
            {"base__window": [8, 12, 20, 30], "base__entry": [1.0, 1.5, 2.0]},
            BacktestConfig(fees=0.001, portfolio="shared"),
        ),
    ],
)
def test_threaded_sweep_equals_sequential_sweep(data, strategy, grid, config):
    sequential = run_sweep(data, strategy, grid, config, workers=1)
    threaded = run_sweep(data, strategy, grid, config, workers=4)
    assert sequential.n_trials > 5
    np.testing.assert_array_equal(threaded.returns.to_numpy(), sequential.returns.to_numpy())
    pd.testing.assert_frame_equal(threaded.table, sequential.table)
    assert threaded.best_params() == sequential.best_params()


def test_threaded_sweep_keeps_rejected_combinations_visible(data):
    grid = {"fast": [5, 20, 60], "slow": [10, 50]}
    sequential = run_sweep(data, MovingAverageCross(), grid, workers=1)
    threaded = run_sweep(data, MovingAverageCross(), grid, workers=3)
    assert threaded.errors == sequential.errors
    assert set(threaded.errors) == {2, 4, 5}
    pd.testing.assert_frame_equal(threaded.table, sequential.table)


@njit(parallel=True)
def _own_parallel_mean(values):  # pragma: no cover - numba
    out = np.empty(values.shape[1])
    for col in prange(values.shape[1]):
        out[col] = values[:, col].mean()
    return out


@dataclass(frozen=True)
class OwnKernel(Strategy):
    """Stratégie dont le module définit un noyau numba parallèle."""

    level: float = 1.0

    def generate(self, data):
        mean = _own_parallel_mean(data.close_values)
        entries = data.close < mean * self.level
        return Signals(entries, ~entries)


@dataclass(frozen=True)
class Declared(OwnKernel):
    thread_safe = False


def test_sweep_stays_on_one_thread_when_threads_would_be_unsafe(data):
    config = BacktestConfig()
    assert sweep_workers(ZScoreReversion(), config) == threads.default_workers()
    assert sweep_workers(ZScoreReversion(), config, workers=3) == 3
    assert sweep_workers(ZScoreReversion(), BacktestConfig(engine="vectorbt"), workers=8) == 1
    # moteur d'ordres en comptes indépendants : déjà parallèle par actif
    orders = BacktestConfig(engine="orders")
    assert sweep_workers(ZScoreReversion(), orders) == 1
    assert sweep_workers(ZScoreReversion(), orders, workers=4) == 4
    shared = BacktestConfig(engine="orders", portfolio="shared")
    assert sweep_workers(ZScoreReversion(), shared) == threads.default_workers()
    # un noyau parallèle dans le module de la stratégie : un seul thread par défaut
    assert sweep_workers(OwnKernel(), config) == 1
    assert sweep_workers(OwnKernel(), config, workers=8) == 1
    assert sweep_workers(Declared(), config, workers=8) == 1
    with pytest.raises(ValueError, match="workers"):
        sweep_workers(ZScoreReversion(), config, workers=0)
    result = run_sweep(data, OwnKernel(), {"level": [0.9, 1.0, 1.1]})
    assert result.n_trials == 3


def test_matrices_are_stored_column_by_column(data):
    """Les noyaux parcourent une colonne à la fois : elle doit être contiguë en mémoire."""
    assert data.close_values.flags.f_contiguous
    assert data.close_filled.flags.f_contiguous
    result = run_backtest(data, ZScoreReversion(), BacktestConfig())
    assert result.sim.position.flags.f_contiguous
    assert result.sim.cash_cum.flags.f_contiguous
    orders = run_backtest(data, ZScoreReversion(), BacktestConfig(engine="orders"))
    assert orders.sim.position.flags.f_contiguous
    assert indicators.ema(data.close, 10).to_numpy().flags.f_contiguous


def test_resample_sums_funding(data):
    funding = pd.DataFrame(0.0001, index=data.index, columns=data.close.columns)
    funding.iloc[5, 0] = 0.01
    coarse = data.with_funding(funding).resample("4h")
    assert coarse.funding is not None
    assert coarse.funding.index.equals(coarse.index)
    # un taux va à la première barre agrégée ouverte à son heure ou après : la barre
    # de 4 h reçoit les heures 1 à 4, la suivante les heures 5 à 8
    assert coarse.funding.iloc[0, 1] == pytest.approx(0.0001)
    assert coarse.funding.iloc[1, 1] == pytest.approx(0.0004)
    assert coarse.funding.iloc[2, 0] == pytest.approx(0.0003 + 0.01)
    assert data.resample("4h").funding is None
