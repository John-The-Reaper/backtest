"""Validation walk-forward : optimiser sur le passé, mesurer sur la suite.

Pour chaque pli, les paramètres sont choisis sur la fenêtre d'entraînement seule,
puis appliqués tels quels à la fenêtre de test qui la suit. Les rendements de test
mis bout à bout forment la seule performance que l'on peut qualifier de hors
échantillon. Les barres précédant chaque test ne servent qu'au warm-up des
indicateurs : aucune position n'y est prise, chaque pli démarre à plat.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..data import MarketData
from ..simulation.engine import BacktestConfig, run_backtest
from ..strategy import Strategy
from . import metrics
from .sweep import run_sweep


@dataclass(frozen=True)
class Fold:
    """Bornes d'un pli en positions entières : train `[train_start, test_start)`,
    test `[test_start, test_stop)`."""

    train_start: int
    test_start: int
    test_stop: int


def make_folds(
    n_bars: int, train_bars: int, test_bars: int, *, anchored: bool = False
) -> list[Fold]:
    """Plis successifs sans recouvrement des tests.

    `anchored=False` : fenêtre d'entraînement glissante de `train_bars`.
    `anchored=True` : l'entraînement repart toujours du début (fenêtre croissante).
    Un reliquat final plus court que `test_bars` est ignoré.
    """
    if train_bars <= 0 or test_bars <= 0:
        raise ValueError("train_bars et test_bars doivent être > 0")
    folds = []
    test_start = train_bars
    while test_start + test_bars <= n_bars:
        train_start = 0 if anchored else test_start - train_bars
        folds.append(Fold(train_start, test_start, test_start + test_bars))
        test_start += test_bars
    if not folds:
        raise ValueError(
            f"Historique trop court : {n_bars} barres pour train={train_bars} + test={test_bars}"
        )
    return folds


@dataclass
class WalkForwardResult:
    """Rendements hors échantillon mis bout à bout et détail par pli."""

    folds: pd.DataFrame
    returns: pd.Series
    ppy: float
    metric: str
    risk_free: float = 0.0

    @property
    def equity(self) -> pd.Series:
        return metrics.equity_curve(self.returns).rename("equity")

    def summary(self) -> pd.Series:
        """Métriques hors échantillon, plus la dégradation par rapport à l'entraînement."""
        out = metrics.summary(self.returns, self.ppy, risk_free=self.risk_free)
        valid = self.folds.dropna(subset=["train_metric", "test_metric"])
        out["n_folds"] = float(len(self.folds))
        out["n_folds_without_params"] = float(self.folds["params"].isna().sum())
        out[f"mean_train_{self.metric}"] = float(valid["train_metric"].mean())
        out[f"mean_test_{self.metric}"] = float(valid["test_metric"].mean())
        out["share_folds_positive"] = float((self.folds["test_return"] > 0).mean())
        return out.rename("walk_forward")


def walk_forward(
    data: MarketData,
    strategy: Strategy,
    grid: Mapping[str, Sequence[Any]],
    config: BacktestConfig | None = None,
    *,
    train_bars: int,
    test_bars: int,
    anchored: bool = False,
    metric: str = "sharpe",
) -> WalkForwardResult:
    """Optimise `grid` sur chaque fenêtre d'entraînement, évalue sur le test suivant."""
    config = config or BacktestConfig()
    ppy = metrics.periods_per_year(data.timeframe, config.calendar)
    index = data.index
    rows, pieces = [], []
    for number, fold in enumerate(make_folds(len(data), train_bars, test_bars, anchored=anchored)):
        train = data.bars(fold.train_start, fold.test_start)
        search = run_sweep(train, strategy, grid, config, metric=metric)
        test_index = index[fold.test_start : fold.test_stop]
        row = {
            "fold": number,
            "train_start": index[fold.train_start],
            "train_end": index[fold.test_start - 1],
            "test_start": test_index[0],
            "test_end": test_index[-1],
            "params": None,
            "train_metric": np.nan,
            "test_metric": np.nan,
            "test_return": 0.0,
            "n_trials": search.n_trials,
        }
        if search.table[metric].notna().any():
            params = search.best_params(metric)
            best = strategy.replace(**params)
            # barres de warm-up avant le test, sans position (trade_from)
            start = max(fold.test_start - best.warmup, 0)
            result = run_backtest(
                data.bars(start, fold.test_stop), best, config, trade_from=test_index[0]
            )
            oos = result.returns.loc[test_index[0] :]
            row["params"] = params
            row["train_metric"] = float(search.table.loc[search.best_id(metric), metric])
            row["test_metric"] = float(
                metrics.summary(oos, ppy, risk_free=config.risk_free)[metric]
            )
            row["test_return"] = float(metrics.total_return(oos))
        else:
            # aucun jeu de paramètres évaluable sur ce train : le pli reste à plat, et visible
            oos = pd.Series(0.0, index=test_index)
        pieces.append(oos)
        rows.append(row)
    returns = pd.concat(pieces).rename("returns")
    folds = pd.DataFrame(rows).set_index("fold")
    return WalkForwardResult(
        folds=folds, returns=returns, ppy=ppy, metric=metric, risk_free=config.risk_free
    )
