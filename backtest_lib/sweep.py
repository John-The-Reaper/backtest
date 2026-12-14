"""Balayage de paramètres avec correction du biais de sélection.

Chaque combinaison est simulée par le moteur vectorisé. Choisir la meilleure parmi
N essais gonfle mécaniquement le Sharpe retenu : `SweepResult.deflated_sharpe()`
donne la probabilité que le meilleur Sharpe soit réel compte tenu du nombre d'essais
(Bailey & López de Prado). Un balayage n'est pas une validation hors échantillon :
voir `walkforward`.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import metrics
from .data import MarketData
from .engine import BacktestConfig, simulate_returns
from .strategy import Strategy


def parameter_grid(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Produit cartésien d'une grille `{paramètre: valeurs}`."""
    if not grid:
        raise ValueError("Grille de paramètres vide")
    names = list(grid)
    return [dict(zip(names, values, strict=True)) for values in itertools.product(*grid.values())]


@dataclass
class SweepResult:
    """Une ligne par combinaison : paramètres, métriques, et rendements conservés."""

    table: pd.DataFrame
    returns: pd.DataFrame  # colonnes = identifiant de combinaison (index de `table`)
    param_names: list[str]
    metric: str
    ppy: float
    # combinaisons rejetées par la stratégie (paramètres invalides) : visibles, pas avalées
    errors: dict[int, str]

    @property
    def n_trials(self) -> int:
        return len(self.table)

    def ranked(self, metric: str | None = None, ascending: bool = False) -> pd.DataFrame:
        return self.table.sort_values(
            metric or self.metric, ascending=ascending, na_position="last"
        )

    def best_id(self, metric: str | None = None) -> int:
        column = self.table[metric or self.metric].dropna()
        if column.empty:
            raise ValueError("Aucune combinaison n'a de métrique définie (pas de trade ?)")
        return int(column.idxmax())

    def best_params(self, metric: str | None = None) -> dict[str, Any]:
        trial = self.best_id(metric)
        # cellule par cellule : une ligne entière convertirait les entiers en flottants
        return {name: _python(self.table.at[trial, name]) for name in self.param_names}

    def deflated_sharpe(self) -> float:
        """Probabilité que le meilleur Sharpe soit > 0 une fois corrigé des N essais."""
        sharpes = self.table["sharpe"].dropna()
        if len(sharpes) < 2:
            return float("nan")
        best = int(sharpes.idxmax())
        return float(
            metrics.deflated_sharpe_ratio(
                self.returns[best], self.ppy, n_trials=len(sharpes), sr_std=float(sharpes.std())
            )
        )


def run_sweep(
    data: MarketData,
    strategy: Strategy,
    grid: Mapping[str, Sequence[Any]],
    config: BacktestConfig | None = None,
    *,
    metric: str = "sharpe",
    trade_from: pd.Timestamp | None = None,
) -> SweepResult:
    """Simule `strategy` pour chaque combinaison de `grid`.

    Les métriques portent sur le portefeuille total. Avec `trade_from`, aucune
    position n'est prise avant cette date et les métriques ne comptent que les
    barres à partir de celle-ci.
    """
    config = config or BacktestConfig()
    combos = parameter_grid(grid)
    unknown = set(grid) - set(strategy.params())
    if unknown:
        raise KeyError(f"Paramètres inconnus pour {strategy.name} : {sorted(unknown)}")
    ppy = metrics.periods_per_year(data.timeframe, config.calendar)
    returns: dict[int, np.ndarray] = {}
    errors: dict[int, str] = {}
    for trial, combo in enumerate(combos):
        try:
            candidate = strategy.replace(**combo)
        except ValueError as exc:
            errors[trial] = f"{type(exc).__name__}: {exc}"
            continue
        returns[trial] = simulate_returns(
            data,
            candidate.generate(data),
            config,
            trade_from=trade_from,
            untraded=[s for s in candidate.untraded_symbols() if s in data.symbols],
        )

    frame = pd.DataFrame(returns, index=data.index)
    if trade_from is not None:
        frame = frame.loc[trade_from:]
    table = pd.DataFrame(combos)
    if frame.shape[1]:
        table = table.join(metrics.summary(frame, ppy, risk_free=config.risk_free))
    if metric not in table.columns:
        table[metric] = np.nan
    table["error"] = pd.Series(errors).reindex(table.index)
    table.index.name = "trial"
    return SweepResult(
        table=table,
        returns=frame,
        param_names=list(grid),
        metric=metric,
        ppy=ppy,
        errors=errors,
    )


def _python(value: Any) -> Any:
    """Scalaire numpy -> type Python natif (pour `Strategy.replace` et le JSON)."""
    return value.item() if isinstance(value, np.generic) else value
