"""Balayage de paramètres avec correction du biais de sélection.

Chaque combinaison est simulée par le moteur vectorisé. Choisir la meilleure parmi
N essais gonfle mécaniquement le Sharpe retenu : `SweepResult.deflated_sharpe()`
donne la probabilité que le meilleur Sharpe soit réel compte tenu du nombre d'essais
(Bailey & López de Prado). Un balayage n'est pas une validation hors échantillon :
voir `walkforward`.
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..data import MarketData
from ..simulation.engine import BacktestConfig, simulate_returns
from ..strategy import Strategy
from ..threads import default_workers, map_tasks
from . import metrics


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
    workers: int | None = None,
) -> SweepResult:
    """Simule `strategy` pour chaque combinaison de `grid`.

    Les métriques portent sur le portefeuille total. Avec `trade_from`, aucune
    position n'est prise avant cette date et les métriques ne comptent que les
    barres à partir de celle-ci.

    Les combinaisons sont réparties sur `workers` threads (par défaut un par cœur) :
    chacune simule alors ses actifs en série, et le résultat est le même qu'avec
    `workers=1`. Le balayage reste sur un seul thread avec `engine="vectorbt"` et pour
    une stratégie qui déclare `thread_safe = False` ; par défaut aussi avec le moteur
    d'ordres en comptes indépendants, où les threads n'apportent rien (`sweep_workers`).
    """
    config = config or BacktestConfig()
    combos = parameter_grid(grid)
    unknown = set(grid) - set(strategy.params())
    if unknown:
        raise KeyError(f"Paramètres inconnus pour {strategy.name} : {sorted(unknown)}")
    ppy = metrics.periods_per_year(data.timeframe, config.calendar)

    def simulate_one(combo: dict[str, Any]) -> np.ndarray | str:
        try:
            candidate = strategy.replace(**combo)
        except ValueError as exc:
            return f"{type(exc).__name__}: {exc}"
        return simulate_returns(
            data,
            candidate.generate(data),
            config,
            trade_from=trade_from,
            untraded=[s for s in candidate.untraded_symbols() if s in data.symbols],
        )

    outcomes = map_tasks(simulate_one, combos, sweep_workers(strategy, config, workers, data))
    returns = {t: out for t, out in enumerate(outcomes) if not isinstance(out, str)}
    errors = {t: out for t, out in enumerate(outcomes) if isinstance(out, str)}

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


def sweep_workers(
    strategy: Strategy,
    config: BacktestConfig,
    workers: int | None = None,
    data: MarketData | None = None,
) -> int:
    """Nombre de threads d'un balayage : 1 dès que plusieurs threads seraient risqués.

    Sans `workers`, le moteur d'ordres en comptes indépendants reste aussi sur un thread :
    sa simulation, déjà répartie sur les cœurs par actif, pèse l'essentiel du temps d'une
    combinaison, et la répartir par combinaison n'apporte rien (mesuré : 583 ms contre
    585 ms pour 192 combinaisons, et plus lent pour 12).
    """
    if workers is not None and int(workers) < 1:
        raise ValueError("workers doit être >= 1")
    # un noyau parallèle propre à la stratégie arrête le processus dès deux threads :
    # ce garde-fou passe avant un `workers` explicite
    if config.uses_vectorbt or not strategy.thread_safe or _own_parallel_kernels(strategy):
        return 1
    if workers is not None:
        return int(workers)
    order_engine = config.needs_orders or (data is not None and data.funding is not None)
    if order_engine and config.portfolio != "shared":
        return 1
    return default_workers()


def _own_parallel_kernels(strategy: Strategy) -> list[str]:
    """Noyaux numba `parallel=True` définis dans le module de la stratégie.

    Filet de sécurité de `thread_safe` : un tel noyau, appelé par deux threads à la
    fois, arrête le processus. Dans le doute, le balayage reste sur un thread.
    """
    module = sys.modules.get(type(strategy).__module__)
    if module is None or module.__name__.startswith("backtest_lib."):
        return []
    found = []
    for name, value in vars(module).items():
        options = getattr(value, "targetoptions", None)
        if isinstance(options, dict) and options.get("parallel"):
            found.append(name)
    return found


def _python(value: Any) -> Any:
    """Scalaire numpy -> type Python natif (pour `Strategy.replace` et le JSON)."""
    return value.item() if isinstance(value, np.generic) else value
