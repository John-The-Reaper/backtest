"""Validation contre le surapprentissage : mesurer ce que vaut le meilleur d'un balayage.

Un balayage de quelques milliers de combinaisons prend quelques secondes : le meilleur
résultat est presque toujours en partie un hasard retenu. Ce module donne de quoi le
mesurer, à partir de la matrice (barres x combinaisons) des rendements par barre
qu'un balayage conserve (`SweepResult.returns`) :

- `probability_of_backtest_overfitting` : PBO par validation croisée combinatoirement
  symétrique (CSCV, Bailey, Borwein, López de Prado & Zhu, 2017) ;
- `purged_kfold`, `combinatorial_purged_splits`, `cpcv_paths` : découpages purgés avec
  embargo (López de Prado, 2018), simples ou combinatoires (CPCV) ;
- `purged_cv_returns` et `purged_cross_validation` : choix des paramètres sur les blocs
  d'entraînement, mesure sur les blocs de test, un ou plusieurs chemins hors échantillon ;
- `bootstrap_metrics` et `bootstrap_backtest` : intervalles de confiance par bootstrap
  stationnaire par blocs (Politis & Romano, 1994) ;
- `reality_check` : test de réalité de White (2000) ou SPA de Hansen (2005).

La longueur minimale d'historique (`minimum_track_record_length`) est dans `metrics`,
à côté du PSR dont elle est l'inverse.

Hypothèse commune aux outils sur blocs disjoints : une stratégie se simule sur une
plage continue. Chaque combinaison est donc simulée UNE fois sur toute la période, puis
la métrique est évaluée sur les seules barres de chaque ensemble. Ce n'est pas tout à
fait une stratégie entraînée puis lancée sur l'ensemble : une position ouverte avant une
frontière déborde sur le bloc suivant, et un indicateur calculé juste après un bloc lit
des prix de ce bloc. La purge (horizon de détention) et l'embargo (fenêtre des
indicateurs) écartent ces barres de l'entraînement ; ils doivent être fournis par
l'appelant, qui seul connaît l'horizon de ses positions.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, prange

from ..data import MarketData
from ..simulation.engine import BacktestConfig, BacktestResult
from ..strategy import Strategy
from ..threads import column_kernel
from . import metrics
from .sweep import SweepResult, _python, parameter_grid, run_sweep

__all__ = [
    "BootstrapResult",
    "CrossValidationResult",
    "PBOResult",
    "PurgedSplit",
    "RealityCheckResult",
    "bootstrap_backtest",
    "bootstrap_metrics",
    "combinatorial_purged_splits",
    "cpcv_paths",
    "probability_of_backtest_overfitting",
    "purged_cross_validation",
    "purged_cv_returns",
    "purged_kfold",
    "reality_check",
    "stationary_bootstrap_indices",
]

# une métrique : nom (`"sharpe"`, `"mean"` ou une clé de `metrics.summary`) ou fonction
# (barres, colonnes) -> une valeur par colonne ; toujours « plus grand = meilleur »
Metric = str | Callable[[np.ndarray], np.ndarray]

_BOOT_STATS = ("sharpe", "cagr", "volatility", "max_drawdown", "total_return")
# variance jugée nulle sous cette fraction du carré moyen (erreurs d'arrondi des sommes)
_FLAT = 1e-12
# découpages CSCV traités ensemble (borne la mémoire : chunk x combinaisons)
_CHUNK = 512


# --------------------------------------------------------------------------- #
# Entrées et métriques
# --------------------------------------------------------------------------- #


def _returns_frame(
    returns: SweepResult | pd.DataFrame | np.ndarray, ppy: float | None
) -> tuple[pd.DataFrame, float]:
    """Matrice (barres, combinaisons) et annualisation, depuis un balayage ou un tableau."""
    if isinstance(returns, SweepResult):
        frame = returns.returns
        ppy = returns.ppy if ppy is None else ppy
    elif isinstance(returns, pd.DataFrame):
        frame = returns
    else:
        frame = pd.DataFrame(np.asarray(returns, dtype=float))
    if frame.ndim != 2 or frame.shape[1] < 2:
        raise ValueError("Il faut au moins deux combinaisons (colonnes) à comparer")
    return frame, float(1.0 if ppy is None else ppy)


def _evaluate(values: np.ndarray, metric: Metric, ppy: float, risk_free: float) -> np.ndarray:
    """Métrique par colonne de `values` (barres, colonnes) ; NaN si indéfinie."""
    if callable(metric):
        return np.asarray(metric(values), dtype=float)
    if metric == "mean":
        with np.errstate(invalid="ignore"):
            return np.nanmean(values, axis=0) * ppy
    keys, out = metrics.summary_arrays(values, ppy, risk_free=risk_free)
    if metric not in keys:
        raise KeyError(f"Métrique inconnue : {metric!r} (attendu 'mean', {keys} ou une fonction)")
    return out[:, keys.index(metric)]


def _check_metric(metric: Metric) -> None:
    if not callable(metric):
        _evaluate(np.zeros((3, 1)), metric, 1.0, 0.0)


# --------------------------------------------------------------------------- #
# PBO par validation croisée combinatoirement symétrique (CSCV)
# --------------------------------------------------------------------------- #


@dataclass
class PBOResult:
    """Résultat de la CSCV : un découpage par ligne des tableaux.

    `best` : combinaison retenue en échantillon pour chaque découpage ;
    `is_performance` / `oos_performance` : sa métrique en et hors échantillon ;
    `logits` : logit de son rang relatif hors échantillon (<= 0 : sous la médiane).
    """

    pbo: float
    logits: np.ndarray
    best: np.ndarray
    is_performance: np.ndarray
    oos_performance: np.ndarray
    # régression oos = intercept + slope * is : pente < 0 = la performance se dégrade
    slope: float
    intercept: float
    # part des découpages où le meilleur en échantillon perd hors échantillon (métrique < 0)
    prob_oos_loss: float
    n_blocks: int
    n_splits: int
    n_trials: int
    metric: str

    def summary(self) -> pd.Series:
        return pd.Series(
            {
                "pbo": self.pbo,
                "slope": self.slope,
                "intercept": self.intercept,
                "prob_oos_loss": self.prob_oos_loss,
                "mean_logit": float(np.mean(self.logits)) if self.logits.size else np.nan,
                f"mean_is_{self.metric}": float(np.nanmean(self.is_performance)),
                f"mean_oos_{self.metric}": float(np.nanmean(self.oos_performance)),
                "n_blocks": float(self.n_blocks),
                "n_splits": float(self.n_splits),
                "n_trials": float(self.n_trials),
            },
            name="pbo",
        )


def probability_of_backtest_overfitting(
    returns: SweepResult | pd.DataFrame | np.ndarray,
    n_blocks: int = 16,
    *,
    metric: Metric = "sharpe",
    ppy: float | None = None,
    risk_free: float = 0.0,
    max_splits: int | None = 20_000,
    seed: int = 0,
) -> PBOResult:
    """Probabilité que le meilleur en échantillon soit sous la médiane hors échantillon.

    Les barres sont coupées en `n_blocks` blocs contigus (pair). Chaque découpage prend
    la moitié des blocs comme échantillon (IS) et l'autre moitié comme test (OOS) : on
    retient la combinaison de meilleure métrique IS, on calcule son rang relatif OOS
    `w = rang / (N + 1)` parmi les N combinaisons, et son logit `ln(w / (1 - w))`.
    PBO = part des logits <= 0. Tous les découpages C(n_blocks, n_blocks / 2) sont
    parcourus, ou `max_splits` d'entre eux tirés sans remise (graine `seed`) quand il y
    en a plus.

    Hypothèses et limites :

    - la matrice vient d'une simulation continue par combinaison : les blocs ne sont
      pas des backtests indépendants (positions et indicateurs à cheval sur les
      frontières). Avec des blocs longs devant l'horizon de détention, l'effet est faible ;
    - la CSCV n'impose pas d'ordre temporel : l'échantillon peut être postérieur au test.
      Elle mesure la stabilité du classement, pas une performance hors échantillon
      utilisable (voir `walk_forward` et `purged_cross_validation`) ;
    - `metric` doit croître avec la qualité. `"sharpe"` (défaut) et `"mean"` (moyenne
      annualisée) se calculent par sommes de blocs, très vite. Toute autre clé de
      `metrics.summary`, ou une fonction (barres, colonnes) -> valeurs, est évaluée sur
      les barres des blocs mises bout à bout, découpage par découpage : plus lent, et une
      métrique de chemin (drawdown) n'a alors qu'un sens approché ;
    - une métrique indéfinie (combinaison sans trade, NaN) compte comme la pire ;
    - les NaN de la matrice sont ignorés barre par barre.
    """
    frame, ppy = _returns_frame(returns, ppy)
    _check_metric(metric)
    values = frame.to_numpy(dtype=float)
    n_bars, n_trials = values.shape
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks doit être pair et >= 2")
    if n_bars < 2 * n_blocks:
        raise ValueError(f"{n_bars} barres : trop peu pour {n_blocks} blocs")
    bounds = (np.arange(n_blocks + 1) * n_bars) // n_blocks
    masks = _half_splits(n_blocks, max_splits, seed)

    fast = metric in ("sharpe", "mean")
    if fast:
        stats = _block_sums(values - (risk_free / ppy if metric == "sharpe" else 0.0), bounds)

    best_all, is_all, oos_all, rank_all = [], [], [], []
    for lo in range(0, len(masks), _CHUNK):
        chunk = masks[lo : lo + _CHUNK]
        if fast:
            is_perf = _metric_from_sums(chunk.astype(float), stats, metric, ppy)
            oos_perf = _metric_from_sums((~chunk).astype(float), stats, metric, ppy)
        else:
            is_perf = np.vstack(
                [_block_metric(values, bounds, m, metric, ppy, risk_free) for m in chunk]
            )
            oos_perf = np.vstack(
                [_block_metric(values, bounds, ~m, metric, ppy, risk_free) for m in chunk]
            )
        # sélection sur l'échantillon seul ; NaN = pire
        is_sel = np.where(np.isnan(is_perf), -np.inf, is_perf)
        best = np.argmax(is_sel, axis=1)
        rows = np.arange(len(chunk))
        valid = np.isfinite(is_sel[rows, best])
        oos_rank = np.where(np.isnan(oos_perf), -np.inf, oos_perf)
        chosen = oos_rank[rows, best][:, None]
        below = (oos_rank < chosen).sum(axis=1)
        ties = (oos_rank == chosen).sum(axis=1)  # inclut la combinaison elle-même
        rank = below + (ties + 1) / 2.0  # rang moyen, de 1 (pire) à N (meilleur)
        best_all.append(best[valid])
        is_all.append(is_perf[rows, best][valid])
        oos_all.append(oos_perf[rows, best][valid])
        rank_all.append(rank[valid])

    best = np.concatenate(best_all)
    is_best = np.concatenate(is_all)
    oos_best = np.concatenate(oos_all)
    omega = np.concatenate(rank_all) / (n_trials + 1.0)
    logits = np.log(omega / (1.0 - omega))
    pairs = np.isfinite(is_best) & np.isfinite(oos_best)
    if pairs.sum() >= 2 and np.ptp(is_best[pairs]) > 0:
        slope, intercept = np.polyfit(is_best[pairs], oos_best[pairs], 1)
    else:
        slope = intercept = np.nan
    finite_oos = oos_best[np.isfinite(oos_best)]
    return PBOResult(
        pbo=float(np.mean(logits <= 0)) if logits.size else np.nan,
        logits=logits,
        best=np.asarray(frame.columns)[best],
        is_performance=is_best,
        oos_performance=oos_best,
        slope=float(slope),
        intercept=float(intercept),
        prob_oos_loss=float(np.mean(finite_oos < 0)) if finite_oos.size else np.nan,
        n_blocks=n_blocks,
        n_splits=len(logits),
        n_trials=n_trials,
        metric=metric if isinstance(metric, str) else getattr(metric, "__name__", "metric"),
    )


def _half_splits(n_blocks: int, max_splits: int | None, seed: int) -> np.ndarray:
    """Masques (découpages, blocs) : vrai = bloc dans l'échantillon."""
    half = n_blocks // 2
    total = math.comb(n_blocks, half)
    if max_splits is None or total <= max_splits:
        chosen = list(itertools.combinations(range(n_blocks), half))
    else:
        rng = np.random.default_rng(seed)
        seen: set[tuple[int, ...]] = set()
        chosen = []
        while len(chosen) < max_splits:
            combo = tuple(sorted(rng.choice(n_blocks, half, replace=False).tolist()))
            if combo not in seen:
                seen.add(combo)
                chosen.append(combo)
    masks = np.zeros((len(chosen), n_blocks), dtype=bool)
    for row, combo in enumerate(chosen):
        masks[row, list(combo)] = True
    return masks


def _block_sums(values: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, ...]:
    """Effectif, somme et somme des carrés par (bloc, colonne), NaN écartés."""
    finite = ~np.isnan(values)
    x = np.where(finite, values, 0.0)
    starts = bounds[:-1]
    count = np.add.reduceat(finite.astype(float), starts, axis=0)
    return count, np.add.reduceat(x, starts, axis=0), np.add.reduceat(x * x, starts, axis=0)


def _metric_from_sums(
    weights: np.ndarray, stats: tuple[np.ndarray, ...], metric: str, ppy: float
) -> np.ndarray:
    """Sharpe (ddof=1) ou moyenne annualisés de l'union des blocs pondérés par `weights`."""
    count, s1, s2 = (weights @ s for s in stats)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / count
        if metric == "mean":
            return np.where(count > 0, mean * ppy, np.nan)
        var = (s2 - s1 * mean) / (count - 1.0)
        flat = ~(var > _FLAT * s2 / count)
        return np.where((count > 1) & ~flat, mean / np.sqrt(var) * math.sqrt(ppy), np.nan)


def _block_metric(
    values: np.ndarray,
    bounds: np.ndarray,
    mask: np.ndarray,
    metric: Metric,
    ppy: float,
    risk_free: float,
) -> np.ndarray:
    rows = np.concatenate([np.arange(bounds[b], bounds[b + 1]) for b in np.flatnonzero(mask)])
    return _evaluate(values[rows], metric, ppy, risk_free)


# --------------------------------------------------------------------------- #
# Découpages purgés (K-fold et combinatoire)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PurgedSplit:
    """Positions entières des barres d'entraînement et de test d'un découpage."""

    train: np.ndarray
    test: np.ndarray
    test_groups: tuple[int, ...]


def purged_kfold(
    n_bars: int, n_folds: int = 5, *, purge: int = 0, embargo: int = 0
) -> list[PurgedSplit]:
    """K-fold purgé : chaque groupe contigu sert de test une fois, le reste entraîne.

    Sont retirées de l'entraînement les `purge` barres qui précèdent chaque test, et les
    `purge + embargo` barres qui le suivent (voir `combinatorial_purged_splits`).
    """
    return combinatorial_purged_splits(n_bars, n_folds, 1, purge=purge, embargo=embargo)


def combinatorial_purged_splits(
    n_bars: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    *,
    purge: int = 0,
    embargo: int = 0,
) -> list[PurgedSplit]:
    """Découpages CPCV : chaque choix de `n_test_groups` groupes parmi `n_groups` teste.

    Les barres sont coupées en `n_groups` groupes contigus. Une barre d'entraînement est
    retirée (purgée) si un test commence dans les `purge` barres qui la suivent :
    une position ouverte sur cette barre, tenue `purge` barres au plus, finirait dans le
    test. Elle l'est aussi si un test s'achève dans les `purge + embargo` barres qui la
    précèdent : positions ouvertes dans le test, et indicateurs qui lisent encore des prix
    du test (l'embargo doit couvrir leur fenêtre). Aucune barre d'entraînement n'est
    donc à `purge` barres ou moins d'une barre de test. Deux groupes de test adjacents
    forment un seul bloc : seules ses frontières extérieures sont purgées.
    """
    if n_groups < 2 or not 1 <= n_test_groups < n_groups:
        raise ValueError("Il faut n_groups >= 2 et 1 <= n_test_groups < n_groups")
    if purge < 0 or embargo < 0:
        raise ValueError("purge et embargo doivent être >= 0")
    if n_bars < n_groups:
        raise ValueError(f"{n_bars} barres : trop peu pour {n_groups} groupes")
    bounds = (np.arange(n_groups + 1) * n_bars) // n_groups
    splits = []
    for groups in itertools.combinations(range(n_groups), n_test_groups):
        test_mask = np.zeros(n_bars, dtype=bool)
        for g in groups:
            test_mask[bounds[g] : bounds[g + 1]] = True
        train = _purged_train(test_mask, purge, embargo)
        if train.size == 0:
            raise ValueError("purge et embargo ne laissent aucune barre d'entraînement")
        splits.append(PurgedSplit(train, np.flatnonzero(test_mask), groups))
    return splits


def _purged_train(test_mask: np.ndarray, purge: int, embargo: int) -> np.ndarray:
    """Barres hors test sans test dans `(t, t + purge]` ni dans `[t - purge - embargo, t)`."""
    n = test_mask.size
    filled = np.concatenate([[0], np.cumsum(test_mask)])
    at = np.arange(n)
    ahead = filled[np.minimum(at + purge + 1, n)] - filled[at + 1]
    behind = filled[at] - filled[np.maximum(at - purge - embargo, 0)]
    return np.flatnonzero(~test_mask & (ahead == 0) & (behind == 0))


def cpcv_paths(n_groups: int, n_test_groups: int) -> np.ndarray:
    """Chemins hors échantillon de la CPCV : matrice (chemins, groupes) -> découpage.

    Chaque groupe est testé dans C(n_groups - 1, n_test_groups - 1) découpages ; le
    chemin `p` prend, pour chaque groupe, le `p`-ième de ces découpages (dans l'ordre de
    `combinatorial_purged_splits`). Chaque chemin couvre donc toutes les barres une fois.
    """
    combos = list(itertools.combinations(range(n_groups), n_test_groups))
    n_paths = math.comb(n_groups - 1, n_test_groups - 1)
    paths = np.empty((n_paths, n_groups), dtype=np.int64)
    for g in range(n_groups):
        paths[:, g] = [s for s, combo in enumerate(combos) if g in combo]
    return paths


# --------------------------------------------------------------------------- #
# Validation croisée purgée d'une sélection de paramètres
# --------------------------------------------------------------------------- #


@dataclass
class CrossValidationResult:
    """Sélection par découpage et chemins hors échantillon.

    `splits` : une ligne par découpage (groupes de test, combinaison retenue, métrique
    d'entraînement et de test) ; `paths` : rendements hors échantillon (barres, chemins).
    Un K-fold n'a qu'un chemin : les plis de test mis bout à bout.
    """

    splits: pd.DataFrame
    paths: pd.DataFrame
    ppy: float
    metric: str
    risk_free: float = 0.0
    purge: int = 0
    embargo: int = 0
    sweep: SweepResult | None = field(default=None, repr=False)

    def path_summary(self) -> pd.DataFrame:
        """Métriques de chaque chemin hors échantillon (une ligne par chemin)."""
        return metrics.summary(self.paths, self.ppy, risk_free=self.risk_free)

    def summary(self) -> pd.Series:
        """Moyenne et dispersion de la métrique entre chemins, et écart entraînement/test."""
        per_path = self.path_summary()
        valid = self.splits.dropna(subset=["train_metric", "test_metric"])
        column = per_path[self.metric] if self.metric in per_path else pd.Series(dtype=float)
        return pd.Series(
            {
                f"mean_path_{self.metric}": float(column.mean()),
                f"std_path_{self.metric}": float(column.std()) if len(column) > 1 else np.nan,
                f"min_path_{self.metric}": float(column.min()),
                f"mean_train_{self.metric}": float(valid["train_metric"].mean()),
                f"mean_test_{self.metric}": float(valid["test_metric"].mean()),
                "share_paths_positive": float((metrics.total_return(self.paths) > 0).mean()),
                "n_paths": float(self.paths.shape[1]),
                "n_splits": float(len(self.splits)),
                "n_splits_without_params": float(self.splits["best"].isna().sum()),
                "purge": float(self.purge),
                "embargo": float(self.embargo),
            },
            name="purged_cv",
        )


def purged_cv_returns(
    returns: SweepResult | pd.DataFrame | np.ndarray,
    *,
    purge: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo: int = 0,
    metric: Metric = "sharpe",
    ppy: float | None = None,
    risk_free: float = 0.0,
) -> CrossValidationResult:
    """CPCV sur une matrice de rendements par barre (barres, combinaisons).

    Pour chaque découpage, la combinaison retenue est celle de meilleure `metric` sur
    les seules barres d'entraînement (purgées) ; ses rendements sur les barres de test
    forment le hors échantillon. `n_test_groups=1` donne un K-fold purgé (un chemin).

    `purge` est obligatoire : au moins l'horizon de détention des positions, en barres.
    Les rendements doivent venir d'une simulation continue de chaque combinaison, sans
    position avant la première barre (warm-up exclu, voir `purged_cross_validation`).
    Hors échantillon ne veut pas dire « dans le futur » : un test au milieu de
    l'historique est choisi avec des données postérieures. La CPCV mesure la dispersion
    de la performance de la procédure de sélection, pas celle d'un run déployé.
    """
    frame, ppy = _returns_frame(returns, ppy)
    _check_metric(metric)
    values = frame.to_numpy(dtype=float)
    splits = combinatorial_purged_splits(
        len(frame), n_groups, n_test_groups, purge=purge, embargo=embargo
    )
    bounds = (np.arange(n_groups + 1) * len(frame)) // n_groups
    labels = np.asarray(frame.columns)
    rows, chosen = [], []
    for number, split in enumerate(splits):
        train_perf = _evaluate(values[split.train], metric, ppy, risk_free)
        row = {
            "split": number,
            "test_groups": split.test_groups,
            "best": None,
            "train_metric": np.nan,
            "test_metric": np.nan,
            "n_train": int(split.train.size),
            "n_test": int(split.test.size),
        }
        if np.isfinite(train_perf).any():
            col = int(np.nanargmax(np.where(np.isfinite(train_perf), train_perf, np.nan)))
            row["best"] = _python(labels[col])
            row["train_metric"] = float(train_perf[col])
            test = values[split.test, col : col + 1]
            row["test_metric"] = float(_evaluate(test, metric, ppy, risk_free)[0])
            chosen.append(col)
        else:
            chosen.append(-1)  # aucune combinaison évaluable : test à plat, et visible
        rows.append(row)

    paths = cpcv_paths(n_groups, n_test_groups)
    out = np.zeros((len(frame), len(paths)))
    for p, assignment in enumerate(paths):
        for g, s in enumerate(assignment):
            if chosen[s] >= 0:
                lo, hi = bounds[g], bounds[g + 1]
                out[lo:hi, p] = values[lo:hi, chosen[s]]
    table = pd.DataFrame(rows).set_index("split")
    # objet : un découpage sans combinaison garde None, les autres leur identifiant exact
    table["best"] = pd.Series([row["best"] for row in rows], index=table.index, dtype=object)
    return CrossValidationResult(
        splits=table,
        paths=pd.DataFrame(out, index=frame.index, columns=pd.RangeIndex(len(paths), name="path")),
        ppy=ppy,
        metric=metric if isinstance(metric, str) else getattr(metric, "__name__", "metric"),
        risk_free=risk_free,
        purge=purge,
        embargo=embargo,
    )


def purged_cross_validation(
    data: MarketData,
    strategy: Strategy,
    grid: Mapping[str, Sequence[Any]],
    config: BacktestConfig | None = None,
    *,
    purge: int,
    n_groups: int = 6,
    n_test_groups: int = 2,
    embargo: int | None = None,
    metric: str = "sharpe",
    workers: int | None = None,
) -> CrossValidationResult:
    """CPCV (ou K-fold purgé avec `n_test_groups=1`) d'une stratégie et d'une grille.

    Chaque combinaison est simulée une fois sur toute la période par `run_sweep`, avec
    `trade_from` placé après le plus long warm-up de la grille : toutes partent à plat à
    la même barre, et les barres de warm-up n'appartiennent à aucun ensemble. Les
    paramètres sont ensuite choisis sur les barres d'entraînement de chaque découpage et
    mesurés sur ses barres de test (`purged_cv_returns`).

    `purge` : horizon de détention maximal des positions, en barres (à fournir).
    `embargo` : barres retirées en plus après chaque test ; par défaut le plus long
    warm-up de la grille, pour que les indicateurs de l'entraînement ne lisent plus de
    prix du test. Limite : l'état d'une stratégie (position tenue plus de `purge` barres,
    capital composé de plusieurs comptes) peut dépendre de barres plus anciennes ; la
    purge ne le coupe pas. Seul le dernier groupe de test est strictement postérieur à
    tout son entraînement.
    """
    config = config or BacktestConfig()
    warmup = _grid_warmup(strategy, grid)
    if embargo is None:
        embargo = warmup
    if warmup >= len(data):
        raise ValueError(f"Warm-up de {warmup} barres : historique trop court")
    trade_from = data.index[warmup] if warmup > 0 else None
    sweep = run_sweep(
        data, strategy, grid, config, metric=metric, trade_from=trade_from, workers=workers
    )
    result = purged_cv_returns(
        sweep,
        purge=purge,
        n_groups=n_groups,
        n_test_groups=n_test_groups,
        embargo=embargo,
        metric=metric,
        risk_free=config.risk_free,
    )
    result.splits["params"] = [
        None if pd.isna(best) else {n: _python(sweep.table.at[best, n]) for n in sweep.param_names}
        for best in result.splits["best"]
    ]
    result.sweep = sweep
    return result


def _grid_warmup(strategy: Strategy, grid: Mapping[str, Sequence[Any]]) -> int:
    """Plus long warm-up parmi les combinaisons valides de la grille."""
    longest = 0
    for combo in parameter_grid(grid):
        try:
            longest = max(longest, int(strategy.replace(**combo).warmup))
        except ValueError:
            continue  # combinaison rejetée : run_sweep la rapporte
    return longest


# --------------------------------------------------------------------------- #
# Bootstrap stationnaire (Politis & Romano)
# --------------------------------------------------------------------------- #


@njit(cache=True, nogil=True)
def _stationary_path(n, p, out):  # pragma: no cover - numba
    """Indices d'un rééchantillon : blocs de longueur géométrique (moyenne 1/p), circulaires.

    Utilise le générateur de numba, à graine fixée par l'appelant.
    """
    i = np.random.randint(0, n)
    out[0] = i
    for t in range(1, n):
        if np.random.random() < p:
            i = np.random.randint(0, n)
        else:
            i += 1
            if i == n:
                i = 0
        out[t] = i


@njit(cache=True, nogil=True)
def _replicate_seed(seed, b):  # pragma: no cover - numba
    # graine propre à chaque réplique : le résultat ne dépend pas de la répartition en threads
    return (seed * 1_000_003 + b * 7919 + 12345) % 4_294_967_291


@njit(cache=True, nogil=True)
def _stats_row(y, ppy, rf_bar, out):  # pragma: no cover - numba
    """Sharpe, CAGR, volatilité, drawdown max (0 sans drawdown), rendement total."""
    n = y.size
    mean = 0.0
    for v in y:
        mean += v
    mean /= n
    ex_mean = mean - rf_bar
    ss = 0.0
    big = 0.0
    for v in y:
        d = v - mean
        ss += d * d
        big = max(big, abs(v))
    std = math.sqrt(ss / (n - 1)) if n > 1 else np.nan
    root = math.sqrt(ppy)
    out[0] = ex_mean / std * root if n > 1 and std > 1e-12 * big else np.nan
    growth = 1.0
    peak = 1.0
    low = 0.0
    for v in y:
        growth *= 1.0 + v
        peak = max(peak, growth)
        dd = growth / peak - 1.0
        low = min(low, dd)
    out[1] = growth ** (ppy / n) - 1.0 if growth >= 0 and n > 1 else np.nan
    out[2] = std * root
    out[3] = low
    out[4] = growth - 1.0


@column_kernel
def _bootstrap_stats(x, p, n_boot, seed, ppy, rf_bar):  # pragma: no cover - numba
    """Statistiques de `n_boot` rééchantillons stationnaires de `x`, une ligne chacun."""
    n = x.size
    out = np.empty((n_boot, 5))
    for b in prange(n_boot):
        np.random.seed(_replicate_seed(seed, b))
        idx = np.empty(n, dtype=np.int64)
        _stationary_path(n, p, idx)
        y = np.empty(n)
        for t in range(n):
            y[t] = x[idx[t]]
        _stats_row(y, ppy, rf_bar, out[b])
    return out


@column_kernel
def _bootstrap_means(d, p, n_boot, seed):  # pragma: no cover - numba
    """Moyenne par colonne de `n_boot` rééchantillons stationnaires des lignes de `d`."""
    n, k = d.shape
    out = np.empty((n_boot, k))
    for b in prange(n_boot):
        np.random.seed(_replicate_seed(seed, b))
        idx = np.empty(n, dtype=np.int64)
        _stationary_path(n, p, idx)
        acc = np.zeros(k)
        for t in range(n):
            row = idx[t]
            for c in range(k):
                acc[c] += d[row, c]
        for c in range(k):
            out[b, c] = acc[c] / n
    return out


@njit(cache=True, nogil=True)
def _indices_matrix(n, p, n_boot, seed):  # pragma: no cover - numba
    out = np.empty((n_boot, n), dtype=np.int64)
    for b in range(n_boot):
        np.random.seed(_replicate_seed(seed, b))
        _stationary_path(n, p, out[b])
    return out


def _block_probability(n: int, block_length: float | None) -> tuple[float, float]:
    length = float(n ** (1.0 / 3.0)) if block_length is None else float(block_length)
    if not length >= 1.0:
        raise ValueError("block_length doit être >= 1 barre")
    return length, 1.0 / length


def stationary_bootstrap_indices(
    n_bars: int, n_boot: int, *, block_length: float | None = None, seed: int = 0
) -> np.ndarray:
    """Indices (rééchantillons, barres) du bootstrap stationnaire.

    Chaque rééchantillon enchaîne des blocs de barres consécutives (circulairement) dont
    la longueur suit une loi géométrique de moyenne `block_length` (défaut n^(1/3)).
    """
    _, p = _block_probability(n_bars, block_length)
    return _indices_matrix(int(n_bars), p, int(n_boot), int(seed))


@dataclass
class BootstrapResult:
    """Intervalles de confiance : une ligne par statistique (estimation, bornes, écart-type)."""

    table: pd.DataFrame
    samples: pd.DataFrame
    level: float
    block_length: float
    n_boot: int
    n_bars: int


def bootstrap_metrics(
    returns: pd.Series | np.ndarray,
    ppy: float,
    *,
    level: float = 0.95,
    n_boot: int = 2000,
    block_length: float | None = None,
    seed: int = 0,
    risk_free: float = 0.0,
) -> BootstrapResult:
    """Intervalles percentiles par bootstrap stationnaire par blocs (Politis & Romano).

    Statistiques : Sharpe (annualisé, ddof=1, excès sur `risk_free` annuel), CAGR,
    volatilité annualisée, drawdown maximal (0 sans drawdown, négatif sinon) et
    rendement total. `estimate` est la valeur sur la série observée, `lower`/`upper`
    les quantiles `(1 - level) / 2` et `(1 + level) / 2` des rééchantillons, `std_error`
    leur écart-type.

    Hypothèses et limites : la série est supposée stationnaire, sa dépendance plus
    courte que `block_length` (défaut n^(1/3) barres) ; les NaN sont retirés et les
    barres restantes recollées. Le drawdown dépend de l'ordre des barres : son intervalle
    est celui d'un historique de même dynamique, il ne borne pas le pire à venir. Un
    intervalle sur le meilleur d'un balayage reste biaisé par la sélection.
    """
    x = np.asarray(returns, dtype=float)
    x = np.ascontiguousarray(x[~np.isnan(x)])
    if x.size < 3:
        raise ValueError("Il faut au moins 3 rendements")
    if not 0 < level < 1:
        raise ValueError("level doit être dans ]0, 1[")
    length, p = _block_probability(x.size, block_length)
    rf_bar = float(risk_free) / float(ppy)
    samples = _bootstrap_stats(x, p, int(n_boot), int(seed), float(ppy), rf_bar)
    point = np.empty(len(_BOOT_STATS))
    _stats_row(x, float(ppy), rf_bar, point)
    alpha = (1.0 - level) / 2.0
    with np.errstate(invalid="ignore"):
        table = pd.DataFrame(
            {
                "estimate": point,
                "lower": np.nanquantile(samples, alpha, axis=0),
                "upper": np.nanquantile(samples, 1.0 - alpha, axis=0),
                "std_error": np.nanstd(samples, axis=0, ddof=1),
            },
            index=pd.Index(_BOOT_STATS, name="statistic"),
        )
    return BootstrapResult(
        table=table,
        samples=pd.DataFrame(samples, columns=list(_BOOT_STATS)),
        level=level,
        block_length=length,
        n_boot=int(n_boot),
        n_bars=int(x.size),
    )


def bootstrap_backtest(result: BacktestResult, **kwargs: Any) -> BootstrapResult:
    """`bootstrap_metrics` sur les rendements d'un run (à partir de `trade_from`).

    Annualisation et taux sans risque viennent du run (`result.ppy`, `config.risk_free`).
    """
    returns = result.returns
    if result.trade_from is not None:
        returns = returns.loc[result.trade_from :]
    kwargs.setdefault("risk_free", result.config.risk_free)
    return bootstrap_metrics(returns, result.ppy, **kwargs)


# --------------------------------------------------------------------------- #
# Test de réalité (White) et SPA (Hansen)
# --------------------------------------------------------------------------- #


@dataclass
class RealityCheckResult:
    """p-valeur de « aucune combinaison ne bat le benchmark »."""

    p_value: float
    statistic: float
    best: Any
    # rendement moyen par barre de l'écart au benchmark, pour la meilleure combinaison
    best_mean_excess: float
    method: str
    n_trials: int
    n_bars: int
    n_boot: int
    block_length: float


def reality_check(
    returns: SweepResult | pd.DataFrame | np.ndarray,
    benchmark: float | pd.Series = 0.0,
    *,
    method: str = "white",
    n_boot: int = 1000,
    block_length: float | None = None,
    seed: int = 0,
) -> RealityCheckResult:
    """Test de réalité de White, ou SPA de Hansen, par bootstrap stationnaire.

    H0 : aucune des N combinaisons n'a une espérance de rendement par barre supérieure
    au benchmark (`benchmark` : rendement par barre, constant ou série alignée). Avec
    `d_k = r_k - benchmark` et sa moyenne `m_k` sur T barres :

    - `"white"` : statistique `max_k sqrt(T) m_k`, comparée à
      `max_k sqrt(T) (m*_k - m_k)` sur les rééchantillons (H0 la moins favorable :
      toutes les espérances nulles) ;
    - `"spa"` (Hansen, version consistante) : statistiques studentisées et recentrage
      qui écarte les combinaisons nettement mauvaises, moins sensible à l'ajout de
      combinaisons médiocres.

    p-valeur = part des rééchantillons dont la statistique atteint l'observée. Le test
    porte sur l'espérance du rendement, pas sur le Sharpe ; les lignes avec un NaN sont
    retirées ; les rendements doivent couvrir la même période pour toutes les combinaisons.
    """
    if method not in ("white", "spa"):
        raise ValueError("method doit être 'white' ou 'spa'")
    frame, _ = _returns_frame(returns, None)
    if isinstance(benchmark, pd.Series):
        excess = frame.sub(benchmark.reindex(frame.index), axis=0)
    else:
        excess = frame - float(benchmark)
    excess = excess.dropna(how="any")
    d = np.ascontiguousarray(excess.to_numpy(dtype=float))
    n, _ = d.shape
    if n < 3:
        raise ValueError("Il faut au moins 3 barres communes")
    length, p = _block_probability(n, block_length)
    means = d.mean(axis=0)
    boot = _bootstrap_means(d, p, int(n_boot), int(seed))
    root = math.sqrt(n)
    centered = root * (boot - means)
    if method == "white":
        stat = float(np.max(root * means))
        null = centered.max(axis=1)
    else:
        omega = np.sqrt(np.mean(centered**2, axis=0))
        keep = omega > 0
        if not keep.any():
            raise ValueError("Aucune combinaison ne varie : test impossible")
        t_obs = root * means[keep] / omega[keep]
        stat = float(max(t_obs.max(), 0.0))
        # recentrage consistant : les combinaisons nettement sous le benchmark sont écartées
        threshold = -math.sqrt(2.0 * math.log(math.log(max(n, 16))))
        shift = np.where(t_obs >= threshold, 0.0, root * means[keep] / omega[keep])
        null = np.maximum((centered[:, keep] / omega[keep] + shift).max(axis=1), 0.0)
    best = int(np.argmax(means))
    label = excess.columns[best]
    return RealityCheckResult(
        p_value=float(np.mean(null >= stat)),
        statistic=stat,
        best=_python(label),
        best_mean_excess=float(means[best]),
        method=method,
        n_trials=int(d.shape[1]),
        n_bars=int(n),
        n_boot=int(n_boot),
        block_length=length,
    )
