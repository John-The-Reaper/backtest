"""Statistiques de série temporelle pour la recherche de paires (numpy/pandas purs).

Seul `adf_pvalue` dépend de statsmodels (import paresseux).
"""

from __future__ import annotations

import math
from inspect import signature
from typing import TypeVar

import numpy as np
import pandas as pd

T = TypeVar("T", pd.Series, pd.DataFrame)


def _clean(series: pd.Series | np.ndarray) -> np.ndarray:
    """Tableau float 1D sans NaN/inf."""
    arr = np.asarray(series, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def half_life(spread: pd.Series | np.ndarray) -> float:
    """Demi-vie AR(1) : Δs_t = a + b·s_{t-1}, soit -ln2 / ln(1+b).

    Retourne NaN s'il n'y a pas de retour à la moyenne (b >= 0 ou b <= -1),
    ou si la série est trop courte / constante.
    """
    s = _clean(spread)
    if len(s) < 20:
        return float("nan")
    lag, delta = s[:-1], np.diff(s)
    lag_c = lag - lag.mean()
    var = float(lag_c @ lag_c)
    if var < 1e-24:
        return float("nan")
    b = float(lag_c @ (delta - delta.mean())) / var  # pente OLS en forme fermée
    if not -1.0 < b < 0.0:
        return float("nan")
    return float(-math.log(2.0) / math.log1p(b))


def hurst_exponent(series: pd.Series | np.ndarray, max_lag: int = 100) -> float:
    """Exposant de Hurst : pente log-log de l'écart-type des différences à lag k.

    ~0.5 pour une marche aléatoire, < 0.5 pour un retour à la moyenne.
    """
    s = _clean(series)
    top = min(max_lag, len(s) // 2)
    if top < 4:
        return float("nan")
    lags = np.arange(2, top + 1)
    tau = np.array([np.std(s[k:] - s[:-k]) for k in lags])
    ok = tau > 0
    if ok.sum() < 3:
        return float("nan")
    slope = np.polyfit(np.log(lags[ok]), np.log(tau[ok]), 1)[0]
    return float(slope)


def variance_ratio(series: pd.Series | np.ndarray, lag: int = 2) -> float:
    """Ratio de variance de Lo-MacKinlay sur les différences de la série fournie.

    VR(q) = Var(x_t - x_{t-q}) / (q · Var(x_t - x_{t-1})) ; passer des log-prix.
    ~1 marche aléatoire, < 1 retour à la moyenne, > 1 tendance.
    """
    if lag < 2:
        raise ValueError("lag doit être >= 2")
    s = _clean(series)
    if len(s) <= lag + 1:
        return float("nan")
    v1 = np.var(np.diff(s), ddof=1)
    if v1 <= 0:
        return float("nan")
    vq = np.var(s[lag:] - s[:-lag], ddof=1)
    return float(vq / (lag * v1))


def adf_pvalue(series: pd.Series | np.ndarray, regression: str = "c") -> float:
    """P-valeur du test ADF (statsmodels, autolag AIC)."""
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError as exc:  # pragma: no cover - dépend de l'environnement
        raise ImportError(
            "adf_pvalue nécessite statsmodels : lancer `uv sync --group research`."
        ) from exc
    s = _clean(series)
    if len(s) < 20:
        return float("nan")
    # statsmodels 0.15 permet de figer l'API tuple ; 0.14 n'a pas cette option.
    opts = {"result_object": False} if "result_object" in signature(adfuller).parameters else {}
    return float(adfuller(s, regression=regression, autolag="AIC", **opts)[1])


def zscore[T: (pd.Series, pd.DataFrame)](series: T, window: int) -> T:
    """Z-score glissant (x - moyenne) / écart-type, ddof=0 ; écart-type nul -> NaN.

    Aucun remplissage arrière : les `window - 1` premières valeurs sont NaN, comme
    toute fenêtre contenant un NaN. Calcul compilé, parallèle par colonne.
    """
    from ..simulation.kernel import rolling_zscore

    frame = series.to_frame() if isinstance(series, pd.Series) else series
    values = rolling_zscore(np.asfortranarray(frame.to_numpy(dtype="float64")), int(window))
    if isinstance(series, pd.Series):
        return pd.Series(values[:, 0], index=series.index, name=series.name)
    return pd.DataFrame(values, index=series.index, columns=series.columns)
