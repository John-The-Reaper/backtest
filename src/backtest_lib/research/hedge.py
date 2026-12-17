"""Ratios de couverture (hedge ratios) : OLS, OLS glissant, filtre de Kalman."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


def ols_hedge_ratio(y: pd.Series, x: pd.Series) -> tuple[float, float]:
    """(alpha, beta) de y = alpha + beta·x en forme fermée ; NaN ignorés par paires."""
    ya = np.asarray(y, dtype=float)
    xa = np.asarray(x, dtype=float)
    ok = np.isfinite(ya) & np.isfinite(xa)
    ya, xa = ya[ok], xa[ok]
    if len(xa) < 2:
        return float("nan"), float("nan")
    xc = xa - xa.mean()
    var = float(xc @ xc)
    if var <= 0:
        return float("nan"), float("nan")
    beta = float(xc @ (ya - ya.mean())) / var
    return float(ya.mean() - beta * xa.mean()), beta


def rolling_hedge_ratio(y: pd.Series, x: pd.Series, window: int) -> pd.DataFrame:
    """(alpha, beta) OLS sur fenêtre glissante, via cov/var roulantes (sans boucle).

    La valeur en t n'utilise que les données <= t ; NaN pendant le warm-up.
    """
    if window < 2:
        raise ValueError("window doit être >= 2")
    ry, rx = y.rolling(window), x.rolling(window)
    var_x = rx.var()
    beta = y.rolling(window).cov(x) / var_x.where(var_x > 0)
    alpha = ry.mean() - beta * rx.mean()
    return pd.DataFrame({"alpha": alpha, "beta": beta})


@njit(cache=True, nogil=True)
def _kalman(y, x, delta, obs_var):  # pragma: no cover - compilé par numba
    n = len(y)
    out = np.full((n, 2), np.nan)
    theta0, theta1 = 0.0, 0.0  # état [alpha, beta]
    p00, p01, p11 = 1.0, 0.0, 1.0  # covariance (symétrique)
    q = delta / (1.0 - delta)
    for t in range(n):
        # prédiction : marche aléatoire, l'état reste, l'incertitude croît
        p00 += q
        p11 += q
        if np.isfinite(y[t]) and np.isfinite(x[t]):
            xt = x[t]
            err = y[t] - (theta0 + theta1 * xt)
            # F = [1, xt] ; S = F R F' + R_obs
            r0 = p00 + p01 * xt
            r1 = p01 + p11 * xt
            s = r0 + xt * r1 + obs_var
            k0, k1 = r0 / s, r1 / s
            theta0 += k0 * err
            theta1 += k1 * err
            # P = R - K F R
            n00 = p00 - k0 * r0
            n01 = p01 - k0 * r1
            n11 = p11 - k1 * r1
            p00, p01, p11 = n00, n01, n11
        out[t, 0] = theta0
        out[t, 1] = theta1
    return out


def kalman_hedge_ratio(
    y: pd.Series, x: pd.Series, delta: float = 1e-4, obs_var: float = 1e-3
) -> pd.DataFrame:
    """Filtre de Kalman à état [alpha, beta] en marche aléatoire.

    Covariance de transition delta/(1-delta)·I, variance d'observation `obs_var`.
    L'estimation en t n'utilise que les observations <= t. Les barres avec NaN
    ne mettent pas à jour l'état (prédiction seule). Initialisation : état 0,
    covariance identité, donc les premières barres sont peu fiables (warm-up).
    """
    if not 0.0 < delta < 1.0:
        raise ValueError("delta doit être dans ]0, 1[")
    if obs_var <= 0:
        raise ValueError("obs_var doit être > 0")
    if not y.index.equals(x.index):
        x = x.reindex(y.index)
    out = _kalman(
        np.ascontiguousarray(y.to_numpy(dtype=float)),
        np.ascontiguousarray(x.to_numpy(dtype=float)),
        float(delta),
        float(obs_var),
    )
    return pd.DataFrame(out, index=y.index, columns=["alpha", "beta"])


def spread(y: pd.Series, x: pd.Series, beta, alpha=0.0) -> pd.Series:
    """Spread y - alpha - beta·x ; beta/alpha scalaires ou Series alignées."""
    return y - alpha - beta * x
