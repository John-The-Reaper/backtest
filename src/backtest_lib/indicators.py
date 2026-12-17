"""Indicateurs techniques compilés (numba) pour panels de barres.

Chaque fonction publique accepte une `pd.Series` ou un `pd.DataFrame` de flottants
(lignes = barres, colonnes = symboles) et renvoie le même type, avec le même index
et les mêmes colonnes. Les indicateurs à plusieurs sorties renvoient un `NamedTuple`
dont chaque champ a ce format.

Familles :

- moyennes : `sma`, `ema`, `rma`, `wma`, `dema`, `tema`, `hma`, `kama`, `vwma`,
  `rolling_median` ;
- dispersion et canaux : `rolling_std`, `rolling_var`, `zscore`, `bollinger`,
  `keltner`, `donchian`, `true_range`, `atr`, `natr`, `ulcer_index` ;
- momentum et oscillateurs : `roc`, `momentum`, `rsi`, `stochastic`, `stoch_rsi`,
  `macd`, `ppo`, `cci`, `williams_r`, `adx`, `aroon`, `trix`, `tsi`, `cmo`,
  `ultimate_oscillator`, `efficiency_ratio` ;
- volume : `obv`, `rolling_vwap`, `mfi`, `cmf`, `ad_line`, `chaikin_oscillator`,
  `force_index` ;
- volatilité : `realized_vol`, `parkinson`, `garman_klass`, `rogers_satchell`,
  `yang_zhang` (par barre ; `periods_per_year` annualise) ;
- statistiques glissantes : `rolling_sum`, `rolling_mean`, `rolling_min`,
  `rolling_max`, `rolling_argmax`, `rolling_argmin`, `rolling_corr`, `rolling_cov`,
  `rolling_beta`, `rolling_skew`, `rolling_kurt`, `rolling_rank`, `rolling_quantile`,
  `rolling_mad`, `rolling_slope`, `rolling_r2`, `ewm_std`, `returns`, `log_returns`,
  `drawdown` ;
- en coupe (par ligne, entre actifs, NaN ignorés) : `cs_rank`, `cs_zscore`,
  `cs_demean`, `cs_scale`, `cs_winsorize` ;
- signaux : `crossover`, `crossunder`, `bars_since`.

Causalité : la valeur à la ligne `t` n'utilise que des données d'indice <= t. Aucun
indicateur ne décale ses sorties ni ne regarde le futur ; le délai d'exécution est
l'affaire du moteur (`BacktestConfig.execution`). Tronquer l'entrée à `k` barres
laisse donc les `k` premières lignes de la sortie inchangées (test de
`tests/test_indicators.py` appliqué à tout `INDICATORS`).

Valeurs absentes :

- fenêtres glissantes : NaN tant que la fenêtre n'est pas pleine
  (`min_periods=window`) et dès qu'elle contient une valeur non finie, comme
  `pandas.rolling` ;
- moyennes exponentielles (`ema`, `rma` et tout ce qui en dérive : MACD, RSI, ATR,
  ADX...) : récurrence `adjust=False`, première valeur = première observation,
  NaN tant que moins de `window` observations ont été vues. Sur une colonne qui
  commence par des NaN, résultat identique à `ewm(adjust=False, min_periods=window)`.
  Un NaN au milieu de la série donne NaN à cette barre, l'état est conservé et la
  récurrence reprend à l'observation suivante comme si la barre manquante
  n'existait pas (`ewm(..., ignore_na=True)` masqué aux barres absentes) ;
- cumuls (`obv`, `ad_line`, `drawdown`) : NaN aux barres absentes, le cumul ignore
  la barre et reprend ensuite.

Fenêtre constante : les rapports dont le dénominateur est une dispersion nulle
(z-score, %B, corrélation, stochastique, CCI...) valent NaN ; les noyaux détectent
les plages constantes exactement, sans dépendre de l'arrondi.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd
from numba import njit, prange

from .threads import column_kernel

Frame = pd.Series | pd.DataFrame
_STOCH_RTOL = 1e-10

# --------------------------------------------------------------------------- #
# Noyaux numba génériques : tableaux float64 C-contigus (barres, actifs),
# une passe par colonne, colonnes en parallèle.
# --------------------------------------------------------------------------- #


@column_kernel
def _roll_sum(x, window):  # pragma: no cover - numba
    """Somme glissante ; recalcul exact périodique ; fenêtre constante -> window * x exact."""
    n, m = x.shape
    out = np.full((m, n), np.nan).T
    refresh = max(256, 2 * window)
    for c in prange(m):
        gap = -1
        same = 0
        since = -1
        total = 0.0
        for i in range(n):
            v = x[i, c]
            if not np.isfinite(v):
                gap = i
                same = 0
                since = -1
                continue
            same = same + 1 if i > 0 and v == x[i - 1, c] else 1
            if i - gap < window:
                continue
            if since < 0 or since >= refresh:
                total = 0.0
                for k in range(i - window + 1, i + 1):
                    total += x[k, c]
                since = 0
            else:
                total += v - x[i - window, c]
                since += 1
            out[i, c] = v * window if same >= window else total
    return out


@column_kernel
def _roll_mean_m2(x, window):  # pragma: no cover - numba
    """Moyenne et somme des carrés des écarts glissantes (même schéma que `rolling_zscore`).

    Mise à jour incrémentale, recalcul exact périodique et dès que la dispersion
    s'effondre ; une fenêtre constante donne exactement (x, 0).
    """
    n, m = x.shape
    mean_out = np.full((m, n), np.nan).T
    m2_out = np.full((m, n), np.nan).T
    refresh = max(512, 4 * window)
    for c in prange(m):
        gap = -1
        same = 0
        valid = False
        mean = 0.0
        ssd = 0.0
        peak = 0.0
        since = 0
        for i in range(n):
            v = x[i, c]
            if not np.isfinite(v):
                gap = i
                same = 0
                valid = False
                continue
            same = same + 1 if i > 0 and v == x[i - 1, c] else 1
            if i - gap < window:
                valid = False
                continue
            if since >= refresh:
                valid = False
            if valid:
                old = x[i - window, c]
                delta = v - old
                new_mean = mean + delta / window
                ssd += delta * (v - new_mean + old - mean)
                mean = new_mean
                since += 1
                peak = max(peak, ssd)
                if ssd < 1e-3 * peak:
                    valid = False
            if not valid:
                mean = 0.0
                for k in range(i - window + 1, i + 1):
                    mean += x[k, c]
                mean /= window
                ssd = 0.0
                for k in range(i - window + 1, i + 1):
                    d = x[k, c] - mean
                    ssd += d * d
                valid = True
                since = 0
                peak = ssd
            if same >= window:
                mean_out[i, c] = v
                m2_out[i, c] = 0.0
            else:
                mean_out[i, c] = mean
                m2_out[i, c] = max(ssd, 0.0)
    return mean_out, m2_out


@column_kernel
def _roll_comoments(x, y, window):  # pragma: no cover - numba
    """Co-moments glissants (sommes des produits des écarts) : (sxy, sxx, syy).

    Fenêtre valide seulement si x et y y sont tous deux finis. Une série constante
    sur la fenêtre donne exactement 0 pour sa variance et pour la covariance.
    """
    n, m = x.shape
    cxy = np.full((m, n), np.nan).T
    cxx = np.full((m, n), np.nan).T
    cyy = np.full((m, n), np.nan).T
    refresh = max(512, 4 * window)
    for c in prange(m):
        gap = -1
        same_x = 0
        same_y = 0
        valid = False
        mx = 0.0
        my = 0.0
        sxy = 0.0
        sxx = 0.0
        syy = 0.0
        px = 0.0
        py = 0.0
        since = 0
        for i in range(n):
            a = x[i, c]
            b = y[i, c]
            if not (np.isfinite(a) and np.isfinite(b)):
                gap = i
                same_x = 0
                same_y = 0
                valid = False
                continue
            same_x = same_x + 1 if i > 0 and a == x[i - 1, c] else 1
            same_y = same_y + 1 if i > 0 and b == y[i - 1, c] else 1
            if i - gap < window:
                valid = False
                continue
            if since >= refresh:
                valid = False
            if valid:
                xo = x[i - window, c]
                yo = y[i - window, c]
                dx = a - xo
                dy = b - yo
                nmx = mx + dx / window
                nmy = my + dy / window
                sxy += dx * (b - nmy) + (xo - mx) * dy
                sxx += dx * (a - nmx + xo - mx)
                syy += dy * (b - nmy + yo - my)
                mx = nmx
                my = nmy
                since += 1
                px = max(px, sxx)
                py = max(py, syy)
                if sxx < 1e-3 * px or syy < 1e-3 * py:
                    valid = False
            if not valid:
                mx = 0.0
                my = 0.0
                for k in range(i - window + 1, i + 1):
                    mx += x[k, c]
                    my += y[k, c]
                mx /= window
                my /= window
                sxx = 0.0
                syy = 0.0
                sxy = 0.0
                for k in range(i - window + 1, i + 1):
                    dx = x[k, c] - mx
                    dy = y[k, c] - my
                    sxx += dx * dx
                    syy += dy * dy
                    sxy += dx * dy
                valid = True
                since = 0
                px = sxx
                py = syy
            flat_x = same_x >= window
            flat_y = same_y >= window
            cxx[i, c] = 0.0 if flat_x else max(sxx, 0.0)
            cyy[i, c] = 0.0 if flat_y else max(syy, 0.0)
            cxy[i, c] = 0.0 if flat_x or flat_y else sxy
    return cxy, cxx, cyy


@column_kernel
def _roll_lin(x, window):  # pragma: no cover - numba
    """Somme pondérée linéairement (poids 1..window, le plus récent pèse window) et somme."""
    n, m = x.shape
    lin_out = np.full((m, n), np.nan).T
    sum_out = np.full((m, n), np.nan).T
    refresh = max(256, 2 * window)
    for c in prange(m):
        gap = -1
        since = -1
        total = 0.0
        lin = 0.0
        for i in range(n):
            v = x[i, c]
            if not np.isfinite(v):
                gap = i
                since = -1
                continue
            if i - gap < window:
                continue
            if since < 0 or since >= refresh:
                total = 0.0
                lin = 0.0
                for k in range(window):
                    val = x[i - window + 1 + k, c]
                    total += val
                    lin += (k + 1) * val
                since = 0
            else:
                lin += window * v - total
                total += v - x[i - window, c]
                since += 1
            lin_out[i, c] = lin
            sum_out[i, c] = total
    return lin_out, sum_out


@column_kernel
def _roll_extreme(x, window, is_max):  # pragma: no cover - numba
    """Max (ou min) glissant par file monotone et âge de l'extrême (barres depuis).

    En cas d'égalité, l'occurrence la plus récente est retenue.
    """
    n, m = x.shape
    val = np.full((m, n), np.nan).T
    age = np.full((m, n), np.nan).T
    cap = window + 1
    for c in prange(m):
        dq = np.empty(cap, dtype=np.int64)
        head = 0
        tail = 0
        gap = -1
        for i in range(n):
            v = x[i, c]
            if not np.isfinite(v):
                gap = i
                head = 0
                tail = 0
                continue
            while tail > head:
                last = x[dq[(tail - 1) % cap], c]
                if (last <= v) if is_max else (last >= v):
                    tail -= 1
                else:
                    break
            dq[tail % cap] = i
            tail += 1
            if dq[head % cap] <= i - window:
                head += 1
            if i - gap >= window:
                j = dq[head % cap]
                val[i, c] = x[j, c]
                age[i, c] = i - j
    return val, age


@njit(cache=True)
def _bisect(buf, count, value, right):  # pragma: no cover - numba
    lo = 0
    hi = count
    while lo < hi:
        mid = (lo + hi) // 2
        if buf[mid] < value or (right and buf[mid] == value):
            lo = mid + 1
        else:
            hi = mid
    return lo


@column_kernel
def _roll_order(x, window, mode, q):  # pragma: no cover - numba
    """Statistiques d'ordre sur fenêtre triée tenue à jour (O(window) par barre).

    mode 0 : quantile q (interpolation linéaire, comme pandas) ;
    mode 1 : rang centile moyen de la dernière valeur (`rank(pct=True)`) ;
    mode 2 : écart absolu moyen à la moyenne (0 exact si fenêtre constante).
    """
    n, m = x.shape
    out = np.full((m, n), np.nan).T
    for c in prange(m):
        buf = np.empty(window)
        cnt = 0
        for i in range(n):
            v = x[i, c]
            if not np.isfinite(v):
                cnt = 0
                continue
            if cnt == window:
                p = _bisect(buf, cnt, x[i - window, c], False)
                for k in range(p, cnt - 1):
                    buf[k] = buf[k + 1]
                cnt -= 1
            p = _bisect(buf, cnt, v, True)
            for k in range(cnt, p, -1):
                buf[k] = buf[k - 1]
            buf[p] = v
            cnt += 1
            if cnt < window:
                continue
            if mode == 0:
                pos = q * (window - 1)
                lo = math.floor(pos)
                hi = min(lo + 1, window - 1)
                frac = pos - lo
                out[i, c] = buf[lo] if frac == 0.0 else buf[lo] + (buf[hi] - buf[lo]) * frac
            elif mode == 1:
                less = _bisect(buf, cnt, v, False)
                leq = _bisect(buf, cnt, v, True)
                out[i, c] = (less + (leq - less + 1) / 2.0) / window
            else:
                if buf[0] == buf[window - 1]:
                    out[i, c] = 0.0
                else:
                    mean = 0.0
                    for k in range(window):
                        mean += buf[k]
                    mean /= window
                    dev = 0.0
                    for k in range(window):
                        dev += abs(buf[k] - mean)
                    out[i, c] = dev / window
    return out


@column_kernel
def _roll_moments(x, window, kurt):  # pragma: no cover - numba
    """Asymétrie (ou kurtosis en excès) glissante, estimateurs biais-corrigés de pandas.

    Sommes de puissances des écarts à un pivot (moyenne de la fenêtre au dernier
    recalcul exact), recalculées toutes les 2 window + 16 barres, quand la variance
    s'effondre ou quand la moyenne s'éloigne du pivot de plus de 5 écarts-types.
    Fenêtre constante -> NaN.
    """
    n, m = x.shape
    out = np.full((m, n), np.nan).T
    refresh = 2 * window + 16
    w = float(window)
    for c in prange(m):
        gap = -1
        same = 0
        since = -1
        pivot = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        peak = 0.0
        for i in range(n):
            v = x[i, c]
            if not np.isfinite(v):
                gap = i
                same = 0
                since = -1
                continue
            same = same + 1 if i > 0 and v == x[i - 1, c] else 1
            if i - gap < window:
                since = -1
                continue
            if 0 <= since < refresh:
                a = v - pivot
                o = x[i - window, c] - pivot
                a2 = a * a
                o2 = o * o
                s1 += a - o
                s2 += a2 - o2
                s3 += a2 * a - o2 * o
                s4 += a2 * a2 - o2 * o2
                since += 1
                mu = s1 / w
                b = s2 / w - mu * mu
                peak = max(peak, b)
                # dispersion effondrée ou pivot trop loin de la moyenne : recalcul exact
                if b < 1e-3 * peak or mu * mu > 25.0 * b:
                    since = -1
            else:
                since = -1
            if since < 0:
                pivot = 0.0
                for k in range(i - window + 1, i + 1):
                    pivot += x[k, c]
                pivot /= w
                s1 = 0.0
                s2 = 0.0
                s3 = 0.0
                s4 = 0.0
                for k in range(i - window + 1, i + 1):
                    a = x[k, c] - pivot
                    a2 = a * a
                    s1 += a
                    s2 += a2
                    s3 += a2 * a
                    s4 += a2 * a2
                since = 0
                mu = s1 / w
                peak = s2 / w - mu * mu
            if same >= window:
                continue
            mu = s1 / w
            b = s2 / w - mu * mu
            if b <= 0.0:
                continue
            cc = s3 / w - mu * mu * mu - 3.0 * mu * b
            if kurt:
                d = s4 / w - mu**4 - 6.0 * b * mu * mu - 4.0 * cc * mu
                k2 = (w * w - 1.0) * d / (b * b) - 3.0 * (w - 1.0) ** 2
                out[i, c] = k2 / ((w - 2.0) * (w - 3.0))
            else:
                out[i, c] = math.sqrt(w * (w - 1.0)) * cc / ((w - 2.0) * b**1.5)
    return out


@column_kernel
def _ewm_mean(x, alpha, min_periods):  # pragma: no cover - numba
    """Moyenne exponentielle `adjust=False` (formules de pandas), NaN ignorés et masqués."""
    n, m = x.shape
    out = np.full((m, n), np.nan).T
    old_wt = 1.0 - alpha
    for c in prange(m):
        mean = np.nan
        nobs = 0
        for i in range(n):
            v = x[i, c]
            if np.isnan(v):
                continue
            nobs += 1
            if np.isnan(mean):
                mean = v
            elif mean != v:
                mean = (old_wt * mean + alpha * v) / (old_wt + alpha)
            if nobs >= min_periods:
                out[i, c] = mean
    return out


@column_kernel
def _ewm_var(x, alpha, min_periods):  # pragma: no cover - numba
    """Variance exponentielle biais-corrigée `adjust=False` (récurrence `ewmcov` de pandas)."""
    n, m = x.shape
    out = np.full((m, n), np.nan).T
    factor = 1.0 - alpha
    for c in prange(m):
        mean = np.nan
        cov = 0.0
        sum_wt = 1.0
        sum_wt2 = 1.0
        nobs = 0
        for i in range(n):
            v = x[i, c]
            if np.isnan(v):
                continue
            nobs += 1
            if np.isnan(mean):
                mean = v
            else:
                sum_wt *= factor
                sum_wt2 *= factor * factor
                old_wt = factor
                old_mean = mean
                if mean != v:
                    mean = (old_wt * old_mean + alpha * v) / (old_wt + alpha)
                d_old = old_mean - mean
                d_new = v - mean
                cov = (old_wt * (cov + d_old * d_old) + alpha * d_new * d_new) / (old_wt + alpha)
                sum_wt += alpha
                sum_wt2 += alpha * alpha
                old_wt += alpha
                sum_wt /= old_wt
                sum_wt2 /= old_wt * old_wt
            if nobs >= min_periods:
                num = sum_wt * sum_wt
                den = num - sum_wt2
                if den > 0.0:
                    out[i, c] = num / den * cov
    return out


@column_kernel
def _ewm_adaptive(x, alpha):  # pragma: no cover - numba
    """Lissage à coefficient variable : y = y_prec + alpha_t (x_t - y_prec).

    Amorcé à la première barre où x et alpha sont finis ; ailleurs NaN, état conservé.
    """
    n, m = x.shape
    out = np.full((m, n), np.nan).T
    for c in prange(m):
        state = np.nan
        for i in range(n):
            v = x[i, c]
            a = alpha[i, c]
            if np.isnan(v) or np.isnan(a):
                continue
            state = v if np.isnan(state) else state + a * (v - state)
            out[i, c] = state
    return out


# --------------------------------------------------------------------------- #
# Conversion, validation, aides sur tableaux
# --------------------------------------------------------------------------- #


def _check_int(value, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < minimum:
        raise ValueError(f"{name} doit être un entier >= {minimum} (reçu : {value!r})")
    return int(value)


def _check_float(value, name: str, low: float = 0.0, high: float = math.inf, *, strict=True):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} doit être un nombre (reçu : {value!r})") from None
    too_low = number <= low if strict else number < low
    if not math.isfinite(number) or too_low or number > high:
        bound = ">" if strict else ">="
        raise ValueError(f"{name} doit être fini, {bound} {low} et <= {high} (reçu : {value!r})")
    return number


def _values(obj, name: str = "x") -> np.ndarray:
    if isinstance(obj, pd.Series):
        arr = obj.to_numpy(dtype=np.float64, na_value=np.nan).reshape(-1, 1)
    elif isinstance(obj, pd.DataFrame):
        arr = obj.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        raise TypeError(f"{name} doit être une pd.Series ou un pd.DataFrame, pas {type(obj)}")
    return np.asfortranarray(arr)


def _inputs(*objs) -> list[np.ndarray]:
    """Tableaux (barres, actifs) des entrées, qui doivent être alignées entre elles."""
    first = objs[0]
    arrays = [_values(first)]
    for other in objs[1:]:
        if isinstance(first, pd.Series) != isinstance(other, pd.Series):
            raise ValueError("entrées incompatibles : Series et DataFrame mélangées")
        aligned = other.shape == first.shape and other.index.equals(first.index)
        if aligned and isinstance(first, pd.DataFrame):
            aligned = other.columns.equals(first.columns)
        if not aligned:
            raise ValueError("entrées non alignées : mêmes index et colonnes requis")
        arrays.append(_values(other))
    return arrays


def _pair(x, y) -> tuple[np.ndarray, np.ndarray]:
    """Comme `_inputs`, mais une Series `y` est diffusée sur les colonnes d'un DataFrame `x`."""
    if isinstance(x, pd.DataFrame) and isinstance(y, pd.Series):
        if not y.index.equals(x.index):
            raise ValueError("entrées non alignées : même index requis")
        col = _values(y)
        return _values(x), np.asfortranarray(np.repeat(col, x.shape[1], axis=1))
    a, b = _inputs(x, y)
    return a, b


def _wrap(arr: np.ndarray, like: Frame) -> Frame:
    if isinstance(like, pd.Series):
        return pd.Series(arr[:, 0], index=like.index, name=like.name)
    return pd.DataFrame(arr, index=like.index, columns=like.columns)


def _shift(a: np.ndarray, periods: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    if periods < len(a):
        out[periods:] = a[: len(a) - periods]
    return out


def _div(num, den) -> np.ndarray:
    """Division où un dénominateur nul ou un résultat non fini donne NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(num / den, dtype=np.float64)
    out = np.where((den == 0) | ~np.isfinite(out), np.nan, out)
    return out


def _c(a: np.ndarray) -> np.ndarray:
    return np.asfortranarray(a, dtype=np.float64)


def _a_sum(a, w):
    return _roll_sum(_c(a), w)


def _a_sma(a, w):
    return _roll_sum(_c(a), w) / w


def _a_ema(a, w):
    return _ewm_mean(_c(a), 2.0 / (w + 1.0), w)


def _a_rma(a, w):
    return _ewm_mean(_c(a), 1.0 / w, w)


def _a_wma(a, w):
    lin, _ = _roll_lin(_c(a), w)
    return lin / (w * (w + 1) / 2.0)


def _a_var(a, w, ddof):
    if w - ddof <= 0:
        return np.full_like(a, np.nan)
    _, m2 = _roll_mean_m2(_c(a), w)
    return m2 / (w - ddof)


def _a_max(a, w):
    return _roll_extreme(_c(a), w, True)[0]


def _a_min(a, w):
    return _roll_extreme(_c(a), w, False)[0]


def _a_tr(h, lo, c):
    prev = _shift(c, 1)
    return np.maximum(h, prev) - np.minimum(lo, prev)


def _a_cumsum(contrib, valid):
    """Cumul des contributions finies ; NaN là où `valid` est faux."""
    total = np.cumsum(np.where(np.isfinite(contrib), contrib, 0.0), axis=0)
    return np.where(valid, total, np.nan)


def _annualize(vol, periods_per_year):
    if periods_per_year is None:
        return vol
    return vol * math.sqrt(_check_float(periods_per_year, "periods_per_year"))


# --------------------------------------------------------------------------- #
# Sorties multiples
# --------------------------------------------------------------------------- #


class Bollinger(NamedTuple):
    mid: Frame
    upper: Frame
    lower: Frame
    percent_b: Frame
    bandwidth: Frame


class Keltner(NamedTuple):
    mid: Frame
    upper: Frame
    lower: Frame


class Donchian(NamedTuple):
    upper: Frame
    lower: Frame
    mid: Frame


class Macd(NamedTuple):
    line: Frame
    signal: Frame
    hist: Frame


class Stochastic(NamedTuple):
    k: Frame
    d: Frame


class Adx(NamedTuple):
    adx: Frame
    plus_di: Frame
    minus_di: Frame


class Aroon(NamedTuple):
    up: Frame
    down: Frame
    oscillator: Frame


# --------------------------------------------------------------------------- #
# Statistiques glissantes
# --------------------------------------------------------------------------- #


def rolling_sum(x: Frame, window: int) -> Frame:
    """Somme glissante sur `window` barres (`rolling(window).sum()`)."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_sum(a, w), x)


def rolling_mean(x: Frame, window: int) -> Frame:
    """Moyenne glissante sur `window` barres (`rolling(window).mean()`)."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_sma(a, w), x)


def sma(x: Frame, window: int) -> Frame:
    """Moyenne mobile simple (alias de `rolling_mean`)."""
    return rolling_mean(x, window)


def rolling_var(x: Frame, window: int, ddof: int = 1) -> Frame:
    """Variance glissante (`rolling(window).var(ddof)`) ; fenêtre constante -> 0 exact."""
    w = _check_int(window, "window")
    ddof = _check_int(ddof, "ddof", 0)
    (a,) = _inputs(x)
    return _wrap(_a_var(a, w, ddof), x)


def rolling_std(x: Frame, window: int, ddof: int = 1) -> Frame:
    """Écart-type glissant (`rolling(window).std(ddof)`) ; fenêtre constante -> 0 exact."""
    w = _check_int(window, "window")
    ddof = _check_int(ddof, "ddof", 0)
    (a,) = _inputs(x)
    return _wrap(np.sqrt(_a_var(a, w, ddof)), x)


def zscore(x: Frame, window: int) -> Frame:
    """Z-score glissant (x - moyenne) / écart-type (ddof=0) ; écart-type nul -> NaN.

    Enveloppe de `backtest_lib.research.stats.zscore` (noyau `kernel.rolling_zscore`).
    """
    from .research.stats import zscore as _zscore

    w = _check_int(window, "window")
    _values(x)
    return _zscore(x, w)


def rolling_min(x: Frame, window: int) -> Frame:
    """Minimum glissant (file monotone, O(n))."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_min(a, w), x)


def rolling_max(x: Frame, window: int) -> Frame:
    """Maximum glissant (file monotone, O(n))."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_max(a, w), x)


def rolling_argmax(x: Frame, window: int) -> Frame:
    """Barres écoulées depuis le plus haut de la fenêtre (0 = barre courante).

    En cas d'égalité, le plus haut le plus récent est retenu.
    """
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_roll_extreme(a, w, True)[1], x)


def rolling_argmin(x: Frame, window: int) -> Frame:
    """Barres écoulées depuis le plus bas de la fenêtre (0 = barre courante, égalité : le plus récent)."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_roll_extreme(a, w, False)[1], x)


def rolling_cov(x: Frame, y: Frame, window: int, ddof: int = 1) -> Frame:
    """Covariance glissante de `x` et `y` (`x.rolling(window).cov(y)`).

    `y` peut être une Series diffusée sur toutes les colonnes d'un DataFrame `x`.
    """
    w = _check_int(window, "window")
    ddof = _check_int(ddof, "ddof", 0)
    a, b = _pair(x, y)
    if w - ddof <= 0:
        return _wrap(np.full_like(a, np.nan), x)
    sxy, _, _ = _roll_comoments(a, b, w)
    return _wrap(sxy / (w - ddof), x)


def rolling_corr(x: Frame, y: Frame, window: int) -> Frame:
    """Corrélation de Pearson glissante ; NaN si l'une des séries est constante sur la fenêtre."""
    w = _check_int(window, "window")
    a, b = _pair(x, y)
    sxy, sxx, syy = _roll_comoments(a, b, w)
    with np.errstate(invalid="ignore"):
        corr = _div(sxy, np.sqrt(sxx * syy))
    return _wrap(np.clip(corr, -1.0, 1.0), x)


def rolling_beta(x: Frame, y: Frame, window: int) -> Frame:
    """Bêta glissant de `x` sur `y` : cov(x, y) / var(y) ; `y` constant -> NaN.

    Typiquement `x` = rendements des actifs, `y` = rendements du marché (Series).
    """
    w = _check_int(window, "window")
    a, b = _pair(x, y)
    sxy, _, syy = _roll_comoments(a, b, w)
    return _wrap(_div(sxy, syy), x)


def rolling_skew(x: Frame, window: int) -> Frame:
    """Asymétrie glissante biais-corrigée (`rolling(window).skew()`), window >= 3."""
    w = _check_int(window, "window", 3)
    (a,) = _inputs(x)
    return _wrap(_roll_moments(a, w, False), x)


def rolling_kurt(x: Frame, window: int) -> Frame:
    """Kurtosis en excès glissante biais-corrigée (`rolling(window).kurt()`), window >= 4."""
    w = _check_int(window, "window", 4)
    (a,) = _inputs(x)
    return _wrap(_roll_moments(a, w, True), x)


def rolling_quantile(x: Frame, window: int, q: float) -> Frame:
    """Quantile glissant, interpolation linéaire (`rolling(window).quantile(q)`)."""
    w = _check_int(window, "window")
    q = _check_float(q, "q", 0.0, 1.0, strict=False)
    (a,) = _inputs(x)
    return _wrap(_roll_order(a, w, 0, q), x)


def rolling_median(x: Frame, window: int) -> Frame:
    """Médiane glissante (`rolling(window).median()`)."""
    return rolling_quantile(x, window, 0.5)


def rolling_rank(x: Frame, window: int) -> Frame:
    """Rang centile de la dernière valeur dans sa fenêtre, dans ]0, 1].

    Rang moyen en cas d'égalité divisé par `window` (`rolling(window).rank(pct=True)`).
    """
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_roll_order(a, w, 1, 0.0), x)


def rolling_mad(x: Frame, window: int) -> Frame:
    """Écart absolu moyen à la moyenne de la fenêtre ; fenêtre constante -> 0 exact."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_roll_order(a, w, 2, 0.0), x)


def _a_slope_parts(a, w):
    lin, total = _roll_lin(_c(a), w)
    _, m2 = _roll_mean_m2(_c(a), w)
    centered = lin - (w + 1) / 2.0 * total  # somme de (k - moyenne des k) * x_k
    time_ss = w * (w * w - 1) / 12.0
    return centered, time_ss, m2


def rolling_slope(x: Frame, window: int) -> Frame:
    """Pente de la régression linéaire de x sur le temps (unité : par barre), window >= 2.

    Fenêtre constante -> 0 exact.
    """
    w = _check_int(window, "window", 2)
    (a,) = _inputs(x)
    centered, time_ss, m2 = _a_slope_parts(a, w)
    return _wrap(np.where(m2 == 0.0, 0.0, centered / time_ss), x)


def rolling_r2(x: Frame, window: int) -> Frame:
    """R² de la régression linéaire de x sur le temps, window >= 2 ; fenêtre constante -> NaN."""
    w = _check_int(window, "window", 2)
    (a,) = _inputs(x)
    centered, time_ss, m2 = _a_slope_parts(a, w)
    r2 = _div(centered * centered, time_ss * m2)
    return _wrap(np.clip(r2, 0.0, 1.0), x)


def ewm_std(x: Frame, window: int) -> Frame:
    """Écart-type exponentiel biais-corrigé, alpha = 2 / (window + 1).

    `ewm(span=window, adjust=False, min_periods=window).std()` ; NaN en milieu de
    série : même règle que `ema`.
    """
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    var = _ewm_var(a, 2.0 / (w + 1.0), w)
    return _wrap(np.sqrt(np.maximum(var, 0.0)), x)


def returns(x: Frame, periods: int = 1) -> Frame:
    """Rendement simple x_t / x_{t-periods} - 1 (x_{t-periods} nul -> NaN)."""
    p = _check_int(periods, "periods")
    (a,) = _inputs(x)
    return _wrap(_div(a, _shift(a, p)) - 1.0, x)


def log_returns(x: Frame, periods: int = 1) -> Frame:
    """Rendement logarithmique ln(x_t / x_{t-periods}) ; rapport <= 0 -> NaN."""
    p = _check_int(periods, "periods")
    (a,) = _inputs(x)
    ratio = _div(a, _shift(a, p))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(ratio > 0, np.log(np.where(ratio > 0, ratio, 1.0)), np.nan)
    return _wrap(out, x)


def drawdown(x: Frame) -> Frame:
    """Repli depuis le plus haut cumulé : x / max(x_0..x_t) - 1 (<= 0 pour x > 0).

    Les barres absentes valent NaN et n'entrent pas dans le plus haut cumulé.
    """
    (a,) = _inputs(x)
    peak = np.fmax.accumulate(a, axis=0)
    return _wrap(np.where(np.isfinite(a), _div(a, peak) - 1.0, np.nan), x)


# --------------------------------------------------------------------------- #
# Moyennes
# --------------------------------------------------------------------------- #


def ema(x: Frame, window: int) -> Frame:
    """Moyenne exponentielle, alpha = 2 / (window + 1), `adjust=False`, `min_periods=window`.

    NaN en milieu de série : NaN à la barre, état conservé (voir docstring du module).
    """
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_ema(a, w), x)


def rma(x: Frame, window: int) -> Frame:
    """Moyenne de Wilder (RMA) : exponentielle d'alpha = 1 / window, amorcée comme `ema`."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_rma(a, w), x)


def wma(x: Frame, window: int) -> Frame:
    """Moyenne pondérée linéairement (poids 1..window, la barre courante pèse window)."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_wma(a, w), x)


def dema(x: Frame, window: int) -> Frame:
    """Double EMA : 2 ema(x) - ema(ema(x)) ; première valeur à la barre 2 (window - 1)."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    e1 = _a_ema(a, w)
    return _wrap(2.0 * e1 - _a_ema(e1, w), x)


def tema(x: Frame, window: int) -> Frame:
    """Triple EMA : 3 e1 - 3 e2 + e3 ; première valeur à la barre 3 (window - 1)."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    e1 = _a_ema(a, w)
    e2 = _a_ema(e1, w)
    e3 = _a_ema(e2, w)
    return _wrap(3.0 * e1 - 3.0 * e2 + e3, x)


def hma(x: Frame, window: int) -> Frame:
    """Moyenne de Hull : wma(2 wma(x, window // 2) - wma(x, window), floor(sqrt(window)))."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    half = max(w // 2, 1)
    root = max(math.isqrt(w), 1)
    raw = 2.0 * _a_wma(a, half) - _a_wma(a, w)
    return _wrap(_a_wma(raw, root), x)


def _a_efficiency(a, w):
    change = np.abs(a - _shift(a, w))
    noise = _a_sum(np.abs(a - _shift(a, 1)), w)
    er = np.where(change == 0.0, 0.0, _div(change, noise))
    er = np.where(np.isfinite(change) & np.isfinite(noise), np.clip(er, 0.0, 1.0), np.nan)
    return er


def efficiency_ratio(x: Frame, window: int = 10) -> Frame:
    """Ratio d'efficience de Kaufman : |x_t - x_{t-window}| / somme des |variations|, dans [0, 1].

    Aucune variation nette -> 0.
    """
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_efficiency(a, w), x)


def kama(x: Frame, window: int = 10, fast: int = 2, slow: int = 30) -> Frame:
    """Moyenne adaptative de Kaufman.

    sc = (ER (2/(fast+1) - 2/(slow+1)) + 2/(slow+1))², kama_t = kama_{t-1} + sc (x_t - kama_{t-1}),
    amorcée au prix de la première barre où ER est défini (barre `window`). Tant que ER
    est NaN (fenêtre contenant un NaN), sortie NaN et état conservé.
    """
    w = _check_int(window, "window")
    fast = _check_int(fast, "fast")
    slow = _check_int(slow, "slow")
    if fast >= slow:
        raise ValueError("fast doit être < slow")
    (a,) = _inputs(x)
    fast_sc, slow_sc = 2.0 / (fast + 1.0), 2.0 / (slow + 1.0)
    sc = (_a_efficiency(a, w) * (fast_sc - slow_sc) + slow_sc) ** 2
    return _wrap(_ewm_adaptive(a, _c(sc)), x)


def vwma(price: Frame, volume: Frame, window: int) -> Frame:
    """Moyenne pondérée par le volume : somme(prix * volume) / somme(volume) ; volume nul -> NaN."""
    w = _check_int(window, "window")
    p, v = _inputs(price, volume)
    return _wrap(_div(_a_sum(p * v, w), _a_sum(v, w)), price)


# --------------------------------------------------------------------------- #
# Dispersion et canaux
# --------------------------------------------------------------------------- #


def bollinger(x: Frame, window: int = 20, mult: float = 2.0, ddof: int = 0) -> Bollinger:
    """Bandes de Bollinger : sma ± mult · écart-type (ddof=0 par défaut).

    percent_b = (x - lower) / (upper - lower) (NaN si écart-type nul) ;
    bandwidth = (upper - lower) / mid (NaN si mid nul).
    """
    w = _check_int(window, "window")
    mult = _check_float(mult, "mult", strict=False)
    ddof = _check_int(ddof, "ddof", 0)
    (a,) = _inputs(x)
    mean, m2 = _roll_mean_m2(a, w)
    std = np.sqrt(m2 / (w - ddof)) if w - ddof > 0 else np.full_like(a, np.nan)
    upper, lower = mean + mult * std, mean - mult * std
    width = upper - lower
    pct_b = np.where(std > 0, _div(a - lower, width), np.nan)
    return Bollinger(
        _wrap(mean, x),
        _wrap(upper, x),
        _wrap(lower, x),
        _wrap(pct_b, x),
        _wrap(_div(width, mean), x),
    )


def true_range(high: Frame, low: Frame, close: Frame) -> Frame:
    """Vrai range : max(high, close_{t-1}) - min(low, close_{t-1}) ; NaN à la première barre."""
    h, lo, c = _inputs(high, low, close)
    return _wrap(_a_tr(h, lo, c), close)


def atr(high: Frame, low: Frame, close: Frame, window: int = 14) -> Frame:
    """Average True Range de Wilder : `rma(true_range, window)` (première valeur barre `window`)."""
    w = _check_int(window, "window")
    h, lo, c = _inputs(high, low, close)
    return _wrap(_a_rma(_a_tr(h, lo, c), w), close)


def natr(high: Frame, low: Frame, close: Frame, window: int = 14) -> Frame:
    """ATR normalisé : 100 · atr / close."""
    w = _check_int(window, "window")
    h, lo, c = _inputs(high, low, close)
    return _wrap(100.0 * _div(_a_rma(_a_tr(h, lo, c), w), c), close)


def keltner(
    high: Frame,
    low: Frame,
    close: Frame,
    window: int = 20,
    mult: float = 2.0,
    atr_window: int = 10,
) -> Keltner:
    """Canal de Keltner : ema(close, window) ± mult · atr(atr_window)."""
    w = _check_int(window, "window")
    aw = _check_int(atr_window, "atr_window")
    mult = _check_float(mult, "mult", strict=False)
    h, lo, c = _inputs(high, low, close)
    mid = _a_ema(c, w)
    band = mult * _a_rma(_a_tr(h, lo, c), aw)
    return Keltner(_wrap(mid, close), _wrap(mid + band, close), _wrap(mid - band, close))


def donchian(high: Frame, low: Frame, window: int = 20) -> Donchian:
    """Canal de Donchian : plus haut des `high`, plus bas des `low` sur `window` barres, milieu."""
    w = _check_int(window, "window")
    h, lo = _inputs(high, low)
    upper, lower = _a_max(h, w), _a_min(lo, w)
    return Donchian(_wrap(upper, high), _wrap(lower, high), _wrap((upper + lower) / 2.0, high))


def ulcer_index(x: Frame, window: int = 14) -> Frame:
    """Ulcer index : racine de la moyenne des replis² (en %) sous le plus haut de `window` barres."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    dd = 100.0 * (_div(a, _a_max(a, w)) - 1.0)
    return _wrap(np.sqrt(np.maximum(_a_sma(dd * dd, w), 0.0)), x)


# --------------------------------------------------------------------------- #
# Momentum et oscillateurs
# --------------------------------------------------------------------------- #


def roc(x: Frame, window: int = 10) -> Frame:
    """Taux de variation en % : 100 (x_t / x_{t-window} - 1)."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(100.0 * (_div(a, _shift(a, w)) - 1.0), x)


def momentum(x: Frame, window: int = 10) -> Frame:
    """Momentum : x_t - x_{t-window}."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(a - _shift(a, w), x)


def _a_rsi(a, w):
    delta = a - _shift(a, 1)
    gain = np.where(delta > 0, delta, np.where(np.isnan(delta), np.nan, 0.0))
    loss = np.where(delta < 0, -delta, np.where(np.isnan(delta), np.nan, 0.0))
    up, down = _a_rma(gain, w), _a_rma(loss, w)
    return 100.0 * _div(up, up + down)


def rsi(x: Frame, window: int = 14) -> Frame:
    """RSI de Wilder : 100 · rma(gains) / (rma(gains) + rma(pertes)).

    Lissage `ewm(alpha=1/window, adjust=False, min_periods=window)` des variations
    (pas d'amorce par moyenne simple) ; première valeur à la barre `window`. Aucune
    variation depuis le début -> NaN.
    """
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    return _wrap(_a_rsi(a, w), x)


def _a_stoch(a, lo_src, hi_src, w):
    """Position dans le range [LL, HH] ; range nul (à 1e-10 relatif près) -> NaN.

    La tolérance relative neutralise le bruit d'arrondi d'une série dérivée (RSI d'un
    prix plat) ; elle est très inférieure à tout pas de cotation réel.
    """
    hh, ll = _a_max(hi_src, w), _a_min(lo_src, w)
    with np.errstate(invalid="ignore"):
        wide = (hh - ll) > _STOCH_RTOL * np.maximum(np.abs(hh), np.abs(ll))
    return np.where(wide, 100.0 * _div(a - ll, hh - ll), np.nan)


def stochastic(
    high: Frame,
    low: Frame,
    close: Frame,
    k_window: int = 14,
    d_window: int = 3,
    smooth_k: int = 1,
) -> Stochastic:
    """Oscillateur stochastique : %K = 100 (close - LL) / (HH - LL), lissé par sma(smooth_k) ;
    %D = sma(%K, d_window). HH == LL (à 1e-10 relatif près) -> NaN.
    """
    kw = _check_int(k_window, "k_window")
    dw = _check_int(d_window, "d_window")
    sk = _check_int(smooth_k, "smooth_k")
    h, lo, c = _inputs(high, low, close)
    k = _a_stoch(c, lo, h, kw)
    if sk > 1:
        k = _a_sma(k, sk)
    return Stochastic(_wrap(k, close), _wrap(_a_sma(k, dw), close))


def stoch_rsi(
    x: Frame,
    rsi_window: int = 14,
    stoch_window: int = 14,
    k_window: int = 3,
    d_window: int = 3,
) -> Stochastic:
    """Stochastique du RSI (0..100) : k = sma(stoch(rsi), k_window), d = sma(k, d_window)."""
    rw = _check_int(rsi_window, "rsi_window")
    sw = _check_int(stoch_window, "stoch_window")
    kw = _check_int(k_window, "k_window")
    dw = _check_int(d_window, "d_window")
    (a,) = _inputs(x)
    r = _a_rsi(a, rw)
    k = _a_sma(_a_stoch(r, r, r, sw), kw)
    return Stochastic(_wrap(k, x), _wrap(_a_sma(k, dw), x))


def _check_fast_slow(fast, slow, signal):
    fast = _check_int(fast, "fast")
    slow = _check_int(slow, "slow")
    signal = _check_int(signal, "signal")
    if fast >= slow:
        raise ValueError("fast doit être < slow")
    return fast, slow, signal


def macd(x: Frame, fast: int = 12, slow: int = 26, signal: int = 9) -> Macd:
    """MACD : ligne = ema(fast) - ema(slow), signal = ema(ligne, signal), histogramme."""
    fast, slow, signal = _check_fast_slow(fast, slow, signal)
    (a,) = _inputs(x)
    line = _a_ema(a, fast) - _a_ema(a, slow)
    sig = _a_ema(line, signal)
    return Macd(_wrap(line, x), _wrap(sig, x), _wrap(line - sig, x))


def ppo(x: Frame, fast: int = 12, slow: int = 26, signal: int = 9) -> Macd:
    """Percentage Price Oscillator : 100 (ema(fast) - ema(slow)) / ema(slow), signal, histogramme."""
    fast, slow, signal = _check_fast_slow(fast, slow, signal)
    (a,) = _inputs(x)
    slow_ema = _a_ema(a, slow)
    line = 100.0 * _div(_a_ema(a, fast) - slow_ema, slow_ema)
    sig = _a_ema(line, signal)
    return Macd(_wrap(line, x), _wrap(sig, x), _wrap(line - sig, x))


def cci(high: Frame, low: Frame, close: Frame, window: int = 20, constant: float = 0.015) -> Frame:
    """Commodity Channel Index : (tp - sma(tp)) / (constant · écart absolu moyen(tp)).

    tp = (high + low + close) / 3 ; écart absolu moyen nul -> NaN.
    """
    w = _check_int(window, "window")
    constant = _check_float(constant, "constant")
    h, lo, c = _inputs(high, low, close)
    tp = (h + lo + c) / 3.0
    mad = _roll_order(_c(tp), w, 2, 0.0)
    return _wrap(_div(tp - _a_sma(tp, w), constant * mad), close)


def williams_r(high: Frame, low: Frame, close: Frame, window: int = 14) -> Frame:
    """Williams %R : -100 (HH - close) / (HH - LL), dans [-100, 0] ; HH == LL -> NaN."""
    w = _check_int(window, "window")
    h, lo, c = _inputs(high, low, close)
    return _wrap(_a_stoch(c, lo, h, w) - 100.0, close)


def adx(high: Frame, low: Frame, close: Frame, window: int = 14) -> Adx:
    """ADX de Wilder avec +DI et -DI (lissages `rma`).

    +DM = h_t - h_{t-1} s'il dépasse l_{t-1} - l_t et est positif, sinon 0 (idem -DM) ;
    ±DI = 100 rma(±DM) / atr ; DX = 100 |+DI - -DI| / (+DI + -DI) ; ADX = rma(DX).
    Première valeur de l'ADX à la barre 2 window - 1.
    """
    w = _check_int(window, "window")
    h, lo, c = _inputs(high, low, close)
    up = h - _shift(h, 1)
    down = _shift(lo, 1) - lo
    missing = np.isnan(up) | np.isnan(down)
    plus_dm = np.where(missing, np.nan, np.where((up > down) & (up > 0), up, 0.0))
    minus_dm = np.where(missing, np.nan, np.where((down > up) & (down > 0), down, 0.0))
    tr = _a_rma(_a_tr(h, lo, c), w)
    plus_di = 100.0 * _div(_a_rma(plus_dm, w), tr)
    minus_di = 100.0 * _div(_a_rma(minus_dm, w), tr)
    dx = 100.0 * _div(np.abs(plus_di - minus_di), plus_di + minus_di)
    return Adx(_wrap(_a_rma(dx, w), close), _wrap(plus_di, close), _wrap(minus_di, close))


def aroon(high: Frame, low: Frame, window: int = 25) -> Aroon:
    """Aroon sur `window + 1` barres : up = 100 (window - barres depuis le plus haut) / window.

    Égalité : le plus haut (bas) le plus récent. oscillator = up - down.
    """
    w = _check_int(window, "window")
    h, lo = _inputs(high, low)
    up = 100.0 * (w - _roll_extreme(h, w + 1, True)[1]) / w
    down = 100.0 * (w - _roll_extreme(lo, w + 1, False)[1]) / w
    return Aroon(_wrap(up, high), _wrap(down, high), _wrap(up - down, high))


def trix(x: Frame, window: int = 15) -> Frame:
    """TRIX : variation en % sur une barre de la triple EMA de x."""
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    e3 = _a_ema(_a_ema(_a_ema(a, w), w), w)
    return _wrap(100.0 * (_div(e3, _shift(e3, 1)) - 1.0), x)


def tsi(x: Frame, long: int = 25, short: int = 13) -> Frame:
    """True Strength Index : 100 ema(ema(Δx, long), short) / ema(ema(|Δx|, long), short)."""
    lw = _check_int(long, "long")
    sw = _check_int(short, "short")
    (a,) = _inputs(x)
    d = a - _shift(a, 1)
    num = _a_ema(_a_ema(d, lw), sw)
    den = _a_ema(_a_ema(np.abs(d), lw), sw)
    return _wrap(100.0 * _div(num, den), x)


def cmo(x: Frame, window: int = 14) -> Frame:
    """Chande Momentum Oscillator : 100 (Σ hausses - Σ baisses) / (Σ hausses + Σ baisses).

    Aucune variation sur la fenêtre -> NaN.
    """
    w = _check_int(window, "window")
    (a,) = _inputs(x)
    d = a - _shift(a, 1)
    up = _a_sum(np.where(d > 0, d, np.where(np.isnan(d), np.nan, 0.0)), w)
    down = _a_sum(np.where(d < 0, -d, np.where(np.isnan(d), np.nan, 0.0)), w)
    return _wrap(100.0 * _div(up - down, up + down), x)


def ultimate_oscillator(
    high: Frame,
    low: Frame,
    close: Frame,
    short: int = 7,
    medium: int = 14,
    long: int = 28,
) -> Frame:
    """Ultimate Oscillator de Williams : 100 (4 A_short + 2 A_medium + A_long) / 7.

    A_n = Σ_n (close - min(low, close_{t-1})) / Σ_n vrai range ; somme de TR nulle -> NaN.
    """
    windows = [
        _check_int(v, name) for v, name in ((short, "short"), (medium, "medium"), (long, "long"))
    ]
    h, lo, c = _inputs(high, low, close)
    prev = _shift(c, 1)
    bp = c - np.minimum(lo, prev)
    tr = np.maximum(h, prev) - np.minimum(lo, prev)
    avg = [_div(_a_sum(bp, w), _a_sum(tr, w)) for w in windows]
    return _wrap(100.0 * (4.0 * avg[0] + 2.0 * avg[1] + avg[2]) / 7.0, close)


# --------------------------------------------------------------------------- #
# Volume
# --------------------------------------------------------------------------- #


def obv(close: Frame, volume: Frame) -> Frame:
    """On-Balance Volume : cumul de signe(Δclose) · volume, 0 à la première barre valide.

    Barre où close ou volume manque : NaN ; elle et la barre suivante (variation
    inconnue) n'ajoutent rien au cumul.
    """
    c, v = _inputs(close, volume)
    contrib = np.sign(c - _shift(c, 1)) * v
    return _wrap(_a_cumsum(contrib, np.isfinite(c) & np.isfinite(v)), close)


def rolling_vwap(high: Frame, low: Frame, close: Frame, volume: Frame, window: int) -> Frame:
    """VWAP glissant sur `window` barres, prix typique (high + low + close) / 3."""
    w = _check_int(window, "window")
    h, lo, c, v = _inputs(high, low, close, volume)
    tp = (h + lo + c) / 3.0
    return _wrap(_div(_a_sum(tp * v, w), _a_sum(v, w)), close)


def mfi(high: Frame, low: Frame, close: Frame, volume: Frame, window: int = 14) -> Frame:
    """Money Flow Index : 100 Σ flux positifs / (Σ flux positifs + Σ flux négatifs).

    Flux = prix typique · volume, signé par la variation du prix typique ;
    première valeur à la barre `window` ; aucun flux -> NaN.
    """
    w = _check_int(window, "window")
    h, lo, c, v = _inputs(high, low, close, volume)
    tp = (h + lo + c) / 3.0
    d = tp - _shift(tp, 1)
    flow = tp * v
    known = np.isfinite(d) & np.isfinite(flow)
    pos = _a_sum(np.where(known, np.where(d > 0, flow, 0.0), np.nan), w)
    neg = _a_sum(np.where(known, np.where(d < 0, flow, 0.0), np.nan), w)
    return _wrap(100.0 * _div(pos, pos + neg), close)


def _a_mfv(h, lo, c, v):
    mfm = np.where(h > lo, _div((c - lo) - (h - c), h - lo), 0.0)
    mfm = np.where(np.isfinite(h) & np.isfinite(lo) & np.isfinite(c), mfm, np.nan)
    return mfm * v


def cmf(high: Frame, low: Frame, close: Frame, volume: Frame, window: int = 20) -> Frame:
    """Chaikin Money Flow : Σ (multiplicateur · volume) / Σ volume ; high == low -> multiplicateur 0."""
    w = _check_int(window, "window")
    h, lo, c, v = _inputs(high, low, close, volume)
    return _wrap(_div(_a_sum(_a_mfv(h, lo, c, v), w), _a_sum(v, w)), close)


def ad_line(high: Frame, low: Frame, close: Frame, volume: Frame) -> Frame:
    """Ligne accumulation/distribution : cumul du money flow volume ; barre absente -> NaN."""
    h, lo, c, v = _inputs(high, low, close, volume)
    mfv = _a_mfv(h, lo, c, v)
    return _wrap(_a_cumsum(mfv, np.isfinite(mfv)), close)


def chaikin_oscillator(
    high: Frame, low: Frame, close: Frame, volume: Frame, fast: int = 3, slow: int = 10
) -> Frame:
    """Oscillateur de Chaikin : ema(ad_line, fast) - ema(ad_line, slow)."""
    fast, slow, _ = _check_fast_slow(fast, slow, 1)
    h, lo, c, v = _inputs(high, low, close, volume)
    mfv = _a_mfv(h, lo, c, v)
    ad = _a_cumsum(mfv, np.isfinite(mfv))
    return _wrap(_a_ema(ad, fast) - _a_ema(ad, slow), close)


def force_index(close: Frame, volume: Frame, window: int = 13) -> Frame:
    """Force index d'Elder : ema(Δclose · volume, window)."""
    w = _check_int(window, "window")
    c, v = _inputs(close, volume)
    return _wrap(_a_ema((c - _shift(c, 1)) * v, w), close)


# --------------------------------------------------------------------------- #
# Volatilité (par barre ; `periods_per_year` multiplie par sa racine)
# --------------------------------------------------------------------------- #


def _log_ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(a / b)
    return np.where(np.isfinite(out), out, np.nan)


def realized_vol(
    close: Frame, window: int = 20, ddof: int = 1, periods_per_year: float | None = None
) -> Frame:
    """Volatilité réalisée : écart-type (ddof) des `window` derniers rendements logarithmiques."""
    w = _check_int(window, "window")
    ddof = _check_int(ddof, "ddof", 0)
    (c,) = _inputs(close)
    vol = np.sqrt(_a_var(_log_ratio(c, _shift(c, 1)), w, ddof))
    return _wrap(_annualize(vol, periods_per_year), close)


def parkinson(
    high: Frame, low: Frame, window: int = 20, periods_per_year: float | None = None
) -> Frame:
    """Volatilité de Parkinson : sqrt(moyenne(ln(high/low)²) / (4 ln 2))."""
    w = _check_int(window, "window")
    h, lo = _inputs(high, low)
    hl = _log_ratio(h, lo)
    vol = np.sqrt(np.maximum(_a_sma(hl * hl, w), 0.0) / (4.0 * math.log(2.0)))
    return _wrap(_annualize(vol, periods_per_year), high)


def garman_klass(
    open_: Frame,
    high: Frame,
    low: Frame,
    close: Frame,
    window: int = 20,
    periods_per_year: float | None = None,
) -> Frame:
    """Volatilité de Garman-Klass : sqrt(moyenne(½ ln(h/l)² - (2 ln 2 - 1) ln(c/o)²)).

    Moyenne négative (rare) -> NaN.
    """
    w = _check_int(window, "window")
    o, h, lo, c = _inputs(open_, high, low, close)
    hl, co = _log_ratio(h, lo), _log_ratio(c, o)
    mean = _a_sma(0.5 * hl * hl - (2.0 * math.log(2.0) - 1.0) * co * co, w)
    with np.errstate(invalid="ignore"):
        vol = np.where(mean >= 0, np.sqrt(np.abs(mean)), np.nan)
    return _wrap(_annualize(vol, periods_per_year), close)


def _a_rs(o, h, lo, c):
    return _log_ratio(h, c) * _log_ratio(h, o) + _log_ratio(lo, c) * _log_ratio(lo, o)


def rogers_satchell(
    open_: Frame,
    high: Frame,
    low: Frame,
    close: Frame,
    window: int = 20,
    periods_per_year: float | None = None,
) -> Frame:
    """Volatilité de Rogers-Satchell : sqrt(moyenne(ln(h/c) ln(h/o) + ln(l/c) ln(l/o)))."""
    w = _check_int(window, "window")
    o, h, lo, c = _inputs(open_, high, low, close)
    vol = np.sqrt(np.maximum(_a_sma(_a_rs(o, h, lo, c), w), 0.0))
    return _wrap(_annualize(vol, periods_per_year), close)


def yang_zhang(
    open_: Frame,
    high: Frame,
    low: Frame,
    close: Frame,
    window: int = 20,
    periods_per_year: float | None = None,
) -> Frame:
    """Volatilité de Yang-Zhang, window >= 2.

    σ² = var(ln(o_t / c_{t-1})) + k var(ln(c/o)) + (1 - k) moyenne(RS),
    variances ddof=1, k = 0.34 / (1.34 + (window + 1) / (window - 1)).
    """
    w = _check_int(window, "window", 2)
    o, h, lo, c = _inputs(open_, high, low, close)
    k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0))
    overnight = _a_var(_log_ratio(o, _shift(c, 1)), w, 1)
    intraday = _a_var(_log_ratio(c, o), w, 1)
    rs = _a_sma(_a_rs(o, h, lo, c), w)
    vol = np.sqrt(np.maximum(overnight + k * intraday + (1.0 - k) * rs, 0.0))
    return _wrap(_annualize(vol, periods_per_year), close)


# --------------------------------------------------------------------------- #
# En coupe : par ligne, entre actifs, NaN ignorés
# --------------------------------------------------------------------------- #


def _cs_frame(x: Frame) -> pd.DataFrame:
    _values(x)
    frame = x.to_frame() if isinstance(x, pd.Series) else x
    return frame.astype(np.float64)


def _cs_out(frame: pd.DataFrame, like: Frame) -> Frame:
    return _wrap(np.asfortranarray(frame.to_numpy(dtype=np.float64)), like)


def cs_rank(x: Frame) -> Frame:
    """Rang en coupe ramené dans [0, 1] : (rang moyen - 1) / (n - 1) ; un seul actif -> 0.5."""
    frame = _cs_frame(x)
    rank = frame.rank(axis=1, method="average")
    count = frame.notna().sum(axis=1)
    scaled = rank.sub(1.0).div((count - 1).where(count > 1), axis=0)
    scaled = scaled.where(~(count == 1).to_numpy()[:, None] | frame.isna(), 0.5)
    return _cs_out(scaled, x)


def cs_demean(x: Frame) -> Frame:
    """Écart à la moyenne de la ligne."""
    frame = _cs_frame(x)
    return _cs_out(frame.sub(frame.mean(axis=1), axis=0), x)


def cs_zscore(x: Frame, ddof: int = 0) -> Frame:
    """Z-score en coupe : (x - moyenne) / écart-type (ddof) ; ligne constante -> NaN."""
    ddof = _check_int(ddof, "ddof", 0)
    frame = _cs_frame(x)
    std = frame.std(axis=1, ddof=ddof)
    flat = frame.max(axis=1) == frame.min(axis=1)
    std = std.where(~flat & (std > 0))
    return _cs_out(frame.sub(frame.mean(axis=1), axis=0).div(std, axis=0), x)


def cs_scale(x: Frame, gross: float = 1.0) -> Frame:
    """Mise à l'échelle en coupe : somme des valeurs absolues = `gross` ; somme nulle -> NaN."""
    gross = _check_float(gross, "gross")
    frame = _cs_frame(x)
    total = frame.abs().sum(axis=1)
    return _cs_out(frame.mul(gross).div(total.where(total > 0), axis=0), x)


def cs_winsorize(x: Frame, lower: float = 0.05, upper: float = 0.95) -> Frame:
    """Écrête chaque ligne à ses quantiles `lower` et `upper` (interpolation linéaire)."""
    lower = _check_float(lower, "lower", 0.0, 1.0, strict=False)
    upper = _check_float(upper, "upper", 0.0, 1.0, strict=False)
    if lower > upper:
        raise ValueError("lower doit être <= upper")
    frame = _cs_frame(x)
    lo = frame.quantile(lower, axis=1)
    hi = frame.quantile(upper, axis=1)
    return _cs_out(frame.clip(lower=lo, upper=hi, axis=0), x)


# --------------------------------------------------------------------------- #
# Signaux
# --------------------------------------------------------------------------- #


def _signal_pair(a: Frame, b) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(b, pd.Series | pd.DataFrame):
        return _pair(a, b)
    try:
        level = float(b)
    except (TypeError, ValueError):
        raise ValueError(
            f"b doit être une Series, un DataFrame ou un nombre (reçu : {b!r})"
        ) from None
    arr = _values(a)
    return arr, np.full_like(arr, level)


def _bool_wrap(arr: np.ndarray, like: Frame) -> Frame:
    out = _wrap(arr, like)
    return out.astype(bool)


def crossover(a: Frame, b) -> Frame:
    """Vrai à la barre où `a` passe strictement au-dessus de `b` (a_t > b_t et a_{t-1} <= b_{t-1}).

    `b` : même forme que `a`, Series diffusée sur les colonnes, ou scalaire. NaN -> False.
    """
    x, y = _signal_pair(a, b)
    with np.errstate(invalid="ignore"):
        now = x > y
        before = _shift(x, 1) <= _shift(y, 1)
    return _bool_wrap(now & before, a)


def crossunder(a: Frame, b) -> Frame:
    """Vrai à la barre où `a` passe strictement sous `b` (a_t < b_t et a_{t-1} >= b_{t-1})."""
    x, y = _signal_pair(a, b)
    with np.errstate(invalid="ignore"):
        now = x < y
        before = _shift(x, 1) >= _shift(y, 1)
    return _bool_wrap(now & before, a)


def bars_since(condition: Frame) -> Frame:
    """Barres écoulées depuis la dernière barre où `condition` est vraie (0 à cette barre).

    NaN avant la première occurrence ; une valeur absente compte comme fausse.
    """
    arr = _values(condition, "condition")
    hit = np.isfinite(arr) & (arr != 0)
    rows = np.arange(len(arr), dtype=np.float64)[:, None]
    last = np.fmax.accumulate(np.where(hit, rows, np.nan), axis=0)
    return _wrap(rows - last, condition)


# --------------------------------------------------------------------------- #
# Registre
# --------------------------------------------------------------------------- #

INDICATORS: dict[str, Callable] = {
    f.__name__: f
    for f in (
        # moyennes
        sma,
        ema,
        rma,
        wma,
        dema,
        tema,
        hma,
        kama,
        vwma,
        rolling_median,
        # dispersion et canaux
        rolling_std,
        rolling_var,
        zscore,
        bollinger,
        keltner,
        donchian,
        true_range,
        atr,
        natr,
        ulcer_index,
        # momentum et oscillateurs
        roc,
        momentum,
        rsi,
        stochastic,
        stoch_rsi,
        macd,
        ppo,
        cci,
        williams_r,
        adx,
        aroon,
        trix,
        tsi,
        cmo,
        ultimate_oscillator,
        efficiency_ratio,
        # volume
        obv,
        rolling_vwap,
        mfi,
        cmf,
        ad_line,
        chaikin_oscillator,
        force_index,
        # volatilité
        realized_vol,
        parkinson,
        garman_klass,
        rogers_satchell,
        yang_zhang,
        # statistiques glissantes
        rolling_sum,
        rolling_mean,
        rolling_min,
        rolling_max,
        rolling_argmax,
        rolling_argmin,
        rolling_corr,
        rolling_cov,
        rolling_beta,
        rolling_skew,
        rolling_kurt,
        rolling_rank,
        rolling_quantile,
        rolling_mad,
        rolling_slope,
        rolling_r2,
        ewm_std,
        returns,
        log_returns,
        drawdown,
        # en coupe
        cs_rank,
        cs_zscore,
        cs_demean,
        cs_scale,
        cs_winsorize,
        # signaux
        crossover,
        crossunder,
        bars_since,
    )
}

__all__ = [
    "INDICATORS",
    "Adx",
    "Aroon",
    "Bollinger",
    "Donchian",
    "Keltner",
    "Macd",
    "Stochastic",
    "ad_line",
    "adx",
    "aroon",
    "atr",
    "bars_since",
    "bollinger",
    "cci",
    "chaikin_oscillator",
    "cmf",
    "cmo",
    "crossover",
    "crossunder",
    "cs_demean",
    "cs_rank",
    "cs_scale",
    "cs_winsorize",
    "cs_zscore",
    "dema",
    "donchian",
    "drawdown",
    "efficiency_ratio",
    "ema",
    "ewm_std",
    "force_index",
    "garman_klass",
    "hma",
    "kama",
    "keltner",
    "log_returns",
    "macd",
    "mfi",
    "momentum",
    "natr",
    "obv",
    "parkinson",
    "ppo",
    "realized_vol",
    "returns",
    "rma",
    "roc",
    "rogers_satchell",
    "rolling_argmax",
    "rolling_argmin",
    "rolling_beta",
    "rolling_corr",
    "rolling_cov",
    "rolling_kurt",
    "rolling_mad",
    "rolling_max",
    "rolling_mean",
    "rolling_median",
    "rolling_min",
    "rolling_quantile",
    "rolling_r2",
    "rolling_rank",
    "rolling_skew",
    "rolling_slope",
    "rolling_std",
    "rolling_sum",
    "rolling_var",
    "rolling_vwap",
    "rsi",
    "sma",
    "stoch_rsi",
    "stochastic",
    "tema",
    "trix",
    "true_range",
    "tsi",
    "ulcer_index",
    "ultimate_oscillator",
    "vwma",
    "williams_r",
    "wma",
    "yang_zhang",
    "zscore",
]
