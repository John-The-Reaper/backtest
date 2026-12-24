"""Métriques de performance sur des rendements périodiques simples.

Fonctions pures et vectorisées. Chaque métrique accepte une ``pd.Series`` (renvoie un
``float``) ou un ``pd.DataFrame`` (calcul par colonne, renvoie une ``pd.Series``).
Les NaN sont ignorés ; les cas dégénérés renvoient ``nan``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from statistics import NormalDist

import numpy as np
import pandas as pd
from numba import njit, prange

from ..threads import column_kernel

__all__ = [
    "alpha",
    "beta",
    "cagr",
    "calmar",
    "conditional_value_at_risk",
    "deflated_sharpe_ratio",
    "drawdown_series",
    "equity_curve",
    "excess_kurtosis",
    "expected_max_sharpe",
    "hit_rate",
    "information_ratio",
    "max_drawdown",
    "max_drawdown_duration",
    "minimum_track_record_length",
    "periods_per_year",
    "probabilistic_sharpe_ratio",
    "profit_factor",
    "sharpe",
    "skewness",
    "sortino",
    "summary",
    "tail_ratio",
    "total_return",
    "tracking_error",
    "trade_stats",
    "value_at_risk",
    "volatility",
]

_NAN = float("nan")
# tolérance relative des égalités à la VaR (voir `conditional_value_at_risk`)
_TIE = 1e-9
_EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()
_TF_RE = re.compile(r"^(\d+)([mhdw])$")


# --------------------------------------------------------------------------- #
# Outils internes
# --------------------------------------------------------------------------- #


def _clean(values: pd.Series) -> np.ndarray:
    """Valeurs flottantes d'une série, sans NaN."""
    arr = values.to_numpy(dtype=float)
    return arr[~np.isnan(arr)]


def _reduce(returns: pd.Series | pd.DataFrame, fn: Callable[[np.ndarray], float]):
    """Applique ``fn`` (tableau 1D sans NaN -> float) à une Series ou par colonne."""
    if isinstance(returns, pd.DataFrame):
        data = [float(fn(_clean(returns.iloc[:, i]))) for i in range(returns.shape[1])]
        return pd.Series(data, index=returns.columns, dtype=float)
    return float(fn(_clean(returns)))


def _aligned(r: pd.Series, b: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Rendements et benchmark alignés par index, observations complètes seulement."""
    both = pd.concat([r, b], axis=1, join="inner").dropna()
    return both.iloc[:, 0].to_numpy(dtype=float), both.iloc[:, 1].to_numpy(dtype=float)


def _reduce_pair(returns, benchmark: pd.Series, fn: Callable[[np.ndarray, np.ndarray], float]):
    """Comme ``_reduce`` mais avec un benchmark aligné par index."""
    if isinstance(returns, pd.DataFrame):
        data = [
            float(fn(*_aligned(returns.iloc[:, i], benchmark))) for i in range(returns.shape[1])
        ]
        return pd.Series(data, index=returns.columns, dtype=float)
    return float(fn(*_aligned(returns, benchmark)))


def _flat(x: np.ndarray, std: float) -> bool:
    """Vrai si l'écart-type est nul aux erreurs d'arrondi près."""
    return not np.isfinite(std) or std <= 1e-12 * float(np.max(np.abs(x)))


def _drawdown_array(x: np.ndarray) -> np.ndarray:
    """Drawdown par barre ; le capital initial (1.0) compte comme premier sommet."""
    eq = np.cumprod(1.0 + x)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0))
    return eq / peak - 1.0


# --------------------------------------------------------------------------- #
# Calendrier
# --------------------------------------------------------------------------- #


def periods_per_year(timeframe: str, calendar: str = "crypto") -> float:
    """Nombre de barres par an pour un timeframe ``<N><m|h|d|w>``.

    ``crypto`` : 365 jours de 24 h. ``equity`` : 252 jours de 6,5 h, 52 semaines.
    """
    if calendar not in ("crypto", "equity"):
        raise ValueError(f"calendrier inconnu : {calendar!r}")
    match = _TF_RE.match(str(timeframe).strip().lower())
    if match is None or int(match.group(1)) == 0:
        raise ValueError(f"timeframe inconnu : {timeframe!r}")
    n, unit = int(match.group(1)), match.group(2)
    if calendar == "crypto":
        days, hours, weeks = 365.0, 24.0, 365.0 / 7.0
    else:
        days, hours, weeks = 252.0, 6.5, 52.0
    per_year = {
        "m": days * hours * 60.0,
        "h": days * hours,
        "d": days,
        "w": weeks,
    }[unit]
    return per_year / n


# --------------------------------------------------------------------------- #
# Courbes
# --------------------------------------------------------------------------- #


def equity_curve(returns: pd.Series | pd.DataFrame, start: float = 1.0):
    """Courbe de capital ``start * cumprod(1 + r)``.

    Les NaN avant le premier rendement valide restent NaN ; ensuite ils valent 0.
    """
    started = returns.notna().cummax()
    filled = returns.fillna(0.0).where(started)
    return start * (1.0 + filled).cumprod()


def drawdown_series(returns: pd.Series | pd.DataFrame):
    """Drawdown ``equity / plus haut - 1`` (<= 0), le capital initial étant un sommet."""
    eq = equity_curve(returns)
    peak = eq.cummax().clip(lower=1.0)
    return eq / peak - 1.0


# --------------------------------------------------------------------------- #
# Rendement et risque
# --------------------------------------------------------------------------- #


def total_return(returns: pd.Series | pd.DataFrame):
    """Rendement cumulé ``prod(1 + r) - 1``."""
    return _reduce(returns, lambda x: np.prod(1.0 + x) - 1.0 if x.size else _NAN)


def cagr(returns: pd.Series | pd.DataFrame, ppy: float):
    """Rendement annualisé composé sur les observations valides."""

    def fn(x: np.ndarray) -> float:
        if x.size < 2:
            return _NAN
        growth = float(np.prod(1.0 + x))
        return growth ** (ppy / x.size) - 1.0 if growth >= 0 else _NAN

    return _reduce(returns, fn)


def volatility(returns: pd.Series | pd.DataFrame, ppy: float):
    """Écart-type (ddof=1) annualisé par ``sqrt(ppy)``."""
    return _reduce(returns, lambda x: np.std(x, ddof=1) * math.sqrt(ppy) if x.size > 1 else _NAN)


def sharpe(returns: pd.Series | pd.DataFrame, ppy: float, risk_free: float = 0.0):
    """Ratio de Sharpe annualisé ; ``risk_free`` est un taux annuel."""

    def fn(x: np.ndarray) -> float:
        if x.size < 2:
            return _NAN
        ex = x - risk_free / ppy
        std = float(np.std(ex, ddof=1))
        # jugé sur l'excès : des rendements tous nuls laissent un écart-type résiduel
        if _flat(ex, std):
            return _NAN
        return float(np.mean(ex)) / std * math.sqrt(ppy)

    return _reduce(returns, fn)


def sortino(returns: pd.Series | pd.DataFrame, ppy: float, risk_free: float = 0.0):
    """Ratio de Sortino annualisé (cible 0 sur l'excès, moyenne sur toutes les obs)."""

    def fn(x: np.ndarray) -> float:
        if x.size < 2:
            return _NAN
        ex = x - risk_free / ppy
        downside = float(np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)))
        if downside <= 1e-12 * float(np.max(np.abs(x))):
            return _NAN
        return float(np.mean(ex)) / downside * math.sqrt(ppy)

    return _reduce(returns, fn)


def max_drawdown(returns: pd.Series | pd.DataFrame):
    """Pire drawdown (nombre négatif) ; ``nan`` s'il n'y en a pas."""

    def fn(x: np.ndarray) -> float:
        if x.size == 0:
            return _NAN
        low = float(np.min(_drawdown_array(x)))
        return low if low < 0 else _NAN

    return _reduce(returns, fn)


def max_drawdown_duration(returns: pd.Series | pd.DataFrame):
    """Plus longue période (en barres) passée sous le plus haut ; ``nan`` sans drawdown."""

    def fn(x: np.ndarray) -> float:
        if x.size == 0:
            return _NAN
        under = _drawdown_array(x) < 0
        if not under.any():
            return _NAN
        # Chaque barre hors de l'eau ouvre un nouveau groupe ; on compte les barres dessous.
        groups = np.cumsum(~under)
        return int(np.bincount(groups[under]).max())

    return _reduce(returns, fn)


def calmar(returns: pd.Series | pd.DataFrame, ppy: float):
    """CAGR divisé par la valeur absolue du drawdown maximal."""
    c = cagr(returns, ppy)
    m = max_drawdown(returns)
    return c / np.abs(m)


# --------------------------------------------------------------------------- #
# Distribution
# --------------------------------------------------------------------------- #


def _moments(x: np.ndarray) -> tuple[float, float]:
    """Asymétrie et kurtosis excédentaire (moments empiriques, non corrigés)."""
    centered = x - x.mean()
    m2 = float(np.mean(centered**2))
    if x.size < 2 or m2 <= 1e-24 * float(np.max(np.abs(x))) ** 2:
        return _NAN, _NAN
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    return m3 / m2**1.5, m4 / m2**2 - 3.0


def skewness(returns: pd.Series | pd.DataFrame):
    """Asymétrie (moment centré d'ordre 3 normalisé, non corrigé du biais)."""
    return _reduce(returns, lambda x: _moments(x)[0] if x.size else _NAN)


def excess_kurtosis(returns: pd.Series | pd.DataFrame):
    """Kurtosis excédentaire (moment d'ordre 4 normalisé moins 3, non corrigé)."""
    return _reduce(returns, lambda x: _moments(x)[1] if x.size else _NAN)


def value_at_risk(returns: pd.Series | pd.DataFrame, level: float = 0.05):
    """Quantile historique de niveau ``level`` (négatif pour une perte)."""
    return _reduce(returns, lambda x: float(np.quantile(x, level)) if x.size > 1 else _NAN)


def conditional_value_at_risk(returns: pd.Series | pd.DataFrame, level: float = 0.05):
    """Moyenne des rendements inférieurs ou égaux à la VaR historique.

    Un rendement égal à la VaR à 1e-9 près (en relatif) compte dans la queue : avec
    des stops, beaucoup de pertes sont identiques à un arrondi près, et une
    comparaison stricte ferait basculer le résultat d'une observation.
    """

    def fn(x: np.ndarray) -> float:
        if x.size < 2:
            return _NAN
        var = np.quantile(x, level)
        return float(np.mean(x[x <= var + _TIE * abs(var)]))

    return _reduce(returns, fn)


def tail_ratio(returns: pd.Series | pd.DataFrame):
    """``|q95| / |q05|`` ; ``nan`` si q05 est nul."""

    def fn(x: np.ndarray) -> float:
        if x.size < 2:
            return _NAN
        q05 = abs(float(np.quantile(x, 0.05)))
        return abs(float(np.quantile(x, 0.95))) / q05 if q05 > 0 else _NAN

    return _reduce(returns, fn)


def hit_rate(returns: pd.Series | pd.DataFrame):
    """Part des barres gagnantes parmi les barres non nulles."""

    def fn(x: np.ndarray) -> float:
        active = int(np.count_nonzero(x))
        return float(np.count_nonzero(x > 0)) / active if active else _NAN

    return _reduce(returns, fn)


def profit_factor(returns: pd.Series | pd.DataFrame):
    """Somme des gains divisée par la valeur absolue de la somme des pertes."""

    def fn(x: np.ndarray) -> float:
        losses = abs(float(x[x < 0].sum()))
        return float(x[x > 0].sum()) / losses if losses > 0 else _NAN

    return _reduce(returns, fn)


# --------------------------------------------------------------------------- #
# Relatif à un benchmark
# --------------------------------------------------------------------------- #


def beta(returns: pd.Series | pd.DataFrame, benchmark: pd.Series):
    """Bêta ``cov(r, b) / var(b)`` sur l'index commun."""

    def fn(r: np.ndarray, b: np.ndarray) -> float:
        if r.size < 2:
            return _NAN
        var_b = float(np.var(b, ddof=1))
        if var_b <= 1e-24 * max(1.0, float(np.max(np.abs(b))) ** 2) or var_b == 0:
            return _NAN
        return float(np.cov(r, b, ddof=1)[0, 1]) / var_b

    return _reduce_pair(returns, benchmark, fn)


def alpha(returns: pd.Series | pd.DataFrame, benchmark: pd.Series, ppy: float, risk_free=0.0):
    """Alpha de Jensen annualisé (linéaire) : ``ppy * (E[r-rf] - beta * E[b-rf])``."""
    rf = risk_free / ppy

    def fn(r: np.ndarray, b: np.ndarray) -> float:
        if r.size < 2:
            return _NAN
        var_b = float(np.var(b, ddof=1))
        if var_b <= 1e-24 * max(1.0, float(np.max(np.abs(b))) ** 2) or var_b == 0:
            return _NAN
        slope = float(np.cov(r, b, ddof=1)[0, 1]) / var_b
        return ppy * (float(np.mean(r - rf)) - slope * float(np.mean(b - rf)))

    return _reduce_pair(returns, benchmark, fn)


def tracking_error(returns: pd.Series | pd.DataFrame, benchmark: pd.Series, ppy: float):
    """Écart-type annualisé des rendements actifs ``r - b``."""

    def fn(r: np.ndarray, b: np.ndarray) -> float:
        return float(np.std(r - b, ddof=1)) * math.sqrt(ppy) if r.size > 1 else _NAN

    return _reduce_pair(returns, benchmark, fn)


def information_ratio(returns: pd.Series | pd.DataFrame, benchmark: pd.Series, ppy: float):
    """Rendement actif annualisé divisé par la tracking error."""

    def fn(r: np.ndarray, b: np.ndarray) -> float:
        if r.size < 2:
            return _NAN
        active = r - b
        std = float(np.std(active, ddof=1))
        if _flat(active, std):
            return _NAN
        return float(np.mean(active)) / std * math.sqrt(ppy)

    return _reduce_pair(returns, benchmark, fn)


# --------------------------------------------------------------------------- #
# Sharpe probabiliste et dégonflé
# --------------------------------------------------------------------------- #


def probabilistic_sharpe_ratio(
    returns: pd.Series | pd.DataFrame, ppy: float, sr_benchmark: float = 0.0
):
    """Probabilité que le vrai Sharpe dépasse ``sr_benchmark`` (annualisé).

    Bailey & López de Prado (2012), avec SR non annualisé par barre, n observations,
    asymétrie g3 et kurtosis g4 (non excédentaire) :
    ``PSR = Phi((SR - SR*) * sqrt(n - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2))``
    où ``SR* = sr_benchmark / sqrt(ppy)``.
    """
    sr_star = sr_benchmark / math.sqrt(ppy)

    def fn(x: np.ndarray) -> float:
        if x.size < 2:
            return _NAN
        std = float(np.std(x, ddof=1))
        if _flat(x, std):
            return _NAN
        sr = float(np.mean(x)) / std
        g3, excess = _moments(x)
        denom = 1.0 - g3 * sr + (excess + 2.0) / 4.0 * sr**2
        if not denom > 0:
            return _NAN
        z = (sr - sr_star) * math.sqrt(x.size - 1) / math.sqrt(denom)
        return _NORMAL.cdf(z)

    return _reduce(returns, fn)


def minimum_track_record_length(
    returns: pd.Series | pd.DataFrame,
    ppy: float,
    sr_benchmark: float = 0.0,
    confidence: float = 0.95,
):
    """Nombre minimal de barres pour que le PSR atteigne ``confidence``.

    Bailey & López de Prado (2012), inverse du PSR avec les mêmes conventions (Sharpe
    par barre, asymétrie g3, kurtosis g4 non excédentaire, ``SR* = sr_benchmark /
    sqrt(ppy)``) : ``MinTRL = 1 + (1 - g3*SR + (g4 - 1)/4 * SR^2) * (z / (SR - SR*))^2``
    avec ``z = Phi^-1(confidence)``. Les moments sont ceux de la série observée : le PSR
    de la série dépasse ``confidence`` exactement quand sa longueur dépasse ce nombre.
    ``inf`` si le Sharpe observé ne dépasse pas ``SR*`` ; diviser par ``ppy`` donne des
    années.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence doit être dans ]0, 1[")
    sr_star = sr_benchmark / math.sqrt(ppy)
    z = _NORMAL.inv_cdf(confidence)

    def fn(x: np.ndarray) -> float:
        if x.size < 2:
            return _NAN
        std = float(np.std(x, ddof=1))
        if _flat(x, std):
            return _NAN
        sr = float(np.mean(x)) / std
        if not sr > sr_star:
            return math.inf
        g3, excess = _moments(x)
        denom = 1.0 - g3 * sr + (excess + 2.0) / 4.0 * sr**2
        if not denom > 0:
            return _NAN
        return 1.0 + denom * (z / (sr - sr_star)) ** 2

    return _reduce(returns, fn)


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Espérance du maximum de ``n_trials`` Sharpe i.i.d. ``N(0, sr_std^2)``.

    Bailey & López de Prado (2014) :
    ``sr_std * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e)))``, g = Euler-Mascheroni.
    Vaut 0 pour un seul essai.
    """
    if n_trials < 1:
        raise ValueError("n_trials doit être >= 1")
    if n_trials == 1:
        return 0.0
    n = float(n_trials)
    return sr_std * (
        (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n)
        + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n * math.e))
    )


def deflated_sharpe_ratio(
    returns: pd.Series | pd.DataFrame, ppy: float, n_trials: int, sr_std: float
):
    """PSR dont le seuil est le Sharpe maximal attendu après ``n_trials`` essais.

    ``sr_std`` est l'écart-type des Sharpe annualisés observés entre essais.
    """
    return probabilistic_sharpe_ratio(returns, ppy, expected_max_sharpe(n_trials, sr_std))


# --------------------------------------------------------------------------- #
# Synthèses
# --------------------------------------------------------------------------- #


_SUMMARY_KEYS = (
    "total_return",
    "cagr",
    "volatility",
    "sharpe",
    "sortino",
    "calmar",
    "max_drawdown",
    "max_drawdown_duration",
    "skew",
    "excess_kurtosis",
    "var_5",
    "cvar_5",
    "tail_ratio",
    "hit_rate",
    "profit_factor",
    "psr",
    "n_bars",
)
_PAIR_KEYS = ("beta", "alpha", "information_ratio", "tracking_error", "benchmark_total_return")


@njit(cache=True)
def _quantile_select(work, q):  # pragma: no cover - numba
    """Quantile par interpolation linéaire (règle de numpy), par sélection partielle.

    `work` est réordonné sur place ; aucun tri complet n'est nécessaire.
    """
    n = work.size
    pos = q * (n - 1)
    low = int(np.floor(pos))
    if low >= n - 1:
        return np.max(work)
    part = np.partition(work, low)
    a = part[low]
    b = np.min(part[low + 1 :])
    t = pos - low
    return b - (b - a) * (1.0 - t) if t >= 0.5 else a + (b - a) * t


@njit(cache=True)
def _summary_row(x, ppy, risk_free, out):  # pragma: no cover - numba
    """Toutes les métriques de `summary` pour un tableau 1D sans NaN, en quelques passes.

    Mêmes définitions que les fonctions publiques du module, qui restent la référence
    (`tests/evaluation/test_metrics.py` vérifie l'égalité).
    """
    out[:] = np.nan
    n = x.size
    out[16] = n
    if n == 0:
        return
    rf = risk_free / ppy
    growth = 1.0
    peak = 1.0
    low = 0.0
    run = 0
    longest = 0
    total = 0.0
    largest = 0.0
    downside = 0.0
    gains = 0.0
    losses = 0.0
    wins = 0
    active = 0
    for i in range(n):
        v = x[i]
        growth *= 1.0 + v
        peak = max(peak, growth)
        dd = growth / peak - 1.0
        if dd < 0.0:
            run += 1
            longest = max(longest, run)
            low = min(low, dd)
        else:
            run = 0
        total += v
        largest = max(largest, abs(v))
        ex = min(v - rf, 0.0)
        downside += ex * ex
        if v > 0.0:
            gains += v
            wins += 1
            active += 1
        elif v < 0.0:
            losses += v
            active += 1
    out[0] = growth - 1.0
    if low < 0.0:
        out[6] = low
        out[7] = longest
    if active:
        out[13] = wins / active
    if losses < 0.0:
        out[14] = gains / abs(losses)
    if n < 2:
        return
    if growth >= 0.0:
        out[1] = growth ** (ppy / n) - 1.0
    out[5] = out[1] / abs(out[6])

    mean = total / n
    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    for i in range(n):
        d = x[i] - mean
        d2 = d * d
        m2 += d2
        m3 += d2 * d
        m4 += d2 * d2
    std = np.sqrt(m2 / (n - 1))
    root = np.sqrt(ppy)
    out[2] = std * root
    flat = not np.isfinite(std) or std <= 1e-12 * largest
    if not flat:
        out[3] = (mean - rf) / std * root
    down = np.sqrt(downside / n)
    if down > 1e-12 * largest:
        out[4] = (mean - rf) / down * root
    m2 /= n
    skew = np.nan
    kurt = np.nan
    if m2 > 1e-24 * largest * largest:
        skew = (m3 / n) / m2**1.5
        kurt = (m4 / n) / (m2 * m2) - 3.0
    out[8] = skew
    out[9] = kurt

    q05 = _quantile_select(x, 0.05)
    out[10] = q05
    tail = 0.0
    count = 0
    limit = q05 + _TIE * abs(q05)
    for i in range(n):
        if x[i] <= limit:
            tail += x[i]
            count += 1
    out[11] = tail / count if count else np.nan
    if abs(q05) > 0.0:
        out[12] = abs(_quantile_select(x, 0.95)) / abs(q05)

    if not flat:
        sr = mean / std
        denom = 1.0 - skew * sr + (kurt + 2.0) / 4.0 * sr * sr
        if denom > 0.0:
            z = sr * np.sqrt(n - 1) / np.sqrt(denom)
            out[15] = 0.5 * (1.0 + math.erf(z / np.sqrt(2.0)))


@njit(cache=True)
def _pair_row(r, b, ppy, risk_free, out):  # pragma: no cover - numba
    """Bêta, alpha, ratio d'information, tracking error et rendement du benchmark."""
    out[:] = np.nan
    n = r.size
    if n == 0:
        return
    growth = 1.0
    mean_r = 0.0
    mean_b = 0.0
    largest_b = 0.0
    largest_a = 0.0
    for i in range(n):
        growth *= 1.0 + b[i]
        mean_r += r[i]
        mean_b += b[i]
        largest_b = max(largest_b, abs(b[i]))
        largest_a = max(largest_a, abs(r[i] - b[i]))
    out[4] = growth - 1.0
    if n < 2:
        return
    mean_r /= n
    mean_b /= n
    cov = 0.0
    var_b = 0.0
    var_a = 0.0
    mean_a = mean_r - mean_b
    for i in range(n):
        db = b[i] - mean_b
        cov += (r[i] - mean_r) * db
        var_b += db * db
        da = r[i] - b[i] - mean_a
        var_a += da * da
    cov /= n - 1
    var_b /= n - 1
    std_a = np.sqrt(var_a / (n - 1))
    root = np.sqrt(ppy)
    rf = risk_free / ppy
    if var_b > 1e-24 * max(1.0, largest_b * largest_b):
        slope = cov / var_b
        out[0] = slope
        out[1] = ppy * ((mean_r - rf) - slope * (mean_b - rf))
    out[3] = std_a * root
    if np.isfinite(std_a) and std_a > 1e-12 * largest_a:
        out[2] = mean_a / std_a * root


@column_kernel
def _summary_matrix(values, ppy, risk_free):  # pragma: no cover - numba
    """`_summary_row` par colonne, en parallèle ; les NaN de chaque colonne sont écartés."""
    n_bars, n_cols = values.shape
    out = np.empty((n_cols, 17))
    for col in prange(n_cols):
        clean = np.empty(n_bars)
        k = 0
        for i in range(n_bars):
            v = values[i, col]
            if not np.isnan(v):
                clean[k] = v
                k += 1
        _summary_row(clean[:k], ppy, risk_free, out[col])
    return out


@column_kernel
def _pair_matrix(values, bench, ppy, risk_free):  # pragma: no cover - numba
    n_bars, n_cols = values.shape
    out = np.empty((n_cols, 5))
    for col in prange(n_cols):
        r = np.empty(n_bars)
        b = np.empty(n_bars)
        k = 0
        for i in range(n_bars):
            if not np.isnan(values[i, col]) and not np.isnan(bench[i]):
                r[k] = values[i, col]
                b[k] = bench[i]
                k += 1
        _pair_row(r[:k], b[:k], ppy, risk_free, out[col])
    return out


def summary_arrays(
    values: np.ndarray,
    ppy: float,
    benchmark: np.ndarray | None = None,
    risk_free: float = 0.0,
) -> tuple[list[str], np.ndarray]:
    """Métriques de `summary` sur un tableau (barres, colonnes) ; renvoie (noms, valeurs).

    Voie rapide sans pandas, utilisée par le moteur et les balayages. `benchmark` est
    un tableau aligné barre par barre.
    """
    values = np.asfortranarray(values, dtype="float64")
    # une seule colonne : rien à répartir, on évite le lancement des threads
    kernel = _summary_matrix.serial if values.shape[1] == 1 else _summary_matrix
    out = kernel(values, float(ppy), float(risk_free))
    keys = list(_SUMMARY_KEYS)
    if benchmark is not None:
        bench = np.ascontiguousarray(benchmark, dtype="float64")
        out = np.hstack([out, _pair_matrix(values, bench, float(ppy), float(risk_free))])
        keys += list(_PAIR_KEYS)
    return keys, out


def summary(
    returns: pd.Series | pd.DataFrame,
    ppy: float,
    benchmark: pd.Series | None = None,
    risk_free: float = 0.0,
):
    """Tableau de métriques : Series pour une Series, DataFrame (une ligne par colonne)."""
    frame = returns if isinstance(returns, pd.DataFrame) else returns.to_frame()
    bench = None
    if benchmark is not None:
        # seules les barres communes comptent, comme pour chaque métrique relative
        if not frame.index.is_unique or not benchmark.index.is_unique:
            raise ValueError("summary : index dupliqué dans les rendements ou le benchmark")
        bench = benchmark.reindex(frame.index).to_numpy(dtype="float64")
    keys, values = summary_arrays(frame.to_numpy(dtype="float64"), ppy, bench, risk_free)
    if isinstance(returns, pd.DataFrame):
        return pd.DataFrame(values, index=returns.columns, columns=keys)
    return pd.Series(values[0], index=keys, dtype=float)


def trade_stats(trades: pd.DataFrame) -> dict[str, float]:
    """Statistiques sur un tableau de trades (colonnes ``pnl`` et ``return``).

    Gagnant : ``pnl > 0`` ; perdant : ``pnl < 0``. ``avg_win`` et ``avg_loss`` sont les
    rendements moyens de ces groupes, ``payoff_ratio = avg_win / |avg_loss|``,
    ``profit_factor`` est calculé sur le pnl, ``expectancy`` est le pnl moyen.
    ``avg_duration`` vaut NaT sans colonnes ``entry_time`` et ``exit_time``.
    """
    if trades is None or len(trades) == 0:
        return trade_stats_arrays(np.empty(0), np.empty(0))
    out = trade_stats_arrays(
        trades["pnl"].to_numpy(dtype=float), trades["return"].to_numpy(dtype=float)
    )
    if "entry_time" in trades.columns and "exit_time" in trades.columns:
        durations = pd.to_datetime(trades["exit_time"]) - pd.to_datetime(trades["entry_time"])
        out["avg_duration"] = durations.mean()
    return out


def trade_stats_arrays(pnl: np.ndarray, ret: np.ndarray) -> dict:
    """`trade_stats` sur les tableaux de pnl et de rendements, sans pandas ni durée."""
    keys = [
        "win_rate",
        "avg_return",
        "avg_win",
        "avg_loss",
        "payoff_ratio",
        "profit_factor",
        "expectancy",
        "best_return",
        "worst_return",
    ]
    out: dict = {"n_trades": 0, **dict.fromkeys(keys, _NAN), "avg_duration": pd.NaT}
    if len(pnl) == 0:
        return out

    wins, losses = pnl > 0, pnl < 0

    def mean_of(mask: np.ndarray) -> float:
        return float(np.mean(ret[mask])) if mask.any() else _NAN

    avg_win, avg_loss = mean_of(wins), mean_of(losses)
    gross_loss = abs(float(pnl[losses].sum()))
    out.update(
        n_trades=len(pnl),
        win_rate=float(np.mean(wins)),
        avg_return=float(np.nanmean(ret)),
        avg_win=avg_win,
        avg_loss=avg_loss,
        payoff_ratio=avg_win / abs(avg_loss) if losses.any() and avg_loss != 0 else _NAN,
        profit_factor=float(pnl[wins].sum()) / gross_loss if gross_loss > 0 else _NAN,
        expectancy=float(np.nanmean(pnl)),
        best_return=float(np.nanmax(ret)),
        worst_return=float(np.nanmin(ret)),
    )
    return out
