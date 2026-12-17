"""Construction de portefeuille : transformations de poids causales et stratégie enveloppe.

Les fonctions de ce module prennent des poids TENUS (barres x actifs, fraction du
capital, 0 = pas de position ; `held_weights` convertit une sortie `Weights` dont les
NaN veulent dire « garder ») et renvoient des poids de même forme. Chacune est causale :
la ligne `t` ne dépend que des rendements et des poids d'indice <= `t`, et rien n'est
décalé : le délai d'exécution reste l'affaire du moteur. Tronquer les entrées à `k`
barres laisse donc les `k` premières lignes de la sortie inchangées.

Estimation du risque (`asset_volatility`, `portfolio_volatility`, `target_volatility`,
`inverse_volatility`) : rendements simples close à close sur la clôture reportée
(`asset_returns`), moments NON centrés (moyenne supposée nulle, usage courant à
l'échelle de la barre) :

- `method="ewma"` : moyenne exponentielle de r_i r_j, alpha = 2 / (window + 1),
  amorcée sur la première observation, valide après `window` observations (même
  récurrence que `indicators.ema`, dont la diagonale est exactement `ema(r², window)`) ;
- `method="rolling"` : moyenne de r_i r_j sur les `window` dernières barres, valide
  si la fenêtre est pleine et sans trou (diagonale = `rolling_mean(r², window)`).

`covariance="full"` utilise la matrice complète (noyau compilé, O(barres x actifs²)) ;
`covariance="diagonal"` ignore les corrélations : approximation rapide qui surestime le
risque d'un livre couvert (long/short corrélés) et sous-estime celui d'un livre
concentré sur des actifs corrélés entre eux.

Règle commune des valeurs absentes : un actif dont le risque (ou le bêta) n'est pas
encore estimable à `t` (historique insuffisant, actif pas encore coté) reçoit un poids
nul à `t` dans les transformations qui en ont besoin. Un trou de cotation ne casse
pas l'estimation (rendement nul sur la barre manquante, clôture reportée) ; un actif
qui ne cote plus garde un rendement nul et sa volatilité estimée décroît : c'est à la
stratégie de base de ne plus le tenir.

`PortfolioStrategy` applique ces briques à n'importe quelle stratégie à signaux ou à
poids, sans la recoder (voir sa docstring pour l'ordre des étapes).

Levier (constaté, le moteur n'est pas modifié ici) : le noyau rapide simule les
`Weights` dans un compte partagé au cash, sans plafond d'exposition brute. Les ventes
passent d'abord, puis les achats dans la limite du cash, du plus petit au plus gros, le
dernier partiellement. Un livre long au-delà de 1 est donc rogné et déformé (des
actifs restent sans position) ; un livre long/short, lui, finance ses achats avec le
produit de ses ventes à découvert et peut dépasser 1 sans contrôle. Pour simuler un
ciblage de volatilité avec levier, régler `BacktestConfig(leverage=L)` : toute valeur
différente de 1 fait passer la simulation par le moteur d'ordres (`order_engine`), qui
plafonne l'exposition brute à `L` fois le capital. Prendre `L` nettement au-dessus de
`max_leverage` / `max_gross` : au plafond, les ordres qui le franchiraient ne sont pas
servis et le livre perd sa couverture (jambe vendeuse absente).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from . import indicators as ind
from .data import MarketData
from .evaluation.metrics import periods_per_year
from .evaluation.sweep import _own_parallel_kernels
from .strategy import Signals, Strategy, Weights

RISK_METHODS = ("ewma", "rolling")
COVARIANCES = ("full", "diagonal")
ASSET_WEIGHTINGS = ("none", "inverse_vol")
NEUTRALS = ("none", "dollar", "beta")
BETA_HEDGES = ("projection", "reference")
NEUTRAL_UNIVERSES = ("all", "held")
REBALANCES = ("base", "every_bar")

# préfixe des paramètres de la stratégie de base dans `params()` / `replace()`
BASE_PREFIX = "base__"


# --------------------------------------------------------------------------- #
# Noyaux compilés (série, sans GIL : sûrs dans les threads d'un balayage)
# --------------------------------------------------------------------------- #


@njit(cache=True, nogil=True)
def _portfolio_variance(returns, weights, window, ewma):  # pragma: no cover - numba
    """Variance ex ante w_t' Σ_t w_t, Σ_t = moments non centrés des rendements <= t.

    `weights` doit être nul pour tout actif dont la variance n'est pas estimable à `t`
    (l'appelant s'en charge) : seuls les couples d'actifs pondérés sont lus.
    EWMA : chaque couple est mis à jour quand ses deux rendements sont finis, amorcé
    sur sa première observation jointe. Fenêtre : somme glissante des produits, couples
    complets seulement (un actif estimable n'a aucun trou dans sa fenêtre).
    """
    n, m = returns.shape
    out = np.zeros(n)
    acc = np.zeros((m, m))
    seen = np.zeros((m, m), dtype=np.int64)
    alpha = 2.0 / (window + 1.0)
    keep = 1.0 - alpha
    norm = 1.0 if ewma else 1.0 / window
    for t in range(n):
        for i in range(m):
            ri = returns[t, i]
            if np.isnan(ri):
                continue
            for j in range(i, m):
                rj = returns[t, j]
                if np.isnan(rj):
                    continue
                if ewma:
                    if seen[i, j] == 0:
                        acc[i, j] = ri * rj
                    else:
                        acc[i, j] = keep * acc[i, j] + alpha * ri * rj
                else:
                    acc[i, j] += ri * rj
                seen[i, j] += 1
        if not ewma and t >= window:
            old = t - window
            for i in range(m):
                ri = returns[old, i]
                if np.isnan(ri):
                    continue
                for j in range(i, m):
                    rj = returns[old, j]
                    if np.isnan(rj):
                        continue
                    acc[i, j] -= ri * rj
                    seen[i, j] -= 1
        q = 0.0
        for i in range(m):
            wi = weights[t, i]
            if wi == 0.0:
                continue
            q += wi * wi * max(acc[i, i], 0.0) * norm
            for j in range(i + 1, m):
                wj = weights[t, j]
                if wj == 0.0:
                    continue
                q += 2.0 * wi * wj * acc[i, j] * norm
        out[t] = max(q, 0.0)
    return out


@njit(cache=True, nogil=True)
def _sticky_scale(raw, cap, band):  # pragma: no cover - numba
    """Facteur de levier avec bande de non-transaction, plafonné barre par barre.

    Le facteur retenu ne suit `raw` que s'il s'en écarte de plus de `band` en relatif ;
    NaN dans `raw` (livre vide) conserve le facteur retenu. Le plafond `cap` s'applique
    toujours, après la bande.
    """
    n = raw.shape[0]
    out = np.zeros(n)
    held = np.nan
    for t in range(n):
        r = raw[t]
        if not np.isnan(r) and (
            np.isnan(held) or held == 0.0 or r == 0.0 or abs(r / held - 1.0) > band
        ):
            held = r
        if np.isnan(held) or np.isnan(cap[t]):
            out[t] = 0.0
        else:
            out[t] = min(held, cap[t])
    return out


# --------------------------------------------------------------------------- #
# Entrées et vérifications
# --------------------------------------------------------------------------- #


def _check_choice(value: str, name: str, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{name} doit être dans {choices} (reçu : {value!r})")
    return value


def _check_window(value: Any, name: str = "window") -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 2:
        raise ValueError(f"{name} doit être un entier >= 2 (reçu : {value!r})")
    return int(value)


def _check_positive(value: Any, name: str, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} doit être un nombre (reçu : {value!r})") from None
    ok = number >= 0 if allow_zero else number > 0
    if not (math.isfinite(number) and ok):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} doit être fini et {bound} (reçu : {value!r})")
    return number


def _frame(weights: pd.DataFrame, name: str = "weights") -> pd.DataFrame:
    if not isinstance(weights, pd.DataFrame):
        raise TypeError(f"{name} doit être un pd.DataFrame, pas {type(weights).__name__}")
    return weights.astype("float64").fillna(0.0)


def _check_aligned(weights: pd.DataFrame, returns: pd.DataFrame) -> None:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns doit être un pd.DataFrame, pas {type(returns).__name__}")
    if not (weights.index.equals(returns.index) and weights.columns.equals(returns.columns)):
        raise ValueError("weights et returns doivent avoir les mêmes index et colonnes")


def _matrix(frame: pd.DataFrame) -> np.ndarray:
    return np.ascontiguousarray(frame.to_numpy(dtype="float64"))


# --------------------------------------------------------------------------- #
# Poids tenus, rendements, risque
# --------------------------------------------------------------------------- #


def held_weights(weights: pd.DataFrame) -> pd.DataFrame:
    """Poids tenus d'une sortie `Weights` : dernière consigne reportée, 0 avant la première.

    Dans `Weights`, NaN veut dire « garder la position » : c'est la dernière consigne
    qui reste visée (le moteur ne rééquilibre pas des poids inchangés).
    """
    if not isinstance(weights, pd.DataFrame):
        raise TypeError(f"weights doit être un pd.DataFrame, pas {type(weights).__name__}")
    return weights.astype("float64").ffill().fillna(0.0)


def signals_to_weights(signals: Signals, size: float | None = None) -> pd.DataFrame:
    """Poids tenus d'une sortie `Signals` : position implicite (+1 / 0 / -1) x `size`.

    `size` par défaut : 1 / nombre de colonnes, fixé d'avance (le moteur, lui, divise
    par le nombre d'actifs qui reçoivent au moins un signal sur tout l'échantillon,
    ce qui dépend du futur).
    """
    positions = signals.positions()
    if size is None:
        size = 1.0 / max(positions.shape[1], 1)
    size = _check_positive(size, "size")
    return positions.astype("float64") * size


def asset_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Rendements simples close à close sur la clôture reportée (NaN avant la cotation).

    Une barre sans cotation donne un rendement nul, la suivante le mouvement cumulé :
    un trou n'interrompt pas les fenêtres d'estimation.
    """
    if not isinstance(close, pd.DataFrame):
        raise TypeError(f"close doit être un pd.DataFrame, pas {type(close).__name__}")
    return ind.returns(close.astype("float64").ffill())


def _asset_variance(returns: pd.DataFrame, window: int, method: str) -> pd.DataFrame:
    squared = returns * returns
    if method == "ewma":
        return ind.ema(squared, window)
    return ind.rolling_mean(squared, window)


def asset_volatility(
    returns: pd.DataFrame,
    window: int = 168,
    method: str = "ewma",
    *,
    periods_per_year: float | None = None,
) -> pd.DataFrame:
    """Volatilité ex ante par actif (moment non centré, voir le module) ; NaN si non estimable.

    Par barre, ou annualisée avec `periods_per_year`.
    """
    window = _check_window(window)
    _check_choice(method, "method", RISK_METHODS)
    vol = np.sqrt(_asset_variance(returns.astype("float64"), window, method).clip(lower=0.0))
    if periods_per_year is not None:
        vol = vol * math.sqrt(_check_positive(periods_per_year, "periods_per_year"))
    return vol


def _risk_ready(
    weights: pd.DataFrame, returns: pd.DataFrame, window: int, method: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Variances par actif, et poids mis à zéro là où la variance n'est pas estimable."""
    var = _asset_variance(returns, window, method)
    return weights.where(var.notna(), 0.0), var


def _portfolio_vol(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    var: pd.DataFrame,
    window: int,
    method: str,
    covariance: str,
) -> np.ndarray:
    """Volatilité ex ante par barre de poids déjà nuls hors du périmètre estimable."""
    w = _matrix(weights)
    if covariance == "diagonal":
        v = var.to_numpy(dtype="float64")
        q = np.where(w != 0.0, w * w * np.where(np.isnan(v), 0.0, v), 0.0).sum(axis=1)
        return np.sqrt(np.maximum(q, 0.0))
    return np.sqrt(_portfolio_variance(_matrix(returns), w, window, method == "ewma"))


def portfolio_volatility(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    window: int = 168,
    method: str = "ewma",
    covariance: str = "full",
    *,
    periods_per_year: float | None = None,
) -> pd.Series:
    """Volatilité ex ante du portefeuille sqrt(w_t' Σ_t w_t), Σ_t estimée sur les rendements <= t.

    Les actifs non estimables à `t` sont comptés à poids nul. Par barre, ou annualisée
    avec `periods_per_year`.
    """
    weights = _frame(weights)
    _check_aligned(weights, returns)
    window = _check_window(window)
    _check_choice(method, "method", RISK_METHODS)
    _check_choice(covariance, "covariance", COVARIANCES)
    returns = returns.astype("float64")
    weights, var = _risk_ready(weights, returns, window, method)
    vol = _portfolio_vol(weights, returns, var, window, method, covariance)
    if periods_per_year is not None:
        vol = vol * math.sqrt(_check_positive(periods_per_year, "periods_per_year"))
    return pd.Series(vol, index=weights.index, name="ex_ante_vol")


def _target_volatility(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    target: float,
    window: int,
    method: str,
    covariance: str,
    max_leverage: float,
    band: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Poids ciblés, facteur appliqué et volatilité ex ante (par barre) avant ciblage."""
    weights, var = _risk_ready(weights, returns.astype("float64"), window, method)
    vol = _portfolio_vol(weights, returns.astype("float64"), var, window, method, covariance)
    gross = np.abs(_matrix(weights)).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap = np.where(gross > 0.0, max_leverage / gross, np.nan)
        raw = np.where(gross > 0.0, np.minimum(target / vol, cap), np.nan)
    scale = _sticky_scale(raw, cap, float(band))
    return weights.mul(scale, axis=0), scale, vol


def target_volatility(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    target: float,
    *,
    window: int = 168,
    method: str = "ewma",
    covariance: str = "full",
    max_leverage: float = 1.0,
    band: float = 0.0,
    periods_per_year: float | None = None,
) -> pd.DataFrame:
    """Met chaque ligne à l'échelle pour que la volatilité ex ante vaille `target`.

    Facteur s_t = target / vol_t, plafonné pour que l'exposition brute ne dépasse pas
    `max_leverage`. `band` > 0 : le facteur n'est révisé que s'il s'écarte de plus de
    `band` (relatif) du dernier facteur retenu, pour limiter la rotation ; le plafond
    reste respecté à chaque barre. `target` est par barre, ou annualisé si
    `periods_per_year` est donné. Livre de volatilité nulle : facteur au plafond.
    Les actifs non estimables à `t` reçoivent un poids nul.
    """
    weights = _frame(weights)
    _check_aligned(weights, returns)
    target = _check_positive(target, "target")
    if periods_per_year is not None:
        target /= math.sqrt(_check_positive(periods_per_year, "periods_per_year"))
    out, _, _ = _target_volatility(
        weights,
        returns,
        target,
        _check_window(window),
        _check_choice(method, "method", RISK_METHODS),
        _check_choice(covariance, "covariance", COVARIANCES),
        _check_positive(max_leverage, "max_leverage"),
        _check_positive(band, "band", allow_zero=True),
    )
    return out


def inverse_volatility(
    returns: pd.DataFrame,
    window: int = 168,
    method: str = "ewma",
    *,
    weights: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pondération en inverse de la volatilité de chaque actif.

    Sans `weights` : portefeuille long, w_i proportionnel à 1 / vol_i, somme 1 sur les
    actifs estimables (parité de risque naïve : contributions égales si les
    corrélations sont égales). Avec `weights` : chaque poids est divisé par la
    volatilité de son actif, signe conservé, puis la ligne est remise à son exposition
    brute d'origine (on redistribue le risque sans changer l'exposition). Actif non
    estimable ou de volatilité nulle : poids nul.
    """
    window = _check_window(window)
    _check_choice(method, "method", RISK_METHODS)
    returns = returns.astype("float64")
    vol = np.sqrt(_asset_variance(returns, window, method).clip(lower=0.0))
    usable = vol.notna() & (vol > 0)
    if weights is None:
        base = pd.DataFrame(1.0, index=returns.index, columns=returns.columns)
        gross = pd.Series(1.0, index=returns.index)
    else:
        base = _frame(weights)
        _check_aligned(base, returns)
        gross = base.abs().sum(axis=1)
    raw = (base / vol.where(usable)).where(usable, 0.0)
    total = raw.abs().sum(axis=1)
    factor = (gross / total.where(total > 0)).fillna(0.0)
    return raw.mul(factor, axis=0)


# --------------------------------------------------------------------------- #
# Neutralité
# --------------------------------------------------------------------------- #


def _universe(weights: pd.DataFrame, universe: pd.DataFrame | None) -> np.ndarray:
    if universe is None:
        return np.ones(weights.shape, dtype=bool)
    if not (universe.index.equals(weights.index) and universe.columns.equals(weights.columns)):
        raise ValueError("universe doit avoir les mêmes index et colonnes que weights")
    return universe.fillna(False).to_numpy(dtype=bool)


def _project_out(w: np.ndarray, loading: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Projection orthogonale de chaque ligne sur {x : x . loading = 0}, sur `eligible`.

    Hors de `eligible` le poids est nul ; une ligne sans charge exploitable devient nulle.
    """
    w = np.where(eligible, w, 0.0)
    b = np.where(eligible, loading, 0.0)
    exposure = (w * b).sum(axis=1)
    norm = (b * b).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(norm > 0.0, exposure / norm, np.nan)
    out = w - k[:, None] * b
    return np.where(np.isnan(k)[:, None], 0.0, out)


def dollar_neutral(weights: pd.DataFrame, universe: pd.DataFrame | None = None) -> pd.DataFrame:
    """Neutralité en dollars : retire de chaque ligne sa moyenne sur `universe`.

    C'est le plus petit changement (au sens des moindres carrés) qui annule la somme
    des poids. `universe` (booléens, défaut : tous les actifs) délimite les actifs qui
    portent la couverture ; hors univers le poids devient nul. Un univers vide à `t`
    donne une ligne nulle.
    """
    weights = _frame(weights)
    eligible = _universe(weights, universe)
    out = _project_out(_matrix(weights), np.ones(weights.shape), eligible)
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def asset_betas(
    returns: pd.DataFrame, window: int = 168, market: pd.Series | None = None
) -> pd.DataFrame:
    """Bêtas glissants causaux de chaque actif sur `market` (`indicators.rolling_beta`).

    `market` par défaut : rendement moyen, à chaque barre, des actifs cotés (univers
    équipondéré). NaN tant que la fenêtre n'est pas pleine.
    """
    window = _check_window(window)
    returns = returns.astype("float64")
    if market is None:
        market = returns.mean(axis=1, skipna=True)
    elif not market.index.equals(returns.index):
        raise ValueError("market doit avoir le même index que returns")
    return ind.rolling_beta(returns, market.astype("float64"), window)


def beta_neutral(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    window: int = 168,
    *,
    market: pd.Series | None = None,
    hedge: str | None = None,
    universe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Neutralité au bêta ex ante : sum_i w_i beta_i = 0 à chaque barre.

    Bêtas de `asset_betas` (fenêtre glissante, `market` par défaut équipondéré).
    Sans `hedge` : projection, le plus petit changement des poids qui annule le bêta,
    portée par les actifs de `universe` dont le bêta est connu ; les autres reçoivent
    un poids nul. Avec `hedge` (nom d'une colonne de `weights`, typiquement l'actif de
    référence) : seul cet actif est ajusté, de -bêta / bêta_hedge ; les actifs sans
    bêta connu sont mis à zéro et une ligne dont la couverture n'a pas de bêta
    exploitable devient nulle.
    """
    weights = _frame(weights)
    _check_aligned(weights, returns)
    beta = asset_betas(returns, window, market).to_numpy(dtype="float64")
    known = ~np.isnan(beta)
    w = _matrix(weights)
    if hedge is None:
        eligible = _universe(weights, universe) & known
        out = _project_out(w, beta, eligible)
    else:
        if hedge not in weights.columns:
            raise KeyError(f"Actif de couverture {hedge!r} absent des poids")
        col = weights.columns.get_loc(hedge)
        w = np.where(known, w, 0.0)
        b = np.where(known, beta, 0.0)
        exposure = (w * b).sum(axis=1)
        own = b[:, col]
        usable = known[:, col] & (own != 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            w[:, col] -= np.where(usable, exposure / own, 0.0)
        out = np.where(usable[:, None], w, 0.0)
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


# --------------------------------------------------------------------------- #
# Plafonds et lissage
# --------------------------------------------------------------------------- #


def cap_weights(weights: pd.DataFrame, max_weight: float) -> pd.DataFrame:
    """Plafond par actif : chaque poids est écrêté à [-max_weight, max_weight]."""
    cap = _check_positive(max_weight, "max_weight")
    return _frame(weights).clip(lower=-cap, upper=cap)


def cap_gross(weights: pd.DataFrame, max_gross: float) -> pd.DataFrame:
    """Plafond d'exposition brute : une ligne dont sum |w| dépasse `max_gross` est réduite
    proportionnellement (les rapports entre poids, donc la neutralité, sont conservés)."""
    cap = _check_positive(max_gross, "max_gross")
    weights = _frame(weights)
    gross = weights.abs().sum(axis=1)
    factor = (cap / gross.where(gross > cap)).fillna(1.0)
    return weights.mul(factor, axis=0)


def cap_net(weights: pd.DataFrame, max_net: float) -> pd.DataFrame:
    """Plafond d'exposition nette : si |sum w| dépasse `max_net`, le côté dominant (les
    longs si le net est positif, les shorts sinon) est réduit jusqu'à |sum w| = max_net.

    Aucun poids ne grossit : les plafonds par actif et brut restent respectés.
    """
    cap = _check_positive(max_net, "max_net", allow_zero=True)
    weights = _frame(weights)
    w = _matrix(weights)
    longs = np.where(w > 0.0, w, 0.0).sum(axis=1)
    shorts = np.where(w < 0.0, -w, 0.0).sum(axis=1)
    net = longs - shorts
    with np.errstate(divide="ignore", invalid="ignore"):
        long_factor = np.where(net > cap, (shorts + cap) / longs, 1.0)
        short_factor = np.where(net < -cap, (longs + cap) / shorts, 1.0)
    out = np.where(w > 0.0, w * long_factor[:, None], w * short_factor[:, None])
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def smooth_weights(weights: pd.DataFrame, window: int) -> pd.DataFrame:
    """Lissage exponentiel des poids (`indicators.ema`), pour réduire la rotation.

    Les `window - 1` premières barres valent 0 (pas assez d'observations). Linéaire :
    une combinaison de livres neutres reste neutre.
    """
    window = _check_window(window)
    return ind.ema(_frame(weights), window).fillna(0.0)


# --------------------------------------------------------------------------- #
# Stratégie enveloppe
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PortfolioStrategy(Strategy):
    """Applique une construction de portefeuille à une stratégie de base, sans la recoder.

    Étapes, dans cet ordre, à chaque barre (toutes causales) :

    1. poids tenus de la base : `Signals` -> position x `signal_size` (défaut
       1 / nombre d'actifs négociés) ; `Weights` -> dernière consigne reportée. Les
       symboles non négociés et les actifs pas encore cotés sont à 0 ;
    2. `asset_weighting="inverse_vol"` : chaque poids divisé par la volatilité de son
       actif, exposition brute de la ligne conservée ;
    3. `neutral` : `"dollar"` (somme nulle) ou `"beta"` (bêta ex ante nul, bêtas
       glissants sur `risk_window` barres par rapport à `beta_reference`, ou à
       l'univers équipondéré des actifs négociés) ; `beta_hedge="projection"` répartit
       la couverture, `"reference"` la porte sur `beta_reference` (qui doit être
       négocié). `neutral_universe="held"` limite la couverture aux actifs tenus ;
    4. `target_vol` (annualisée selon `calendar`) : livre mis à l'échelle de la
       volatilité ex ante (`covariance`, `risk_method`, `risk_window`), exposition
       brute plafonnée à `max_leverage`, bande `vol_band` sur le facteur ;
    5. `smooth` > 0 : lissage exponentiel des poids sur `smooth` barres ;
    6. plafonds durs : `max_weight` par actif, puis `max_net`, puis `max_gross` ;
       chacun ne fait que réduire des poids, les trois sont donc respectés ensemble.
       Ils peuvent rompre la neutralité (plafond par actif, plafond net) et laisser
       la volatilité sous la cible ;
    7. `rebalance="base"` : la consigne n'est émise qu'aux barres où la base en émet
       une (au moins une valeur non NaN pour `Weights`, un changement de position
       pour `Signals`), NaN ailleurs (le moteur garde alors la position) ;
       `"every_bar"` : consigne à chaque barre (coûteux en frais avec un ciblage de
       volatilité : voir `vol_band` et `BacktestConfig.rebalance_tolerance`).

    Les plafonds et la neutralité portent sur les consignes émises, pas sur les poids
    qui dérivent avec les prix entre deux consignes.

    Paramètres de la base : `params()` les expose préfixés par `base__`
    (`base__lookback`), et `replace(base__lookback=48)` les modifie : un balayage
    (`run_sweep`, `walk_forward`, grille TOML) peut ainsi viser base et construction.

    Levier : au-delà d'une exposition brute de 1, régler `BacktestConfig(leverage=...)`
    (voir la docstring du module), sinon le noyau rapide rogne les achats faute de cash.
    """

    base: Strategy
    signal_size: float | None = None
    risk_window: int = 168
    risk_method: str = "ewma"
    covariance: str = "full"
    asset_weighting: str = "none"
    neutral: str = "none"
    beta_reference: str | None = None
    beta_hedge: str = "projection"
    neutral_universe: str = "all"
    target_vol: float | None = None
    max_leverage: float = 1.0
    vol_band: float = 0.0
    smooth: int = 0
    max_weight: float | None = None
    max_net: float | None = None
    max_gross: float | None = None
    rebalance: str = "base"
    calendar: str = "crypto"

    def __post_init__(self) -> None:
        if not isinstance(self.base, Strategy):
            raise TypeError(f"base doit être une Strategy, pas {type(self.base).__name__}")
        _check_window(self.risk_window, "risk_window")
        _check_choice(self.risk_method, "risk_method", RISK_METHODS)
        _check_choice(self.covariance, "covariance", COVARIANCES)
        _check_choice(self.asset_weighting, "asset_weighting", ASSET_WEIGHTINGS)
        _check_choice(self.neutral, "neutral", NEUTRALS)
        _check_choice(self.beta_hedge, "beta_hedge", BETA_HEDGES)
        _check_choice(self.neutral_universe, "neutral_universe", NEUTRAL_UNIVERSES)
        _check_choice(self.rebalance, "rebalance", REBALANCES)
        _check_choice(self.calendar, "calendar", ("crypto", "equity"))
        if self.beta_hedge == "reference" and self.beta_reference is None:
            raise ValueError('beta_hedge="reference" demande un beta_reference')
        if self.signal_size is not None:
            _check_positive(self.signal_size, "signal_size")
        if self.target_vol is not None:
            _check_positive(self.target_vol, "target_vol")
        _check_positive(self.max_leverage, "max_leverage")
        _check_positive(self.vol_band, "vol_band", allow_zero=True)
        if self.smooth != 0:
            _check_window(self.smooth, "smooth")
        for name in ("max_weight", "max_gross"):
            if getattr(self, name) is not None:
                _check_positive(getattr(self, name), name)
        if self.max_net is not None:
            _check_positive(self.max_net, "max_net", allow_zero=True)

    # ------------------------------------------------------- contrat Strategy
    @property
    def name(self) -> str:
        return f"Portfolio-{self.base.name}"

    @property
    def thread_safe(self) -> bool:  # type: ignore[override]
        # les noyaux de ce module sont série ; le risque vient de la base seule
        return bool(self.base.thread_safe) and not _own_parallel_kernels(self.base)

    @property
    def uses_risk(self) -> bool:
        """Vrai si une étape estime un risque (fenêtre `risk_window` à remplir)."""
        return (
            self.asset_weighting != "none" or self.neutral == "beta" or self.target_vol is not None
        )

    @property
    def warmup(self) -> int:
        warmup = int(self.base.warmup)
        if self.uses_risk:
            # un rendement demande une barre de plus que la fenêtre
            warmup = max(warmup, self.risk_window + 1)
        return warmup + int(self.smooth)

    def untraded_symbols(self) -> list[str]:
        return list(self.base.untraded_symbols())

    def params(self) -> dict[str, Any]:
        out: dict[str, Any] = {"base": self.base.name}
        out.update({f"{BASE_PREFIX}{k}": v for k, v in self.base.params().items()})
        for f in dataclasses.fields(self):
            if f.name != "base":
                out[f.name] = getattr(self, f.name)
        return out

    def replace(self, **changes: Any) -> PortfolioStrategy:
        """Copie modifiée ; les clés `base__<nom>` sont transmises à `base.replace`."""
        base_changes = {
            key[len(BASE_PREFIX) :]: value
            for key, value in changes.items()
            if key.startswith(BASE_PREFIX)
        }
        own = {k: v for k, v in changes.items() if not k.startswith(BASE_PREFIX)}
        unknown = set(own) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise KeyError(f"Paramètres inconnus pour {self.name} : {sorted(unknown)}")
        if base_changes:
            own["base"] = own.get("base", self.base).replace(**base_changes)
        return dataclasses.replace(self, **own)

    # ------------------------------------------------------------ génération
    def generate(self, data: MarketData) -> Weights:
        output = self.base.generate(data)
        columns = data.close.columns
        untraded = set(self.base.untraded_symbols())
        traded = [s for s in columns if s not in untraded]
        if not traded:
            raise ValueError("Aucun actif négocié : rien à construire")
        if self.beta_hedge == "reference" and self.beta_reference not in traded:
            raise KeyError(f"beta_reference {self.beta_reference!r} doit être un actif négocié")
        if self.beta_reference is not None and self.beta_reference not in columns:
            raise KeyError(f"beta_reference {self.beta_reference!r} absent du panel")

        if isinstance(output, Signals):
            size = self.signal_size if self.signal_size is not None else 1.0 / len(traded)
            held = signals_to_weights(output, size)
            held = held.reindex(index=data.index, columns=columns).fillna(0.0)
            events = held.ne(held.shift(1, fill_value=0.0)).any(axis=1)
        elif isinstance(output, Weights):
            raw = output.weights.reindex(index=data.index, columns=columns)
            events = raw.notna().any(axis=1)
            held = held_weights(raw)
        else:
            raise TypeError(
                f"{self.name} construit des poids à partir de Signals ou de Weights,"
                f" pas de {type(output).__name__}"
            )
        listed = data.close.ffill().notna()
        held = held.where(listed, 0.0)
        returns_all = asset_returns(data.close)
        returns = returns_all[traded]
        w = held[traded]
        indicators: dict[str, pd.DataFrame] = dict(output.indicators)
        indicators["base_weights"] = held

        if self.asset_weighting == "inverse_vol":
            w = inverse_volatility(returns, self.risk_window, self.risk_method, weights=w)
        if self.neutral != "none":
            universe = listed[traded].copy()
            if self.neutral_universe == "held":
                universe = universe & (w != 0.0)
            if self.neutral == "dollar":
                w = dollar_neutral(w, universe)
            else:
                market = None if self.beta_reference is None else returns_all[self.beta_reference]
                hedge = self.beta_reference if self.beta_hedge == "reference" else None
                if hedge is not None:
                    universe[hedge] = True
                w = beta_neutral(
                    w, returns, self.risk_window, market=market, hedge=hedge, universe=universe
                )
        if self.target_vol is not None:
            ppy = periods_per_year(data.timeframe, self.calendar)
            w, scale, vol = _target_volatility(
                w,
                returns,
                self.target_vol / math.sqrt(ppy),
                self.risk_window,
                self.risk_method,
                self.covariance,
                self.max_leverage,
                self.vol_band,
            )
            indicators["ex_ante_vol"] = pd.DataFrame(
                {"portfolio": vol * math.sqrt(ppy)}, index=data.index
            )
            indicators["vol_scale"] = pd.DataFrame({"portfolio": scale}, index=data.index)
        if self.smooth:
            w = smooth_weights(w, self.smooth)
        if self.max_weight is not None:
            w = cap_weights(w, self.max_weight)
        if self.max_net is not None:
            w = cap_net(w, self.max_net)
        if self.max_gross is not None:
            w = cap_gross(w, self.max_gross)

        weights = w.reindex(columns=columns, fill_value=0.0)
        if self.rebalance == "base":
            weights = weights.where(events, axis=0)
        return Weights(weights, indicators=indicators)
