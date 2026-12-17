"""Scan de paires cointégrées (Engle-Granger) avec sélection sur le train uniquement."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .hedge import ols_hedge_ratio
from .stats import half_life, hurst_exponent

_COLUMNS = [
    "y",
    "x",
    "n_train",
    "alpha",
    "beta",
    "pvalue",
    "pvalue_adj",
    "half_life",
    "hurst",
    "corr",
    "spread_mean",
    "spread_std",
    "eligible",
    "reason",
]


@dataclass(frozen=True)
class PairScanConfig:
    """Paramètres du scan. Tout est estimé et sélectionné sur le train."""

    train_frac: float = 0.7
    alpha: float = 0.05  # seuil sur la p-valeur ajustée
    correction: str = "fdr_by"  # méthode statsmodels.multipletests
    min_train_bars: int = 250
    min_abs_corr: float = 0.0  # préfiltre sur la corrélation des rendements log (train)
    min_half_life: float = 1.0
    max_half_life: float = 250.0
    require_positive_beta: bool = True
    max_pairs: int | None = None  # garde les meilleures éligibles après tri


_DEFAULT_CONFIG = PairScanConfig()  # dataclass gelée : défaut partagé sans risque


def train_test_split(prices: pd.DataFrame, train_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coupure chronologique unique : les `int(n·train_frac)` premières barres = train."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac doit être dans ]0, 1[")
    cut = int(len(prices) * train_frac)
    return prices.iloc[:cut], prices.iloc[cut:]


def _validate(prices: pd.DataFrame) -> None:
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices doit avoir un DatetimeIndex")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("l'index doit être trié et sans doublon")
    if prices.columns.has_duplicates:
        raise ValueError("colonnes (symboles) dupliquées")
    values = prices.to_numpy(dtype=float)
    finite = values[~np.isnan(values)]
    if np.isinf(finite).any() or (finite <= 0).any():
        raise ValueError("les prix doivent être finis et > 0 (NaN autorisés)")


def _empty_row(y: str, x: str, corr: float, reason: str, n: int = 0) -> dict:
    row = dict.fromkeys(_COLUMNS, np.nan)
    row.update(y=y, x=x, n_train=n, corr=corr, eligible=False, reason=reason)
    return row


def _fit_pair(y: str, x: str, logp: pd.DataFrame, corr: float, cfg: PairScanConfig) -> dict:
    """OLS + Engle-Granger sur les barres communes du train."""
    from statsmodels.tsa.stattools import coint

    common = logp[[y, x]].dropna()
    n = len(common)
    if n < cfg.min_train_bars:
        return _empty_row(y, x, corr, "insufficient common train bars", n)
    ly, lx = common[y], common[x]
    alpha, beta = ols_hedge_ratio(ly, lx)
    if not np.isfinite(beta):
        return _empty_row(y, x, corr, "degenerate series (constant price)", n)
    resid = ly.to_numpy() - alpha - beta * lx.to_numpy()
    std = float(np.std(resid, ddof=1))
    if std < 1e-9:
        return _empty_row(y, x, corr, "estimation failed: degenerate residual", n)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, pval, _ = coint(ly.to_numpy(), lx.to_numpy(), trend="c", autolag="aic")
    except (ValueError, np.linalg.LinAlgError) as exc:
        return _empty_row(y, x, corr, f"estimation failed: {exc}", n)
    if not (np.isfinite(stat) and np.isfinite(pval)):
        return _empty_row(y, x, corr, "estimation failed: non-finite cointegration test", n)
    ret_corr = float(np.corrcoef(np.diff(ly.to_numpy()), np.diff(lx.to_numpy()))[0, 1])
    row = _empty_row(y, x, corr, "", n)
    row.update(
        alpha=alpha,
        beta=beta,
        pvalue=float(pval),
        half_life=half_life(resid),
        hurst=hurst_exponent(resid, max_lag=min(100, n // 4)),
        corr=ret_corr,
        spread_mean=float(np.mean(resid)),
        spread_std=std,
    )
    return row


def scan_pairs(prices: pd.DataFrame, config: PairScanConfig = _DEFAULT_CONFIG) -> pd.DataFrame:
    """Scanne toutes les paires (y, x) d'une matrice large de closes.

    Orientation fixée ex ante : ordre alphabétique des symboles (y = premier), pour ne
    pas choisir la direction à plus petite p-valeur. Estimation et sélection sur le train
    uniquement. La correction multiple porte sur toutes les paires réellement testées.
    Les paires exclues restent visibles avec leur raison. Les paires écartées par le
    préfiltre de corrélation ne sont pas testées : voir `attrs["n_prefiltered"]`.
    """
    from statsmodels.stats.multitest import multipletests

    _validate(prices)
    train, _ = train_test_split(prices, config.train_frac)
    if len(train) < config.min_train_bars:
        raise ValueError(
            f"train trop court : {len(train)} barres < min_train_bars={config.min_train_bars}"
        )
    logp = np.log(train[sorted(prices.columns)])
    # Préfiltre : une seule matrice de corrélations (rendements log, NaN par paires).
    corr = logp.diff().corr(min_periods=30)
    rows: list[dict] = []
    n_prefiltered = 0
    for y, x in itertools.combinations(logp.columns, 2):
        c = float(corr.loc[y, x])
        if config.min_abs_corr > 0 and not abs(c) >= config.min_abs_corr:
            n_prefiltered += 1
            continue
        rows.append(_fit_pair(str(y), str(x), logp, c, config))

    out = pd.DataFrame(rows, columns=_COLUMNS)
    pvals = out["pvalue"]
    tested = pvals.notna()
    out["pvalue_adj"] = np.nan
    if tested.any():
        _, adj, _, _ = multipletests(
            pvals[tested].to_numpy(), alpha=config.alpha, method=config.correction
        )
        out.loc[tested, "pvalue_adj"] = adj

    # Garde-fous : raisons cumulées pour les paires testées.
    reasons = pd.Series("", index=out.index, dtype=object)
    pre_excluded = out["reason"] != ""
    reasons[pre_excluded] = out.loc[pre_excluded, "reason"]

    def add(mask: pd.Series, text: str) -> None:
        m = mask & tested
        reasons[m] = np.where(reasons[m] == "", text, reasons[m] + "; " + text)

    add(~(out["pvalue_adj"] <= config.alpha), f"pvalue_adj > {config.alpha}")
    if config.require_positive_beta:
        add(~(out["beta"] > 0), "beta <= 0")
    hl = out["half_life"]
    add(hl.isna(), "no mean reversion (half-life undefined)")
    add(
        hl.notna() & ~hl.between(config.min_half_life, config.max_half_life),
        f"half-life outside [{config.min_half_life}, {config.max_half_life}]",
    )
    out["reason"] = reasons
    out["eligible"] = reasons == ""

    out = out.sort_values(
        ["eligible", "pvalue_adj", "y", "x"],
        ascending=[False, True, True, True],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)

    if config.max_pairs is not None:
        over = out["eligible"].cumsum() > config.max_pairs
        out.loc[over & out["eligible"], "reason"] = f"rank > max_pairs={config.max_pairs}"
        out.loc[over & out["eligible"], "eligible"] = False

    out["eligible"] = out["eligible"].astype(bool)
    out.attrs = {
        "train_end": train.index[-1],
        "n_tested": int(tested.sum()),
        "n_prefiltered": n_prefiltered,
    }
    return out
