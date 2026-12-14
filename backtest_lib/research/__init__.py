"""Recherche de paires : statistiques, ratios de couverture et scan de cointégration.

statsmodels (groupe uv `research`) n'est importé que dans les fonctions qui en ont besoin.
"""

from __future__ import annotations

from .hedge import kalman_hedge_ratio, ols_hedge_ratio, rolling_hedge_ratio, spread
from .pairs import PairScanConfig, scan_pairs, train_test_split
from .stats import adf_pvalue, half_life, hurst_exponent, variance_ratio, zscore

__all__ = [
    "PairScanConfig",
    "adf_pvalue",
    "half_life",
    "hurst_exponent",
    "kalman_hedge_ratio",
    "ols_hedge_ratio",
    "rolling_hedge_ratio",
    "scan_pairs",
    "spread",
    "train_test_split",
    "variance_ratio",
    "zscore",
]
