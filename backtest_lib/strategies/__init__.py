"""Stratégies vectorisées fournies avec la bibliothèque.

`PortfolioStrategy` (module `backtest_lib.portfolio`) est une enveloppe : elle prend une
stratégie de base du registre et lui applique une construction de portefeuille.
"""

from __future__ import annotations

from ..portfolio import PortfolioStrategy
from .mean_reversion import BollingerRocReversion, LeadSpreadReversion, ZScoreReversion
from .momentum import CrossSectionalMomentum, MovingAverageCross
from .pairs import PairsSpread

REGISTRY = {
    cls.__name__: cls
    for cls in (
        BollingerRocReversion,
        CrossSectionalMomentum,
        LeadSpreadReversion,
        MovingAverageCross,
        PairsSpread,
        PortfolioStrategy,
        ZScoreReversion,
    )
}

__all__ = [
    "REGISTRY",
    "BollingerRocReversion",
    "CrossSectionalMomentum",
    "LeadSpreadReversion",
    "MovingAverageCross",
    "PairsSpread",
    "PortfolioStrategy",
    "ZScoreReversion",
]
