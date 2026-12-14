"""Stratégies vectorisées fournies avec la bibliothèque."""

from __future__ import annotations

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
    "ZScoreReversion",
]
