"""Stratégies de tendance et de momentum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import MarketData
from ..indicators import sma
from ..strategy import Signals, Strategy, Weights, frame_like


@dataclass(frozen=True)
class MovingAverageCross(Strategy):
    """Croisement de moyennes mobiles : long quand la rapide passe au-dessus de la lente."""

    fast: int = 20
    slow: int = 50

    def __post_init__(self) -> None:
        if self.fast >= self.slow:
            raise ValueError("fast doit être < slow")

    @property
    def warmup(self) -> int:
        return self.slow + 1

    def generate(self, data: MarketData) -> Signals:
        fast = sma(data.close, self.fast)
        slow = sma(data.close, self.slow)
        slow_values = slow.to_numpy()
        above = fast.to_numpy() > slow_values
        known = ~np.isnan(slow_values)
        entries = np.zeros_like(above)
        exits = np.zeros_like(above)
        ready = known[1:] & known[:-1]
        entries[1:] = above[1:] & ~above[:-1] & ready
        exits[1:] = ~above[1:] & above[:-1] & ready
        return Signals(
            frame_like(entries, slow),
            frame_like(exits, slow),
            indicators={"fast": fast, "slow": slow},
        )


@dataclass(frozen=True)
class CrossSectionalMomentum(Strategy):
    """Momentum en coupe transversale, rééquilibré périodiquement.

    Classe les actifs sur leur rendement des `lookback` dernières barres (en sautant
    les `skip` plus récentes), achète la fraction `top` la mieux classée et, si
    `long_short`, vend la fraction la moins bien classée. Poids égaux par jambe,
    exposition brute `gross`. Exige un portefeuille partagé.
    """

    lookback: int = 168
    skip: int = 0
    top: float = 0.2
    rebalance_every: int = 24
    long_short: bool = True
    gross: float = 1.0

    @property
    def warmup(self) -> int:
        return self.lookback + self.skip

    def generate(self, data: MarketData) -> Weights:
        close = data.close
        score = close.shift(self.skip) / close.shift(self.skip + self.lookback) - 1.0
        # consigne seulement aux barres de rééquilibrage, et une fois le classement possible :
        # inutile de classer les autres
        bars = np.flatnonzero(pd.Series(np.arange(len(close))) % self.rebalance_every == 0)
        bars = bars[score.iloc[bars].notna().to_numpy().sum(axis=1) >= 2]
        rank = score.iloc[bars].rank(axis=1, pct=True).to_numpy()
        leg = self.gross / (2.0 if self.long_short else 1.0)
        target = _equal_leg(rank > 1.0 - self.top, leg)
        if self.long_short:
            target -= _equal_leg(rank <= self.top, leg)
        weights = np.full(score.shape, np.nan, order="F")
        weights[bars] = target
        return Weights(frame_like(weights, score), indicators={"score": score})


def _equal_leg(chosen: np.ndarray, gross: float) -> np.ndarray:
    """Poids égaux entre les actifs choisis de chaque ligne ; ligne sans choix -> 0."""
    count = np.maximum(chosen.sum(axis=1, keepdims=True), 1)
    return np.where(chosen, 1.0 / count * gross, 0.0)
