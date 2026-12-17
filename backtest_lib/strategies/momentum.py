"""Stratégies de tendance et de momentum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import MarketData
from ..indicators import sma
from ..strategy import Signals, Strategy, Weights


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
        above = fast > slow
        was_above = above.shift(1, fill_value=False)
        ready = slow.notna() & slow.shift(1).notna()
        entries = above & ~was_above & ready
        exits = ~above & was_above & ready
        return Signals(entries, exits, indicators={"fast": fast, "slow": slow})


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
        rank = score.rank(axis=1, pct=True)
        n_valid = score.notna().sum(axis=1)
        longs = (rank > 1.0 - self.top).astype(float)
        shorts = (rank <= self.top).astype(float) if self.long_short else longs * 0.0
        leg = self.gross / (2.0 if self.long_short else 1.0)
        n_long = longs.sum(axis=1).replace(0.0, np.nan)
        n_short = shorts.sum(axis=1).replace(0.0, np.nan)
        weights = longs.div(n_long, axis=0).fillna(0.0) * leg
        weights -= shorts.div(n_short, axis=0).fillna(0.0) * leg
        # consigne seulement aux barres de rééquilibrage, et une fois le classement possible
        bar = pd.Series(np.arange(len(close)), index=close.index)
        active = (bar % self.rebalance_every == 0) & (n_valid >= 2)
        return Weights(weights.where(active, axis=0), indicators={"score": score})
