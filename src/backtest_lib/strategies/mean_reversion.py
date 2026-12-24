"""Stratégies de retour à la moyenne."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import indicators as ind
from ..data import MarketData
from ..research.stats import zscore
from ..strategy import Signals, Strategy, frame_like


@dataclass(frozen=True)
class ZScoreReversion(Strategy):
    """Z-score du prix sur fenêtre glissante, actif par actif.

    Long quand le z-score passe sous `-entry`, sortie quand il remonte à `exit`.
    `stop` > 0 coupe la position si le z-score s'enfonce sous `-stop`. Avec
    `allow_short`, la règle miroir est appliquée à la vente à découvert (short au-dessus
    de `+entry`, sortie quand il redescend à `-exit`) ; la jambe longue ne change pas.
    """

    window: int = 12
    entry: float = 2.0
    exit: float = 0.0
    stop: float = 0.0
    allow_short: bool = False

    @property
    def warmup(self) -> int:
        return self.window

    def generate(self, data: MarketData) -> Signals:
        z = zscore(data.close, self.window)
        return _zscore_signals(z, self.entry, self.exit, self.stop, self.allow_short)


@dataclass(frozen=True)
class LeadSpreadReversion(Strategy):
    """Retour à la moyenne du spread log(suiveur / lead), une seule jambe négociée.

    Seul le suiveur est acheté : ce n'est pas une paire couverte, l'exposition au
    marché reste entière (pour deux jambes, voir `PairsSpread`). `lead_filter_window`
    > 0 n'autorise les entrées que si le lead est au-dessus de sa moyenne mobile.
    """

    lead: str = "BTC/USDT"
    window: int = 12
    entry: float = 2.0
    exit: float = 0.0
    stop: float = 0.0
    lead_filter_window: int = 0

    @property
    def warmup(self) -> int:
        return max(self.window, self.lead_filter_window)

    def untraded_symbols(self) -> list[str]:
        return [self.lead]

    def generate(self, data: MarketData) -> Signals:
        if self.lead not in data.close.columns:
            raise KeyError(f"Lead {self.lead!r} absent du panel")
        lead = data.close[self.lead]
        spread = np.log(data.close).sub(np.log(lead), axis=0)
        z = zscore(spread, self.window)
        signals = _zscore_signals(z, self.entry, self.exit, self.stop, allow_short=False)
        entries = signals.entries
        if self.lead_filter_window > 0:
            above = lead > ind.sma(lead, self.lead_filter_window)
            entries = entries & above.to_numpy()[:, None]
        entries = entries.copy()
        entries[self.lead] = False
        return Signals(entries, signals.exits, indicators={"zscore": z, "spread": spread})


@dataclass(frozen=True)
class BollingerRocReversion(Strategy):
    """Bandes de Bollinger élargies par l'ATR, filtrées par le taux de variation (ROC).

    Long sous la bande basse si la baisse récente n'est pas une chute libre
    (ROC > -seuil), short symétrique au-dessus de la bande haute. Sortie au
    croisement du prix et de sa moyenne mobile, dans le sens qui ramène vers elle.
    """

    sma_window: int = 25
    band_mult: float = 2.25
    atr_window: int = 14
    roc_window: int = 14
    allow_short: bool = True

    @property
    def warmup(self) -> int:
        return max(self.sma_window, self.atr_window + 1, self.roc_window + 1)

    def generate(self, data: MarketData) -> Signals:
        close = data.close
        # ATR en moyenne simple de l'amplitude vraie (et non le lissage de Wilder d'`atr`)
        atr = ind.sma(ind.true_range(data.high, data.low, close), self.atr_window)
        mean = ind.sma(close, self.sma_window)
        std = ind.rolling_std(close, self.sma_window, ddof=0)
        change = ind.roc(close, self.roc_window)
        price, center, roc = close.to_numpy(), mean.to_numpy(), change.to_numpy()
        atr_ratio = atr.to_numpy() / np.where(center != 0, center, np.nan)
        band = (self.band_mult + atr_ratio) * std.to_numpy()
        upper, lower = center + band, center - band
        threshold = atr_ratio * 100.0

        entries = frame_like((price < lower) & (roc > -threshold), close)
        # un long sort quand le prix repasse au-dessus de sa moyenne, un short en dessous
        exits = ind.crossover(close, mean)
        indicators = {
            "sma": mean,
            "upper": frame_like(upper, close),
            "lower": frame_like(lower, close),
            "roc": change,
        }
        if not self.allow_short:
            return Signals(entries, exits, indicators=indicators)
        short_entries = frame_like((price > upper) & (roc < threshold), close)
        short_exits = ind.crossunder(close, mean)
        return Signals(entries, exits, short_entries, short_exits, indicators=indicators)


def _zscore_signals(
    z: pd.DataFrame, entry: float, exit_level: float, stop: float, allow_short: bool
) -> Signals:
    values = z.to_numpy()
    entries = values < -entry
    # même sortie longue avec ou sans vente à découvert ; le short en est le miroir
    exits = values >= exit_level
    if stop > 0:
        stopped = values < -stop
        exits |= stopped
        # pas de réentrée tant que le z-score reste au-delà du stop
        entries &= ~stopped
    if not allow_short:
        return Signals(frame_like(entries, z), frame_like(exits, z), indicators={"zscore": z})
    short_entries = values > entry
    short_exits = values <= -exit_level
    if stop > 0:
        stopped = values > stop
        short_exits |= stopped
        short_entries &= ~stopped
    return Signals(
        frame_like(entries, z),
        frame_like(exits, z),
        frame_like(short_entries, z),
        frame_like(short_exits, z),
        indicators={"zscore": z},
    )
