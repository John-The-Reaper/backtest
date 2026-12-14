"""Stratégies de retour à la moyenne."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import MarketData
from ..research.stats import zscore
from ..strategy import Signals, Strategy


@dataclass(frozen=True)
class ZScoreReversion(Strategy):
    """Z-score du prix sur fenêtre glissante, actif par actif.

    Long quand le z-score passe sous `-entry`, sortie quand il remonte à `exit`.
    `stop` > 0 coupe la position si le z-score s'enfonce sous `-stop`. Avec
    `allow_short`, la règle symétrique est appliquée à la vente à découvert.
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
            above = lead > lead.rolling(self.lead_filter_window).mean()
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
        prev_close = close.shift(1)
        true_range = np.maximum(
            data.high - data.low,
            np.maximum((data.high - prev_close).abs(), (data.low - prev_close).abs()),
        )
        atr = true_range.rolling(self.atr_window).mean()
        sma = close.rolling(self.sma_window).mean()
        std = close.rolling(self.sma_window).std(ddof=0)
        atr_ratio = atr / sma.where(sma != 0)
        mult = self.band_mult + atr_ratio
        upper, lower = sma + mult * std, sma - mult * std
        roc = (close / close.shift(self.roc_window) - 1.0) * 100.0
        threshold = atr_ratio * 100.0

        entries = (close < lower) & (roc > -threshold)
        # un long sort quand le prix repasse au-dessus de sa moyenne, un short en dessous
        exits = (close > sma) & (prev_close <= sma.shift(1))
        indicators = {"sma": sma, "upper": upper, "lower": lower, "roc": roc}
        if not self.allow_short:
            return Signals(entries, exits, indicators=indicators)
        short_entries = (close > upper) & (roc < threshold)
        short_exits = (close < sma) & (prev_close >= sma.shift(1))
        return Signals(entries, exits, short_entries, short_exits, indicators=indicators)


def _zscore_signals(
    z: pd.DataFrame, entry: float, exit_level: float, stop: float, allow_short: bool
) -> Signals:
    entries = z < -entry
    exits = z >= -abs(exit_level) if allow_short else z >= exit_level
    if stop > 0:
        exits = exits | (z < -stop)
        # pas de réentrée tant que le z-score reste au-delà du stop
        entries = entries & ~(z < -stop)
    if not allow_short:
        return Signals(entries, exits, indicators={"zscore": z})
    short_entries = z > entry
    short_exits = z <= abs(exit_level)
    if stop > 0:
        short_exits = short_exits | (z > stop)
        short_entries = short_entries & ~(z > stop)
    return Signals(entries, exits, short_entries, short_exits, indicators={"zscore": z})
