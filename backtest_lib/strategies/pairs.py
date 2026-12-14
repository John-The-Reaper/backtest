"""Pairs trading à deux jambes sur le spread de log-prix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import MarketData
from ..research.hedge import kalman_hedge_ratio, ols_hedge_ratio, rolling_hedge_ratio
from ..research.stats import zscore
from ..strategy import Strategy, Weights, signals_to_positions

HEDGES = ("rolling", "kalman", "static")


@dataclass(frozen=True)
class PairsSpread(Strategy):
    """Retour à la moyenne du spread `log(y) - beta * log(x)`, les deux jambes négociées.

    `pairs` liste les couples `(y, x)`. Quand le z-score du spread passe sous
    `-entry`, on achète le spread (long y, short x) ; au-dessus de `+entry`, on le
    vend. Sortie quand le z-score revient à `exit`, coupure au-delà de `stop`.

    Le hedge ratio `beta` est estimé sans regarder le futur : fenêtre glissante
    (`rolling`), filtre de Kalman (`kalman`) ou valeur fixe estimée sur les
    `hedge_window` premières barres (`static`, aucune position avant la fin de cette
    période d'estimation). Il est figé à l'entrée de chaque position, et aucune position
    n'est prise si `beta` sort de `[min_beta, max_beta]`.

    Chaque paire reçoit `gross / nombre de paires` du capital, réparti entre les
    jambes en `1 : beta` (beta sur log-prix = ratio de notionnels). Exige un
    portefeuille partagé. Le coût d'emprunt de la jambe vendue n'est pas modélisé.
    """

    pairs: tuple[tuple[str, str], ...] = ()
    window: int = 48
    entry: float = 2.0
    exit: float = 0.0
    stop: float = 4.0
    hedge: str = "rolling"
    hedge_window: int = 240
    # hors de ces bornes le hedge ratio n'est pas exploitable : une jambe écrase l'autre
    min_beta: float = 0.2
    max_beta: float = 5.0
    gross: float = 1.0

    def __post_init__(self) -> None:
        if self.hedge not in HEDGES:
            raise ValueError(f"hedge doit être dans {HEDGES}")
        object.__setattr__(self, "pairs", tuple(tuple(p) for p in self.pairs))
        if not self.pairs:
            raise ValueError("PairsSpread a besoin d'au moins une paire (y, x)")

    @property
    def warmup(self) -> int:
        return self.hedge_window + self.window

    def hedge_ratio(self, log_y: pd.Series, log_x: pd.Series) -> pd.DataFrame:
        """Colonnes `alpha`, `beta` ; NaN tant que l'estimation n'est pas disponible."""
        if self.hedge == "rolling":
            return rolling_hedge_ratio(log_y, log_x, self.hedge_window)
        if self.hedge == "kalman":
            ratio = kalman_hedge_ratio(log_y, log_x)
            # les premières estimations du filtre dépendent de son initialisation
            ratio.iloc[: self.hedge_window] = np.nan
            return ratio
        alpha, beta = ols_hedge_ratio(
            log_y.iloc[: self.hedge_window], log_x.iloc[: self.hedge_window]
        )
        ratio = pd.DataFrame({"alpha": alpha, "beta": beta}, index=log_y.index)
        ratio.iloc[: self.hedge_window] = np.nan
        return ratio

    def generate(self, data: MarketData) -> Weights:
        missing = {s for pair in self.pairs for s in pair} - set(data.close.columns)
        if missing:
            raise KeyError(f"Symboles de paires absents du panel : {sorted(missing)}")
        log_price = np.log(data.close)
        names = [f"{y}|{x}" for y, x in self.pairs]
        betas, spreads = {}, {}
        for name, (y, x) in zip(names, self.pairs, strict=True):
            ratio = self.hedge_ratio(log_price[y], log_price[x])
            betas[name] = ratio["beta"]
            spreads[name] = log_price[y] - ratio["alpha"] - ratio["beta"] * log_price[x]
        beta = pd.DataFrame(betas)
        spread = pd.DataFrame(spreads)
        z = zscore(spread, self.window)

        long_in, short_in = z < -self.entry, z > self.entry
        long_out, short_out = z >= -abs(self.exit), z <= abs(self.exit)
        if self.stop > 0:
            beyond = z.abs() > self.stop
            long_out, short_out = long_out | beyond, short_out | beyond
            long_in, short_in = long_in & ~beyond, short_in & ~beyond
        # sans z-score ou sans beta exploitable (NaN, hors bornes), on est à plat
        usable = z.notna() & (beta >= self.min_beta) & (beta <= self.max_beta)
        position = signals_to_positions(
            long_in & usable, long_out | ~usable, short_in & usable, short_out | ~usable
        )

        # beta figé à l'entrée : pas de rééquilibrage tant que la position ne change pas
        changed = position.ne(position.shift(1, fill_value=0.0))
        beta_held = beta.where(changed).ffill().where(position != 0)
        budget = self.gross / len(self.pairs)
        weight_y = position * budget / (1.0 + beta_held)
        weight_x = -weight_y * beta_held

        weights = pd.DataFrame(0.0, index=data.index, columns=data.close.columns)
        for name, (y, x) in zip(names, self.pairs, strict=True):
            weights[y] += weight_y[name].fillna(0.0)
            weights[x] += weight_x[name].fillna(0.0)
        indicators = {"zscore": z, "spread": spread, "beta": beta, "position": position}
        return Weights(weights, indicators=indicators)
