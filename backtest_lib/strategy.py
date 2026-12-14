"""Contrat des stratégies vectorisées.

Une stratégie reçoit tout le panel (`MarketData`) et renvoie, pour tous les actifs
à la fois, soit des signaux d'entrée/sortie (`Signals`), soit des poids cibles
(`Weights`).

Convention temporelle, à respecter par toute stratégie : la valeur à la ligne `t`
est ce que l'on sait à la CLÔTURE de la barre `t`, calculée uniquement avec des
données d'indice <= `t`. La stratégie ne décale jamais ses sorties ; c'est le moteur
qui applique le délai d'exécution (`BacktestConfig.execution`).
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numba import njit, prange

from .data import MarketData


@dataclass(frozen=True)
class Signals:
    """Signaux booléens par actif (lignes = barres, colonnes = symboles)."""

    entries: pd.DataFrame
    exits: pd.DataFrame
    short_entries: pd.DataFrame | None = None
    short_exits: pd.DataFrame | None = None
    indicators: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.short_entries is None) != (self.short_exits is None):
            raise ValueError("short_entries et short_exits vont ensemble")

    @property
    def has_shorts(self) -> bool:
        return self.short_entries is not None

    def positions(self) -> pd.DataFrame:
        """État de position implicite : +1 long, -1 short, 0 à plat.

        Une entrée et une sortie simultanées du même côté s'annulent (pas de
        changement), comme dans le moteur de signaux.
        """
        return signals_to_positions(self.entries, self.exits, self.short_entries, self.short_exits)


@dataclass(frozen=True)
class Weights:
    """Poids cibles par actif, en fraction du capital (négatif = vente à découvert).

    NaN signifie « pas de consigne » : la position existante est conservée.
    """

    weights: pd.DataFrame
    indicators: dict[str, pd.DataFrame] = field(default_factory=dict)


class Strategy(ABC):
    """Base des stratégies : une dataclass dont les champs sont les paramètres."""

    @property
    def name(self) -> str:
        return type(self).__name__

    @property
    def warmup(self) -> int:
        """Nombre de barres d'historique nécessaires avant le premier signal valide."""
        return 0

    def untraded_symbols(self) -> list[str]:
        """Symboles requis dans le panel mais jamais négociés (référence d'un spread...)."""
        return []

    @abstractmethod
    def generate(self, data: MarketData) -> Signals | Weights:
        """Calcule signaux ou poids pour tout le panel (voir la convention du module)."""

    def params(self) -> dict[str, Any]:
        if not dataclasses.is_dataclass(self):
            return {}
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    def replace(self, **changes: Any) -> Strategy:
        """Copie avec des paramètres modifiés (utilisée par les balayages)."""
        if not dataclasses.is_dataclass(self):
            raise TypeError(f"{self.name} doit être une dataclass pour être balayée")
        unknown = set(changes) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise KeyError(f"Paramètres inconnus pour {self.name} : {sorted(unknown)}")
        return dataclasses.replace(self, **changes)


def signals_to_positions(
    entries: pd.DataFrame,
    exits: pd.DataFrame,
    short_entries: pd.DataFrame | None = None,
    short_exits: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Convertit des signaux en état de position (+1 / 0 / -1).

    Règles, identiques des deux côtés : une sortie ne ferme que la position de son
    côté ; une entrée et une sortie simultanées du même côté s'annulent ; deux entrées
    opposées simultanées s'annulent ; une entrée opposée retourne la position.
    """
    long_in = _as_bool(entries)
    long_out = _as_bool(exits)
    if short_entries is None or short_exits is None:
        short_in = short_out = np.zeros_like(long_in)
    else:
        short_in = _as_bool(short_entries)
        short_out = _as_bool(short_exits)
    state = _position_state(long_in, long_out, short_in, short_out)
    return pd.DataFrame(state, index=entries.index, columns=entries.columns)


def _as_bool(frame: pd.DataFrame) -> np.ndarray:
    # NaN -> False : astype(bool) seul transformerait un NaN en signal fantôme
    return np.ascontiguousarray(frame.fillna(False).to_numpy(dtype=bool))


@njit(cache=True, parallel=True)
def _position_state(long_in, long_out, short_in, short_out):  # pragma: no cover - numba
    n_bars, n_assets = long_in.shape
    out = np.zeros((n_bars, n_assets))
    for col in prange(n_assets):
        state = 0.0
        for t in range(n_bars):
            if state > 0.0 and long_out[t, col] or state < 0.0 and short_out[t, col]:
                state = 0.0
            go_long = long_in[t, col] and not long_out[t, col]
            go_short = short_in[t, col] and not short_out[t, col]
            if go_long and not go_short:
                state = 1.0
            elif go_short and not go_long:
                state = -1.0
            out[t, col] = state
    return out
