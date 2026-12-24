"""Contrat des stratégies vectorisées.

Une stratégie reçoit tout le panel (`MarketData`) et renvoie, pour tous les actifs
à la fois, l'une de cinq sorties :

- `Signals` : signaux d'entrée/sortie, tout le capital du compte à chaque entrée ;
- `Weights` : poids cibles d'un compte partagé ;
- `Orders` : ordres explicites (marché, limite, stop), dimensionnés librement ;
- `OrderSlots` : plusieurs `Orders` en attente à la fois par actif, avec groupes OCO ;
- `OrderRule` : une règle compilée appelée à chaque barre avec l'état du compte,
  pour ce qui dépend de la position en cours.

Les deux premières passent par le noyau rapide, les autres par le moteur
d'ordres (`order_engine`).

Convention temporelle, à respecter par toute stratégie : la valeur à la ligne `t`
est ce que l'on sait à la CLÔTURE de la barre `t`, calculée uniquement avec des
données d'indice <= `t`. La stratégie ne décale jamais ses sorties ; c'est le moteur
qui applique le délai d'exécution (`BacktestConfig.execution`).
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numba import prange

from .data import MarketData
from .threads import column_kernel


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


@dataclass(frozen=True)
class Orders:
    """Ordres explicites par actif, connus à la clôture de la barre où ils figurent.

    `size` porte la quantité signée (NaN = pas d'ordre), exprimée en `size_type` :
    `units`, `value`, `percent` du capital, ou une cible `target_units`,
    `target_value`, `target_percent`. Sans `limit` ni `stop`, l'ordre est au marché ;
    avec `limit`, c'est un ordre limite ; avec `stop`, un ordre stop ; avec les deux,
    un stop-limite. `Orders` occupe un seul emplacement d'ordre par actif : un nouvel
    ordre remplace l'ancien, `cancel` l'annule (plusieurs ordres : `OrderSlots`). `valid_for` est la durée de vie en barres des ordres
    limite et stop (0 = jusqu'à remplacement). `sl_stop`, `tp_stop` et `trail_stop`
    sont des fractions du prix d'exécution, attachées à la position ouverte ; None
    reprend ceux de `BacktestConfig`.
    """

    size: pd.DataFrame
    size_type: str = "units"
    limit: pd.DataFrame | None = None
    stop: pd.DataFrame | None = None
    cancel: pd.DataFrame | None = None
    valid_for: int = 0
    sl_stop: float | pd.DataFrame | None = None
    tp_stop: float | pd.DataFrame | None = None
    trail_stop: float | pd.DataFrame | None = None
    indicators: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.size_type not in _SIZE_TYPES:
            raise ValueError(f"size_type doit être dans {_SIZE_TYPES}")
        if self.valid_for < 0:
            raise ValueError("valid_for doit être >= 0")


@dataclass(frozen=True)
class OrderSlots:
    """Plusieurs ordres en attente par actif : chaque `Orders` occupe son emplacement.

    Jusqu'à `order_engine.MAX_SLOTS` (4) emplacements, indépendants : un ordre ne remplace
    que celui de son emplacement, le `cancel` d'un emplacement n'annule que lui. `oco`
    donne le groupe de chaque emplacement (0 = aucun) : quand un ordre d'un groupe est
    exécuté, les ordres en attente des autres emplacements du même groupe sont annulés.
    Exemple : une entrée sur cassure des deux côtés, un stop d'achat au-dessus et un stop
    de vente en dessous, `oco=(1, 1)`. Les sorties attachées (`sl_stop`...) restent celles
    de la position, posées par l'ordre qui l'ouvre.
    """

    slots: tuple[Orders, ...]
    oco: tuple[int, ...] = ()
    indicators: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1 <= len(self.slots) <= 4:
            raise ValueError("OrderSlots : de 1 à 4 emplacements")
        if self.oco and len(self.oco) != len(self.slots):
            raise ValueError("oco : un groupe par emplacement")
        if any(group < 0 for group in self.oco):
            raise ValueError("oco : groupes >= 0")


@dataclass(frozen=True)
class OrderRule:
    """Règle compilée, appelée à la clôture de chaque barre pour chaque actif.

    `rule` est une fonction `@njit` de signature
    `rule(i, col, position, cash, equity, entry_price, bars_held, open, high, low,
    close, *args)` qui renvoie un ordre construit avec les fonctions de
    `order_engine` (`market`, `limit`, `stop`, `stop_limit`, `close_position`,
    `cancel`, `set_exits`, `no_order`). `open`, `high`, `low` et `close` sont les matrices
    (barres, actifs) du panel : la règle ne doit lire que les lignes <= `i`.
    `args` porte ses indicateurs ; un DataFrame y est aligné sur le panel et passé en
    matrice. Chaque nouvelle règle fait compiler la boucle une fois (quelques secondes).

    `orders_per_bar` > 1 (au plus 4) : la règle renvoie à chaque appel un tuple de ce
    nombre d'ordres, chacun dans l'emplacement donné par son argument `slot` (voir
    `order_engine.market`) ; `no_order()` remplit les places inutilisées.

    `memory` > 0 : nombre de cases que la règle garde d'une barre à l'autre, pour chaque
    actif. Sa signature devient `rule(i, col, position, cash, equity, entry_price,
    bars_held, open, high, low, close, realized, memory, *args)` :

    - `memory[col, k]` est la case `k` de l'actif, à zéro au départ ;
    - `realized` est le gain réalisé cumulé de l'actif, net des frais payés et du
      financement : sa variation donne le résultat du dernier trade.

    En compte partagé, la règle est appelée actif par actif, dans l'ordre des colonnes, et
    voit la mémoire de tous : `col == 0` marque le début d'une barre. En comptes séparés,
    les actifs s'ignorent : les cases des autres restent à zéro.
    """

    rule: Callable[..., tuple]
    args: tuple = ()
    indicators: dict[str, pd.DataFrame] = field(default_factory=dict)
    orders_per_bar: int = 1
    memory: int = 0

    def __post_init__(self) -> None:
        if self.memory < 0:
            raise ValueError("memory doit être >= 0")
        if not 1 <= self.orders_per_bar <= 4:
            raise ValueError("orders_per_bar doit être entre 1 et 4")


_SIZE_TYPES = ("units", "value", "percent", "target_units", "target_value", "target_percent")


class Strategy(ABC):
    """Base des stratégies : une dataclass dont les champs sont les paramètres.

    `thread_safe` : un balayage lance `generate` dans plusieurs threads à la fois. C'est
    sans risque avec pandas, numpy et `backtest_lib.indicators`. Une stratégie qui appelle
    ses propres noyaux numba `parallel=True` doit mettre `thread_safe = False` : numba
    arrête le processus quand deux threads entrent ensemble dans un tel noyau.
    """

    thread_safe: ClassVar[bool] = True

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
    def generate(self, data: MarketData) -> Signals | Weights | Orders | OrderSlots | OrderRule:
        """Calcule signaux, poids ou ordres pour tout le panel (voir la convention du module)."""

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


def frame_like(values: np.ndarray, like: pd.DataFrame) -> pd.DataFrame:
    """DataFrame aux étiquettes de `like`, sans copie : `values` ne doit plus servir ailleurs."""
    return pd.DataFrame(values, index=like.index, columns=like.columns, copy=False)


def _as_bool(frame: pd.DataFrame) -> np.ndarray:
    # NaN -> False : astype(bool) seul transformerait un NaN en signal fantôme
    return np.asfortranarray(frame.fillna(False).to_numpy(dtype=bool))


@column_kernel
def _position_state(long_in, long_out, short_in, short_out):  # pragma: no cover - numba
    n_bars, n_assets = long_in.shape
    out = np.zeros((n_assets, n_bars)).T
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
