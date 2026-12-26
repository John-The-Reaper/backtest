"""Limites de risque de `LiveRunner`, vérifiées avant tout envoi."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ON_HALT = ("reduce_only", "flatten")


@dataclass(frozen=True)
class RiskLimits:
    """Garde-fous du runner ; aucune limite par défaut.

    Aucune limite n'empêche de réduire une position : bloquer une sortie augmenterait le
    risque. Un ordre trop gros est refusé en entier, jamais rogné.
    """

    # perte, en fraction du capital de référence (celui du premier `step`, ou du premier
    # après `resume`), qui déclenche l'arrêt
    max_loss: float | None = None
    # valeur maximale, en devise de cotation, de ce qu'un ordre ouvre ou ajoute
    max_order_value: float | None = None
    # l'existence de ce fichier déclenche l'arrêt : `touch STOP` depuis n'importe quel terminal
    kill_file: str | Path | None = None
    # après l'arrêt : "reduce_only" laisse la stratégie réduire ses positions, sans en ouvrir ;
    # "flatten" ferme au marché toutes les positions des actifs suivis
    on_halt: str = "reduce_only"

    def __post_init__(self) -> None:
        if self.max_loss is not None and not 0 < self.max_loss < 1:
            raise ValueError("max_loss doit être dans ]0, 1[ ou None")
        if self.max_order_value is not None and not self.max_order_value > 0:
            raise ValueError("max_order_value doit être > 0 ou None")
        if self.on_halt not in ON_HALT:
            raise ValueError(f"on_halt doit être dans {ON_HALT}")
