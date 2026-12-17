"""Point d'entrée historique : z-score du spread alt / BTC sur crypto spot.

Toute la configuration vit désormais dans le fichier d'expérience ; ce script
équivaut à :

    uv run --locked backtest run experiments/zscore_lead_spread_crypto.toml

Il télécharge les données manquantes via ccxt (réseau requis).
"""

from __future__ import annotations

import sys
from pathlib import Path

from backtest_lib.cli import main

EXPERIMENT = Path(__file__).resolve().parent / "experiments" / "zscore_lead_spread_crypto.toml"

if __name__ == "__main__":
    sys.exit(main(["run", str(EXPERIMENT), *sys.argv[1:]]))
