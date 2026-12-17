"""Capacité d'une stratégie : part du volume prise par ses ordres, tenue quand le capital monte.

Sans modèle de capacité, le moteur sert tout ordre en entier et un backtest donne le
même rendement à 1 000 ou à 100 millions de capital. Deux réglages de
`BacktestConfig` rendent le résultat dépendant de la taille : `max_participation`
(plafond de la part du volume d'une barre) et `market_impact` (prix dégradé selon la
taille de l'ordre). Ce module mesure ce qu'ils changent.

- `participation(result)` : ce que les ordres d'un run ont pris du volume des barres.
  Il se lit sur n'importe quel run, même sans plafond : c'est le premier diagnostic.
- `capacity_curve(...)` : la même stratégie rejouée à plusieurs capitaux.

Le volume est celui des barres du panel, dans l'unité de la source (quantité d'actif
de base pour les sources crypto de `data_manager`). C'est le volume de la place dont
viennent les barres, pas celui du marché entier.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..data import MarketData
from ..simulation.engine import BacktestConfig, BacktestResult, run_backtest
from ..strategy import Strategy

__all__ = ["capacity_curve", "order_participation", "participation"]


def order_participation(result: BacktestResult) -> np.ndarray:
    """Part du volume de sa barre prise par chaque ordre exécuté (NaN sans volume)."""
    sim = result.sim
    volume = result.data.volume.reindex(index=sim.index, columns=sim.columns)
    traded = volume.to_numpy(dtype="float64")[sim.order_idx, sim.order_col]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(traded > 0, sim.order_size / traded, np.nan)


def participation(result: BacktestResult, levels: Sequence[float] = (0.01, 0.1)) -> pd.DataFrame:
    """Participation au volume par actif, et sur l'ensemble (ligne `ALL`).

    Colonnes : nombre d'ordres, participation moyenne, médiane, 95e centile et maximum,
    part des ordres au-dessus de chaque niveau de `levels`, et nombre d'ordres passés
    sur une barre sans volume (leur participation n'est pas définie). Deux exécutions
    d'un même actif sur une même barre comptent séparément.
    """
    sim = result.sim
    share = order_participation(result)
    rows = {}
    groups = [(str(symbol), sim.order_col == k) for k, symbol in enumerate(sim.columns)]
    for name, mask in [*groups, ("ALL", np.ones(len(share), dtype=bool))]:
        if name in result.untraded:
            continue
        values = share[mask]
        known = values[~np.isnan(values)]
        row = {
            "orders": int(mask.sum()),
            "mean": float(known.mean()) if known.size else np.nan,
            "median": float(np.median(known)) if known.size else np.nan,
            "p95": float(np.quantile(known, 0.95)) if known.size else np.nan,
            "max": float(known.max()) if known.size else np.nan,
        }
        for level in levels:
            row[f"above_{level:g}"] = float((known > level).mean()) if known.size else np.nan
        row["no_volume"] = int(np.isnan(values).sum())
        rows[name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "symbol"
    return table


def capacity_curve(
    data: MarketData,
    strategy: Strategy,
    config: BacktestConfig,
    capitals: Sequence[float],
    *,
    trade_from: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Rejoue `strategy` à chaque capital de `capitals` et compare les résultats.

    `config` doit modéliser la capacité (`max_participation` ou `market_impact`),
    sinon le rendement ne dépend pas du capital et la courbe serait plate. Le capital
    remplace `init_cash` : en comptes séparés c'est le capital de CHAQUE actif. Les
    frais fixes par ordre pèsent moins à mesure que le capital monte ; ne pas les
    confondre avec un effet de capacité.

    Une ligne par capital : rendement, rendement annualisé, Sharpe, drawdown maximal,
    exposition brute moyenne, rotation, participation médiane, au 95e centile et
    maximale. La capacité se lit là où le rendement décroche. Avec l'impact seul, le
    rendement baisse à mesure que le capital monte. Avec un plafond, un gros capital
    n'arrive plus à s'investir : l'exposition tombe et le rendement tend vers zéro, ce
    qui n'est pas une amélioration. Tout est dans l'échantillon : les coefficients
    d'impact sont des hypothèses, pas des mesures.
    """
    if not config.limits_capacity:
        raise ValueError(
            "capacity_curve demande max_participation ou market_impact dans la configuration :"
            " sans eux le rendement ne dépend pas du capital"
        )
    capitals = [float(capital) for capital in capitals]
    if not capitals or min(capitals) <= 0:
        raise ValueError("capitals doit contenir des montants > 0")
    rows = {}
    for capital in capitals:
        sized = dataclasses.replace(config, init_cash=capital)
        result = run_backtest(data, strategy, sized, trade_from=trade_from)
        summary = result.summary()
        share = order_participation(result)
        known = share[~np.isnan(share)]
        rows[capital] = {
            "total_return": summary["total_return"],
            "cagr": summary["cagr"],
            "sharpe": summary["sharpe"],
            "max_drawdown": summary["max_drawdown"],
            "mean_gross_exposure": summary["mean_gross_exposure"],
            "turnover": summary["turnover"],
            "orders": len(share),
            "median_participation": float(np.median(known)) if known.size else np.nan,
            "p95_participation": float(np.quantile(known, 0.95)) if known.size else np.nan,
            "max_participation": float(known.max()) if known.size else np.nan,
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "init_cash"
    return table
