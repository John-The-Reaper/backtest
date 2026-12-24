"""Moteur de simulation : un noyau compilé pour tout l'univers, vectorbt en référence.

Deux modes de portefeuille :

- `independent` : un compte séparé par actif, doté chacun de `init_cash`.
- `shared` : un seul compte, cash partagé entre les actifs. Obligatoire pour les
  stratégies à poids cibles (paires deux jambes, long/short, cross-section).

Le délai d'exécution est appliqué ici et nulle part ailleurs : un signal connu à la
clôture de `t` est exécuté à l'ouverture ou à la clôture de `t+1`, sauf en
`same_close` (hypothèse optimiste : le signal est exécuté sur la barre qui le produit).

Deux moteurs produisent les mêmes ordres (`tests/simulation/test_kernel.py`) : `native`, le
noyau numba de `backtest_lib.simulation.kernel` (défaut), et `vectorbt`, la référence, à
laquelle le noyau est comparé stratégie par stratégie, stops compris.

Un troisième, `orders` (`backtest_lib.simulation.order_engine`), simule des ordres explicites :
limite, stop, tailles libres, stop suiveur, frais maker et par actif, levier, coût
d'emprunt et funding, plafond de participation au volume, exécution partielle et impact
de marché. Il est pris d'office pour les sorties `Orders`, `OrderSlots` et `OrderRule`, et dès qu'une
hypothèse de `BacktestConfig` le demande.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from ..data import MarketData, timeframe_to_freq
from ..evaluation import metrics
from ..strategy import (
    OrderRule,
    Orders,
    OrderSlots,
    Signals,
    Strategy,
    Weights,
    _position_state,
)
from . import kernel, order_engine

EXECUTIONS = ("next_open", "next_close", "same_close")
PORTFOLIOS = ("independent", "shared")
ENGINES = ("native", "vectorbt", "orders")
LIMIT_FILLS = ("touch", "through")
UNFILLED = ("carry", "cancel")
STOP_MODELS = ("orders", "vectorbt")
DELISTINGS = ("close", "hold")


@dataclass(frozen=True)
class BacktestConfig:
    """Hypothèses de simulation, toutes explicites et sérialisées avec chaque run."""

    init_cash: float = 10_000.0
    # frais proportionnels par ordre (fraction du notionnel) et frais fixes par ordre
    fees: float = 0.001
    fixed_fees: float = 0.0
    # glissement appliqué au prix d'exécution (fraction, défavorable)
    slippage: float = 0.0005
    execution: str = "next_open"
    portfolio: str = "independent"
    # mode `shared` avec des signaux : fraction du capital par position
    # (défaut : 1 / nombre d'actifs négociés, qu'ils reçoivent un signal ou non)
    position_size: float | None = None
    # poids cibles : écart minimal de poids déclenchant un ordre de rééquilibrage
    rebalance_tolerance: float = 0.0
    # stop-loss et take-profit, en fraction du prix d'entrée. Avec `stop_model="orders"`
    # (défaut), ils passent par le moteur d'ordres : niveau calculé sur le prix d'exécution
    # d'entrée, stop-loss testé dès la barre d'entrée, glissement et frais taker sur le stop.
    # `stop_model="vectorbt"` garde la convention du noyau rapide et de vectorbt (niveau sur
    # la clôture de la barre d'entrée, rien sur la barre d'entrée, stop sans glissement :
    # optimiste), en mode `independent` seulement, pour comparer les deux moteurs
    sl_stop: float | None = None
    tp_stop: float | None = None
    stop_model: str = "orders"
    # annualisation : "crypto" (365 j, 24 h) ou "equity" (252 j, 6,5 h)
    calendar: str = "crypto"
    risk_free: float = 0.0
    # "equal_weight" (achat-conservation équipondéré de l'univers), un symbole, ou None
    benchmark: str | None = "equal_weight"
    # "native" (noyau numba), "vectorbt" (référence, mêmes résultats, plus lente) ou
    # "orders" (moteur d'ordres général, pris d'office quand une hypothèse le demande)
    engine: str = "native"
    # --- hypothèses propres au moteur d'ordres ---------------------------------
    # frais des exécutions passives (ordres limite, take-profit) ; None = `fees`
    maker_fees: float | None = None
    # frais et glissement propres à certains symboles, à la place de `fees` / `slippage`
    asset_fees: dict[str, float] | None = None
    asset_slippage: dict[str, float] | None = None
    # exposition brute maximale, en multiple du capital du compte
    leverage: float = 1.0
    allow_short: bool = True
    # un ordre limite est servi dès que la barre touche son prix ("touch") ou seulement
    # si elle le traverse ("through", prudent : toucher ne garantit pas d'être servi)
    limit_fill: str = "touch"
    # coût annuel d'emprunt des titres vendus à découvert, en fraction du notionnel
    borrow_rate: float = 0.0
    # stop suiveur, en fraction du meilleur prix atteint depuis l'entrée
    trail_stop: float | None = None
    # --- capacité (moteur d'ordres) : sans elle, tout ordre est servi en entier ----
    # part maximale du volume d'une barre que nos exécutions prennent sur un actif ;
    # None = pas de plafond
    max_participation: float | None = None
    # sort de ce que le volume n'a pas permis de servir : "carry" (reste en attente
    # jusqu'à être servi, remplacé ou annulé) ou "cancel" (abandonné)
    unfilled: str = "carry"
    # impact de marché des exécutions agressives (marché, stop, stop-loss), loi en racine
    # carrée : `m = market_impact x sqrt(quantité / volume de la barre)`, multiplié par la
    # volatilité des rendements par barre si `impact_window` est donné (forme usuelle
    # Y x sigma x sqrt(Q / V), Y de l'ordre de 1) ; un achat paie `prix x (1 + m)`, une
    # vente reçoit `prix / (1 + m)`
    market_impact: float = 0.0
    # fenêtre, en barres, de la volatilité utilisée par l'impact ; None = pas de volatilité
    impact_window: int | None = None
    # --- marge et liquidation (moteur d'ordres) -----------------------------------
    # marge de maintenance, en fraction de l'exposition brute : un compte dont le capital
    # passe sous `maintenance_margin x exposition` est liquidé. En compte séparé, au prix où
    # ce seuil est atteint dans la barre (avant le stop-loss si ce prix vient en premier) ;
    # en compte partagé, à la clôture. 0 = liquidation quand le capital tombe à zéro
    maintenance_margin: float = 0.0
    # frais de liquidation, en fraction du notionnel liquidé, en plus des frais taker
    liquidation_fee: float = 0.0
    # actif dont les cotations s'arrêtent avant la fin du panel (délistage, fin de
    # l'historique) : "close" ferme la position à la première barre sans cotation, au
    # dernier prix connu diminué de `delisting_loss`, avec glissement et frais taker (on
    # n'apprend la fin qu'en constatant l'absence de cotation) ; le capital est libéré.
    # "hold" la laisse ouverte, valorisée indéfiniment à son dernier prix (optimiste)
    delisting: str = "close"
    delisting_loss: float = 0.0

    def __post_init__(self) -> None:
        if self.execution not in EXECUTIONS:
            raise ValueError(f"execution doit être dans {EXECUTIONS}")
        if self.portfolio not in PORTFOLIOS:
            raise ValueError(f"portfolio doit être dans {PORTFOLIOS}")
        if self.engine not in ENGINES:
            raise ValueError(f"engine doit être dans {ENGINES}")
        if self.init_cash <= 0:
            raise ValueError("init_cash doit être > 0")
        if min(self.fees, self.fixed_fees, self.slippage, self.rebalance_tolerance) < 0:
            raise ValueError("frais, glissement et tolérance doivent être >= 0")
        for name in ("sl_stop", "tp_stop", "trail_stop"):
            stop = getattr(self, name)
            if stop is not None and not stop >= 0:
                raise ValueError(f"{name} doit être >= 0 ou None")
        if self.stop_model not in STOP_MODELS:
            raise ValueError(f"stop_model doit être dans {STOP_MODELS}")
        if self.limit_fill not in LIMIT_FILLS:
            raise ValueError(f"limit_fill doit être dans {LIMIT_FILLS}")
        if not self.leverage > 0:
            raise ValueError("leverage doit être > 0")
        if self.borrow_rate < 0:
            raise ValueError("borrow_rate doit être >= 0")
        if self.max_participation is not None and not 0 < self.max_participation <= 1:
            raise ValueError("max_participation doit être dans ]0, 1] ou None")
        if self.unfilled not in UNFILLED:
            raise ValueError(f"unfilled doit être dans {UNFILLED}")
        if not self.market_impact >= 0:
            raise ValueError("market_impact doit être >= 0")
        if not 0 <= self.maintenance_margin < 1:
            raise ValueError("maintenance_margin doit être dans [0, 1[")
        if self.liquidation_fee < 0:
            raise ValueError("liquidation_fee doit être >= 0")
        if self.delisting not in DELISTINGS:
            raise ValueError(f"delisting doit être dans {DELISTINGS}")
        if not 0 <= self.delisting_loss <= 1:
            raise ValueError("delisting_loss doit être dans [0, 1]")
        if self.impact_window is not None and self.impact_window < 2:
            raise ValueError("impact_window doit être >= 2 ou None")
        for name in ("asset_fees", "asset_slippage"):
            if any(value < 0 for value in (getattr(self, name) or {}).values()):
                raise ValueError(f"{name} : les valeurs doivent être >= 0")

    @property
    def delay(self) -> int:
        return 0 if self.execution == "same_close" else 1

    @property
    def uses_vectorbt(self) -> bool:
        """Vrai si la simulation passe par vectorbt, le moteur de référence."""
        return self.engine == "vectorbt"

    @property
    def needs_orders(self) -> bool:
        """Vrai si une hypothèse n'existe que dans le moteur d'ordres."""
        return (
            self.engine == "orders"
            or self.maker_fees is not None
            or bool(self.asset_fees)
            or bool(self.asset_slippage)
            or self.leverage != 1.0
            or not self.allow_short
            or self.borrow_rate > 0
            or self.trail_stop is not None
            or self.limits_capacity
            or (self.has_stops and self.stop_model == "orders")
            or self.maintenance_margin > 0
            or self.liquidation_fee > 0
        )

    @property
    def has_stops(self) -> bool:
        return self.sl_stop is not None or self.tp_stop is not None

    @property
    def limits_capacity(self) -> bool:
        """Vrai si le volume des barres limite ou renchérit les exécutions."""
        return self.max_participation is not None or self.market_impact > 0

    @property
    def _stops(self) -> tuple[float, float]:
        """Stop-loss et take-profit pour le noyau, NaN quand il n'y en a pas."""
        return (
            float("nan") if self.sl_stop is None else float(self.sl_stop),
            float("nan") if self.tp_stop is None else float(self.tp_stop),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class Simulation:
    """Sortie brute d'une simulation, en tableaux numpy (barres x actifs négociés).

    `position` est la quantité détenue, `cash_cum` le flux de trésorerie cumulé de
    l'actif (ventes moins achats moins frais). Tout le reste s'en déduit.
    """

    index: pd.DatetimeIndex
    columns: pd.Index
    shared: bool
    init_cash: float
    close: np.ndarray  # clôtures sans trou (dernière connue, sinon première à venir)
    position: np.ndarray
    cash_cum: np.ndarray
    # ordres exécutés, triés par actif puis par barre
    order_col: np.ndarray
    order_idx: np.ndarray
    order_size: np.ndarray
    order_price: np.ndarray
    order_fees: np.ndarray
    order_side: np.ndarray  # 0 achat, 1 vente
    engine: str = "native"

    @cached_property
    def asset_value(self) -> np.ndarray:
        """Valeur des titres par actif (négative pour un short)."""
        return np.where(self.position != 0.0, self.position * self.close, 0.0)

    @cached_property
    def account_value(self) -> np.ndarray | None:
        """Capital par compte (mode `independent`) ; None en mode `shared`."""
        return None if self.shared else self.init_cash + self.cash_cum + self.asset_value

    @cached_property
    def _curves(self) -> tuple[np.ndarray, np.ndarray]:
        return kernel.curves(self.position, self.cash_cum, self.close, self.init_cash, self.shared)

    @property
    def equity(self) -> np.ndarray:
        """Capital total par barre."""
        return self._curves[0]

    @property
    def gross(self) -> np.ndarray:
        """Somme des valeurs absolues des positions, par barre."""
        return self._curves[1]

    @cached_property
    def returns(self) -> np.ndarray:
        """Rendements du capital total ; 0 sur la première barre."""
        return _pct_change(self.equity)

    @cached_property
    def trade_records(self) -> np.ndarray:
        """Trades bruts : voir `kernel.exit_trades` pour les colonnes."""
        last_close = self.close[-1] if len(self.close) else np.empty(0)
        return kernel.exit_trades(
            self.order_col,
            self.order_idx,
            self.order_size,
            self.order_price,
            self.order_fees,
            self.order_side,
            np.ascontiguousarray(last_close),
            len(self.index),
        )

    @cached_property
    def closed_trades(self) -> np.ndarray:
        """Trades clos de `trade_records`, un champ par ligne (contigu) et un trade par colonne."""
        rec = self.trade_records
        return np.ascontiguousarray(rec[rec[:, 11] == kernel.CLOSED].T)


def _pct_change(values: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values, dtype="float64")
    if len(values) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            out[1:] = values[1:] / values[:-1] - 1.0
        out[np.isnan(out)] = 0.0
    return out


@dataclass
class BacktestResult:
    """Résultat d'une simulation : tableaux bruts (`sim`) et vues pandas dérivées."""

    sim: Simulation
    data: MarketData
    strategy: Strategy
    config: BacktestConfig
    output: Signals | Weights | Orders | OrderSlots | OrderRule
    # symboles présents dans le panel mais non négociés (ex. le lead d'un spread)
    untraded: list[str] = field(default_factory=list)
    trade_from: pd.Timestamp | None = None

    @property
    def ppy(self) -> float:
        return metrics.periods_per_year(self.data.timeframe, self.config.calendar)

    @property
    def shared(self) -> bool:
        return self.sim.shared

    @cached_property
    def portfolio(self):
        """Portefeuille vectorbt équivalent, construit à la demande (graphiques, audit)."""
        return simulate_vectorbt(
            self.data, self.output, self.config, trade_from=self.trade_from, untraded=self.untraded
        )

    def _frame(self, values: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values, index=self.sim.index, columns=self.sim.columns)

    @cached_property
    def _start(self) -> int:
        """Première barre comptée dans les métriques : celle de `trade_from`, sinon la première.

        Les barres d'avant ne servent qu'au warm-up : rendement et exposition y sont nuls,
        et les compter diluerait rendement annualisé, Sharpe, exposition et rotation.
        """
        if self.trade_from is None:
            return 0
        return int(self.sim.index.searchsorted(self.trade_from))

    @cached_property
    def asset_equity(self) -> pd.DataFrame | None:
        """Capital par compte (mode `independent`) ; None en mode `shared`."""
        return None if self.shared else self._frame(self.sim.account_value)

    @cached_property
    def equity(self) -> pd.Series:
        """Capital total : somme des comptes (`independent`) ou compte unique (`shared`)."""
        return pd.Series(self.sim.equity, index=self.sim.index, name="equity")

    @cached_property
    def returns(self) -> pd.Series:
        return pd.Series(self.sim.returns, index=self.sim.index, name="returns")

    @cached_property
    def _asset_returns(self) -> np.ndarray:
        sim = self.sim
        if not sim.shared:
            return kernel.account_returns(sim.position, sim.cash_cum, sim.close, sim.init_cash)
        # contribution = variation de (valeur des titres + cash généré) / capital total
        return kernel.contribution_returns(
            sim.position, sim.cash_cum, sim.close, sim.equity, sim.init_cash
        )

    @cached_property
    def asset_returns(self) -> pd.DataFrame:
        """Rendements par actif : par compte, ou contribution au compte partagé."""
        return self._frame(self._asset_returns)

    @cached_property
    def asset_value(self) -> pd.DataFrame:
        """Valeur des titres détenus par actif (négative pour un short)."""
        return self._frame(self.sim.asset_value)

    @cached_property
    def _benchmark(self) -> np.ndarray | None:
        name = self.config.benchmark
        if name is None:
            return None
        close, filled = self.data.close_values, self.data.close_filled
        if name == "equal_weight":
            keep = [s for s in self.data.symbols if s not in self.untraded]
        elif name in self.data.close.columns:
            keep = [name]
        else:
            raise KeyError(f"Benchmark {name!r} absent du panel")
        if len(keep) != close.shape[1]:
            cols = self.data.close.columns.get_indexer(keep)
            close = np.asfortranarray(close[:, cols])
            filled = np.asfortranarray(filled[:, cols])
        return kernel.mean_returns(close, filled)

    @cached_property
    def benchmark_returns(self) -> pd.Series | None:
        values = self._benchmark
        return (
            None if values is None else pd.Series(values, index=self.data.index, name="benchmark")
        )

    @cached_property
    def orders(self) -> pd.DataFrame:
        """Ordres exécutés : actif, date, sens, quantité, prix (glissement inclus), frais."""
        sim = self.sim
        return pd.DataFrame(
            {
                "symbol": np.asarray(sim.columns, dtype=object)[sim.order_col],
                "time": sim.index[sim.order_idx],
                "side": np.where(sim.order_side == kernel.BUY, "buy", "sell"),
                "size": sim.order_size,
                "price": sim.order_price,
                "fees": sim.order_fees,
            }
        )

    @cached_property
    def trades(self) -> pd.DataFrame:
        """Trades clos et ouverts, une ligne par trade, colonnes normalisées."""
        sim = self.sim
        rec = sim.trade_records
        return pd.DataFrame(
            {
                "symbol": np.asarray(sim.columns, dtype=object)[rec[:, 0].astype(np.int64)],
                "direction": np.where(rec[:, 10] == kernel.LONG, "long", "short"),
                "status": np.where(rec[:, 11] == kernel.CLOSED, "closed", "open"),
                "entry_time": sim.index[rec[:, 2].astype(np.int64)],
                "exit_time": sim.index[rec[:, 5].astype(np.int64)],
                "entry_price": rec[:, 3],
                "exit_price": rec[:, 6],
                "size": rec[:, 1],
                "fees": rec[:, 4] + rec[:, 7],
                "pnl": rec[:, 8],
                "return": rec[:, 9],
            }
        )

    @cached_property
    def _exposure(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.sim.gross / self.sim.equity

    @cached_property
    def exposure(self) -> pd.Series:
        """Exposition brute (valeur absolue des positions / capital), par barre."""
        return pd.Series(self._exposure, index=self.sim.index, name="gross_exposure")

    def turnover(self) -> float:
        """Rotation annualisée : notionnel échangé / capital moyen / années."""
        sim = self.sim
        traded = float((sim.order_size * sim.order_price).sum())
        equity = sim.equity[self._start :]
        years = len(equity) / self.ppy
        mean_equity = float(equity.mean()) if len(equity) else float("nan")
        return traded / mean_equity / years if years > 0 and mean_equity > 0 else float("nan")

    def summary(self) -> pd.Series:
        """Métriques globales du portefeuille (rendement, risque, trades, benchmark).

        Avec `trade_from`, elles portent sur les barres à partir de cette date, comme
        celles d'un balayage ; `equity` et `returns` gardent tout l'historique.
        """
        sim = self.sim
        start = self._start
        benchmark = self._benchmark
        keys, values = metrics.summary_arrays(
            sim.returns[start:, None],
            self.ppy,
            None if benchmark is None else benchmark[start:],
            self.config.risk_free,
        )
        out = dict(zip(keys, values[0].tolist(), strict=True))
        closed = sim.closed_trades
        trade = metrics.trade_stats_arrays(closed[8], closed[9])
        trade.pop("avg_duration")
        # préfixe sur les clés qui existent déjà au niveau des barres
        out.update({_TRADE_KEYS.get(key, key): value for key, value in trade.items()})
        if closed.shape[1]:
            times = sim.index.values  # datetime64 UTC ; to_numpy() créerait un objet par date
            held = times[closed[5].astype(np.int64)] - times[closed[2].astype(np.int64)]
            mean_held = pd.TimedeltaIndex(held).mean()
            out["avg_trade_hours"] = float(mean_held / pd.Timedelta(hours=1))
        else:
            out["avg_trade_hours"] = np.nan
        exposure = self._exposure[start:]
        out["mean_gross_exposure"] = float(exposure.mean()) if len(exposure) else np.nan
        out["time_in_market"] = float((exposure > 0).mean()) if len(exposure) else np.nan
        out["turnover"] = self.turnover()
        out["total_fees"] = float(sim.order_fees.sum())
        out["final_equity"] = float(sim.equity[-1]) if len(sim.equity) else np.nan
        return pd.Series(out, dtype="float64", name=self.strategy.name)

    def per_asset(self) -> pd.DataFrame:
        """Métriques par actif négocié (rendements, trades, frais).

        `n_trades` et `win_rate` comptent les trades clos ; `fees` et `pnl` comptent aussi
        la position encore ouverte.
        """
        sim = self.sim
        keys, values = metrics.summary_arrays(
            self._asset_returns[self._start :], self.ppy, risk_free=self.config.risk_free
        )
        table = pd.DataFrame(values, index=sim.columns, columns=keys)
        closed = sim.closed_trades
        cols = closed[0].astype(np.int64)
        n_cols = len(sim.columns)
        count = np.bincount(cols, minlength=n_cols)
        wins = np.bincount(cols, weights=(closed[8] > 0).astype("float64"), minlength=n_cols)
        table["n_trades"] = count
        with np.errstate(divide="ignore", invalid="ignore"):
            table["win_rate"] = np.where(count > 0, wins / count, np.nan)
        if len(sim.index):
            held = np.where(sim.position[-1] != 0.0, sim.position[-1] * sim.close[-1], 0.0)
            table["pnl"] = held + sim.cash_cum[-1]
        else:
            table["pnl"] = np.nan
        table["fees"] = np.bincount(sim.order_col, weights=sim.order_fees, minlength=n_cols)
        table.index.name = "symbol"
        return table.drop(index=[s for s in self.untraded if s in table.index])

    def _stop_label(self) -> str:
        if self.sim.engine == "orders":
            parts = [
                f"{name} à {value:g} {basis}"
                for name, value, basis in (
                    ("stop-loss", self.config.sl_stop, "du prix d'exécution d'entrée"),
                    ("take-profit", self.config.tp_stop, "du prix d'exécution d'entrée"),
                    ("stop suiveur", self.config.trail_stop, "du meilleur prix depuis l'entrée"),
                )
                if value is not None
            ]
            if isinstance(self.output, Orders | OrderSlots | OrderRule):
                parts.append("sorties éventuellement attachées ordre par ordre par la stratégie")
            if not parts:
                return "aucun"
            return (
                ", ".join(parts)
                + " ; testés sur l'ouverture, le haut et le bas de chaque barre suivante, et"
                + " le stop-loss dès la barre d'entrée pour le reste de celle-ci ;"
                + " le stop paie le glissement et les frais taker, le take-profit les frais maker"
            )
        parts = [
            f"{name} à {value:g} de la clôture d'entrée"
            for name, value in (
                ("stop-loss", self.config.sl_stop),
                ("take-profit", self.config.tp_stop),
            )
            if value is not None
        ]
        if not parts:
            return "aucun"
        return (
            ", ".join(parts)
            + " ; exécutés au niveau du stop, ou à l'ouverture si elle l'a déjà franchi,"
            + " sans glissement (optimiste)"
        )

    def _order_assumptions(self) -> dict[str, Any]:
        if self.sim.engine != "orders":
            notes = {"coût d'emprunt des ventes à découvert": "non modélisé"}
            if self.sim.shared:
                # le moteur d'ordres, lui, plafonne l'exposition brute à `leverage`
                notes["levier maximal"] = (
                    "non plafonné : les achats sont financés par le produit des ventes à découvert"
                )
            return notes
        config = self.config
        return {
            "frais maker (ordres limite, take-profit)": (
                config.fees if config.maker_fees is None else config.maker_fees
            ),
            "frais propres à un symbole": config.asset_fees or "aucun",
            "glissement propre à un symbole": config.asset_slippage or "aucun",
            "ordres limite": (
                "servis dès que la barre touche leur prix (optimiste)"
                if config.limit_fill == "touch"
                else "servis seulement si la barre traverse leur prix"
            ),
            "levier maximal": config.leverage,
            "vente à découvert": "autorisée" if config.allow_short else "interdite",
            "coût d'emprunt des ventes à découvert": (
                f"{config.borrow_rate:g} par an du notionnel" if config.borrow_rate else "nul"
            ),
            "funding": _funding_label(self.data),
            "capacité": _capacity_label(config),
            "impact de marché": _impact_label(config),
            "liquidation": _liquidation_label(config),
        }

    def assumptions(self) -> dict[str, Any]:
        """Hypothèses à faire figurer dans tout compte rendu de ce run."""
        index = self.data.index
        return {
            "nature": "simulation historique (pas de paper, pas d'exécution réelle)",
            "stratégie": self.strategy.name,
            "paramètres": self.strategy.params(),
            "symboles négociés": [s for s in self.data.symbols if s not in self.untraded],
            "symboles en échec": self.data.failures or "aucun",
            "période UTC": f"{index[0].isoformat()} -> {index[-1].isoformat()}",
            "négociation à partir de": (
                "début du panel" if self.trade_from is None else str(self.trade_from)
            ),
            "timeframe": self.data.timeframe,
            "source": self.data.source or "non renseignée",
            "barres": len(index),
            "capital initial": self.config.init_cash,
            "portefeuille": self.config.portfolio,
            "moteur": self.sim.engine,
            "exécution": _EXECUTION_LABEL[self.config.execution],
            "frais par ordre": self.config.fees,
            "frais fixes par ordre": self.config.fixed_fees,
            "glissement": self.config.slippage,
            "stops": self._stop_label(),
            "actifs qui cessent d'être cotés": _delisting_label(self.data, self.config),
            **self._order_assumptions(),
            "benchmark": self.config.benchmark or "aucun",
            "calendrier d'annualisation": self.config.calendar,
            "empreinte des données": self.data.fingerprint(),
        }


def _liquidation_label(config: BacktestConfig) -> str:
    threshold = (
        f"capital sous {config.maintenance_margin:g} x l'exposition brute"
        if config.maintenance_margin
        else "capital à zéro"
    )
    where = (
        "dans la barre au prix du seuil en compte séparé, à la clôture en compte partagé"
        if config.portfolio == "independent"
        else "à la clôture"
    )
    fee = f", frais de liquidation {config.liquidation_fee:g}" if config.liquidation_fee else ""
    return f"position fermée si {threshold}, {where}{fee} ; hors plafond de volume et impact"


def _delisting_label(data: MarketData, config: BacktestConfig) -> str:
    ended = [
        str(s)
        for s, last in zip(data.symbols, data.last_quotes, strict=True)
        if 0 <= last < len(data) - 1
    ]
    if not ended:
        return "aucun actif ne cesse d'être coté avant la fin"
    names = ", ".join(ended[:10]) + ("..." if len(ended) > 10 else "")
    if config.delisting == "close":
        loss = f", moins {config.delisting_loss:g}" if config.delisting_loss else ""
        return (
            f"positions fermées à la première barre sans cotation, au dernier prix{loss} ({names})"
        )
    return f"positions gardées à leur dernier prix, optimiste ({names})"


def _capacity_label(config: BacktestConfig) -> str:
    if config.max_participation is None:
        return "aucune limite : tout ordre est servi en entier, quel que soit le volume"
    rest = (
        "le reste attend les barres suivantes"
        if config.unfilled == "carry"
        else "le reste est abandonné"
    )
    return (
        f"au plus {config.max_participation:g} du volume de la barre par actif, {rest} ;"
        " une barre sans volume ne sert aucun ordre"
    )


def _impact_label(config: BacktestConfig) -> str:
    if not config.market_impact > 0:
        return "non modélisé : nos ordres ne déplacent pas le prix"
    scale = f"{config.market_impact:g} x sqrt(quantité / volume de la barre)"
    if config.impact_window is not None:
        scale = (
            f"{config.market_impact:g} x volatilité par barre ({config.impact_window} barres,"
            " connue à la barre précédente) x sqrt(quantité / volume de la barre)"
        )
    return (
        f"m = {scale} : les exécutions agressives (marché, stop, stop-loss) achètent à"
        " prix x (1 + m) et vendent à prix / (1 + m) ; ordres limite et take-profit sans impact"
    )


def _funding_label(data: MarketData) -> str:
    funding = data.funding
    if funding is None:
        return "non modélisé"
    values = funding.to_numpy()
    label = (
        f"taux par barre fournis avec les données ({int(np.count_nonzero(values))} barres "
        f"avec règlement, moyenne par barre {float(values.mean()) if values.size else 0.0:.3g}), "
        "appliqués à la position d'ouverture de la barre"
    )
    if data.funding_failures:
        label += f" ; funding indisponible, compté à zéro, pour {sorted(data.funding_failures)}"
    return label


_TRADE_KEYS = {
    "avg_return": "avg_trade_return",
    "profit_factor": "trade_profit_factor",
    "best_return": "best_trade_return",
    "worst_return": "worst_trade_return",
}

_EXECUTION_LABEL = {
    "next_open": "signal à la clôture de t, exécution à l'ouverture de t+1",
    "next_close": "signal à la clôture de t, exécution à la clôture de t+1",
    "same_close": "signal et exécution à la clôture de t (optimiste : même barre)",
}


def run_backtest(
    data: MarketData,
    strategy: Strategy,
    config: BacktestConfig | None = None,
    *,
    trade_from: pd.Timestamp | None = None,
) -> BacktestResult:
    """Simule `strategy` sur tout le panel en un seul appel au noyau.

    `trade_from` neutralise toute consigne antérieure à cette date : les barres
    précédentes ne servent qu'au warm-up des indicateurs (validation walk-forward).
    """
    config = config or BacktestConfig()
    output = strategy.generate(data)
    untraded = [s for s in strategy.untraded_symbols() if s in data.symbols]
    sim = simulate(data, output, config, trade_from=trade_from, untraded=untraded)
    return BacktestResult(
        sim=sim,
        data=data,
        strategy=strategy,
        config=config,
        output=output,
        untraded=untraded,
        trade_from=trade_from,
    )


def uses_orders(data: MarketData, output: Any, config: BacktestConfig) -> bool:
    """Vrai si la simulation passe par le moteur d'ordres général.

    C'est le cas d'un panel dont un actif cesse d'être coté avant la fin : seul le moteur
    d'ordres ferme sa position (sauf `delisting="hold"`).
    """
    return (
        isinstance(output, Orders | OrderSlots | OrderRule)
        or config.needs_orders
        or data.funding is not None
        or _closes_delisted(data, config)
    )


def simulate(
    data: MarketData,
    output: Signals | Weights | Orders | OrderSlots | OrderRule,
    config: BacktestConfig,
    *,
    trade_from: pd.Timestamp | None = None,
    untraded: Sequence[str] = (),
) -> Simulation:
    """Simule les sorties d'une stratégie et renvoie les tableaux bruts.

    Les symboles `untraded` restent disponibles pour les indicateurs mais n'ouvrent
    pas de compte : en mode `independent`, un compte oisif diluerait le rendement.
    """
    if untraded and config.portfolio == "independent":
        data = data.select([s for s in data.symbols if s not in set(untraded)])
    shared = _is_shared(output, config)
    close = data.close_filled
    base = {
        "index": data.index,
        "columns": data.close.columns,
        "shared": shared,
        "init_cash": float(config.init_cash),
        "close": close,
    }
    if uses_orders(data, output, config):
        position, cash_cum, orders = _simulate_orders(
            data, output, config, trade_from, shared, untraded
        )
        return Simulation(
            **base,
            position=position,
            cash_cum=cash_cum,
            engine="orders",
            **dict(zip(_ORDER_FIELDS, orders, strict=True)),
        )
    if config.uses_vectorbt:
        portfolio = simulate_vectorbt(
            data, output, config, trade_from=trade_from, untraded=untraded
        )
        records = portfolio.orders.records_arr
        records = records[np.lexsort((records["idx"], records["col"]))]
        orders = (
            records["col"].astype(np.int64),
            records["idx"].astype(np.int64),
            records["size"].astype("float64"),
            records["price"].astype("float64"),
            records["fees"].astype("float64"),
            records["side"].astype(np.int8),
        )
        position, cash_cum = kernel.replay_orders(len(data.index), close.shape[1], *orders)
        return Simulation(
            **base,
            position=position,
            cash_cum=cash_cum,
            engine="vectorbt",
            **dict(zip(_ORDER_FIELDS, orders, strict=True)),
        )

    price = data.open_values if config.execution == "next_open" else data.close_values
    costs = (
        float(config.init_cash),
        float(config.fees),
        float(config.fixed_fees),
        float(config.slippage),
    )
    if not shared:
        signals, start = _signal_inputs(data, output, trade_from)
        out = kernel.simulate_signals(
            price,
            *signals,
            output.has_shorts,
            config.delay,
            start,
            *costs,
            *_stop_inputs(data, config, price),
        )
        orders = kernel.flatten_orders(*out[2:])
        position, cash_cum = out[0], out[1]
    else:
        out = kernel.simulate_targets(
            price, _target_matrix(data, output, config, trade_from, untraded), *costs
        )
        position, cash_cum, orders = out[0], out[1], out[2:]
    return Simulation(
        **base,
        position=position,
        cash_cum=cash_cum,
        **dict(zip(_ORDER_FIELDS, orders, strict=True)),
    )


_ORDER_FIELDS = ("order_col", "order_idx", "order_size", "order_price", "order_fees", "order_side")


_ORDER_GUESS = 4096


def _delisting_bars(data: MarketData, config: BacktestConfig) -> np.ndarray:
    """Barre de fermeture forcée de chaque actif : la première sans cotation après la
    dernière ; `n_bars` quand il n'y en a pas (actif coté jusqu'au bout, ou `hold`)."""
    n_bars = len(data)
    last = data.last_quotes
    if config.delisting == "hold":
        return np.full(len(last), n_bars, dtype=np.int64)
    ended = (last >= 0) & (last < n_bars - 1)
    return np.where(ended, last + 1, n_bars).astype(np.int64)


def _closes_delisted(data: MarketData, config: BacktestConfig) -> bool:
    """Vrai si un actif cesse d'être coté et que sa position doit être fermée."""
    return config.delisting == "close" and bool((_delisting_bars(data, config) < len(data)).any())


def _is_shared(output: Any, config: BacktestConfig) -> bool:
    """Un seul compte pour tous les actifs ? Les poids cibles l'imposent."""
    if isinstance(output, Weights):
        return True
    return config.portfolio == "shared"


def _simulate_orders(
    data: MarketData,
    output: Signals | Weights | Orders | OrderSlots | OrderRule,
    config: BacktestConfig,
    trade_from: pd.Timestamp | None,
    shared: bool,
    untraded: Sequence[str] = (),
) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Passe la sortie d'une stratégie au moteur d'ordres général."""
    if config.uses_vectorbt:
        raise ValueError(
            "engine='vectorbt' ne simule que des signaux et des poids avec les hypothèses de"
            " base : cette stratégie ou cette configuration demande le moteur d'ordres"
            " (pour des stops comparables à vectorbt : stop_model='vectorbt' ; pour un actif"
            " qui cesse d'être coté : delisting='hold')"
        )
    nan = float("nan")
    n_bars, n_cols = data.close.shape
    start = 0 if trade_from is None else int(data.index.searchsorted(trade_from))
    stops = tuple(
        nan if value is None else float(value)
        for value in (config.sl_stop, config.tp_stop, config.trail_stop)
    )
    scalar = np.full((1, 1), nan)
    no_cancel = np.zeros((1, 1), dtype=np.bool_)
    emitted_most: int | None = None  # plus grand nombre d'ordres émis par un actif, si connu
    n_out = 1
    memory = 0
    if isinstance(output, OrderRule):
        rule = output.rule
        args = tuple(_rule_argument(value, data) for value in output.args)
        n_out = output.orders_per_bar
        memory = output.memory
    elif isinstance(output, OrderSlots):
        rule = order_engine.slots_rule
        args = _slot_arguments(output, config, data)
        if args[0].shape[1] > 1:
            emitted_most = int((~np.isnan(args[0])).sum(axis=(0, 1)).max())
    elif isinstance(output, Orders):
        rule = order_engine.frame_rule
        attached = (
            _flex_matrix(own if own is not None else default, data)
            for own, default in zip(
                (output.sl_stop, output.tp_stop, output.trail_stop),
                (config.sl_stop, config.tp_stop, config.trail_stop),
                strict=True,
            )
        )
        args = (
            _flex_matrix(output.size, data),
            np.full((1, 1), order_engine.SIZE_TYPES[output.size_type], dtype=np.int64),
            _flex_matrix(output.limit, data),
            _flex_matrix(output.stop, data),
            no_cancel if output.cancel is None else _bool_matrix(output.cancel, data),
            int(output.valid_for),
            *attached,
        )
        emitted_most = _most_per_column(~np.isnan(args[0])) if args[0].shape[0] > 1 else n_bars
    elif isinstance(output, Signals) and not shared:
        signals, start = _signal_inputs(data, output, trade_from)
        rule = order_engine.signal_rule
        args = (*signals, output.has_shorts, 1.0, *stops)
        any_signal = signals[0] | signals[1]
        if output.has_shorts:
            any_signal = any_signal | signals[2] | signals[3]
        emitted_most = _most_per_column(any_signal)
    elif isinstance(output, Signals | Weights):
        # consignes du compte partagé, données à leur barre d'exécution : on les
        # remonte du délai, le moteur d'ordres le réapplique
        plain = dataclasses.replace(config, sl_stop=None, tp_stop=None)
        target = _target_matrix(data, output, plain, trade_from, untraded)
        emitted = target
        if config.delay:
            emitted = np.full_like(target, nan)
            emitted[: -config.delay] = target[config.delay :]
        rule = order_engine.frame_rule
        args = (
            emitted,
            np.full((1, 1), order_engine.TARGET_PERCENT, dtype=np.int64),
            scalar,
            scalar,
            no_cancel,
            0,
            *(np.full((1, 1), value) for value in stops),
        )
        emitted_most = _most_per_column(~np.isnan(emitted))
        start = 0
    else:
        raise TypeError(f"Sortie de stratégie non reconnue : {type(output).__name__}")

    symbols = [str(symbol) for symbol in data.close.columns]
    taker = np.array([float((config.asset_fees or {}).get(s, config.fees)) for s in symbols])
    maker = taker.copy() if config.maker_fees is None else np.full(n_cols, float(config.maker_fees))
    slippage = np.array(
        [float((config.asset_slippage or {}).get(s, config.slippage)) for s in symbols]
    )
    funding = np.zeros((1, 1))
    if data.funding is not None:
        aligned = data.funding.reindex(index=data.index, columns=data.close.columns)
        funding = _matrix(aligned.fillna(0.0))
    volume, impact = _capacity_inputs(data, config)
    ppy = metrics.periods_per_year(data.timeframe, config.calendar)
    price = data.open_values if config.execution == "next_open" else data.close_values
    run = order_engine.run_shared if shared else order_engine.run_independent
    bars = (data.open_values, data.high_values, data.low_values, data.close_values)
    marks = (price, data.close_filled, funding)
    if config.max_participation is not None:
        emitted_most = None  # un ordre servi en plusieurs barres laisse plusieurs exécutions
    if shared:
        # le compte partagé avance barre par barre : il lit des matrices rangées par ligne
        args = tuple(_by_row(value) for value in args)
        bars = tuple(_by_row(value) for value in bars)
        marks = tuple(_by_row(value) for value in marks)
        volume, impact = _by_row(volume), _by_row(impact)
    # tampons d'ordres : au plus une exécution et une sortie attachée par ordre émis quand
    # les ordres sont connus d'avance ; sinon une estimation, corrigée par une relance
    capacity = min(
        (n_out + 1) * n_bars + 2,
        _ORDER_GUESS if emitted_most is None else 2 * emitted_most + 2,
    )
    while True:
        out = run(
            rule,
            args,
            *bars,
            *marks,
            start,
            config.delay,
            float(config.init_cash),
            taker,
            maker,
            slippage,
            float(config.fixed_fees),
            float(config.leverage),
            bool(config.allow_short),
            config.limit_fill == "through",
            float(config.borrow_rate) / ppy,
            volume,
            float("inf") if config.max_participation is None else float(config.max_participation),
            impact,
            config.unfilled == "carry",
            config.execution != "next_open",
            float(config.maintenance_margin),
            float(config.liquidation_fee),
            _delisting_bars(data, config),
            float(config.delisting_loss),
            capacity,
            n_out=n_out,
            memory=memory,
        )
        most = int(out[2].max()) if n_cols else 0
        if most <= capacity:
            break
        capacity = most  # un actif a passé plus d'ordres que prévu : on relance à sa taille
    return out[0], out[1], kernel.flatten_orders(*out[2:])


def _slot_arguments(output: OrderSlots, config: BacktestConfig, data: MarketData) -> tuple:
    """Arguments de `order_engine.slots_rule` : tableaux (emplacements, barres, actifs)."""

    def stack(values: list[np.ndarray], dtype=np.float64) -> np.ndarray:
        rows = max(v.shape[0] for v in values)
        cols = max(v.shape[1] for v in values)
        return np.ascontiguousarray(
            np.stack([np.broadcast_to(v, (rows, cols)) for v in values]), dtype=dtype
        )

    slots = output.slots
    no_cancel = np.zeros((1, 1), dtype=np.bool_)
    attached = [
        stack(
            [
                _flex_matrix(getattr(o, name) if getattr(o, name) is not None else default, data)
                for o in slots
            ]
        )
        for name, default in (
            ("sl_stop", config.sl_stop),
            ("tp_stop", config.tp_stop),
            ("trail_stop", config.trail_stop),
        )
    ]
    return (
        stack([_flex_matrix(o.size, data) for o in slots]),
        np.array([order_engine.SIZE_TYPES[o.size_type] for o in slots], dtype=np.int64),
        stack([_flex_matrix(o.limit, data) for o in slots]),
        stack([_flex_matrix(o.stop, data) for o in slots]),
        stack(
            [no_cancel if o.cancel is None else _bool_matrix(o.cancel, data) for o in slots],
            dtype=np.bool_,
        ),
        np.array([o.valid_for for o in slots], dtype=np.int64),
        *attached,
        np.array(output.oco or [0] * len(slots), dtype=np.int64),
    )


def _capacity_inputs(data: MarketData, config: BacktestConfig) -> tuple[np.ndarray, np.ndarray]:
    """Volume par barre et échelle d'impact, en 1 x 1 quand la capacité n'est pas modélisée."""
    none = np.zeros((1, 1))
    if not config.limits_capacity:
        return none, none
    volume = data.volume_values
    if not (volume > 0).any():
        raise ValueError(
            "max_participation et market_impact demandent le volume des barres : ce panel"
            " n'en a pas"
        )
    if not config.market_impact > 0:
        return volume, none
    if config.impact_window is None:
        return volume, np.full((1, 1), float(config.market_impact))
    from .. import indicators  # chargé à la demande : le module est long à importer

    # volatilité connue à la clôture précédente : l'exécution de la barre `i` ne lit que
    # des rendements jusqu'à `i - 1` ; nulle tant que la fenêtre n'est pas pleine
    sigma = indicators.rolling_std(indicators.returns(data.close), config.impact_window)
    scale = np.zeros(volume.shape, order="F")
    scale[1:] = np.nan_to_num(sigma.to_numpy(dtype="float64")[:-1]) * float(config.market_impact)
    return volume, scale


def _most_per_column(mask: np.ndarray) -> int:
    return int(mask.sum(axis=0).max()) if mask.size else 0


def _by_row(value: Any) -> Any:
    """Matrice rangée par ligne ; tout autre argument est rendu tel quel."""
    if isinstance(value, np.ndarray) and value.ndim == 2:
        return np.ascontiguousarray(value)
    return value


def _flex_matrix(value: Any, data: MarketData) -> np.ndarray:
    """Matrice (barres, actifs) alignée sur le panel, ou 1 x 1 pour un scalaire ou None."""
    if value is None:
        return np.full((1, 1), float("nan"))
    if isinstance(value, pd.DataFrame):
        frame = value if _is_aligned(value, data) else _align(value, data)
        return _matrix(frame)
    return np.full((1, 1), float(value))


def _rule_argument(value: Any, data: MarketData) -> Any:
    """Argument d'une `OrderRule` : les objets pandas sont alignés et passés en tableaux."""
    if isinstance(value, pd.DataFrame):
        frame = value if _is_aligned(value, data) else _align(value, data)
        values = frame.to_numpy()
        if values.dtype != np.bool_:
            values = frame.to_numpy(dtype="float64")
        return np.asfortranarray(values)
    if isinstance(value, pd.Series):
        return np.ascontiguousarray(value.reindex(data.index).to_numpy(dtype="float64"))
    if isinstance(value, np.ndarray):
        return np.asfortranarray(value) if value.ndim == 2 else np.ascontiguousarray(value)
    return value


def _matrix(frame: pd.DataFrame) -> np.ndarray:
    return np.asfortranarray(frame.to_numpy(dtype="float64"))


def _signal_inputs(
    data: MarketData, output: Signals, trade_from: pd.Timestamp | None
) -> tuple[list[np.ndarray], int]:
    """Quatre matrices booléennes alignées sur le panel, et la première barre négociable.

    Rien n'est décalé ici : le noyau lit le signal `delay` barres plus tôt, et ignore
    ceux qui précèdent `trade_from`.
    """
    frames = [output.entries, output.exits]
    if output.has_shorts:
        frames += [output.short_entries, output.short_exits]
    arrays = [_bool_matrix(frame, data) for frame in frames]
    if not output.has_shorts:
        arrays += [arrays[0], arrays[0]]  # jamais lus : `has_shorts` est faux
    start = 0 if trade_from is None else int(data.index.searchsorted(trade_from))
    return arrays, start


def _bool_matrix(frame: pd.DataFrame, data: MarketData) -> np.ndarray:
    if not _is_aligned(frame, data):
        frame = _align(frame, data)
    values = frame.to_numpy()
    if values.dtype != np.bool_:
        values = frame.fillna(False).to_numpy(dtype=bool)
    return np.asfortranarray(values)


def simulate_returns(
    data: MarketData,
    output: Signals | Weights,
    config: BacktestConfig,
    *,
    trade_from: pd.Timestamp | None = None,
    untraded: Sequence[str] = (),
) -> np.ndarray:
    """Rendements du capital total, sans les tableaux détaillés (balayages).

    Même résultat que `simulate(...).returns` ; les comptes indépendants passent par
    un noyau allégé qui ne conserve ni positions ni ordres.
    """
    shared = _is_shared(output, config)
    if shared or config.uses_vectorbt or uses_orders(data, output, config):
        return simulate(data, output, config, trade_from=trade_from, untraded=untraded).returns
    if untraded:
        data = data.select([s for s in data.symbols if s not in set(untraded)])
    price = data.open_values if config.execution == "next_open" else data.close_values
    signals, start = _signal_inputs(data, output, trade_from)
    equity = kernel.simulate_signals_equity(
        price,
        data.close_filled,
        *signals,
        output.has_shorts,
        config.delay,
        start,
        float(config.init_cash),
        float(config.fees),
        float(config.fixed_fees),
        float(config.slippage),
        *_stop_inputs(data, config, price),
    )
    return _pct_change(equity)


def _stop_inputs(data: MarketData, config: BacktestConfig, price: np.ndarray) -> tuple:
    """Barres OHLC brutes et niveaux de stop attendus par le noyau.

    Sans stop, le noyau ne lit pas ces matrices : on lui repasse celle des prix
    d'exécution pour ne pas en extraire trois de plus du panel.
    """
    stops = config._stops
    if np.isnan(stops[0]) and np.isnan(stops[1]):
        return (price, price, price, price, *stops)
    return (data.open_values, data.high_values, data.low_values, data.close_values, *stops)


def shared_signal_size(
    output: Signals, config: BacktestConfig, symbols: Sequence[str], untraded: Sequence[str] = ()
) -> float:
    """Fraction du capital par position d'une sortie `Signals` en compte partagé.

    Par défaut 1 / nombre d'actifs négociés, connu dès la première barre : compter ceux
    qui reçoivent un signal sur tout le panel ferait dépendre la taille du futur.
    """
    if config.position_size is not None:
        return float(config.position_size)
    traded = set(output.entries.columns) & set(symbols) - set(untraded)
    return 1.0 / max(len(traded), 1)


def _target_matrix(
    data: MarketData,
    output: Signals | Weights,
    config: BacktestConfig,
    trade_from: pd.Timestamp | None,
    untraded: Sequence[str] = (),
) -> np.ndarray:
    """Consignes du compte partagé, barre par barre (NaN = aucun ordre), délai appliqué.

    La sortie de la stratégie est d'abord alignée sur le panel : un symbole absent du
    panel n'a pas de consigne et ne compte pas dans la taille des positions.
    """
    if config.has_stops:
        raise ValueError(
            "stop_model='vectorbt' : sl_stop / tp_stop ne sont pris en charge qu'en"
            " portfolio='independent'"
        )
    scale = 1.0
    if isinstance(output, Signals):
        frames = [output.entries, output.exits]
        if output.has_shorts:
            frames += [output.short_entries, output.short_exits]
        signals = [_bool_matrix(frame, data) for frame in frames]
        if not output.has_shorts:
            signals += [np.zeros_like(signals[0])] * 2
        scale = shared_signal_size(output, config, data.symbols, untraded)
        target = _position_state(*signals)
    elif isinstance(output, Weights):
        weights = output.weights
        target = _matrix(weights if _is_aligned(weights, data) else _align(weights, data))
    else:
        raise TypeError(f"Sortie de stratégie non reconnue : {type(output).__name__}")
    price = data.open_values if config.execution == "next_open" else data.close_values
    start = 0 if trade_from is None else int(data.index.searchsorted(trade_from))
    return kernel.target_orders(
        target,
        scale,
        price,
        data.close_values,
        config.delay,
        start,
        float(config.rebalance_tolerance),
    )


def _is_aligned(frame: pd.DataFrame, data: MarketData) -> bool:
    return (frame.index is data.index or frame.index.equals(data.index)) and (
        frame.columns is data.close.columns or frame.columns.equals(data.close.columns)
    )


def simulate_vectorbt(
    data: MarketData,
    output: Signals | Weights,
    config: BacktestConfig,
    *,
    trade_from: pd.Timestamp | None = None,
    untraded: Sequence[str] = (),
):
    """Même simulation avec vectorbt, moteur de référence du noyau numba."""
    try:
        import vectorbt as vbt
    except ImportError as exc:
        raise ImportError(
            "vectorbt n'est installé qu'avec les outils de développement : `uv sync --locked`"
            " (sans --no-dev), ou choisir engine='native'"
        ) from exc

    if untraded and config.portfolio == "independent":
        data = data.select([s for s in data.symbols if s not in set(untraded)])
    price = data.open if config.execution == "next_open" else data.close
    common = {
        "fees": config.fees,
        "fixed_fees": config.fixed_fees,
        "slippage": config.slippage,
        "init_cash": config.init_cash,
        "freq": timeframe_to_freq(data.timeframe),
    }

    if isinstance(output, Signals) and config.portfolio == "independent":
        frames = [output.entries, output.exits]
        if output.has_shorts:
            frames += [output.short_entries, output.short_exits]
        frames = [_shift_bool(_align(f, data), config.delay, trade_from) for f in frames]
        kwargs = dict(common)
        if output.has_shorts:
            kwargs.update(short_entries=frames[2], short_exits=frames[3])
        if config.sl_stop is not None or config.tp_stop is not None:
            kwargs.update(
                open=data.open,
                high=data.high,
                low=data.low,
                sl_stop=config.sl_stop,
                tp_stop=config.tp_stop,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return vbt.Portfolio.from_signals(
                data.close, frames[0], frames[1], price=price, **kwargs
            )

    orders = pd.DataFrame(
        _target_matrix(data, output, config, trade_from, untraded),
        index=data.index,
        columns=data.close.columns,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vbt.Portfolio.from_orders(
            data.close,
            size=orders,
            size_type="targetpercent",
            price=price,
            group_by=True,
            cash_sharing=True,
            call_seq="auto",
            **common,
        )


def _align(frame: pd.DataFrame, data: MarketData) -> pd.DataFrame:
    """Réindexe une sortie de stratégie sur le panel (actifs absents = pas de consigne)."""
    return frame.reindex(index=data.index, columns=data.close.columns)


def _shift_bool(frame: pd.DataFrame, delay: int, trade_from: pd.Timestamp | None) -> pd.DataFrame:
    clean = frame.fillna(False).astype(bool)
    if trade_from is not None:
        clean = clean & pd.Series(clean.index >= trade_from, index=clean.index).to_numpy()[:, None]
    return clean.shift(delay, fill_value=False) if delay else clean
