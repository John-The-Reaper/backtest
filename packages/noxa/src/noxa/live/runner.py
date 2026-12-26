"""Pont entre une stratégie et un broker : le même code en simulation, en papier et en réel.

`LiveRunner.step(data)` reçoit l'historique jusqu'à la dernière barre CLÔTURÉE, appelle
`strategy.generate` comme le fait `run_backtest`, lit la dernière ligne (ce qui est connu
à cette clôture) et en déduit les ordres au marché qui amènent les positions du broker
vers la cible. Les ordres partent à la clôture et sont servis à la barre suivante : c'est
l'hypothèse `execution="next_open"` du moteur, la seule que le runner accepte.

Règles de dimensionnement, les mêmes que le moteur :

- `Signals`, `portfolio="independent"` : un sous-compte virtuel de `init_cash` par actif,
  tenu par le runner à partir des exécutions ; une entrée engage tout son cash, une
  position du même sens n'est pas rééquilibrée ;
- `Signals` en compte partagé et `Weights` : poids cible en fraction du capital du compte,
  émis seulement quand il change (comme `kernel.target_orders`).

Un seul ordre à la fois par actif : tant qu'un ordre reste ouvert chez le broker (envoyé
par ce runner ou non), aucun autre ne part sur cet actif. La décision est reprise à la
première barre où il est soldé ; un poids cible donné entre-temps est gardé jusque-là.

Avec `state_path`, l'état du runner est écrit sur disque avant et après chaque envoi, et
relu au démarrage. Un envoi en erreur n'arrête pas les autres :

- refus du broker (solde, ordre invalide, quota...) : rien n'est parti, la décision est
  reprise à la barre suivante ;
- toute autre erreur (réseau...) : l'ordre est peut-être arrivé. À la barre suivante, le
  runner le cherche par son identifiant client parmi les ordres ouverts, puis déduit son
  exécution du mouvement de la position ; il n'est renvoyé que si rien n'a bougé.

`limits` (voir `RiskLimits`) fixe une perte maximale, une taille maximale par ordre et un
fichier d'arrêt d'urgence. Une fois arrêté, le runner n'ouvre plus rien, même après un
redémarrage, jusqu'à un appel explicite à `resume()`.

`Orders` et `OrderRule` ne sont pas pris en charge. Par défaut `send=False` : le runner
calcule et journalise les ordres sans les placer. Avec un broker réel, `send=True` envoie
de vrais ordres : c'est une décision à prendre explicitement, hors de ce module.
"""

from __future__ import annotations

import json
import logging
import math
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from noxa.broker.base import Broker
from noxa.broker.exceptions import (
    AuthError,
    BrokerError,
    InsufficientFunds,
    InvalidOrder,
    OrderNotFound,
    RateLimited,
    SymbolNotFound,
)
from noxa.broker.models import Balance, OrderSide, OrderStatus

from ..data import MarketData
from ..simulation.engine import BacktestConfig, shared_signal_size
from ..strategy import Signals, Strategy, Weights, signals_to_positions
from .risk import RiskLimits

logger = logging.getLogger(__name__)

# erreurs qui prouvent que l'ordre n'est pas parti ; les autres laissent un doute
_REFUSED = (AuthError, InsufficientFunds, InvalidOrder, RateLimited, SymbolNotFound)
_STATE_VERSION = 1
# réglages qui changent les ordres du moteur et que le runner n'applique pas ; les autres
# hypothèses (impact, emprunt, liquidation...) décrivent le marché, que le broker subit déjà
_UNSUPPORTED = (
    "sl_stop",
    "tp_stop",
    "trail_stop",
    "leverage",
    "allow_short",
    "rebalance_tolerance",
    "max_participation",
    "asset_fees",
    "asset_slippage",
)


@dataclass
class PlannedOrder:
    """Ordre décidé à la clôture d'une barre."""

    time: pd.Timestamp
    symbol: str
    side: OrderSide
    quantity: float
    reference_price: float
    target: float
    sent: bool = False
    order_id: str | None = None
    client_order_id: str | None = None
    error: str | None = None
    # position du broker juste avant l'envoi, pour déduire l'exécution d'un ordre introuvable
    held_before: float = 0.0
    # consigne de poids portée par l'ordre et celle d'avant, rétablie si rien n'est exécuté
    weight: float | None = None
    previous_weight: float = 0.0


def _side(delta: float) -> OrderSide:
    return OrderSide.BUY if delta > 0 else OrderSide.SELL


@dataclass
class _Account:
    cash: float
    units: float = 0.0


@dataclass
class LiveRunner:
    """Fait tourner `strategy` barre par barre contre un `Broker` (papier ou réel)."""

    strategy: Strategy
    broker: Broker
    config: BacktestConfig = field(default_factory=BacktestConfig)
    send: bool = False
    min_quantity: float = 1e-8
    quote_currency: str | None = None
    # fichier JSON de l'état, relu au démarrage ; None = état perdu à l'arrêt
    state_path: str | Path | None = None
    limits: RiskLimits = field(default_factory=RiskLimits)
    journal: list[PlannedOrder] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.config.execution != "next_open":
            raise ValueError(
                "LiveRunner : un ordre décidé à la clôture est servi à la barre suivante,"
                " seule l'hypothèse execution='next_open' est reproductible"
            )
        default = BacktestConfig()
        ignored = [
            name for name in _UNSUPPORTED if getattr(self.config, name) != getattr(default, name)
        ]
        if ignored:
            raise ValueError(
                f"LiveRunner n'applique pas {', '.join(ignored)} : la simulation en tiendrait"
                " compte, pas les ordres réels. Les retirer de la configuration."
            )
        self._accounts: dict[str, _Account] = {}
        self._emitted: dict[str, float] = {}
        # poids cibles retenus par un ordre encore ouvert, à reprendre une fois celui-ci soldé
        self._deferred: dict[str, float] = {}
        # ordres envoyés et pas encore soldés, par identifiant client
        self._pending: dict[str, PlannedOrder] = {}
        self._first_bar: pd.Timestamp | None = None
        self._last_bar: pd.Timestamp | None = None
        # motif de l'arrêt en cours, None quand le runner est libre d'ouvrir des positions
        self.halted: str | None = None
        self._reference_capital: float | None = None
        if self.state_path is not None:
            self.state_path = Path(self.state_path)
            if self.state_path.exists():
                self._load()

    # ------------------------------------------------------------------------- #
    def step(self, data: MarketData) -> list[PlannedOrder]:
        """Décide les ordres à la clôture de la dernière barre de `data`.

        `data` commence toujours à la même barre et s'allonge à chaque appel.
        """
        closing = self.guard(data)
        if self.halted is not None and self.limits.on_halt == "flatten":
            return closing
        self._check_history(data)
        if len(data) <= self.strategy.warmup:
            return []
        output = self.strategy.generate(data)
        untraded = set(self.strategy.untraded_symbols())
        symbols = [s for s in data.symbols if s not in untraded]
        close = data.close.iloc[-1]
        time = data.index[-1]
        if isinstance(output, Signals) and self.config.portfolio == "independent":
            targets = self._independent_targets(output, symbols, close)
        elif isinstance(output, Signals | Weights):
            targets = self._shared_targets(output, data, symbols, close)
        else:
            raise TypeError(
                f"LiveRunner ne prend pas en charge {type(output).__name__} :"
                " seulement Signals et Weights"
            )
        self._last_bar = time
        planned = []
        for symbol, target in targets.items():
            if self.send and self._has_open_order(symbol):
                logger.warning("%s : ordre encore ouvert, décision reportée (%s)", symbol, time)
                continue
            price = float(close[symbol])
            # lue après les ordres ouverts : un ordre servi entre les deux y figure déjà
            held = self.broker.get_position(symbol).quantity
            # la consigne n'est plus à reprendre : elle est traitée ici, ou rétablie par `_undo`
            weight = self._deferred.pop(symbol, None)
            previous = self._emitted.get(symbol, 0.0)
            if weight is not None:
                self._emitted[symbol] = weight
            account = self._accounts.get(symbol)
            if account is not None and target == account.units and held * target > 0:
                continue  # position gardée : un écart de quantité ne vaut pas un ordre
            delta = target - held
            if not math.isfinite(price) or abs(delta) < self.min_quantity:
                continue
            blocked = self._blocked(held, target, price)
            if blocked is not None:
                refused = PlannedOrder(time, symbol, _side(delta), abs(delta), price, target)
                refused.error = blocked
                logger.error("%s : ordre bloqué, %s", symbol, blocked)
                planned.append(refused)
                self.journal.append(refused)
                # un retournement bloqué ferme tout de même la position ; la consigne reste
                # à reprendre quand la limite ne s'appliquera plus
                flips = target * held < 0
                if weight is not None:
                    self._deferred[symbol] = weight
                    weight = 0.0 if flips else None
                    self._emitted[symbol] = 0.0 if flips else previous
                if not flips:
                    continue
                target, delta = 0.0, -held
            order = PlannedOrder(
                time,
                symbol,
                _side(delta),
                abs(delta),
                price,
                target,
                held_before=held,
                weight=weight,
                previous_weight=previous,
            )
            planned.append(order)
            self.journal.append(order)
            if self.send:
                self._place(order)
        if self.limits.max_loss is not None and self._reference_capital is None:
            self._reference_capital = self._capital(data.close.ffill().iloc[-1])
        self._save()
        return planned

    def _check_history(self, data: MarketData) -> None:
        """Refuse un historique qui ne commence plus à la même barre.

        L'état de la stratégie est recalculé depuis la première barre : une fenêtre
        glissante oublie les entrées anciennes et déplace les rééquilibrages.
        """
        first = data.index[0]
        if self._first_bar is None:
            self._first_bar = first
        elif first != self._first_bar:
            raise ValueError(
                f"LiveRunner : l'historique commence le {first.isoformat()}, et non plus le"
                f" {self._first_bar.isoformat()}. Une fenêtre glissante créerait de faux ordres :"
                " toujours fournir l'historique depuis la même barre."
            )

    # ------------------------------------------------------------------------- #
    def guard(self, data: MarketData) -> list[PlannedOrder]:
        """Vérifie les limites sans consulter la stratégie ; renvoie les fermetures décidées.

        `step` commence par là. À appeler aussi entre deux barres, avec les derniers prix
        connus, pour qu'un arrêt d'urgence n'attende pas la prochaine clôture.
        """
        self._settle()
        close = data.close.ffill().iloc[-1]
        if self.halted is None:
            reason = self._breach(close)
            if reason is None:
                return []
            self.halt(reason)
        if self.send and self._cancel_openings():
            self._settle()
        planned = []
        if self.limits.on_halt == "flatten":
            untraded = set(self.strategy.untraded_symbols())
            for symbol in data.symbols:
                if symbol in untraded:
                    continue
                try:
                    order = self._close_position(symbol, float(close[symbol]), data.index[-1])
                except BrokerError as exc:  # les autres positions doivent être fermées quand même
                    logger.error("%s : fermeture impossible pour l'instant (%s)", symbol, exc)
                    continue
                if order is not None:
                    planned.append(order)
        self._save()
        return planned

    def halt(self, reason: str) -> None:
        """Arrête les ouvertures ; les fermetures partent au prochain `guard` ou `step`."""
        self.halted = reason
        logger.critical("LiveRunner arrêté : %s", reason)
        self._save()

    def resume(self) -> None:
        """Lève l'arrêt ; la perte est ensuite comptée depuis le capital du prochain `step`."""
        self.halted = None
        self._reference_capital = None
        self._save()

    def _breach(self, close: pd.Series) -> str | None:
        """Motif d'arrêt si une limite est franchie."""
        limits = self.limits
        if limits.kill_file is not None and Path(limits.kill_file).exists():
            return f"fichier d'arrêt {limits.kill_file} présent"
        if limits.max_loss is None or self._reference_capital is None:
            return None
        capital = self._capital(close)
        if not math.isfinite(capital):
            return "capital incalculable : une position n'a pas de prix"
        loss = 1.0 - capital / self._reference_capital
        if loss >= limits.max_loss:
            return f"perte de {loss:.2%}, limite {limits.max_loss:.2%}"
        return None

    def _capital(self, close: pd.Series) -> float:
        """Capital suivi : somme des sous-comptes s'il y en a, sinon celui du broker."""
        if not self._accounts:
            return self._equity(close)
        return sum(
            account.cash
            + (account.units * float(close.get(symbol, math.nan)) if account.units else 0.0)
            for symbol, account in self._accounts.items()
        )

    def _blocked(self, held: float, target: float, price: float) -> str | None:
        """Motif de blocage de la part de l'ordre qui ouvre ou agrandit une position."""
        opened = abs(target) if target * held < 0 else abs(target) - abs(held)
        if opened < self.min_quantity:
            return None
        if self.halted is not None:
            return f"runner arrêté ({self.halted})"
        limit = self.limits.max_order_value
        if limit is not None and opened * price > limit:
            return f"valeur {opened * price:g} au-dessus de la limite {limit:g}"
        return None

    def _cancel_openings(self) -> bool:
        """Annule nos ordres encore ouverts qui agrandiraient une position."""
        canceled = False
        for order in self._pending.values():
            sign = 1.0 if order.side == OrderSide.BUY else -1.0
            reduces = sign * order.held_before < 0 and order.quantity <= abs(order.held_before)
            if order.order_id is None or reduces:
                continue
            try:
                self.broker.cancel_order(order.order_id, order.symbol)
                canceled = True
            except BrokerError as exc:
                logger.error("%s : annulation impossible (%s)", order.symbol, exc)
        return canceled

    def _close_position(self, symbol: str, price: float, time: pd.Timestamp) -> PlannedOrder | None:
        if self.send and self._has_open_order(symbol):
            logger.error("%s : fermeture en attente d'un ordre encore ouvert", symbol)
            return None
        if self._emitted.get(symbol, 0.0) != 0.0:
            # après `resume`, la dernière consigne de la stratégie sera reprise
            self._deferred.setdefault(symbol, self._emitted[symbol])
            self._emitted[symbol] = 0.0
        held = self.broker.get_position(symbol).quantity
        if abs(held) < self.min_quantity:
            return None
        order = PlannedOrder(time, symbol, _side(-held), abs(held), price, 0.0, held_before=held)
        self.journal.append(order)
        if self.send:
            self._place(order)
        return order

    def _place(self, order: PlannedOrder) -> None:
        """Envoie `order` ; il est noté en attente avant l'envoi, qui peut être interrompu."""
        order.client_order_id = f"bt-{uuid.uuid4().hex[:24]}"
        self._pending[order.client_order_id] = order
        self._save()
        try:
            placed = self.broker.place_order(
                order.symbol, order.side, order.quantity, client_order_id=order.client_order_id
            )
        except _REFUSED as exc:
            order.error = f"{type(exc).__name__}: {exc}"
            logger.error("%s : ordre refusé, repris à la barre suivante (%s)", order.symbol, exc)
            del self._pending[order.client_order_id]
            self._undo(order)
        except BrokerError as exc:
            order.error = f"{type(exc).__name__}: {exc}"
            logger.error(
                "%s : envoi incertain, vérifié à la barre suivante (%s)", order.symbol, exc
            )
        else:
            order.sent = True
            order.order_id = placed.id
        self._save()

    def _undo(self, order: PlannedOrder) -> None:
        """Rien n'a été exécuté : la consigne de poids est à reprendre, sauf si remplacée."""
        if order.weight is not None:
            self._emitted[order.symbol] = order.previous_weight
            self._deferred.setdefault(order.symbol, order.weight)

    # ------------------------------------------------------------------------- #
    def _has_open_order(self, symbol: str) -> bool:
        """Vrai si un ordre sur `symbol` n'est pas soldé, même envoyé par un autre processus."""
        if any(planned.symbol == symbol for planned in self._pending.values()):
            return True
        return bool(self.broker.get_open_orders(symbol))

    def _independent_targets(
        self, output: Signals, symbols: list[str], close: pd.Series
    ) -> dict[str, float]:
        state = signals_to_positions(
            output.entries, output.exits, output.short_entries, output.short_exits
        ).iloc[-1]
        costs = 1.0 + self.config.fees
        targets = {}
        for symbol in symbols:
            account = self._accounts.setdefault(symbol, _Account(float(self.config.init_cash)))
            wanted = float(state.get(symbol, 0.0))
            units = account.units
            if wanted == 0.0:
                targets[symbol] = 0.0
            elif np.sign(units) == wanted:
                targets[symbol] = units  # pas de rééquilibrage, comme le moteur
            else:
                price = float(close[symbol]) * (1.0 + self.config.slippage)
                equity = account.cash + units * float(close[symbol])
                spend = max(equity - self.config.fixed_fees, 0.0)
                targets[symbol] = wanted * spend / (price * costs)
        return targets

    def _shared_targets(
        self, output: Signals | Weights, data: MarketData, symbols: list[str], close: pd.Series
    ) -> dict[str, float]:
        if isinstance(output, Signals):
            frames = [output.entries, output.exits, output.short_entries, output.short_exits]
            scale = shared_signal_size(output, self.config, symbols)
            weights = signals_to_positions(*frames).iloc[-1] * scale
        else:
            rows = output.weights.reindex(columns=data.close.columns)
            weights = rows.iloc[-1]
            if self._last_bar is not None:
                # dernière consigne depuis la barre déjà traitée : le runner a pu être arrêté
                missed = rows.loc[rows.index > self._last_bar]
                if len(missed) > 1:
                    weights = missed.ffill().iloc[-1]
        equity = self._equity(close)
        targets = {}
        for symbol in symbols:
            wanted = float(weights.get(symbol, np.nan))
            deferred = self._deferred.pop(symbol, math.nan)
            if math.isnan(wanted):
                wanted = deferred
            if math.isnan(wanted) or wanted == self._emitted.get(symbol, 0.0):
                continue
            # à reprendre tant que `step` ne l'a pas traitée (ordre ouvert, interruption...)
            self._deferred[symbol] = wanted
            targets[symbol] = wanted * equity / float(close[symbol])
        return targets

    def _equity(self, close: pd.Series) -> float:
        balances = self.broker.get_balance()
        currency = self.quote_currency or self._infer_currency(balances, close.index)
        cash = sum(b.total for b in balances if b.currency == currency)
        held = 0.0
        for symbol in close.index:
            quantity = self.broker.get_position(symbol).quantity
            if quantity:
                held += quantity * float(close[symbol])
        return cash + held

    @staticmethod
    def _infer_currency(balances: list[Balance], symbols: pd.Index) -> str:
        """Devise du cash quand `quote_currency` n'est pas donné ; erreur au moindre doute."""
        pairs = [str(s).split("/") for s in symbols if "/" in str(s)]
        quotes = {pair[1] for pair in pairs}
        currencies = {b.currency for b in balances}
        if len(quotes) == 1 and quotes <= currencies:
            return quotes.pop()
        if len(currencies) == 1 and not currencies & {pair[0] for pair in pairs}:
            return currencies.pop()
        raise ValueError(
            f"LiveRunner : devise du capital ambiguë parmi {sorted(currencies)},"
            " préciser quote_currency"
        )

    def _settle(self) -> None:
        """Reporte dans les sous-comptes les exécutions des ordres envoyés."""
        for key, planned in list(self._pending.items()):
            if planned.order_id is None:
                planned.order_id = self._find_open(planned)
            order = None
            if planned.order_id is not None:
                try:
                    order = self.broker.get_order(planned.order_id, planned.symbol)
                except OrderNotFound:
                    logger.warning("%s : ordre %s introuvable", planned.symbol, planned.order_id)
                    found = self._find_open(planned)  # le broker a pu changer d'identifiant
                    if found is not None:
                        planned.order_id = found
                        order = self.broker.get_order(found, planned.symbol)
            if order is not None:
                planned.sent = True
                if order.status in (OrderStatus.NEW, OrderStatus.PARTIALLY_FILLED):
                    continue
                filled = order.filled_quantity
                price = order.avg_fill_price or planned.reference_price
                fee = order.raw.get("fee")
                # un ordre annulé par l'arrêt est à reprendre après `resume`
                retry = order.status == OrderStatus.REJECTED or self.halted is not None
            else:
                filled = self._filled_from_position(planned)
                price, fee, retry = planned.reference_price, None, True
                logger.warning(
                    "%s : exécution déduite de la position, %g sur %g, au prix de décision",
                    planned.symbol,
                    filled,
                    planned.quantity,
                )
            del self._pending[key]
            if not filled:
                if retry:
                    self._undo(planned)
                continue
            planned.sent = True
            if not isinstance(fee, int | float):  # absent, ou au format propre au broker
                fee = filled * price * self.config.fees + self.config.fixed_fees
            account = self._accounts.get(planned.symbol)
            if account is not None:
                kept = self._kept_after_fee(planned, filled)
                if kept < filled:  # frais pris sur les jetons achetés, pas sur le cash
                    account.units -= filled - kept
                    fee = 0.0
                sign = 1.0 if planned.side == OrderSide.BUY else -1.0
                account.cash -= sign * filled * price + fee
                account.units += sign * filled

    def _kept_after_fee(self, planned: PlannedOrder, filled: float) -> float:
        """Quantité gardée d'un achat, quand le broker prend ses frais dans l'actif acheté.

        Un manque de plus de 1 % n'est pas pris pour des frais : position pas encore à jour
        chez le broker, ou modifiée à la main.
        """
        if planned.side != OrderSide.BUY:
            return filled
        kept = self.broker.get_position(planned.symbol).quantity - planned.held_before
        return kept if 0.99 * filled <= kept <= filled - self.min_quantity else filled

    def _find_open(self, planned: PlannedOrder) -> str | None:
        """Identifiant broker d'un envoi incertain, s'il figure parmi les ordres ouverts."""
        for order in self.broker.get_open_orders(planned.symbol):
            # IBKR ne rend l'identifiant client que dans `raw["orderRef"]`
            if planned.client_order_id in (order.client_order_id, order.raw.get("orderRef")):
                return order.id
        return None

    def _filled_from_position(self, planned: PlannedOrder) -> float:
        """Quantité exécutée déduite du mouvement de la position depuis l'envoi."""
        moved = self.broker.get_position(planned.symbol).quantity - planned.held_before
        if planned.side == OrderSide.SELL:
            moved = -moved
        return min(moved, planned.quantity) if moved >= self.min_quantity else 0.0

    # ------------------------------------------------------------------------- #
    def _identity(self) -> dict:
        """Ce qui doit rester identique pour reprendre un état."""
        identity = {
            "strategy": self.strategy.name,
            "params": self.strategy.params(),
            "config": self.config.to_dict(),
            "broker": self.broker.name,
            "paper": self.broker.paper,
        }
        return json.loads(json.dumps(identity, default=str))

    def _save(self) -> None:
        """Écrit l'état d'un bloc (fichier temporaire puis renommage) ; rien si `send=False`."""
        if self.state_path is None or not self.send:
            return
        state = {
            "version": _STATE_VERSION,
            "identity": self._identity(),
            "first_bar": None if self._first_bar is None else self._first_bar.isoformat(),
            "last_bar": None if self._last_bar is None else self._last_bar.isoformat(),
            "accounts": {symbol: asdict(account) for symbol, account in self._accounts.items()},
            "emitted": self._emitted,
            "deferred": self._deferred,
            "halted": self.halted,
            "reference_capital": self._reference_capital,
            "pending": [
                {**asdict(order), "time": order.time.isoformat(), "side": order.side.value}
                for order in self._pending.values()
            ],
        }
        path = Path(self.state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=1, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)

    def _load(self) -> None:
        path = Path(self.state_path)
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            version, identity = state["version"], state["identity"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"LiveRunner : état illisible dans {path} ({exc})") from exc
        if version != _STATE_VERSION or identity != self._identity():
            raise ValueError(
                f"LiveRunner : {path} vient d'une autre stratégie, configuration ou d'un autre"
                " broker ; choisir un autre fichier pour repartir de zéro"
            )
        first_bar = state.get("first_bar")  # absent des états écrits avant cette vérification
        self._first_bar = None if first_bar is None else pd.Timestamp(first_bar)
        last_bar = state["last_bar"]
        self._last_bar = None if last_bar is None else pd.Timestamp(last_bar)
        self._accounts = {s: _Account(**account) for s, account in state["accounts"].items()}
        self._emitted = dict(state["emitted"])
        self._deferred = dict(state["deferred"])
        self.halted = state["halted"]
        self._reference_capital = state["reference_capital"]
        for row in state["pending"]:
            order = PlannedOrder(
                **{**row, "time": pd.Timestamp(row["time"]), "side": OrderSide(row["side"])}
            )
            self._pending[order.client_order_id] = order
