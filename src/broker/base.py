from __future__ import annotations

import time
from abc import ABC, abstractmethod

from .exceptions import BrokerError, InvalidOrder, OrderNotFound
from .models import Balance, Order, OrderSide, OrderStatus, OrderType, Position, Quote


class Broker(ABC):
    """
    Interface minimale pour un broker d'execution.

    Toute nouvelle integration (ccxt, ib_insync, REST custom, ...) implemente
    cette interface. Les ordres sont normalises dans `Order`, les positions
    dans `Position`, les soldes dans `Balance`. Les exceptions natives doivent
    etre wrappees dans `broker.exceptions.*`.
    """

    name: str  # "binance" | "ibkr" | "saxo"
    paper: bool  # True = testnet/sim
    _CONFIRM_S = 5.0  # delai maximal pour connaitre l'etat final d'un ordre annule

    @abstractmethod
    def place_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
        price: float | None = None,
        client_order_id: str | None = None,
        outside_rth: bool = False,
    ) -> Order:
        """Place un ordre. Pour LIMIT, `price` est obligatoire.

        `outside_rth=True` autorise l'execution hors RTH (pre/after market).
        Seul IBKR utilise reellement ce flag (set sur l'attribut
        ib_insync.Order.outsideRth). Binance (crypto 24/7) et Saxo l'ignorent.
        """
        raise NotImplementedError

    @abstractmethod
    def cancel_order(self, order_id: str, symbol: str | None = None) -> Order:
        """Annule un ordre par id. `symbol` peut etre requis selon le broker."""
        raise NotImplementedError

    @abstractmethod
    def get_order(self, order_id: str, symbol: str | None = None) -> Order:
        """Recupere l'etat courant d'un ordre par id."""
        raise NotImplementedError

    @abstractmethod
    def get_open_orders(self, symbol: str | None = None) -> list[Order]:
        """Liste les ordres ouverts (eventuellement filtres par symbole)."""
        raise NotImplementedError

    @abstractmethod
    def get_position(self, symbol: str) -> Position:
        """Position courante sur `symbol`. Quantite = 0 si absente."""
        raise NotImplementedError

    @abstractmethod
    def get_balance(self) -> list[Balance]:
        """Liste des soldes par devise."""
        raise NotImplementedError

    @abstractmethod
    def get_quote(self, symbol: str) -> Quote:
        """Snapshot bid/ask. Necessaire pour smart_buy / smart_sell."""
        raise NotImplementedError

    def validate(self, symbol: str) -> None:
        """Verifie que le symbole est tradable. No-op par defaut."""
        return

    def disconnect(self) -> None:
        """Libere les ressources (socket, session). No-op par defaut."""
        return

    # ---- Smart entry (climbing limit + market fallback) ----------------

    def smart_buy(
        self,
        symbol: str,
        quantity: float,
        max_wait_s: float = 10.0,
        steps: int = 3,
        allow_market_fallback: bool = True,
        poll_interval_s: float = 0.5,
        outside_rth: bool = False,
    ) -> Order:
        """
        Achat au meilleur prix possible en au plus `max_wait_s` secondes.

        Strategie generique (LIMIT grimpant) :
          1) Lit le quote bid/ask, calcule le mid
          2) Poste un LIMIT au mid, puis grimpe par paliers vers ask sur `steps` etapes
          3) A chaque palier, attend `max_wait_s / steps` secondes en pollant
          4) Cancel si pas rempli, repart sur la quantite restante au palier suivant
          5) Au dernier palier, optionnellement bascule en MARKET pour garantir le fill
             (LIMIT @ ask+0.5%% si `outside_rth=True`, IBKR refusant MARKET hors RTH)

        Les brokers peuvent override (ex: IBKR utilise MIDPRICE natif si en RTH).
        """
        return self._smart_entry_climb(
            symbol, OrderSide.BUY, quantity, max_wait_s, steps,
            allow_market_fallback, poll_interval_s, outside_rth,
        )

    def smart_sell(
        self,
        symbol: str,
        quantity: float,
        max_wait_s: float = 10.0,
        steps: int = 3,
        allow_market_fallback: bool = True,
        poll_interval_s: float = 0.5,
        outside_rth: bool = False,
    ) -> Order:
        """Vente au meilleur prix possible. Symetrique de `smart_buy`."""
        return self._smart_entry_climb(
            symbol, OrderSide.SELL, quantity, max_wait_s, steps,
            allow_market_fallback, poll_interval_s, outside_rth,
        )

    def _smart_entry_climb(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        max_wait_s: float,
        steps: int,
        allow_market_fallback: bool,
        poll_interval_s: float,
        outside_rth: bool = False,
    ) -> Order:
        if steps < 1:
            raise InvalidOrder("steps doit etre >= 1")
        if quantity <= 0:
            raise InvalidOrder("quantity doit etre > 0")

        quote = self.get_quote(symbol)
        bid, ask, mid = quote.bid, quote.ask, quote.mid
        if bid <= 0 or ask <= 0 or ask < bid:
            raise InvalidOrder(f"quote invalide pour {symbol} : bid={bid} ask={ask}")

        # Prix par palier : mid -> ask (BUY) ou mid -> bid (SELL).
        # steps=1 -> [mid], steps=3 -> [mid, mid+1/3*delta, mid+2/3*delta].
        if side == OrderSide.BUY:
            prices = [mid + i * (ask - mid) / steps for i in range(steps)]
        else:
            prices = [mid - i * (mid - bid) / steps for i in range(steps)]

        step_time = max_wait_s / steps
        remaining = float(quantity)
        last_order: Order | None = None

        for price in prices:
            if remaining <= 0:
                break
            order = self.place_order(symbol, side, remaining, OrderType.LIMIT,
                                     price=price, outside_rth=outside_rth)
            last_order = order
            deadline = time.monotonic() + step_time
            while time.monotonic() < deadline:
                self._pause(poll_interval_s)
                current = self._safe_get_order(order.id, symbol)
                if current is not None and current.status == OrderStatus.FILLED:
                    return current
            # timeout : annule, puis ne repart que sur ce qui n'est surement pas rempli
            last_order = self._cancel_and_confirm(order.id, symbol, poll_interval_s)
            if last_order.status == OrderStatus.FILLED:
                return last_order
            remaining -= last_order.filled_quantity

        if remaining > 0 and allow_market_fallback:
            if outside_rth:
                # MARKET refuse hors RTH par IBKR. On utilise un LIMIT agressif
                # cross-spread sur le quote frais : ask*1.005 (BUY) / bid*0.995 (SELL).
                fresh = self.get_quote(symbol)
                fb_price = fresh.ask * 1.005 if side == OrderSide.BUY else fresh.bid * 0.995
                return self.place_order(symbol, side, remaining, OrderType.LIMIT,
                                        price=fb_price, outside_rth=True)
            return self.place_order(symbol, side, remaining, OrderType.MARKET)
        if remaining > 0:
            raise InvalidOrder(
                f"smart_{side.value} {symbol} : {remaining}/{quantity} non remplis apres {max_wait_s}s "
                f"(allow_market_fallback=False)"
            )
        return last_order  # type: ignore[return-value]

    def _pause(self, seconds: float) -> None:
        """Attente entre deux lectures d'un ordre (IBKR y traite ses evenements)."""
        time.sleep(seconds)

    def _cancel_and_confirm(self, order_id: str, symbol: str, poll_interval_s: float) -> Order:
        """Annule un ordre et attend son etat final, relu chez le broker.

        Tant que l'ordre peut encore etre rempli, en renvoyer un autre risquerait un
        doublon : sans etat final apres `_CONFIRM_S` secondes, leve `BrokerError`.
        """
        reason = ""
        try:
            self.cancel_order(order_id, symbol=symbol)
        except BrokerError as e:  # peut-etre deja rempli : la relecture tranche
            reason = f" ({e})"
        deadline = time.monotonic() + self._CONFIRM_S
        while True:
            current = self._safe_get_order(order_id, symbol)
            if current is not None and current.status not in (
                OrderStatus.NEW, OrderStatus.PARTIALLY_FILLED,
            ):
                return current
            if time.monotonic() >= deadline:
                raise BrokerError(
                    f"{symbol} : etat final de l'ordre {order_id} inconnu apres annulation{reason}. "
                    "Rien d'autre n'est envoye : verifier l'ordre chez le broker."
                )
            self._pause(poll_interval_s)

    def _safe_get_order(self, order_id: str, symbol: str | None) -> Order | None:
        try:
            return self.get_order(order_id, symbol=symbol)
        except (OrderNotFound, BrokerError):
            return None
