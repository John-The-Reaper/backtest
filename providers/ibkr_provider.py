from __future__ import annotations

import math
import random
import time
from datetime import datetime, timezone
from typing import List, Optional

import pandas as pd

from .base import Provider


class IBKRDataError(RuntimeError):
    """Requete historique IBKR non aboutie (timeout) : donnees incompletes."""


class IBKRProvider(Provider):
    """
    Provider Interactive Brokers via ib_async (TWS/IB Gateway requis).

    Prerequis:
      - TWS ou IB Gateway lance et logge
      - "Enable ActiveX and Socket Clients" coche dans API settings
      - Port API ouvert (par defaut 4002 paper / 4001 live pour IB Gateway,
        7497 paper / 7496 live pour TWS)

    Timeframes supportes (mapping vers `barSizeSetting`):
      1m, 2m, 3m, 5m, 10m, 15m, 20m, 30m, 1h, 2h, 3h, 4h, 8h, 1d, 1w, 1mo

    Notes:
      - clientId aleatoire par defaut pour eviter les collisions
      - une seule connexion persistante reutilisee entre les fetch
      - les symboles sont resolus en Stock SMART/USD par defaut; passer un
        Contract ib_async directement pour les futures/forex/options
      - les grosses plages sont decoupees en tranches (`_CHUNK_DAYS` par
        timeframe): IBKR rejette ou timeout les durees trop longues en intraday
      - le debut de plage est borne au head timestamp du contrat (premier
        point de donnee disponible) pour ne pas requeter avant l'IPO
      - `min_request_interval` espace les requetes historiques pour rester
        sous le pacing IBKR (~60 requetes / 10 min -> 10s par defaut).
        Baisser a 2-3s pour des petits fetchs interactifs, garder 10s pour
        les gros telechargements type 100 symboles x 10 ans
    """

    name = "ibkr"

    _TF_MAP = {
        "1m": "1 min",
        "2m": "2 mins",
        "3m": "3 mins",
        "5m": "5 mins",
        "10m": "10 mins",
        "15m": "15 mins",
        "20m": "20 mins",
        "30m": "30 mins",
        "1h": "1 hour",
        "2h": "2 hours",
        "3h": "3 hours",
        "4h": "4 hours",
        "8h": "8 hours",
        "1d": "1 day",
        "1w": "1 week",
        "1mo": "1 month",
    }

    # Taille max d'une tranche (en jours calendaires) par timeframe.
    # Valeurs pratiques constatees: au-dela IBKR rejette ("invalid duration")
    # ou timeout. 1 an en 1h passe de facon fiable; les bougies < 30m sont
    # beaucoup plus limitees.
    # FIXME(KNOWN_ISSUES.md #1): 1 requete par jour en 1m, tres lent ; IBKR accepte "10 D".
    _CHUNK_DAYS = {
        "1m": 1,
        "2m": 2,
        "3m": 7,
        "5m": 7,
        "10m": 14,
        "15m": 14,
        "20m": 30,
        "30m": 30,
        "1h": 365,
        "2h": 365,
        "3h": 365,
        "4h": 365,
        "8h": 365,
        "1d": 3650,
        "1w": 3650,
        "1mo": 3650,
    }

    # Tranches vides consecutives tolerees avant d'arreter de remonter dans
    # le passe. > 4 pour survivre aux plus longues fermetures du marche US
    # (jour ferie accole a un week-end) quand les tranches font 1-2 jours.
    _MAX_EMPTY_CHUNKS = 5

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4002,
        client_id: Optional[int] = None,
        what_to_show: str = "TRADES",
        use_rth: bool = True,
        timeout: float = 15.0,
        min_request_interval: float = 10.0,
        request_timeout: float = 120.0,
    ) -> None:
        try:
            from ib_async import IB  # noqa: F401
        except ImportError as e:
            raise ImportError("ib_async requis: pip install ib_async") from e

        self.host = host
        self.port = port
        self.client_id = client_id if client_id is not None else random.randint(1000, 9999)
        self.what_to_show = what_to_show
        self.use_rth = use_rth
        self.timeout = timeout
        self.min_request_interval = min_request_interval
        # Delai max d'une requete historique. IBKR met les requetes en file (40-60 s
        # chacune une fois le pacing enclenche) : l'ancien defaut ib_async de 60 s
        # coupait en renvoyant [] sans erreur.
        self.request_timeout = request_timeout
        self._last_request = 0.0  # time.monotonic() de la derniere requete
        self._ib = None

    # ---- Connexion -----------------------------------------------------

    def _ensure_connected(self):
        from ib_async import IB

        if self._ib is None or not self._ib.isConnected():
            self._ib = IB()
            self._ib.connect(self.host, self.port, clientId=self.client_id, timeout=self.timeout)
        return self._ib

    def disconnect(self) -> None:
        if self._ib is not None and self._ib.isConnected():
            self._ib.disconnect()
        self._ib = None

    def __deepcopy__(self, memo):
        # Pas de copie de socket : on rend une instance neuve, non connectee,
        # avec un clientId different pour eviter la collision.
        # NB: le rate limiter est par instance, donc par worker — le pacing
        # IBKR etant par compte, garder max_workers=1 pour les gros runs.
        return IBKRProvider(
            host=self.host,
            port=self.port,
            client_id=None,
            what_to_show=self.what_to_show,
            use_rth=self.use_rth,
            timeout=self.timeout,
            min_request_interval=self.min_request_interval,
            request_timeout=self.request_timeout,
        )

    # ---- Pacing ----------------------------------------------------------

    def _throttle(self) -> None:
        """Garantit min_request_interval secondes entre deux requetes."""
        if self.min_request_interval <= 0:
            return
        wait = self._last_request + self.min_request_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

    # ---- Provider API --------------------------------------------------

    def _to_bar_size(self, timeframe: str) -> str:
        if timeframe not in self._TF_MAP:
            raise ValueError(
                f"Timeframe '{timeframe}' non supporte par IBKR. Valides: {sorted(self._TF_MAP)}"
            )
        return self._TF_MAP[timeframe]

    @staticmethod
    def _build_duration(start_ms: int, end_ms: int) -> str:
        """Convertit la plage en durationStr IBKR ('86400 S', '11 D', '2 Y', ...).

        IBKR lit "N D" comme N *sessions de trading*, pas N x 24 h : jusqu'a 24 h
        on demande donc des secondes, et au-dela une session de plus que de jours
        calendaires pour ne pas perdre le debut d'une session partielle. Le surplus
        est filtre et dedoublonne par `fetch`.
        """
        delta_s = max(1, math.ceil((end_ms - start_ms) / 1000))
        if delta_s <= 86400:
            return f"{delta_s} S"
        days = math.ceil(delta_s / 86400)
        if days + 1 <= 365:
            return f"{days + 1} D"
        return f"{math.ceil(days / 365)} Y"

    @staticmethod
    def _end_dt(end_ms: int) -> str:
        """Format endDateTime IBKR : 'YYYYMMDD-HH:MM:SS' en UTC, ou vide si ~now."""
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        if abs(now_ms - end_ms) < 60_000:
            return ""
        dt = datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc)
        return dt.strftime("%Y%m%d-%H:%M:%S")

    def _resolve_contract(self, symbol):
        from ib_async import Contract, Stock

        if isinstance(symbol, Contract):
            return symbol
        # Par defaut : action US sur SMART en USD
        return Stock(symbol, "SMART", "USD")

    def validate(self, symbol) -> None:
        ib = self._ensure_connected()
        contract = self._resolve_contract(symbol)
        qualified = ib.qualifyContracts(contract)
        if not qualified:
            raise ValueError(f"Symbole IBKR non resolu: {symbol!r}")

    def _head_ms(self, ib, contract) -> Optional[int]:
        """Premier point de donnee disponible pour ce contrat, en ms epoch UTC."""
        try:
            self._throttle()
            head = ib.reqHeadTimeStamp(
                contract,
                whatToShow=self.what_to_show,
                useRTH=self.use_rth,
                formatDate=2,
            )
        except Exception:
            return None
        if not head:
            return None
        ts = pd.Timestamp(head)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return int(ts.timestamp() * 1000)

    def _fetch_chunk(self, ib, contract, bar_size: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Une requete reqHistoricalData sur [start_ms, end_ms]."""
        from ib_async import util

        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        self._throttle()
        started = time.monotonic()
        bars = ib.reqHistoricalData(
            contract,
            endDateTime=self._end_dt(end_ms),
            durationStr=self._build_duration(start_ms, end_ms),
            barSizeSetting=bar_size,
            whatToShow=self.what_to_show,
            useRTH=self.use_rth,
            formatDate=2,  # epoch / UTC
            timeout=self.request_timeout,
        )

        # ib_async renvoie [] au timeout, indiscernable d'une tranche sans donnees :
        # on ne laisse pas un historique tronque passer pour un succes.
        if not bars and time.monotonic() - started >= self.request_timeout - 1:
            raise IBKRDataError(
                f"Timeout IBKR apres {self.request_timeout:.0f} s sur "
                f"{contract.symbol if hasattr(contract, 'symbol') else contract} "
                f"({bar_size}) : tranche non recue, historique incomplet."
            )

        df = util.df(bars)
        if df is None or df.empty:
            return pd.DataFrame(columns=cols)

        df["timestamp"] = pd.to_datetime(df["date"], utc=True).dt.as_unit("ms").astype("int64")
        return df[cols]

    def fetch(self, symbol, timeframe: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        bar_size = self._to_bar_size(timeframe)
        ib = self._ensure_connected()
        contract = self._resolve_contract(symbol)
        ib.qualifyContracts(contract)

        # Borne la plage au premier point de donnee du contrat (IPO, debut
        # de l'historique IBKR) pour eviter des tranches vides inutiles.
        head_ms = self._head_ms(ib, contract)
        if head_ms is not None:
            start_ms = max(start_ms, head_ms)
        if start_ms >= end_ms:
            return pd.DataFrame(columns=cols)

        # Decoupe en tranches en remontant depuis end_ms. La duree IBKR etant
        # arrondie au jour, les tranches peuvent se chevaucher legerement :
        # le drop_duplicates final s'en charge.
        chunk_ms = self._CHUNK_DAYS[timeframe] * 86_400_000
        pieces: List[pd.DataFrame] = []
        empty_streak = 0
        chunk_end = end_ms

        while chunk_end > start_ms:
            chunk_start = max(start_ms, chunk_end - chunk_ms)
            df = self._fetch_chunk(ib, contract, bar_size, chunk_start, chunk_end)
            if df.empty:
                empty_streak += 1
                if empty_streak >= self._MAX_EMPTY_CHUNKS:
                    break
            else:
                empty_streak = 0
                pieces.append(df)
            chunk_end = chunk_start - 1

        if not pieces:
            return pd.DataFrame(columns=cols)

        out = pd.concat(pieces, ignore_index=True)
        out = out[(out["timestamp"] >= start_ms) & (out["timestamp"] <= end_ms)]
        return (
            out.drop_duplicates(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
