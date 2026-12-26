from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Union

import pandas as pd

from .base import Provider


class AlpacaProvider(Provider):
    """
    Provider actions US via l'API market data d'Alpaca (alpaca-py requis).

    Prerequis:
      - compte Alpaca gratuit (pas besoin de le financer), cles API generees
        depuis le dashboard (les cles paper trading suffisent pour la data)
      - cles passees au constructeur ou via les variables d'environnement
        APCA_API_KEY_ID / APCA_API_SECRET_KEY (ou ALPACA_API_KEY / ALPACA_SECRET_KEY)

    Timeframes supportes: Nm (1-59), Nh (1-23), 1d, 1w, 1mo
      ex: 1m, 5m, 15m, 30m, 1h, 2h, 4h, 1d, 1w, 1mo

    Notes:
      - historique disponible depuis 2016 environ
      - feed="sip" par defaut: donnees consolidees de toutes les bourses US,
        accessibles sur le plan gratuit pour tout ce qui a plus de 15 minutes
        (la fin de plage est bornee a now-16min automatiquement). Passer
        feed="iex" pour du recent temps reel sur le plan gratuit
      - les barres intraday incluent le pre/post-market (4h00-20h00 ET),
        contrairement a IBKR avec use_rth=True. Filtrer cote client si besoin
      - adjustment="split" par defaut (prix/volumes ajustes des splits).
        ATTENTION: le cache Feather ne memorise pas le mode d'ajustement, et
        un nouveau split rend les anciennes barres ajustees incoherentes ->
        supprimer le .feather du symbole apres un split ou un changement
        d'adjustment
      - la pagination (10 000 barres/page) est geree par alpaca-py
      - rate limit plan gratuit: 200 requetes/min -> max_workers=4 est ok
      - `fetch_many` requete plusieurs symboles par appel HTTP (le manager
        l'utilise automatiquement dans get_many); le client est en raw_data
        pour eviter le parsing pydantic de chaque barre (tres couteux sur
        des dizaines de milliers de barres)
    """

    name = "alpaca"

    # Symboles par requete batch dans fetch_many. Les barres de tous les
    # symboles partagent les pages de 10 000: batcher reduit surtout le
    # nombre d'appels et remplit mieux les pages pour les petits symboles.
    batch_size = 25

    _TF_RE = re.compile(r"(\d+)(mo|m|h|d|w)")
    _TF_LIMITS = {"m": 59, "h": 23, "d": 1, "w": 1, "mo": 12}

    # Le plan gratuit refuse les donnees SIP de moins de 15 minutes.
    _SIP_DELAY_MS = 16 * 60_000

    def __init__(
        self,
        api_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        feed: str = "sip",
        adjustment: str = "split",
    ) -> None:
        try:
            import alpaca  # noqa: F401
        except ImportError as e:
            raise ImportError("alpaca-py requis: pip install alpaca-py") from e

        self.api_key = api_key or os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY")
        self.secret_key = (
            secret_key or os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_SECRET_KEY")
        )
        if not self.api_key or not self.secret_key:
            raise ValueError(
                "Cles API Alpaca manquantes: passer api_key/secret_key ou definir "
                "APCA_API_KEY_ID / APCA_API_SECRET_KEY"
            )
        self.feed = feed
        self.adjustment = adjustment
        self._client = None

    # ---- Client ----------------------------------------------------------

    def _ensure_client(self):
        from alpaca.data.historical import StockHistoricalDataClient

        if self._client is None:
            # raw_data=True: on recoit {symbole: [dicts]} sans construction
            # de modeles pydantic (gain enorme sur les grosses plages).
            self._client = StockHistoricalDataClient(self.api_key, self.secret_key, raw_data=True)
        return self._client

    def __deepcopy__(self, memo):
        # Pas de copie de session HTTP: instance neuve, client recree lazy.
        return AlpacaProvider(
            api_key=self.api_key,
            secret_key=self.secret_key,
            feed=self.feed,
            adjustment=self.adjustment,
        )

    # ---- Provider API ----------------------------------------------------

    def _to_timeframe(self, timeframe: str):
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        m = self._TF_RE.fullmatch(timeframe.strip().lower())
        if not m:
            raise ValueError(
                f"Timeframe '{timeframe}' non supporte par Alpaca. "
                f"Format: Nm (1-59), Nh (1-23), 1d, 1w, 1mo"
            )
        n, unit = int(m.group(1)), m.group(2)
        if not (1 <= n <= self._TF_LIMITS[unit]):
            raise ValueError(
                f"Timeframe '{timeframe}' hors bornes Alpaca (max {self._TF_LIMITS[unit]}{unit})"
            )
        units = {
            "m": TimeFrameUnit.Minute,
            "h": TimeFrameUnit.Hour,
            "d": TimeFrameUnit.Day,
            "w": TimeFrameUnit.Week,
            "mo": TimeFrameUnit.Month,
        }
        return TimeFrame(n, units[unit])

    def validate(self, symbol: str) -> None:
        # L'API bars renvoie une erreur claire pour un symbole inconnu,
        # on fait juste un check de format (comme yfinance).
        if not symbol or " " in symbol or "/" in symbol:
            raise ValueError(f"Symbole Alpaca invalide: {symbol!r}")

    @staticmethod
    def _bars_to_df(bars: list, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Convertit une liste de barres raw ({t,o,h,l,c,v,...}) en DataFrame OHLCV."""
        cols = ["timestamp", "open", "high", "low", "close", "volume"]
        if not bars:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(bars)
        df["timestamp"] = (
            pd.to_datetime(df["t"], utc=True, format="ISO8601").dt.as_unit("ms").astype("int64")
        )
        df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})[
            cols
        ]
        df = df[(df["timestamp"] >= start_ms) & (df["timestamp"] <= end_ms)]
        return (
            df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        )

    def fetch_many(
        self,
        symbols: List[str],
        timeframe: str,
        start_ms: int,
        end_ms: int,
    ) -> Dict[str, pd.DataFrame]:
        """
        Recupere plusieurs symboles en une seule requete batch (paginee).
        Retourne une entree par symbole demande (DataFrame vide si aucune
        donnee sur la plage — symbole inconnu inclus: l'API l'ignore
        silencieusement dans les requetes multi-symboles).
        """
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest

        cols = ["timestamp", "open", "high", "low", "close", "volume"]

        # Plan gratuit: pas de SIP sur les 15 dernieres minutes.
        if self.feed == "sip":
            end_ms = min(end_ms, int(time.time() * 1000) - self._SIP_DELAY_MS)
        if start_ms >= end_ms:
            return {s: pd.DataFrame(columns=cols) for s in symbols}

        req = StockBarsRequest(
            symbol_or_symbols=list(symbols),
            timeframe=self._to_timeframe(timeframe),
            start=datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc),
            end=datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc),
            adjustment=Adjustment(self.adjustment),
            feed=DataFeed(self.feed),
        )
        raw = self._ensure_client().get_stock_bars(req)  # {symbole: [barres raw]}

        return {s: self._bars_to_df(raw.get(s), start_ms, end_ms) for s in symbols}

    def fetch(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        return self.fetch_many([symbol], timeframe, start_ms, end_ms)[symbol]
