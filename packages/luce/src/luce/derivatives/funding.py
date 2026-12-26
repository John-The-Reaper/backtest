"""Historique des taux de funding des contrats perpetuels, avec cache local.

Un evenement de funding est un reglement a un instant donne: a `timestamp`, les
positions longues paient `funding_rate` fois leur notionnel aux positions courtes
(taux negatif: l'inverse). L'intervalle entre deux reglements depend du contrat et
peut changer dans le temps (8 h le plus souvent, parfois 4 h ou 1 h): il n'est donc
jamais suppose, seuls les evenements publies par la source sont conserves.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, ClassVar

import pandas as pd
from pyarrow import feather

from ..cache import FeatherCache, Range
from ..timeutils import parse_duration, to_ms

FUNDING_COLS = ["timestamp", "funding_rate"]

# Un reglement peut n'apparaitre dans l'API que quelques minutes apres son heure:
# la plage la plus recente n'est pas marquee comme acquise et sera redemandee.
SETTLE_LAG_MS = 3_600_000


class FundingTruncated(RuntimeError):
    """La pagination n'a pas pu couvrir toute la plage demandee."""


class CCXTFundingProvider:
    """
    Historique de funding via ccxt (`fetchFundingRateHistory`).

    Un symbole spot `BASE/QUOTE` designe le contrat perpetuel lineaire regle dans la
    devise de cotation (`BTC/USDT` -> `BTC/USDT:USDT`); un symbole ccxt de contrat
    (`BTC/USD:BTC`) est pris tel quel. Les resultats restent indexes par le symbole
    demande, pour s'aligner sur un panel de prix.
    """

    # Taille de page acceptee par la source; ailleurs, la valeur prudente par defaut.
    PAGE_LIMITS: ClassVar[dict[str, int]] = {
        "binance": 1000,
        "binanceusdm": 1000,
        "bybit": 200,
        "okx": 100,
    }
    DEFAULT_PAGE_LIMIT = 100
    MAX_REQUESTS = 2000

    def __init__(self, exchange: str = "binance", *, page_limit: int | None = None) -> None:
        self._exchange = self._build(exchange)
        self.page_limit = int(page_limit or self.PAGE_LIMITS.get(exchange, self.DEFAULT_PAGE_LIMIT))
        if self.page_limit < 2:
            raise ValueError("page_limit doit etre >= 2")
        self.requests = 0  # nombre d'appels a la source, pour les tests et le diagnostic

    @property
    def name(self) -> str:
        return str(self._exchange.id)

    @staticmethod
    def _build(exchange_name: str) -> Any:
        import ccxt

        return getattr(ccxt, exchange_name)({"enableRateLimit": True})

    @staticmethod
    def contract_symbol(symbol: str) -> str:
        """Symbole ccxt du contrat perpetuel correspondant a `symbol`."""
        if ":" in symbol:
            return symbol
        if "/" not in symbol:
            raise ValueError(f"Symbole ccxt invalide (attendu BASE/QUOTE): {symbol}")
        return f"{symbol}:{symbol.split('/', 1)[1]}"

    def validate(self, symbol: str) -> None:
        contract = self.contract_symbol(symbol)
        if not self._exchange.has.get("fetchFundingRateHistory"):
            raise ValueError(f"{self.name} ne publie pas d'historique de funding via ccxt")
        market = self._exchange.load_markets().get(contract)
        if market is None:
            raise ValueError(f"Contrat perpetuel inconnu sur {self.name}: {contract}")
        if not market.get("swap"):
            raise ValueError(f"{contract} n'est pas un contrat perpetuel sur {self.name}")

    def _retryable(self) -> tuple[type[BaseException], ...]:
        import ccxt

        return (
            ccxt.NetworkError,
            ccxt.RequestTimeout,
            ccxt.RateLimitExceeded,
            ccxt.ExchangeNotAvailable,
        )

    def _page(self, contract: str, since: int, until: int, max_retries: int = 5) -> list[dict]:
        retryable = self._retryable()
        for attempt in range(max_retries):
            try:
                self.requests += 1
                return self._exchange.fetch_funding_rate_history(
                    contract, since, self.page_limit, {"until": until}
                )
            except retryable:
                if attempt == max_retries - 1:
                    raise
                time.sleep(min(8.0, 0.5 * (2**attempt)))
        return []

    def fetch_funding(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        """
        Evenements de funding dans [start_ms, end_ms]: colonnes `timestamp` (int64,
        ms epoch UTC) et `funding_rate`, tries, sans doublons.

        Les sources ne paginent pas toutes dans le meme sens: certaines rendent les
        premiers evenements apres `since`, d'autres les derniers avant `until`. Une
        page pleine laisse donc deux plages a verifier, avant son premier evenement et
        apres son dernier, plutot que de supposer un sens et de tronquer en silence.
        """
        contract = self.contract_symbol(symbol)
        rates: dict[int, float] = {}
        todo: list[Range] = [(int(start_ms), int(end_ms))]
        budget = self.MAX_REQUESTS
        while todo:
            a, b = todo.pop()
            if a > b:
                continue
            if budget == 0:
                raise FundingTruncated(
                    f"{symbol}: plus de {self.MAX_REQUESTS} requetes pour couvrir la plage"
                )
            budget -= 1
            page = self._page(contract, a, b)
            inside = sorted(
                (int(row["timestamp"]), float(row["fundingRate"]))
                for row in page
                if row.get("timestamp") is not None
                and row.get("fundingRate") is not None
                and a <= int(row["timestamp"]) <= b
            )
            if not inside:
                continue
            rates.update(inside)
            if len(page) >= self.page_limit:
                todo.append((a, inside[0][0] - 1))
                todo.append((inside[-1][0] + 1, b))
        frame = pd.DataFrame(sorted(rates.items()), columns=FUNDING_COLS)
        frame["timestamp"] = frame["timestamp"].astype("int64")
        frame["funding_rate"] = frame["funding_rate"].astype("float64")
        return frame


class FundingManager:
    """
    Historique de funding avec cache local Feather, un fichier par (symbole, source).

        funding = FundingManager(CCXTFundingProvider("binance"))
        funding.get("BTC/USDT", "2022-03-28", "2024-12-31")
        funding.get_many(["BTC/USDT", "ETH/USDT"], "3mois")

    `get` rend un DataFrame indexe par l'heure de reglement (UTC), colonne
    `funding_rate`. Un fichier voisin `.meta.json` retient les plages deja demandees
    a la source: une plage sans reglement (avant la cotation du contrat) n'est pas
    redemandee, et la derniere heure, ou un reglement peut manquer, l'est toujours.
    """

    def __init__(self, provider: Any, data_dir: str = "data") -> None:
        self.provider = provider
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)

    # ---- API publique --------------------------------------------------

    def get(
        self, symbol: str, start: Any, end: Any | None = None, validate: bool = True
    ) -> pd.DataFrame:
        start_ms, end_ms = self._resolve_range(start, end)
        if validate:
            self.provider.validate(symbol)
        return self._get_with_cache(symbol, start_ms, end_ms)

    def get_many(
        self,
        symbols: list[str],
        start: Any,
        end: Any | None = None,
        max_workers: int = 1,
        validate: bool = True,
    ) -> dict[str, pd.DataFrame]:
        """Un historique par symbole. Echoue des qu'un symbole echoue: voir `get`."""
        start_ms, end_ms = self._resolve_range(start, end)
        if validate:
            for symbol in symbols:
                self.provider.validate(symbol)
        if max_workers <= 1 or len(symbols) <= 1:
            return {s: self._get_with_cache(s, start_ms, end_ms) for s in symbols}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            frames = pool.map(lambda s: self._get_with_cache(s, start_ms, end_ms), symbols)
            return dict(zip(symbols, frames, strict=True))

    # ---- Cache ---------------------------------------------------------

    def path(self, symbol: str) -> str:
        safe = FeatherCache._safe
        return os.path.join(
            self.data_dir, f"{safe(symbol)}_funding_{safe(self.provider.name)}.feather"
        )

    def meta_path(self, symbol: str) -> str:
        return self.path(symbol) + ".meta.json"

    def _load(self, symbol: str) -> pd.DataFrame:
        p = self.path(symbol)
        if not os.path.exists(p):
            return pd.DataFrame(columns=FUNDING_COLS).astype(
                {"timestamp": "int64", "funding_rate": "float64"}
            )
        frame = feather.read_feather(p)
        if list(frame.columns) != FUNDING_COLS:
            raise ValueError(f"Cache de funding invalide: {p}")
        frame["timestamp"] = frame["timestamp"].astype("int64")
        return frame

    def _covered(self, symbol: str) -> list[Range]:
        p = self.meta_path(symbol)
        if not os.path.exists(p):
            return []
        try:
            with open(p, encoding="utf-8") as f:
                return [(int(a), int(b)) for a, b in json.load(f).get("covered", [])]
        except (OSError, ValueError, TypeError, AttributeError):
            # Metadonnees illisibles: tout redemander plutot que croire un fichier abime.
            return []

    def _save(self, symbol: str, frame: pd.DataFrame, covered: list[Range]) -> None:
        """Ecritures atomiques: les donnees d'abord, puis les plages qu'elles couvrent."""
        self._replace(self.path(symbol), lambda tmp: feather.write_feather(frame, tmp))

        def write_meta(tmp: str) -> None:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "covered": covered}, f)

        self._replace(self.meta_path(symbol), write_meta)

    def _replace(self, target: str, write: Any) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.data_dir, suffix=".tmp")
        os.close(fd)
        try:
            write(tmp)
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @staticmethod
    def _now_ms() -> int:
        return int(datetime.now(UTC).timestamp() * 1000)

    @staticmethod
    def _missing(start_ms: int, end_ms: int, covered: list[Range]) -> list[Range]:
        """Parties de [start_ms, end_ms] absentes des plages `covered` (fusionnees)."""
        missing: list[Range] = []
        cursor = start_ms
        for a, b in covered:
            if b < cursor:
                continue
            if a > end_ms:
                break
            if a > cursor:
                missing.append((cursor, a - 1))
            cursor = max(cursor, b + 1)
        if cursor <= end_ms:
            missing.append((cursor, end_ms))
        return missing

    def _get_with_cache(self, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        cached = self._load(symbol)
        covered = FeatherCache.merge_ranges(self._covered(symbol))
        missing = self._missing(start_ms, end_ms, covered)
        if missing:
            settled = self._now_ms() - SETTLE_LAG_MS
            parts = [cached]
            for a, b in missing:
                parts.append(self.provider.fetch_funding(symbol, a, b)[FUNDING_COLS])
                if a <= min(b, settled):
                    covered.append((a, min(b, settled)))
            cached = (
                pd.concat([p for p in parts if not p.empty] or [cached], ignore_index=True)
                .drop_duplicates(subset=["timestamp"], keep="last")
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            self._save(symbol, cached, FeatherCache.merge_ranges(covered))
        window = cached[(cached["timestamp"] >= start_ms) & (cached["timestamp"] <= end_ms)]
        out = pd.DataFrame(
            {"funding_rate": window["funding_rate"].to_numpy(dtype="float64")},
            index=pd.DatetimeIndex(
                pd.to_datetime(window["timestamp"].to_numpy(), unit="ms", utc=True),
                name="timestamp",
            ),
        )
        out.attrs["source"] = self.provider.name
        return out

    @staticmethod
    def _resolve_range(start: Any, end: Any | None) -> Range:
        if end is None:
            now = datetime.now(UTC)
            return (
                int((now - parse_duration(str(start))).timestamp() * 1000),
                int(now.timestamp() * 1000),
            )
        start_ms, end_ms = to_ms(start), to_ms(end)
        if start_ms >= end_ms:
            raise ValueError("start doit etre < end")
        return start_ms, end_ms
