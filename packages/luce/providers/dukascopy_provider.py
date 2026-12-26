"""Provider Dukascopy : bougies BID du flux public datafeed.dukascopy.com (sans clé).

Couvre FX, métaux, CFD d'indices et d'actions, cotés presque 24 h/24 (historique FX
depuis ~2003). Fichiers lus :
  - minute : /{SYM}/{AAAA}/{MM-1}/{JJ}/BID_candles_min_1.bi5   (un fichier par jour UTC)
  - heure  : /{SYM}/{AAAA}/{MM-1}/BID_candles_hour_1.bi5       (un fichier par mois)
Chaque enregistrement (LZMA, 24 octets, gros-boutiste) : décalage en secondes depuis le
début du fichier, open, close, low, high (entiers / point), volume (float).

Les minutes sans transaction sont publiées avec un volume nul et le prix précédent :
elles sont retirées (comme une barre absente chez Alpaca). Prix BID, pas mid : l'écart
bid/ask n'est pas dans ces fichiers.

    p = DukascopyProvider()
    df = p.fetch("EURUSD", "5m", start_ms, end_ms)   # 1m agrégé en 5m
"""
from __future__ import annotations

import lzma
import re
import struct
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta

import pandas as pd

from .base import Provider

_BASE = "https://datafeed.dukascopy.com/datafeed"
_REC = struct.Struct(">5if")

# Diviseur des prix entiers. Vérifié le 2026-11-15 contre les niveaux de marché du
# 2024-03-06 (EURUSD 1,08757 ; USDJPY 150,05 ; USA500 5095,12 ; XAUUSD 2132,4).
POINTS = {
    "EURUSD": 1e5, "GBPUSD": 1e5, "AUDUSD": 1e5, "NZDUSD": 1e5, "USDCHF": 1e5,
    "USDCAD": 1e5, "EURGBP": 1e5, "EURCHF": 1e5, "AUDNZD": 1e5, "EURAUD": 1e5,
    "USDJPY": 1e3, "EURJPY": 1e3, "GBPJPY": 1e3, "AUDJPY": 1e3, "CHFJPY": 1e3,
    "CADJPY": 1e3, "NZDJPY": 1e3,
    "XAUUSD": 1e3, "XAGUSD": 1e3,
    "USA500IDXUSD": 1e3, "USATECHIDXUSD": 1e3, "USA30IDXUSD": 1e3, "USSC2000IDXUSD": 1e3,
    "DEUIDXEUR": 1e3, "GBRIDXGBP": 1e3, "FRAIDXEUR": 1e3, "JPNIDXJPY": 1e3,
    "HKGIDXHKD": 1e3, "EUSIDXEUR": 1e3,
}

_TF_RE = re.compile(r"^(\d+)(m|h|d)$")


class DukascopyError(RuntimeError):
    pass


class DukascopyProvider(Provider):
    name = "dukascopy"

    def __init__(self, points: dict[str, float] | None = None, *, min_interval: float = 0.4,
                 transport=None) -> None:
        self.points = {**POINTS, **(points or {})}
        self._min_interval = min_interval if transport is None else 0.0
        self._transport = transport or self._http
        self._last = 0.0

    # ---- interface Provider ---------------------------------------------

    def validate(self, symbol: str) -> None:
        if symbol.upper() not in self.points:
            raise DukascopyError(
                f"point inconnu pour {symbol} : passer points={{'{symbol}': ...}} après "
                "vérification du niveau de prix")

    def fetch(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        sym = symbol.upper()
        self.validate(sym)
        m = _TF_RE.fullmatch(timeframe.strip().lower())
        if not m:
            raise ValueError(f"timeframe {timeframe!r} non supporté (Nm, Nh, Nd)")
        n, unit = int(m.group(1)), m.group(2)
        start = datetime.fromtimestamp(start_ms / 1000, tz=UTC)
        end = datetime.fromtimestamp(end_ms / 1000, tz=UTC)
        base = self._minutes(sym, start, end) if unit == "m" else self._hours(sym, start, end)
        if base.empty:
            return base
        # Grille ancrée sur l'époque (jours exprimés en heures, seule forme où pandas
        # applique `origin`) : indépendante de la plage chargée, donc cache cohérent.
        rule = {"m": f"{n}min", "h": f"{n}h", "d": f"{n * 24}h"}[unit]
        if not (unit == "m" and n == 1) and not (unit == "h" and n == 1):
            base = _resample(base, rule)
        base = base[(base["timestamp"] >= start_ms) & (base["timestamp"] <= end_ms)]
        return base.reset_index(drop=True)

    # ---- lecture des fichiers -------------------------------------------

    def _minutes(self, sym: str, start: datetime, end: datetime) -> pd.DataFrame:
        frames, d = [], start.date()
        while d <= end.date():
            frames.append(self._decode(
                self._get(f"{_BASE}/{sym}/{d.year}/{d.month - 1:02d}/{d.day:02d}/"
                          "BID_candles_min_1.bi5"),
                datetime(d.year, d.month, d.day, tzinfo=UTC), self.points[sym]))
            d += timedelta(days=1)
        return _concat(frames)

    def _hours(self, sym: str, start: datetime, end: datetime) -> pd.DataFrame:
        frames, y, mo = [], start.year, start.month
        while (y, mo) <= (end.year, end.month):
            frames.append(self._decode(
                self._get(f"{_BASE}/{sym}/{y}/{mo - 1:02d}/BID_candles_hour_1.bi5"),
                datetime(y, mo, 1, tzinfo=UTC), self.points[sym]))
            y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
        return _concat(frames)

    @staticmethod
    def _decode(raw: bytes, t0: datetime, point: float) -> pd.DataFrame:
        if not raw:
            return pd.DataFrame()
        buf = lzma.decompress(raw)
        recs = [_REC.unpack_from(buf, i) for i in range(0, len(buf) - len(buf) % 24, 24)]
        df = pd.DataFrame(recs, columns=["sec", "open", "close", "low", "high", "volume"])
        df = df[df["volume"] > 0]
        base_ms = int(t0.timestamp() * 1000)
        out = pd.DataFrame({"timestamp": base_ms + df["sec"].astype("int64") * 1000})
        for k in ("open", "high", "low", "close"):
            out[k] = df[k].to_numpy() / point
        out["volume"] = df["volume"].to_numpy().astype(float)
        return out

    def _get(self, url: str) -> bytes:
        wait = self._min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        return self._transport(url)

    @staticmethod
    def _http(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return b""
                if e.code not in (429, 500, 502, 503) or attempt == 5:
                    raise DukascopyError(f"HTTP {e.code} sur {url}") from e
            except (TimeoutError, OSError) as e:
                if attempt == 5:
                    raise DukascopyError(f"réseau : {e} sur {url}") from e
            time.sleep(min(2 ** attempt, 30))
        raise DukascopyError(f"échec persistant sur {url}")


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in frames if not f.empty]
    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if not frames:
        return pd.DataFrame(columns=cols)
    df = pd.concat(frames, ignore_index=True)[cols]
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    s = df.set_index(pd.to_datetime(df["timestamp"], unit="ms", utc=True))
    agg = s.resample(rule, label="left", closed="left", origin="epoch").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["open"])
    agg.insert(0, "timestamp", agg.index.as_unit("ms").asi8)
    return agg.reset_index(drop=True)
