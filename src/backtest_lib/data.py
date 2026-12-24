"""Panel de marché large et contrôle de couverture.

`MarketData` aligne les OHLCV de plusieurs symboles sur un index UTC commun :
une matrice par champ (lignes = barres, colonnes = symboles). C'est la forme que
consomment les stratégies vectorisées et le moteur. Rien n'est rempli : une barre
absente reste NaN et apparaît dans `coverage()`.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FIELDS = ("open", "high", "low", "close", "volume")
_TIMEFRAME_RE = re.compile(r"^(\d+)\s*(m|min|h|d|w)$")
_UNIT_SECONDS = {"m": 60, "min": 60, "h": 3600, "d": 86_400, "w": 604_800}
_PANDAS_UNIT = {"m": "min", "min": "min", "h": "h", "d": "D", "w": "W"}


def timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    """Durée d'une barre (`"5m"`, `"1h"`, `"1d"`, `"1w"`)."""
    match = _TIMEFRAME_RE.match(str(timeframe).strip().lower())
    if not match:
        raise ValueError(f"Timeframe non reconnu : {timeframe!r} (attendu <N><m|h|d|w>)")
    return pd.Timedelta(seconds=int(match.group(1)) * _UNIT_SECONDS[match.group(2)])


def timeframe_to_freq(timeframe: str) -> str:
    """Alias de fréquence pandas (`"5m"` -> `"5min"` : chez pandas `m` désigne le mois)."""
    match = _TIMEFRAME_RE.match(str(timeframe).strip().lower())
    if not match:
        raise ValueError(f"Timeframe non reconnu : {timeframe!r} (attendu <N><m|h|d|w>)")
    return f"{match.group(1)}{_PANDAS_UNIT[match.group(2)]}"


def normalize_bars(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Met un OHLCV au format canonique : index UTC trié et unique, 5 colonnes float.

    Accepte un `DatetimeIndex` ou une colonne `timestamp` (datetime ou epoch en ms).
    Un index naïf est interprété comme UTC. Renvoie aussi le nombre de doublons retirés.
    """
    df = frame.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "timestamp" in df.columns:
        stamps = df.pop("timestamp")
        if pd.api.types.is_numeric_dtype(stamps):
            index = pd.to_datetime(stamps.astype("int64"), unit="ms", utc=True)
        else:
            index = pd.to_datetime(stamps, utc=True)
        df.index = pd.DatetimeIndex(index)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("OHLCV sans DatetimeIndex ni colonne 'timestamp'")
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    # résolution unique : pandas 3 garde celle de la source (ms, us, ns), ce qui changerait
    # l'empreinte d'un même contenu selon sa provenance
    df.index = df.index.as_unit("ns")
    df.index.name = "timestamp"
    missing = [c for c in FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes OHLCV absentes : {missing}")
    df = df.loc[:, list(FIELDS)].astype("float64")
    duplicated = df.index.duplicated(keep="last")
    n_duplicates = int(duplicated.sum())
    if n_duplicates:
        df = df[~duplicated]
    return df.sort_index(), n_duplicates


def read_ohlcv_file(path: str | Path) -> pd.DataFrame:
    """Lit un OHLCV local (Feather, Parquet ou CSV) au format canonique, sans réseau."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".feather":
        raw = pd.read_feather(path)
    elif suffix == ".parquet":
        raw = pd.read_parquet(path)
    elif suffix == ".csv":
        raw = pd.read_csv(path)
    else:
        raise ValueError(f"Format non pris en charge : {path.name}")
    if "timestamp" not in {str(c).lower() for c in raw.columns} and not isinstance(
        raw.index, pd.DatetimeIndex
    ):
        # horodatage rangé sous un autre nom (index remis à plat, "date", "datetime"...)
        dated = [c for c in raw.columns if pd.api.types.is_datetime64_any_dtype(raw[c])]
        named = [c for c in raw.columns if str(c).lower() in ("date", "datetime", "time", "index")]
        candidates = dated or named
        if not candidates:
            raise ValueError(f"Aucune colonne d'horodatage dans {path.name}")
        raw = raw.rename(columns={candidates[0]: "timestamp"})
    return normalize_bars(raw)[0]


@dataclass(frozen=True)
class MarketData:
    """OHLCV multi-actifs alignés (une matrice par champ, index UTC commun)."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    timeframe: str
    source: str = ""
    # symbole -> raison de l'échec de chargement : un actif en échec reste visible
    failures: dict[str, str] = field(default_factory=dict)
    # symbole -> nombre de timestamps en double retirés à la normalisation
    duplicates: dict[str, int] = field(default_factory=dict)
    # taux de funding par barre (contrats perpétuels) : payé par les longs, reçu par
    # les shorts quand il est positif. Lu par le moteur d'ordres ; None = aucun.
    # La ligne `t` cumule les règlements survenus après l'ouverture de la barre
    # précédente et jusqu'à l'ouverture de `t` : ils portent sur la position tenue
    # à l'ouverture de `t`, avant les ordres de cette barre.
    funding: pd.DataFrame | None = None
    # symbole -> raison pour laquelle son funding n'a pas pu être chargé (compté à 0)
    funding_failures: dict[str, str] = field(default_factory=dict)
    # données autres que les prix (on-chain, flux d'ETF...), posées par `with_extra` : pour
    # chaque nom, une matrice barres x symboles de la valeur connue à la clôture de la barre
    extra: dict[str, pd.DataFrame] = field(default_factory=dict)

    # ------------------------------------------------------------ construction
    @classmethod
    def from_frames(
        cls,
        frames: Mapping[str, pd.DataFrame],
        timeframe: str,
        *,
        source: str = "",
        failures: Mapping[str, str] | None = None,
    ) -> MarketData:
        """Construit le panel depuis un `dict[symbole, OHLCV]` (sortie de `get_many`)."""
        timeframe_to_timedelta(timeframe)  # valide le format
        if not frames:
            raise ValueError("Aucun symbole chargé : impossible de construire le panel")
        clean: dict[str, pd.DataFrame] = {}
        duplicates: dict[str, int] = {}
        for symbol, frame in frames.items():
            clean[symbol], n_dup = normalize_bars(frame)
            if n_dup:
                duplicates[symbol] = n_dup
        index = None
        for frame in clean.values():
            index = frame.index if index is None else index.union(frame.index)
        panels = {
            name: pd.DataFrame(
                {symbol: frame[name].reindex(index) for symbol, frame in clean.items()},
                index=index,
            )
            for name in FIELDS
        }
        return cls(
            **panels,
            timeframe=timeframe,
            source=source,
            failures=dict(failures or {}),
            duplicates=duplicates,
        )

    @classmethod
    def from_manager(
        cls,
        manager: Any,
        symbols: Iterable[str],
        timeframe: str,
        start: str,
        end: str,
        *,
        max_workers: int = 1,
        drop_unclosed: bool = True,
        funding: Any | None = None,
    ) -> MarketData:
        """Charge via un `data_manager.DataManager` et garde la trace des échecs.

        `funding` est un `data_manager.derivatives.FundingManager` : l'historique de
        funding de chaque symbole est alors chargé sur la même plage et posé sur les
        barres (`with_funding_events`). Un symbole dont le funding échoue reste dans
        le panel, avec un funding nul, et figure dans `funding_failures`.

        `get_many` échoue en bloc dès qu'un symbole manque : on retente alors symbole
        par symbole pour conserver les actifs valides et consigner les autres dans
        `failures`. Avec `drop_unclosed`, les barres dont la clôture est postérieure à
        l'instant présent sont retirées (une barre en cours n'est pas une donnée).
        """
        symbols = list(dict.fromkeys(symbols))
        frames: dict[str, pd.DataFrame] = {}
        failures: dict[str, str] = {}
        try:
            frames = dict(manager.get_many(symbols, timeframe, start, end, max_workers=max_workers))
        except Exception:  # noqa: BLE001 - toute panne du fournisseur déclenche le repli
            for symbol in symbols:
                try:
                    frames[symbol] = manager.get(symbol, timeframe, start, end)
                except Exception as exc:  # noqa: BLE001 - l'échec est consigné, pas avalé
                    failures[symbol] = f"{type(exc).__name__}: {exc}"
        for symbol in symbols:
            if symbol not in frames and symbol not in failures:
                failures[symbol] = "absent de la réponse du gestionnaire de données"
        if drop_unclosed:
            cutoff = pd.Timestamp.now(tz="UTC") - timeframe_to_timedelta(timeframe)
            frames = {s: f[f.index <= cutoff] for s, f in frames.items()}
        empty = [s for s, f in frames.items() if f.empty]
        for symbol in empty:
            failures[symbol] = "aucune barre close sur la plage demandée"
            del frames[symbol]
        if not frames:
            raise RuntimeError(f"Aucun symbole chargé. Échecs : {failures}")
        source = str(getattr(getattr(manager, "provider", None), "name", ""))
        data = cls.from_frames(frames, timeframe, source=source, failures=failures)
        if funding is None:
            return data
        events: dict[str, pd.DataFrame] = {}
        funding_failures: dict[str, str] = {}
        for symbol in data.symbols:
            try:
                events[symbol] = funding.get(symbol, start, end)
            except Exception as exc:  # noqa: BLE001 - l'échec est consigné, pas avalé
                funding_failures[symbol] = f"{type(exc).__name__}: {exc}"
        return replace(data.with_funding_events(events), funding_failures=funding_failures)

    # --------------------------------------------------------------- accès
    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.close.index

    @cached_property
    def open_values(self) -> np.ndarray:
        """Ouvertures en tableau contigu (barres, actifs), calculé une fois."""
        return np.asfortranarray(self.open.to_numpy(dtype="float64"))

    @cached_property
    def high_values(self) -> np.ndarray:
        """Plus hauts en tableau contigu (barres, actifs), calculé une fois."""
        return np.asfortranarray(self.high.to_numpy(dtype="float64"))

    @cached_property
    def low_values(self) -> np.ndarray:
        """Plus bas en tableau contigu (barres, actifs), calculé une fois."""
        return np.asfortranarray(self.low.to_numpy(dtype="float64"))

    @cached_property
    def close_values(self) -> np.ndarray:
        """Clôtures en tableau contigu (barres, actifs), calculé une fois."""
        return np.asfortranarray(self.close.to_numpy(dtype="float64"))

    @cached_property
    def volume_values(self) -> np.ndarray:
        """Volumes en tableau contigu (barres, actifs), calculé une fois."""
        return np.asfortranarray(self.volume.to_numpy(dtype="float64"))

    @cached_property
    def close_filled(self) -> np.ndarray:
        """Clôtures sans trou (dernière connue, sinon première à venir), pour valoriser."""
        from .simulation.kernel import fill_prices

        return fill_prices(self.close_values)

    @cached_property
    def last_quotes(self) -> np.ndarray:
        """Indice de la dernière clôture cotée de chaque actif (-1 s'il n'en a aucune)."""
        quoted = np.isfinite(self.close_values)
        last = quoted.shape[0] - 1 - np.argmax(quoted[::-1], axis=0)
        return np.where(quoted.any(axis=0), last, -1)

    def __len__(self) -> int:
        return len(self.close)

    def _map(self, func) -> MarketData:
        changes = {name: func(getattr(self, name)) for name in FIELDS}
        if self.funding is not None:
            changes["funding"] = func(self.funding.reindex(index=self.index, columns=self.symbols))
        changes["extra"] = {name: func(frame) for name, frame in self.extra.items()}
        return replace(self, **changes)

    def with_funding(self, funding: pd.DataFrame) -> MarketData:
        """Même panel avec des taux de funding par barre (alignés, absents = 0)."""
        aligned = funding.reindex(index=self.index, columns=self.symbols).astype("float64")
        return replace(self, funding=aligned.fillna(0.0))

    def with_funding_events(
        self,
        events: Mapping[str, pd.Series | pd.DataFrame],
        *,
        tolerance: str | pd.Timedelta = "1min",
    ) -> MarketData:
        """Même panel avec des règlements de funding horodatés, posés sur les barres.

        `events[symbole]` est une `Series` de taux indexée par l'heure de règlement
        (UTC), ou un DataFrame à colonne `funding_rate` (sortie de `FundingManager`).
        Voir `funding_per_bar` pour la règle d'affectation. Un symbole absent de
        `events` a un funding nul.
        """
        return replace(
            self, funding=funding_per_bar(events, self.index, self.symbols, tolerance=tolerance)
        )

    def with_extra(
        self,
        name: str,
        rows: pd.DataFrame | Mapping[str, pd.DataFrame],
        *,
        max_age: str | pd.Timedelta | None = None,
    ) -> MarketData:
        """Même panel avec une série datée de plus, lue par la stratégie dans `extra[name]`.

        `rows` a une ligne par valeur publiée : `timestamp` (date que la valeur décrit),
        `available_at` (instant où elle a été publiée, UTC) et `value`. Un DataFrame vaut
        pour tous les symboles ; un `dict[symbole, DataFrame]` donne une série par symbole,
        et NaN aux autres.

        La ligne `t` porte la valeur la plus récente déjà publiée à la clôture de la barre
        `t` (ouverture + timeframe). Une révision remplace l'ancienne valeur à partir de sa
        propre publication, jamais avant. NaN avant la première publication et, avec
        `max_age`, quand la dernière date de plus longtemps (source arrêtée).
        """
        closes = self.index + timeframe_to_timedelta(self.timeframe)
        age = None if max_age is None else pd.Timedelta(max_age)
        if isinstance(rows, Mapping):
            unknown = sorted(set(rows) - set(self.symbols))
            if unknown:
                raise KeyError(f"{name} fourni pour des symboles absents du panel : {unknown}")
            values = np.full((len(self), len(self.symbols)), np.nan)
            for symbol, table in rows.items():
                values[:, self.symbols.index(symbol)] = _known_at(name, table, closes, age)
        else:
            known = _known_at(name, rows, closes, age)
            values = np.repeat(known[:, None], len(self.symbols), axis=1)
        frame = pd.DataFrame(values, index=self.index, columns=self.close.columns)
        return replace(self, extra={**self.extra, name: frame})

    def select(self, symbols: Iterable[str]) -> MarketData:
        """Sous-panel restreint à `symbols` (ordre conservé)."""
        symbols = list(symbols)
        unknown = [s for s in symbols if s not in self.close.columns]
        if unknown:
            raise KeyError(f"Symboles absents du panel : {unknown}")
        return self._map(lambda frame: frame.loc[:, symbols])

    def between(self, start=None, end=None) -> MarketData:
        """Sous-panel sur `[start, end]` (bornes incluses, UTC) ; erreur s'il est vide."""
        part = self._map(lambda frame: frame.loc[_utc(start) : _utc(end)])
        if not len(part) and len(self):
            raise ValueError(
                f"Aucune barre entre {start} et {end} : le panel va de"
                f" {self.index[0].isoformat()} à {self.index[-1].isoformat()}"
            )
        return part

    def bars(self, start: int | None = None, stop: int | None = None) -> MarketData:
        """Sous-panel par positions entières `[start, stop)`."""
        return self._map(lambda frame: frame.iloc[start:stop])

    def returns(self) -> pd.DataFrame:
        """Rendements simples close à close, sans remplissage des trous."""
        return self.close.pct_change(fill_method=None)

    def resample(self, timeframe: str, *, drop_unclosed: bool = True) -> MarketData:
        """Agrège vers un timeframe plus long (barres étiquetées par leur ouverture).

        La dernière barre est retirée si le panel s'arrête avant sa fin : ses prix ne sont
        pas définitifs. `drop_unclosed=False` la garde, pour un marché dont la séance finit
        avant la barre (actions : la journée de bourse s'arrête avant minuit UTC).
        """
        if timeframe_to_timedelta(timeframe) < timeframe_to_timedelta(self.timeframe):
            raise ValueError(f"{timeframe} est plus fin que {self.timeframe}")
        rule = timeframe_to_freq(timeframe)
        how = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}

        def aggregate(name: str) -> pd.DataFrame:
            grouped = getattr(self, name).resample(rule, label="left", closed="left")
            # min_count=1 : un intervalle sans barre donne NaN, pas un volume nul inventé
            return grouped.sum(min_count=1) if name == "volume" else grouped.agg(how[name])

        frames = {name: aggregate(name) for name in FIELDS}
        keep = frames["close"].notna().any(axis=1)
        if drop_unclosed:
            known_until = self.index[-1] + timeframe_to_timedelta(self.timeframe)
            keep &= keep.index + timeframe_to_timedelta(timeframe) <= known_until
            if not keep.any():
                raise ValueError(f"Aucune barre {timeframe} complète dans ce panel")
        changes = {n: f[keep] for n, f in frames.items()}
        if self.funding is not None:
            # même règle que `funding_per_bar` : le taux d'une barre fine va à la
            # première barre agrégée qui s'ouvre à son heure ou après
            coarse = changes["close"].index
            totals = _accumulate(
                self.index, self.funding.to_numpy(dtype="float64"), coarse, pd.Timedelta(0)
            )
            changes["funding"] = pd.DataFrame(totals, index=coarse, columns=self.funding.columns)
        changes["extra"] = {
            # skipna=False : une valeur périmée en fin de barre reste NaN
            name: frame.resample(rule, label="left", closed="left").last(skipna=False)[keep]
            for name, frame in self.extra.items()
        }
        return replace(self, **changes, timeframe=timeframe)

    # ------------------------------------------------------------- qualité
    def coverage(self, outlier_sigma: float = 10.0) -> pd.DataFrame:
        """Rapport de couverture et de qualité, une ligne par symbole.

        `missing_in_span` compte les barres de l'index commun absentes pour le symbole
        entre sa première et sa dernière barre ; `gaps` compte les sauts plus longs que
        le timeframe dans ses propres barres (fermetures de marché comprises).
        `extreme_returns` compte les rendements au-delà de `outlier_sigma` écarts-types
        robustes (1,4826 x MAD).
        """
        step = timeframe_to_timedelta(self.timeframe)
        valid = self.close.notna()
        n_bars = valid.sum()
        first = valid.idxmax().where(n_bars > 0)
        last = valid[::-1].idxmax().where(n_bars > 0)
        position = pd.Series(np.arange(len(self.index)), index=self.index)
        span = (position.reindex(last).to_numpy() - position.reindex(first).to_numpy()) + 1
        span = pd.Series(span, index=self.close.columns)
        missing = (span - n_bars).where(n_bars > 0)

        rets = self.returns()
        median = rets.median()
        mad = (rets - median).abs().median() * 1.4826
        extreme = ((rets - median).abs() > outlier_sigma * mad.replace(0.0, np.nan)).sum()

        body_high = np.maximum(self.open, self.close)
        body_low = np.minimum(self.open, self.close)
        inconsistent = ((self.high < body_high) | (self.low > body_low)).sum()

        gaps, largest = {}, {}
        for symbol in self.close.columns:
            stamps = self.index[valid[symbol].to_numpy()]
            deltas = stamps[1:] - stamps[:-1]
            gaps[symbol] = int((deltas > step).sum())
            largest[symbol] = deltas.max() if len(deltas) else pd.NaT

        report = pd.DataFrame(
            {
                "first": first,
                "last": last,
                "n_bars": n_bars,
                "missing_in_span": missing,
                "coverage_pct": (100.0 * n_bars / span).round(3),
                "gaps": pd.Series(gaps),
                "largest_gap": pd.Series(largest),
                "duplicates_removed": pd.Series(self.duplicates).reindex(self.close.columns),
                "zero_volume": (self.volume == 0).sum(),
                "ohlc_inconsistent": inconsistent,
                "non_positive": (self.close <= 0).sum(),
                "extreme_returns": extreme,
                "max_abs_return": rets.abs().max(),
            }
        )
        report["duplicates_removed"] = report["duplicates_removed"].fillna(0).astype(int)
        report.index.name = "symbol"
        return report

    def fingerprint(self) -> str:
        """Empreinte SHA-256 du contenu (index, colonnes, valeurs, timeframe)."""
        return self._fingerprint

    @cached_property
    def _fingerprint(self) -> str:
        # calculée une fois : un run enregistré la demande trois fois
        digest = hashlib.sha256()
        digest.update(self.timeframe.encode())
        digest.update("|".join(self.symbols).encode())
        digest.update(np.ascontiguousarray(self.index.asi8).tobytes())
        for name in FIELDS:
            values = getattr(self, name).to_numpy(dtype="float64")
            digest.update(np.ascontiguousarray(values).tobytes())
        if self.funding is not None:
            digest.update(b"funding")
            digest.update(np.ascontiguousarray(self.funding.to_numpy(dtype="float64")).tobytes())
        for name in sorted(self.extra):
            digest.update(f"extra:{name}".encode())
            values = self.extra[name].to_numpy(dtype="float64")
            digest.update(np.ascontiguousarray(values).tobytes())
        return digest.hexdigest()

    def describe(self) -> dict[str, Any]:
        """Résumé sérialisable du panel, pour les manifestes de run."""
        return {
            "symbols": self.symbols,
            "timeframe": self.timeframe,
            "source": self.source,
            "start": self.index[0].isoformat() if len(self) else None,
            "end": self.index[-1].isoformat() if len(self) else None,
            "n_bars": len(self),
            "fingerprint": self.fingerprint(),
            "failures": dict(self.failures),
            "funding": self.funding is not None,
            "funding_failures": dict(self.funding_failures),
            # part des barres où chaque série datée est connue
            "extra": {name: float(f.notna().mean().mean()) for name, f in self.extra.items()},
        }


def _known_at(
    name: str, rows: pd.DataFrame, closes: pd.DatetimeIndex, max_age: pd.Timedelta | None
) -> np.ndarray:
    """Dernière valeur publiée à chaque instant de `closes` (voir `MarketData.with_extra`)."""
    missing = [c for c in ("timestamp", "available_at", "value") if c not in rows.columns]
    if missing:
        raise ValueError(f"{name} : colonnes absentes : {missing}")
    rows = rows[rows["value"].notna()]
    described = pd.DatetimeIndex(pd.to_datetime(rows["timestamp"], utc=True)).as_unit("ns")
    published = pd.DatetimeIndex(pd.to_datetime(rows["available_at"], utc=True)).as_unit("ns")
    if described.hasnans or published.hasnans:
        raise ValueError(f"{name} : une valeur sans date ou sans date de publication")
    if (published < described).any():
        raise ValueError(f"{name} : une valeur est publiée avant la date qu'elle décrit")
    out = np.full(len(closes), np.nan)
    order = np.lexsort((described.asi8, published.asi8))
    stamps = described.asi8[order]
    # la correction tardive d'une date ancienne ne masque pas une valeur plus récente
    newest = stamps >= np.maximum.accumulate(stamps) if len(stamps) else stamps.astype(bool)
    times = published.asi8[order][newest]
    values = rows["value"].to_numpy(dtype="float64")[order][newest]
    clock = closes.as_unit("ns").asi8
    last = np.searchsorted(times, clock, side="right") - 1
    known = last >= 0
    if max_age is not None:
        known[known] = clock[known] - times[last[known]] <= max_age.value
    out[known] = values[last[known]]
    return out


def funding_per_bar(
    events: Mapping[str, pd.Series | pd.DataFrame],
    index: pd.DatetimeIndex,
    symbols: Iterable[str],
    *,
    tolerance: str | pd.Timedelta = "1min",
) -> pd.DataFrame:
    """Taux de funding par barre à partir de règlements horodatés.

    Un règlement survenu à `T` est payé par la position tenue à `T`. Il est donc
    affecté à la première barre qui s'ouvre à `T` ou après : le moteur l'applique à
    la position d'ouverture de cette barre, avant ses ordres. Plusieurs règlements
    entre deux barres se cumulent. `tolerance` absorbe le retard d'horodatage des
    sources (un règlement de 08:00:00.003 appartient à la barre de 08:00).

    C'est exact quand les règlements tombent sur des ouvertures de barres (barres de
    1 h, 4 h ou 8 h pour un funding toutes les 8 h). Sur des barres plus longues, un
    règlement en cours de barre est appliqué à la position de la barre suivante.
    Les règlements antérieurs à la première barre ou postérieurs à l'ouverture de la
    dernière sont ignorés.
    """
    symbols = list(symbols)
    tol = pd.Timedelta(tolerance)
    if tol < pd.Timedelta(0):
        raise ValueError("tolerance doit être >= 0")
    unknown = sorted(set(events) - set(symbols))
    if unknown:
        raise KeyError(f"Funding fourni pour des symboles absents du panel : {unknown}")
    out = np.zeros((len(index), len(symbols)))
    for col, symbol in enumerate(symbols):
        if symbol not in events:
            continue
        series = events[symbol]
        if isinstance(series, pd.DataFrame):
            if "funding_rate" not in series.columns:
                raise ValueError(f"{symbol} : colonne funding_rate absente")
            series = series["funding_rate"]
        series = series.dropna()
        if series.empty:
            continue
        times = pd.DatetimeIndex(series.index)
        times = times.tz_localize("UTC") if times.tz is None else times.tz_convert("UTC")
        out[:, col] = _accumulate(times, series.to_numpy(dtype="float64")[:, None], index, tol)[
            :, 0
        ]
    return pd.DataFrame(out, index=index, columns=symbols)


def _accumulate(
    times: pd.DatetimeIndex, values: np.ndarray, index: pd.DatetimeIndex, tolerance: pd.Timedelta
) -> np.ndarray:
    """Somme les lignes de `values` sur la première barre ouverte à `times - tolerance` ou après."""
    out = np.zeros((len(index), values.shape[1]))
    if not len(index) or not len(times):
        return out
    # même résolution des deux côtés : la comparaison porte sur des entiers
    bars = index.as_unit("ns").asi8
    stamps = times.as_unit("ns").asi8
    target = np.searchsorted(bars, stamps - tolerance.value, side="left")
    keep = (target < len(bars)) & (stamps >= bars[0] - tolerance.value)
    np.add.at(out, target[keep], np.nan_to_num(values[keep]))
    return out


def _utc(value) -> pd.Timestamp | None:
    if value is None:
        return None
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
