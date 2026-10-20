from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from .cache import FeatherCache, OHLCV_COLS
from .providers.base import Provider
from .timeutils import parse_duration, to_ms

DateLike = Union[str, int, float, datetime]


class DataManager:
    """
    Gestionnaire de donnees OHLCV avec cache local Feather.

    Une seule API publique:
      - get(symbol, timeframe, start, end)     : une serie
      - get_many(symbols, timeframe, ...)      : plusieurs en parallele

    `start`/`end` peuvent etre soit deux dates, soit (start=duration, end=None)
    pour exprimer "les N derniers ...".

    Exemples:
        dm = DataManager(CCXTProvider("binance"))
        dm.get("BTC/USDT", "1h", "3mois")                 # 3 derniers mois
        dm.get("BTC/USDT", "1h", "2024-01-01", "2024-06-01")

        dm = DataManager(YFinanceProvider())
        dm.get("AAPL", "1d", "2y")
    """

    def __init__(self, provider: Provider, data_dir: str = "data") -> None:
        self.provider = provider
        self.cache = FeatherCache(data_dir)

    # ---- API publique --------------------------------------------------

    def get(
        self,
        symbol: str,
        timeframe: str,
        start: Union[DateLike, str],  # date OU duration string ("3mois")
        end: Optional[DateLike] = None,
        validate: bool = True,
    ) -> pd.DataFrame:
        start_ms, end_ms = self._resolve_range(start, end)
        if validate:
            self.provider.validate(symbol)
        return self._get_with_cache(self.provider, symbol, timeframe, start_ms, end_ms)

    def get_many(
        self,
        symbols: List[str],
        timeframe: str,
        start: Union[DateLike, str],
        end: Optional[DateLike] = None,
        max_workers: int = 1,
        validate: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        start_ms, end_ms = self._resolve_range(start, end)

        if validate:
            for s in symbols:
                self.provider.validate(s)

        # Si le provider sait requeter plusieurs symboles par appel (alpaca),
        # on passe par le chemin batch: beaucoup moins de requetes HTTP.
        if hasattr(self.provider, "fetch_many"):
            return self._get_many_batched(symbols, timeframe, start_ms, end_ms, max_workers)

        def task(sym: str, prov: Provider) -> pd.DataFrame:
            return self._get_with_cache(prov, sym, timeframe, start_ms, end_ms)

        return self._run_parallel(symbols, task, max_workers)

    # ---- Chemin batch (providers avec fetch_many) ------------------------

    def _get_many_batched(
        self,
        symbols: List[str],
        timeframe: str,
        start_ms: int,
        end_ms: int,
        max_workers: int,
    ) -> Dict[str, pd.DataFrame]:
        """
        Pipeline cache identique a _get_with_cache, mais les fetch sont
        regroupes: les symboles auxquels il manque la meme plage partent
        ensemble par lots de provider.batch_size. Cas typique (cache vide ou
        a jour de la meme date): un seul groupe, len(symbols)/batch_size lots.
        """
        source = self.provider.name
        tol_ms = self._timeframe_tolerance(self.provider, timeframe)
        batch_size = max(1, int(getattr(self.provider, "batch_size", 20)))

        cached: Dict[str, pd.DataFrame] = {}
        groups: Dict[Tuple[int, int], List[str]] = {}
        for s in symbols:
            cached[s] = self.cache.load(s, timeframe, source)
            for rng in self.cache.missing_ranges(cached[s], start_ms, end_ms, tolerance_ms=tol_ms):
                groups.setdefault(rng, []).append(s)

        # Un job = (plage manquante, lot de symboles).
        jobs = [
            (a, b, grp[i : i + batch_size])
            for (a, b), grp in groups.items()
            for i in range(0, len(grp), batch_size)
        ]

        pieces: Dict[str, List[pd.DataFrame]] = {s: [] for s in symbols}
        errors: Dict[str, Exception] = {}

        if jobs:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold cyan]{task.description:<30}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeElapsedColumn(),
            )

            def run_job(job, prov):
                a, b, syms = job
                return prov.fetch_many(syms, timeframe, a, b)

            with progress:
                task_id = progress.add_task(f"Telechargement ({len(jobs)} lots)", total=len(jobs))
                if max_workers <= 1:
                    for job in jobs:
                        try:
                            for s, df in run_job(job, self.provider).items():
                                pieces[s].append(df)
                        except Exception as e:
                            for s in job[2]:
                                errors[s] = e
                            progress.console.print(f"[red][ERREUR][/red] lot {job[2][:3]}...: {e}")
                        progress.advance(task_id)
                else:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        futs = {
                            pool.submit(run_job, job, copy.deepcopy(self.provider)): job
                            for job in jobs
                        }
                        for fut in as_completed(futs):
                            job = futs[fut]
                            try:
                                for s, df in fut.result().items():
                                    pieces[s].append(df)
                            except Exception as e:
                                for s in job[2]:
                                    errors[s] = e
                                progress.console.print(
                                    f"[red][ERREUR][/red] lot {job[2][:3]}...: {e}"
                                )
                            progress.advance(task_id)

        # Merge + save + window par symbole (meme logique que _get_with_cache).
        results: Dict[str, pd.DataFrame] = {}
        for s in symbols:
            if s in errors:
                continue
            new = [p for p in pieces[s] if p is not None and not p.empty]
            # cached[s] exclu s'il est vide pour eviter le FutureWarning pandas
            # sur la concat de DataFrames vides.
            parts = ([cached[s]] if not cached[s].empty else []) + new
            full = pd.concat(parts, ignore_index=True) if parts else cached[s]
            if full.empty:
                errors[s] = ValueError(
                    f"Aucune donnee pour {s} ({timeframe}) sur la plage demandee."
                )
                continue
            if new:
                full = (
                    full.drop_duplicates(subset=["timestamp"])
                    .sort_values("timestamp")
                    .reset_index(drop=True)
                )
                self.cache.save(s, timeframe, source, full)
            results[s] = self._window(full, start_ms, end_ms)

        if errors:
            raise RuntimeError(f"Echec pour {len(errors)} symbole(s): {list(errors)}")

        return {s: results[s] for s in symbols if s in results}

    # ---- Logique interne -----------------------------------------------

    @staticmethod
    def _resolve_range(start, end):
        """
        Si end est None, start est interprete comme une duree ('3mois')
        et la plage devient [now - duration, now].
        Sinon les deux sont parsees comme des dates.
        """
        if end is None:
            now = datetime.now(timezone.utc)
            return int((now - parse_duration(str(start))).timestamp() * 1000), int(
                now.timestamp() * 1000
            )

        s_ms, e_ms = to_ms(start), to_ms(end)
        if s_ms >= e_ms:
            raise ValueError("start doit etre < end")
        return s_ms, e_ms

    def _get_with_cache(
        self,
        provider: Provider,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
    ) -> pd.DataFrame:
        """Pipeline cache: load -> detect missing -> fetch -> merge -> save -> window."""
        # An auto CCXT provider may have been resolved for a different symbol
        # during get_many's validation. Choose the exchange before cache lookup.
        cache_source = getattr(provider, "cache_source", None)
        source = cache_source(symbol) if callable(cache_source) else provider.name
        cached = self.cache.load(symbol, timeframe, source)

        # Tolerance = 1 timeframe pour ignorer la bougie en cours non fermee.
        # On la calcule via le provider quand c'est ccxt, sinon 0 (yfinance gere
        # mal les requetes sur la barre courante de toute facon).
        tol_ms = self._timeframe_tolerance(provider, timeframe)
        missing = self.cache.missing_ranges(cached, start_ms, end_ms, tolerance_ms=tol_ms)

        if missing:
            new_pieces = [provider.fetch(symbol, timeframe, a, b) for a, b in missing]
            parts = ([cached] if not cached.empty else []) + [p for p in new_pieces if not p.empty]
            full = pd.concat(parts, ignore_index=True) if parts else cached
            if full.empty:
                raise ValueError(
                    f"Aucune donnee pour {symbol} ({timeframe}) sur la plage demandee."
                )
            full = (
                full.drop_duplicates(subset=["timestamp"])
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            self.cache.save(symbol, timeframe, provider.name, full)
        else:
            full = cached

        return self._window(full, start_ms, end_ms)

    @staticmethod
    def _timeframe_tolerance(provider: Provider, timeframe: str) -> int:
        """Retourne la duree d'une bougie en ms si on peut la calculer, sinon 0."""
        ex = getattr(provider, "_exchange", None)  # ccxt
        if ex is not None:
            try:
                return int(ex.parse_timeframe(timeframe) * 1000)
            except Exception:
                return 0
        if getattr(provider, "name", None) == "yfinance":
            units = {
                "1d": 86_400_000,
                "5d": 5 * 86_400_000,
                "1w": 7 * 86_400_000,
                "1wk": 7 * 86_400_000,
                "1mo": 31 * 86_400_000,
                "3mo": 93 * 86_400_000,
            }
            return units.get(timeframe, 0)
        return 0

    @staticmethod
    def _window(df: pd.DataFrame, start_ms: int, end_ms: int) -> pd.DataFrame:
        """Filtre par fenetre et passe en DatetimeIndex UTC."""
        out = df[(df["timestamp"] >= start_ms) & (df["timestamp"] <= end_ms)].copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"], unit="ms", utc=True)
        return out.set_index("timestamp")[
            OHLCV_COLS[1:]
        ]  # drop "timestamp" since it's now the index

    # ---- Parallelisme --------------------------------------------------

    def _run_parallel(self, symbols, task_fn, max_workers: int):
        """
        Execute task_fn(symbol, provider) pour chaque symbole avec barre de progression.
        Chaque worker recoit une copie du provider (deepcopy) pour eviter le partage
        d'etat interne (sessions HTTP, markets cache de ccxt, etc.).
        """
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description:<30}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
        )

        results: Dict[str, pd.DataFrame] = {}
        errors: Dict[str, Exception] = {}

        with progress:
            task_id = progress.add_task("Telechargement", total=len(symbols))

            if max_workers <= 1:
                for s in symbols:
                    progress.update(task_id, description=s)
                    try:
                        results[s] = task_fn(s, self.provider)
                    except Exception as e:
                        errors[s] = e
                        progress.console.print(f"[red][ERREUR][/red] {s}: {e}")
                    progress.advance(task_id)
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futs = {
                        pool.submit(task_fn, s, copy.deepcopy(self.provider)): s for s in symbols
                    }
                    for fut in as_completed(futs):
                        s = futs[fut]
                        try:
                            results[s] = fut.result()
                        except Exception as e:
                            errors[s] = e
                            progress.console.print(f"[red][ERREUR][/red] {s}: {e}")
                        progress.advance(task_id)

        if errors:
            raise RuntimeError(f"Echec pour {len(errors)} symbole(s): {list(errors)}")

        return {s: results[s] for s in symbols if s in results}
