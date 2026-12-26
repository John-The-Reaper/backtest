from __future__ import annotations

import json
import os
import tempfile

import pandas as pd
import pyarrow.feather as feather

OHLCV_COLS = ["timestamp", "open", "high", "low", "close", "volume"]

Range = tuple[int, int]


class FeatherCache:
    """
    Cache OHLCV au format Feather, un fichier par (symbol, timeframe, source).

    Un fichier voisin `<cache>.meta.json` retient les plages dont les trous ont
    deja ete redemandes a la source: un trou qui subsiste apres verification
    (marche ferme, panne de l'exchange) n'est pas redemande a chaque appel.
    """

    def __init__(self, data_dir: str = "data") -> None:
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)

    @staticmethod
    def _safe(s: str) -> str:
        return s.replace("/", "_").replace(":", "_").replace("\\", "_")

    def path(self, symbol: str, timeframe: str, source: str) -> str:
        return os.path.join(
            self.data_dir,
            f"{self._safe(symbol)}_{self._safe(timeframe)}_{self._safe(source)}.feather",
        )

    def meta_path(self, symbol: str, timeframe: str, source: str) -> str:
        return self.path(symbol, timeframe, source) + ".meta.json"

    def load(self, symbol: str, timeframe: str, source: str) -> pd.DataFrame:
        p = self.path(symbol, timeframe, source)
        if not os.path.exists(p):
            return pd.DataFrame(columns=OHLCV_COLS)
        df = feather.read_feather(p)
        if df.empty:
            return pd.DataFrame(columns=OHLCV_COLS)
        if "timestamp" not in df.columns:
            raise ValueError(f"Cache invalide (timestamp manquant): {p}")
        df["timestamp"] = df["timestamp"].astype("int64")
        return df[OHLCV_COLS]

    def save(self, symbol: str, timeframe: str, source: str, df: pd.DataFrame) -> None:
        """Ecriture atomique: un arret en cours d'ecriture laisse l'ancien fichier intact."""
        out = df[OHLCV_COLS].reset_index(drop=True)
        target = self.path(symbol, timeframe, source)
        fd, tmp = tempfile.mkstemp(dir=self.data_dir, suffix=".feather.tmp")
        os.close(fd)
        try:
            feather.write_feather(out, tmp)
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    # ---- Plages manquantes ---------------------------------------------

    @staticmethod
    def missing_ranges(
        cache: pd.DataFrame,
        start_ms: int,
        end_ms: int,
        tolerance_ms: int = 0,
    ) -> list[Range]:
        """
        Retourne les intervalles [a, b] manquants AUX BORDS du cache (avant le
        min, apres le max) pour couvrir [start_ms, end_ms]. Les trous internes
        sont traites a part par `internal_gaps`.

        `tolerance_ms` permet d'ignorer un manque a la fin (bougie en cours).
        La plage de fin repart de la derniere barre en cache, incluse: si cette
        barre avait ete enregistree avant sa cloture, elle est ainsi rafraichie.
        """
        if cache.empty:
            return [(start_ms, end_ms)]

        ranges: list[Range] = []
        cmin = int(cache["timestamp"].min())
        cmax = int(cache["timestamp"].max())

        if start_ms < cmin:
            ranges.append((start_ms, cmin - 1))
        if end_ms > cmax + tolerance_ms:
            ranges.append((cmax, end_ms))
        return ranges

    @staticmethod
    def internal_gaps(
        cache: pd.DataFrame,
        start_ms: int,
        end_ms: int,
        bar_ms: int,
    ) -> list[Range]:
        """
        Retourne les trous internes du cache dans [start_ms, end_ms]: les
        intervalles [a, b] entre deux barres consecutives espacees de plus
        d'une duree de barre.
        """
        if cache.empty or bar_ms <= 0:
            return []
        ts = cache["timestamp"].astype("int64").sort_values().to_numpy()
        ts = ts[(ts >= start_ms) & (ts <= end_ms)]
        if len(ts) < 2:
            return []
        delta = ts[1:] - ts[:-1]
        return [(int(ts[i]) + bar_ms, int(ts[i + 1]) - 1) for i in (delta > bar_ms).nonzero()[0]]

    # ---- Trous deja verifies aupres de la source --------------------------

    def checked_ranges(self, symbol: str, timeframe: str, source: str) -> list[Range]:
        p = self.meta_path(symbol, timeframe, source)
        if not os.path.exists(p):
            return []
        try:
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f).get("checked_gaps", [])
            return [(int(a), int(b)) for a, b in raw]
        except (OSError, ValueError, TypeError, AttributeError):
            # Metadonnees illisibles: on revérifie plutot que de croire un fichier abime.
            return []

    def mark_checked(self, symbol: str, timeframe: str, source: str, ranges: list[Range]) -> None:
        if not ranges:
            return
        merged = self.merge_ranges(self.checked_ranges(symbol, timeframe, source) + list(ranges))
        target = self.meta_path(symbol, timeframe, source)
        fd, tmp = tempfile.mkstemp(dir=self.data_dir, suffix=".meta.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "checked_gaps": merged}, f)
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @staticmethod
    def merge_ranges(ranges: list[Range]) -> list[Range]:
        """Fusionne des intervalles fermes qui se chevauchent ou se touchent."""
        out: list[Range] = []
        for a, b in sorted(ranges):
            if out and a <= out[-1][1] + 1:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
        return out

    @staticmethod
    def is_covered(rng: Range, checked: list[Range]) -> bool:
        """Vrai si `rng` est entierement contenu dans un intervalle deja verifie."""
        return any(a <= rng[0] and rng[1] <= b for a, b in checked)
