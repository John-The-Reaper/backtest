from __future__ import annotations

import json
import os

import pandas as pd
import pytest
from data_manager import DataManager
from data_manager.cache import FeatherCache
from data_manager.providers.base import Provider
from data_manager.timeutils import timeframe_ms

HOUR = 3_600_000
T0 = 1_800_000_000_000 - 1_800_000_000_000 % HOUR  # aligne sur l'heure


class FakeProvider(Provider):
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int, int]] = []

    def fetch(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        self.calls.append((symbol, timeframe, start_ms, end_ms))
        timestamps = list(range(start_ms, end_ms + 1, 1000))
        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "open": 1.0,
                "high": 2.0,
                "low": 0.5,
                "close": 1.5,
                "volume": 10.0,
            }
        )


class HourlyProvider(Provider):
    """Source horaire scriptee: `bars` = {timestamp: close}, modifiable entre deux appels."""

    name = "hourly"

    def __init__(self, bars: dict[int, float], continuous: bool = True) -> None:
        self.bars = dict(bars)
        self.continuous = continuous
        self.calls: list[tuple[int, int]] = []

    def fetch(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        self.calls.append((start_ms, end_ms))
        rows = [(t, c) for t, c in sorted(self.bars.items()) if start_ms <= t <= end_ms]
        return pd.DataFrame(
            {
                "timestamp": [t for t, _ in rows],
                "open": [c for _, c in rows],
                "high": [c for _, c in rows],
                "low": [c for _, c in rows],
                "close": [c for _, c in rows],
                "volume": 1.0,
            }
        ).astype({"timestamp": "int64"})


def hours(*offsets: int) -> dict[int, float]:
    return {T0 + h * HOUR: 100.0 + h for h in offsets}


def make_manager(tmp_path, provider, now_hours: float) -> DataManager:
    manager = DataManager(provider, data_dir=str(tmp_path))
    manager._now_ms = lambda: int(T0 + now_hours * HOUR)
    return manager


def cached_timestamps(tmp_path, name: str = "hourly") -> list[int]:
    df = FeatherCache(str(tmp_path)).load("X", "1h", name)
    return [int((t - T0) // HOUR) for t in df["timestamp"]]


def test_manager_reuses_feather_cache(tmp_path) -> None:
    provider = FakeProvider()
    manager = DataManager(provider, data_dir=str(tmp_path))
    # Horloge fixee apres les barres: une barre non close n'est jamais mise en cache.
    manager._now_ms = lambda: 1_800_000_100_000

    first = manager.get("TEST", "1s", 1_800_000_000_000, 1_800_000_003_000)
    second = manager.get("TEST", "1s", 1_800_000_000_000, 1_800_000_003_000)

    assert len(first) == 4
    assert first.equals(second)
    assert len(provider.calls) == 1


def test_timeframe_ms() -> None:
    assert timeframe_ms("1m") == 60_000
    assert timeframe_ms("15min") == 15 * 60_000
    assert timeframe_ms("4h") == 4 * HOUR
    assert timeframe_ms("1d") == 24 * HOUR
    assert timeframe_ms("1wk") == timeframe_ms("1w") == 7 * 24 * HOUR
    assert timeframe_ms("1mo") == 31 * 24 * HOUR
    assert timeframe_ms("bogus") is None and timeframe_ms("0h") is None


def test_unclosed_bar_is_returned_but_never_cached(tmp_path) -> None:
    # A 3h30, la barre de 3h est en formation (close partiel 999).
    provider = HourlyProvider({**hours(0, 1, 2), T0 + 3 * HOUR: 999.0})
    manager = make_manager(tmp_path, provider, now_hours=3.5)

    live = manager.get("X", "1h", T0, T0 + 4 * HOUR)
    assert live["close"].iloc[-1] == 999.0 and len(live) == 4
    assert cached_timestamps(tmp_path) == [0, 1, 2]

    # Une heure plus tard la barre de 3h est close avec sa vraie valeur.
    provider.bars[T0 + 3 * HOUR] = 103.0
    provider.bars[T0 + 4 * HOUR] = 555.0
    manager._now_ms = lambda: int(T0 + 4.5 * HOUR)
    later = manager.get("X", "1h", T0, T0 + 5 * HOUR)
    assert later["close"].tolist() == [100.0, 101.0, 102.0, 103.0, 555.0]
    assert cached_timestamps(tmp_path) == [0, 1, 2, 3]
    cache = FeatherCache(str(tmp_path)).load("X", "1h", "hourly")
    assert cache["close"].tolist() == [100.0, 101.0, 102.0, 103.0]


def test_bar_frozen_by_an_older_version_is_repaired(tmp_path) -> None:
    # Cache herite: la derniere barre (2h) avait ete enregistree avant sa cloture.
    stale = HourlyProvider({**hours(0, 1), T0 + 2 * HOUR: 999.0}).fetch(
        "X", "1h", T0, T0 + 9 * HOUR
    )
    FeatherCache(str(tmp_path)).save("X", "1h", "hourly", stale)

    provider = HourlyProvider(hours(0, 1, 2, 3, 4))
    manager = make_manager(tmp_path, provider, now_hours=10)
    fresh = manager.get("X", "1h", T0, T0 + 4 * HOUR)

    assert provider.calls == [(T0 + 2 * HOUR, T0 + 4 * HOUR)]  # repart de la barre douteuse
    assert fresh["close"].tolist() == [100.0, 101.0, 102.0, 103.0, 104.0]
    assert FeatherCache(str(tmp_path)).load("X", "1h", "hourly")["close"].tolist() == [
        100.0,
        101.0,
        102.0,
        103.0,
        104.0,
    ]


def test_internal_gap_is_refetched_once_for_a_continuous_source(tmp_path) -> None:
    # Premier telechargement tronque: il manque les barres 3 et 4.
    provider = HourlyProvider(hours(0, 1, 2, 5, 6))
    manager = make_manager(tmp_path, provider, now_hours=100)
    assert len(manager.get("X", "1h", T0, T0 + 6 * HOUR)) == 5

    provider.bars.update(hours(3, 4))  # la source a maintenant les barres
    provider.calls.clear()
    repaired = manager.get("X", "1h", T0, T0 + 6 * HOUR)
    assert provider.calls == [(T0 + 3 * HOUR, T0 + 5 * HOUR - 1)]
    assert repaired["close"].tolist() == [100.0 + h for h in range(7)]
    assert cached_timestamps(tmp_path) == list(range(7))

    provider.calls.clear()
    manager.get("X", "1h", T0, T0 + 6 * HOUR)
    assert provider.calls == []


def test_gap_absent_at_the_source_is_asked_only_once(tmp_path) -> None:
    provider = HourlyProvider(hours(0, 1, 2, 5, 6))  # panne reelle de la source
    manager = make_manager(tmp_path, provider, now_hours=100)
    manager.get("X", "1h", T0, T0 + 6 * HOUR)

    provider.calls.clear()
    again = manager.get("X", "1h", T0, T0 + 6 * HOUR)
    assert provider.calls == [(T0 + 3 * HOUR, T0 + 5 * HOUR - 1)]
    assert len(again) == 5  # le trou reste visible, rien n'est invente

    provider.calls.clear()
    manager.get("X", "1h", T0, T0 + 6 * HOUR)
    assert provider.calls == []
    meta = json.loads((tmp_path / "X_1h_hourly.feather.meta.json").read_text())
    assert meta["checked_gaps"] == [[T0 + 3 * HOUR, T0 + 5 * HOUR - 1]]


def test_session_market_gaps_are_left_alone_unless_requested(tmp_path) -> None:
    provider = HourlyProvider(hours(0, 1, 2, 5, 6), continuous=False)
    manager = make_manager(tmp_path, provider, now_hours=100)
    manager.get("X", "1h", T0, T0 + 6 * HOUR)
    provider.bars.update(hours(3, 4))

    provider.calls.clear()
    assert len(manager.get("X", "1h", T0, T0 + 6 * HOUR)) == 5
    assert provider.calls == []  # nuit / week-end supposes: pas de requete

    assert len(manager.get("X", "1h", T0, T0 + 6 * HOUR, fill_gaps=True)) == 7
    assert provider.calls == [(T0 + 3 * HOUR, T0 + 5 * HOUR - 1)]

    # et une source continue peut etre laissee telle quelle
    other = HourlyProvider(hours(0, 1, 2, 5, 6))
    other.name = "other"
    quiet = make_manager(tmp_path, other, now_hours=100)
    quiet.get("X", "1h", T0, T0 + 6 * HOUR)
    other.calls.clear()
    quiet.get("X", "1h", T0, T0 + 6 * HOUR, fill_gaps=False)
    assert other.calls == []


def test_many_gaps_are_refetched_in_one_request(tmp_path) -> None:
    provider = HourlyProvider(hours(*range(0, 80, 2)))  # un trou toutes les deux barres
    manager = make_manager(tmp_path, provider, now_hours=1000)
    manager.get("X", "1h", T0, T0 + 78 * HOUR)

    provider.bars.update(hours(*range(1, 79, 2)))
    provider.calls.clear()
    full = manager.get("X", "1h", T0, T0 + 78 * HOUR)
    assert provider.calls == [(T0 + HOUR, T0 + 78 * HOUR - 1)]
    assert len(full) == 79


def test_cache_file_is_not_rewritten_when_nothing_changed(tmp_path, monkeypatch) -> None:
    provider = HourlyProvider(hours(0, 1, 2), continuous=False)
    manager = make_manager(tmp_path, provider, now_hours=100)
    manager.get("X", "1h", T0, T0 + 2 * HOUR)

    saves: list[str] = []
    monkeypatch.setattr(manager.cache, "save", lambda *args: saves.append(args[0]))
    # La fin demandee depasse le cache: la source est interrogee, sans rien de neuf.
    manager.get("X", "1h", T0, T0 + 9 * HOUR)
    assert provider.calls[-1] == (T0 + 2 * HOUR, T0 + 9 * HOUR)
    assert saves == []


def test_save_is_atomic_and_leaves_no_temporary_file(tmp_path, monkeypatch) -> None:
    cache = FeatherCache(str(tmp_path))
    good = HourlyProvider(hours(0, 1)).fetch("X", "1h", T0, T0 + HOUR)
    cache.save("X", "1h", "hourly", good)

    from pyarrow import feather

    def boom(*args, **kwargs):
        raise OSError("disque plein")

    monkeypatch.setattr(feather, "write_feather", boom)
    with pytest.raises(OSError, match="disque plein"):
        cache.save("X", "1h", "hourly", good.iloc[:1])
    monkeypatch.undo()

    assert sorted(os.listdir(tmp_path)) == ["X_1h_hourly.feather"]
    assert len(cache.load("X", "1h", "hourly")) == 2  # l'ancien fichier est intact


def test_range_helpers() -> None:
    assert FeatherCache.merge_ranges([(5, 9), (0, 3), (4, 4), (20, 30)]) == [(0, 9), (20, 30)]
    assert FeatherCache.is_covered((2, 3), [(0, 9)]) and not FeatherCache.is_covered(
        (8, 12), [(0, 9)]
    )
    frame = HourlyProvider(hours(0, 1, 4, 5, 9)).fetch("X", "1h", T0, T0 + 9 * HOUR)
    assert FeatherCache.internal_gaps(frame, T0, T0 + 9 * HOUR, HOUR) == [
        (T0 + 2 * HOUR, T0 + 4 * HOUR - 1),
        (T0 + 6 * HOUR, T0 + 9 * HOUR - 1),
    ]
    # un trou hors de la fenetre demandee n'est pas signale
    assert FeatherCache.internal_gaps(frame, T0, T0 + 5 * HOUR, HOUR) == [
        (T0 + 2 * HOUR, T0 + 4 * HOUR - 1)
    ]


class BatchProvider(HourlyProvider):
    """Meme source, avec le chemin par lots (`fetch_many`) du DataManager."""

    name = "batch"
    batch_size = 10

    def fetch_many(self, symbols, timeframe, start_ms, end_ms):
        return {s: self.fetch(s, timeframe, start_ms, end_ms) for s in symbols}


def test_batched_path_follows_the_same_cache_rules(tmp_path) -> None:
    provider = BatchProvider({**hours(0, 1, 2, 5), T0 + 6 * HOUR: 999.0})
    manager = make_manager(tmp_path, provider, now_hours=6.5)
    out = manager.get_many(["X", "Y"], "1h", T0, T0 + 7 * HOUR)
    assert out["X"]["close"].iloc[-1] == 999.0
    assert cached_timestamps(tmp_path, "batch") == [0, 1, 2, 5]  # barre de 6h non close

    provider.bars.update(hours(3, 4))
    provider.bars[T0 + 6 * HOUR] = 106.0
    manager._now_ms = lambda: int(T0 + 50 * HOUR)
    out = manager.get_many(["X", "Y"], "1h", T0, T0 + 6 * HOUR)
    assert out["Y"]["close"].tolist() == [100.0 + h for h in range(7)]
    assert cached_timestamps(tmp_path, "batch") == list(range(7))
