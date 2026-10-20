from __future__ import annotations

import pandas as pd
from data_manager import DataManager
from data_manager.providers.base import Provider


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


def test_manager_reuses_feather_cache(tmp_path) -> None:
    provider = FakeProvider()
    manager = DataManager(provider, data_dir=str(tmp_path))

    first = manager.get("TEST", "1s", 1_800_000_000_000, 1_800_000_003_000)
    second = manager.get("TEST", "1s", 1_800_000_000_000, 1_800_000_003_000)

    assert len(first) == 4
    assert first.equals(second)
    assert len(provider.calls) == 1
