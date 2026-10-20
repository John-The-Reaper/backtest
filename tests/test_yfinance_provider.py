from __future__ import annotations

import pandas as pd
import yfinance as yf
from data_manager import YFinanceProvider


def test_daily_fetch_preserves_millisecond_timestamps(monkeypatch) -> None:
    index = pd.DatetimeIndex(["2026-08-28", "2026-08-31"]).astype("datetime64[us]")
    downloaded = pd.DataFrame(
        {
            "Open": [219.0, 220.0],
            "High": [221.0, 222.0],
            "Low": [218.0, 219.0],
            "Close": [220.0, 221.0],
            "Volume": [100.0, 120.0],
        },
        index=index,
    )
    downloaded.index.name = "Date"
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: downloaded)

    start = int(pd.Timestamp("2026-08-01", tz="UTC").timestamp() * 1_000)
    end = int(pd.Timestamp("2026-09-01", tz="UTC").timestamp() * 1_000)
    result = YFinanceProvider().fetch("NVDA", "1d", start, end)

    assert result["timestamp"].tolist() == [1787875200000, 1788134400000]
    assert result["close"].tolist() == [220.0, 221.0]


def test_extended_hours_are_opt_in_and_have_an_isolated_cache_key(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: calls.append(kwargs) or pd.DataFrame())
    regular = YFinanceProvider()
    extended = YFinanceProvider(extended_hours=True)
    regular.fetch("ASTS", "30m", 0, 1000)
    extended.fetch("ASTS", "30m", 0, 1000)
    assert calls[0]["prepost"] is False
    assert calls[1]["prepost"] is True
    assert regular.name != extended.name
    assert YFinanceProvider(adjusted=True, extended_hours=True).name == "yfinance_adjusted_extended"
