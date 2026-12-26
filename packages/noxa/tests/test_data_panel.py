"""Panel large : alignement, couverture, qualité, échecs de chargement."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import MarketData
from backtest_lib.data import normalize_bars, read_ohlcv_file, timeframe_to_freq


def test_alignment_keeps_missing_bars_as_nan(frames):
    late = frames["A1/USD"].iloc[200:]
    holed = frames["A2/USD"].drop(frames["A2/USD"].index[500:510])
    data = MarketData.from_frames(
        {"A0/USD": frames["A0/USD"], "A1/USD": late, "A2/USD": holed}, "1h"
    )
    assert data.close.shape == (1500, 3)
    assert str(data.index.tz) == "UTC"
    assert data.close["A1/USD"].iloc[:200].isna().all()
    assert data.close["A2/USD"].iloc[500:510].isna().all()
    # rien n'est rempli : le rendement qui enjambe le trou reste NaN
    assert np.isnan(data.returns()["A2/USD"].iloc[510])


def test_coverage_reports_gaps_and_quality(frames):
    late = frames["A1/USD"].iloc[200:]
    holed = frames["A2/USD"].drop(frames["A2/USD"].index[500:510]).copy()
    holed.iloc[20, holed.columns.get_loc("volume")] = 0.0
    holed.iloc[30, holed.columns.get_loc("high")] = holed["low"].iloc[30] * 0.5
    spiked = frames["A3/USD"].copy()
    spiked.iloc[700, spiked.columns.get_loc("close")] *= 3.0
    data = MarketData.from_frames(
        {"A0/USD": frames["A0/USD"], "A1/USD": late, "A2/USD": holed, "A3/USD": spiked}, "1h"
    )
    cov = data.coverage()
    assert cov.loc["A0/USD", "missing_in_span"] == 0 and cov.loc["A0/USD", "coverage_pct"] == 100.0
    assert cov.loc["A1/USD", "n_bars"] == 1300 and cov.loc["A1/USD", "missing_in_span"] == 0
    assert cov.loc["A1/USD", "first"] == data.index[200]
    assert cov.loc["A2/USD", "missing_in_span"] == 10 and cov.loc["A2/USD", "gaps"] == 1
    assert cov.loc["A2/USD", "largest_gap"] == pd.Timedelta(hours=11)
    assert cov.loc["A2/USD", "zero_volume"] == 1 and cov.loc["A2/USD", "ohlc_inconsistent"] == 1
    assert cov.loc["A3/USD", "extreme_returns"] >= 1
    assert cov.loc["A0/USD", "extreme_returns"] == 0


def test_normalize_handles_timestamp_column_naive_index_and_duplicates(frames):
    base = normalize_bars(frames["A0/USD"])[0]
    as_ms = base.reset_index(names="timestamp")
    as_ms["timestamp"] = as_ms["timestamp"].astype("int64") // 1_000_000
    from_ms, _ = normalize_bars(as_ms.astype({"timestamp": "float64"}))
    pd.testing.assert_frame_equal(from_ms, base, check_freq=False)

    naive = base.copy()
    naive.index = naive.index.tz_localize(None)
    assert str(normalize_bars(naive)[0].index.tz) == "UTC"

    doubled = pd.concat([base, base.iloc[:5]])
    clean, removed = normalize_bars(doubled)
    assert removed == 5 and clean.index.is_unique and clean.index.is_monotonic_increasing

    with pytest.raises(ValueError, match="Colonnes OHLCV absentes"):
        normalize_bars(base.drop(columns="volume"))


def test_read_ohlcv_file_roundtrip(tmp_path, frames):
    path = tmp_path / "bars.feather"
    frames["A0/USD"].reset_index().to_feather(path)
    expected = normalize_bars(frames["A0/USD"])[0]
    pd.testing.assert_frame_equal(read_ohlcv_file(path), expected, check_freq=False)


def test_resample_aggregates_ohlcv(data):
    four = data.resample("4h")
    assert four.timeframe == "4h" and len(four) == 375
    first = data.bars(0, 4)
    symbol = data.symbols[0]
    assert four.open[symbol].iloc[0] == first.open[symbol].iloc[0]
    assert four.close[symbol].iloc[0] == first.close[symbol].iloc[-1]
    assert four.high[symbol].iloc[0] == first.high[symbol].max()
    assert four.low[symbol].iloc[0] == first.low[symbol].min()
    assert four.volume[symbol].iloc[0] == pytest.approx(first.volume[symbol].sum())
    with pytest.raises(ValueError, match="plus fin"):
        four.resample("1h")


def test_resample_drops_an_unfinished_last_bar(data):
    """26 heures ne font qu'une journée : la deuxième n'a que deux heures."""
    hours = data.bars(0, 26)
    assert len(hours.resample("1d")) == 1
    assert len(data.bars(0, 48).resample("1d")) == 2
    kept = hours.resample("1d", drop_unclosed=False)
    assert len(kept) == 2 and kept.close.iloc[-1].equals(hours.close.iloc[-1])
    with pytest.raises(ValueError, match="complète"):
        data.bars(0, 5).resample("1d")


def test_empty_period_says_what_the_panel_covers(data):
    with pytest.raises(ValueError, match=f"panel va de {data.index[0].year}"):
        data.between("1990-01-01", "1990-02-01")


def test_timeframe_minutes_are_not_months():
    assert timeframe_to_freq("5m") == "5min"
    with pytest.raises(ValueError):
        timeframe_to_freq("1mo")


def test_fingerprint_tracks_content(data, frames):
    same = MarketData.from_frames(make_frames(), "1h")
    assert same.fingerprint() == data.fingerprint()
    changed = {k: v.copy() for k, v in frames.items()}
    changed["A0/USD"].iloc[10, 3] += 1e-9
    assert MarketData.from_frames(changed, "1h").fingerprint() != data.fingerprint()


class _Manager:
    """Faux DataManager : `get_many` échoue en bloc, comme le vrai, si un symbole manque."""

    def __init__(self, frames):
        self.frames = frames
        self.provider = type("P", (), {"name": "fake"})()

    def get(self, symbol, timeframe, start, end):
        if symbol not in self.frames:
            raise ValueError(f"Aucune donnee pour {symbol}")
        return self.frames[symbol]

    def get_many(self, symbols, timeframe, start, end, max_workers=1):
        missing = [s for s in symbols if s not in self.frames]
        if missing:
            raise RuntimeError(f"Echec pour {len(missing)} symbole(s): {missing}")
        return {s: self.frames[s] for s in symbols}


def test_failed_symbol_stays_visible_and_others_survive(frames):
    data = MarketData.from_manager(
        _Manager(frames), [*frames, "GHOST/USD"], "1h", "2024-01-01", "2024-03-01"
    )
    assert data.symbols == list(frames)
    assert "GHOST/USD" in data.failures and "Aucune donnee" in data.failures["GHOST/USD"]
    assert data.source == "fake"
    assert data.describe()["failures"] == data.failures


def test_unclosed_bar_is_dropped(frames):
    now = pd.Timestamp.now(tz="UTC").floor("h")
    index = pd.date_range(end=now, periods=50, freq="1h")  # la dernière barre est en cours
    live = {"A0/USD": frames["A0/USD"].iloc[:50].set_axis(index)}
    data = MarketData.from_manager(_Manager(live), ["A0/USD"], "1h", "x", "y")
    assert data.index[-1] == now - pd.Timedelta(hours=1)
    kept = MarketData.from_manager(_Manager(live), ["A0/USD"], "1h", "x", "y", drop_unclosed=False)
    assert kept.index[-1] == now
