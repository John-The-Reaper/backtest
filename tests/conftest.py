"""Données synthétiques partagées par les tests (aucun réseau, graines fixées)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_lib import MarketData


def make_frames(n_bars: int = 1500, n_assets: int = 4, seed: int = 7, freq: str = "1h"):
    """OHLCV aléatoires mais cohérents (high >= max(open, close), low <= min)."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n_bars, freq=freq, tz="UTC")
    frames = {}
    for asset in range(n_assets):
        close = 100.0 * (asset + 1) * np.exp(np.cumsum(rng.normal(0, 0.01, n_bars)))
        open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, 0.001, n_bars))
        spread = np.abs(rng.normal(0, 0.003, n_bars))
        frames[f"A{asset}/USD"] = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close) * (1 + spread),
                "low": np.minimum(open_, close) * (1 - spread),
                "close": close,
                "volume": rng.uniform(10, 100, n_bars),
            },
            index=index,
        )
    return frames


@pytest.fixture
def frames():
    return make_frames()


@pytest.fixture
def data(frames):
    return MarketData.from_frames(frames, "1h", source="synthetic")


@pytest.fixture
def cointegrated():
    """Deux actifs cointégrés (Y = 1.5 X + bruit stationnaire) et un indépendant."""
    rng = np.random.default_rng(11)
    n = 3000
    index = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    log_x = np.log(50.0) + np.cumsum(rng.normal(0, 0.004, n))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 0.004)
    log_y = 0.3 + 1.5 * log_x + noise
    log_z = np.log(20.0) + np.cumsum(rng.normal(0, 0.004, n))
    frames = {}
    for name, log_price in (("Y", log_y), ("X", log_x), ("Z", log_z)):
        close = np.exp(log_price)
        open_ = np.concatenate([[close[0]], close[:-1]])
        frames[name] = pd.DataFrame(
            {
                "open": open_,
                "high": np.maximum(open_, close),
                "low": np.minimum(open_, close),
                "close": close,
                "volume": 1.0,
            },
            index=index,
        )
    return MarketData.from_frames(frames, "1h", source="synthetic")
