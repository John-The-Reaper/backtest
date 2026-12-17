"""Offline checks for the editable data package and its vectorbt consumer."""

from pathlib import Path
from types import SimpleNamespace

import data_manager
import numpy as np
import pandas as pd
from data_manager import DataManager, EToroProvider
from data_manager.providers.base import Provider

from legacy_engine.simulator import TradingSimulator
from legacy_engine.strategies.zscore_simple import ZScoreSimpleStrategy


def test_import_uses_sibling_package_not_archived_copy():
    expected = Path(__file__).resolve().parents[3] / "data_manager"
    assert Path(data_manager.__file__).resolve().parent == expected.resolve()
    assert EToroProvider.__module__ == "data_manager.providers.etoro_provider"


class SyntheticProvider(Provider):
    name = "offline_integration"

    def fetch(self, symbol, timeframe, start_ms, end_ms):
        stamps = np.arange(start_ms, end_ms + 1, 3_600_000)
        price = 100 + 5 * np.sin(np.arange(len(stamps)) / 3)
        return pd.DataFrame({
            "timestamp": stamps, "open": price, "high": price + 1,
            "low": price - 1, "close": price, "volume": 10,
        })


def test_data_manager_to_vectorbt_offline(tmp_path):
    manager = DataManager(SyntheticProvider(), data_dir=str(tmp_path / "data"))
    bars = manager.get("BTC/USD", "1h", "2024-01-01", "2024-01-05")
    assert str(bars.index.tz) == "UTC"
    simulator = TradingSimulator(
        config=SimpleNamespace(PORTFOLIO_DIR=str(tmp_path / "portfolios")),
        strategy=ZScoreSimpleStrategy(),
    )
    result = simulator.run_simulation(
        "BTC/USD", {"BTC/USD": bars},
        params={"window": 5, "z_score_entry": 1, "z_score_exit": 0,
                "capital_initial": 1000, "fees": 0.001, "slippage_base": 0.0005,
                "timeframe": "1h"}, reload=True,
    )["portfolio_data"]
    assert np.isfinite(result["final_value"])
    assert result["trade_count"] > 0
    assert len(result["equity_curve"]) == len(bars)
    assert Path(result["portfolio_path"]).is_file()
