import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from acquire_prices import export_prices
from analyze_pairs import discover
from data_manager import DataManager
from data_manager.providers.base import Provider
from run_library_backtest import NextCloseStrategy, replay
from test_research import config

from legacy_engine.strategies.zscore_simple import ZScoreSimpleStrategy


class OfflineProvider(Provider):
    name = "synthetic"

    def fetch(self, symbol, timeframe, start_ms, end_ms):
        times = np.arange(start_ms, end_ms + 1, 3_600_000)
        prices = 100 + 5 * np.sin(np.arange(len(times)) / 3)
        return pd.DataFrame(
            {
                "timestamp": times,
                "open": prices,
                "high": prices + 1,
                "low": prices - 1,
                "close": prices,
                "volume": 10,
            }
        )


def acquisition(tmp_path):
    manager = DataManager(OfflineProvider(), data_dir=str(tmp_path / "cache"))
    output = tmp_path / "snapshot"
    export_prices(
        manager,
        ["AAA", "BBB"],
        "2024-01-01",
        "2024-01-05",
        "1h",
        output,
        currency="USD",
        adjusted=False,
    )
    return output


def test_export_snapshot_and_existing_simulator_replay(tmp_path):
    snapshot = acquisition(tmp_path)
    manifest = json.loads((snapshot / "data_manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["provider"] == "synthetic"
    assert manifest["missing_cells"] == 0
    params = {
        "window": 5,
        "z_score_entry": 1,
        "z_score_exit": 0,
        "capital_initial": 1000,
        "fees": 0.001,
        "slippage_base": 0.0005,
        "timeframe": "1h",
    }
    replay(
        snapshot / "data_manifest.json",
        tmp_path / "simulation",
        symbol="AAA",
        strategy=ZScoreSimpleStrategy(),
        params=params,
    )
    run = json.loads((tmp_path / "simulation/run_config.json").read_text())
    assert run["legs"] == 1
    assert run["reload"] is True
    assert "close[t+1]" in run["execution"]
    with pytest.raises(FileExistsError):
        replay(
            snapshot / "data_manifest.json",
            tmp_path / "simulation",
            symbol="AAA",
            strategy=ZScoreSimpleStrategy(),
            params=params,
        )
    # Modified input cannot silently replay against the original manifest.
    path = snapshot / manifest["coverage"]["AAA"]["snapshot"]
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        replay(
            snapshot / "data_manifest.json",
            tmp_path / "other",
            symbol="AAA",
            strategy=ZScoreSimpleStrategy(),
            params=params,
        )


def test_adapter_delays_signals_instead_of_same_close_execution():
    class Strategy:
        name = "test"

        def generate_signals(self, data, asset, params):
            return (
                data,
                pd.DataFrame({asset: [True, False, False]}),
                pd.DataFrame({asset: [False, True, False]}),
            )

    _, entries, exits = NextCloseStrategy(Strategy()).generate_signals(None, "AAA", {})
    assert entries["AAA"].tolist() == [False, True, False]
    assert exits["AAA"].tolist() == [False, False, True]


def test_no_eligible_pairs_is_successful_negative_result():
    prices = pd.DataFrame(
        {"AAA": 1.0, "BBB": 2.0}, index=pd.date_range("2020-01-01", periods=500, tz="UTC")
    )
    candidates, _, _ = discover(prices, config())
    assert not candidates["selected"].any()
    assert candidates["status"].eq("excluded").all()
