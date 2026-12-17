"""Funding des contrats perpétuels : pose des règlements sur les barres et chargement.

Aucun réseau : le `FundingManager` du paquet voisin est branché sur une fausse source.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from data_manager import DataManager
from data_manager.derivatives import FundingManager
from data_manager.providers.base import Provider

from backtest_lib import BacktestConfig, MarketData, run_backtest
from backtest_lib.data import funding_per_bar
from backtest_lib.runs.experiment import Experiment
from backtest_lib.strategy import Orders, Strategy

HOUR = pd.Timedelta("1h")
INDEX = pd.date_range("2024-01-01", periods=24, freq="1h", tz="UTC")


def at(text):
    return pd.Timestamp(f"2024-01-01 {text}", tz="UTC")


def events(pairs):
    return pd.Series([rate for _, rate in pairs], index=pd.DatetimeIndex([t for t, _ in pairs]))


def placed(frame, symbol="A"):
    """`{heure d'ouverture: taux}` des barres dont le funding n'est pas nul."""
    column = frame[symbol]
    return {t.strftime("%H:%M"): rate for t, rate in column[column != 0].items()}


# --------------------------------------------------------------------------- #
# Pose sur les barres
# --------------------------------------------------------------------------- #
def test_settlement_on_a_bar_open_belongs_to_that_bar():
    frame = funding_per_bar({"A": events([(at("08:00"), 1e-4)])}, INDEX, ["A"])
    assert placed(frame) == {"08:00": 1e-4}
    assert frame.index.equals(INDEX) and frame.to_numpy().sum() == pytest.approx(1e-4)


def test_timestamp_jitter_is_absorbed_by_the_tolerance():
    late = {"A": events([(at("08:00:00.003"), 1e-4)])}
    assert placed(funding_per_bar(late, INDEX, ["A"])) == {"08:00": 1e-4}
    # sans tolérance, le règlement glisse à la barre suivante
    assert placed(funding_per_bar(late, INDEX, ["A"], tolerance="0s")) == {"09:00": 1e-4}


def test_settlement_inside_a_bar_goes_to_the_next_open():
    frame = funding_per_bar({"A": events([(at("08:30"), 1e-4)])}, INDEX, ["A"])
    assert placed(frame) == {"09:00": 1e-4}


def test_settlements_between_two_bars_accumulate_on_the_next_one():
    sparse = INDEX[[0, 1, 2, 20, 21]]  # cotations absentes de 03:00 à 19:00
    pairs = [(at("02:00"), 1e-4), (at("08:00"), 2e-4), (at("16:00"), 3e-4), (at("20:00"), 4e-4)]
    frame = funding_per_bar({"A": events(pairs)}, sparse, ["A"])
    assert placed(frame) == {"02:00": 1e-4, "20:00": pytest.approx(9e-4)}


def test_settlements_outside_the_panel_are_ignored():
    pairs = [
        (at("00:00") - 8 * HOUR, 9.0),  # avant la première barre
        (at("00:00"), 1e-4),
        (at("23:00"), 2e-4),
        (at("23:30"), 9.0),  # après l'ouverture de la dernière barre
    ]
    frame = funding_per_bar({"A": events(pairs)}, INDEX, ["A"])
    assert placed(frame) == {"00:00": 1e-4, "23:00": 2e-4}


def test_inputs_are_normalised_and_checked():
    naive = pd.Series([1e-4], index=pd.DatetimeIndex(["2024-01-01 08:00"]))  # lu comme UTC
    paris = pd.Series([2e-4], index=pd.DatetimeIndex(["2024-01-01 17:00+01:00"]))
    table = pd.DataFrame({"funding_rate": [3e-4, np.nan]}, index=[at("04:00"), at("05:00")])
    frame = funding_per_bar({"A": naive, "B": paris, "C": table}, INDEX, ["A", "B", "C", "D"])
    assert placed(frame, "A") == {"08:00": 1e-4}
    assert placed(frame, "B") == {"16:00": 2e-4}
    assert placed(frame, "C") == {"04:00": 3e-4}
    assert not frame["D"].any()  # symbole sans funding : zéro
    with pytest.raises(KeyError, match="absents du panel"):
        funding_per_bar({"Z": naive}, INDEX, ["A"])
    with pytest.raises(ValueError, match="funding_rate"):
        funding_per_bar({"A": pd.DataFrame({"rate": [1.0]}, index=[at("04:00")])}, INDEX, ["A"])
    with pytest.raises(ValueError, match="tolerance"):
        funding_per_bar({"A": naive}, INDEX, ["A"], tolerance="-1s")


# --------------------------------------------------------------------------- #
# Effet dans le moteur
# --------------------------------------------------------------------------- #
class BuyTwoAtBarZero(Strategy):
    def generate(self, data):
        size = pd.DataFrame(np.nan, index=data.index, columns=data.close.columns)
        size.iloc[0, 0] = 2.0
        return Orders(size=size)


def flat_panel(n=6, freq="1h"):
    index = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    frame = pd.DataFrame(100.0, index=index, columns=["open", "high", "low", "close"])
    frame["volume"] = 1.0
    return MarketData.from_frames({"A": frame}, freq, source="test")


def final_cash_flow(data):
    config = BacktestConfig(init_cash=1000.0, fees=0.0, slippage=0.0, benchmark=None)
    return run_backtest(data, BuyTwoAtBarZero(), config).sim.cash_cum[-1, 0]


def test_engine_charges_the_position_held_at_the_settlement():
    data = flat_panel()
    # l'ordre de la barre 0 est exécuté à l'ouverture de la barre 1 (01:00)
    before = data.with_funding_events({"A": events([(at("01:00"), 1e-3)])})
    after = data.with_funding_events({"A": events([(at("02:00"), 1e-3), (at("04:00"), -5e-4)])})
    # règlement de 01:00 : la position n'existe pas encore à cet instant
    assert final_cash_flow(before) == pytest.approx(-200.0)
    # 2 unités à 100 : paie 0,1 % à 02:00, reçoit 0,05 % à 04:00
    assert final_cash_flow(after) == pytest.approx(-200.0 - 200.0 * 1e-3 + 200.0 * 5e-4)
    assert after.fingerprint() != data.fingerprint()


def test_resample_moves_each_rate_to_the_first_coarse_bar_open_at_or_after_it():
    data = flat_panel(12)
    hourly = pd.Series(0.0, index=data.index)
    hourly.iloc[[0, 3, 4, 5, 9]] = [1e-4, 2e-4, 4e-4, 8e-4, 16e-4]
    coarse = data.with_funding(hourly.to_frame("A")).resample("4h")
    # ouvertures 00:00, 04:00, 08:00 ; 05:00 et 09:00 vont à l'ouverture suivante
    assert coarse.funding["A"].tolist() == pytest.approx([1e-4, 6e-4, 8e-4])
    events_first = data.with_funding_events({"A": hourly[hourly != 0]})
    pd.testing.assert_frame_equal(events_first.resample("4h").funding, coarse.funding)
    assert data.resample("4h").funding is None


# --------------------------------------------------------------------------- #
# Chargement depuis data_manager
# --------------------------------------------------------------------------- #
class SyntheticBars(Provider):
    name = "offline_bars"

    def fetch(self, symbol, timeframe, start_ms, end_ms):
        stamps = np.arange(start_ms, end_ms + 1, 3_600_000)
        price = 100 + 5 * np.sin(np.arange(len(stamps)) / 3)
        return pd.DataFrame(
            {
                "timestamp": stamps,
                "open": price,
                "high": price + 1,
                "low": price - 1,
                "close": price,
                "volume": 10,
            }
        )


class EightHourlyFunding:
    """Un règlement toutes les 8 h, horodaté avec 2 ms de retard ; `BAD/USD` échoue."""

    name = "offline_funding"

    def validate(self, symbol):
        if symbol == "BAD/USD":
            raise ValueError("Contrat perpetuel inconnu sur offline_funding: BAD/USD:USD")

    def fetch_funding(self, symbol, start_ms, end_ms):
        step = 8 * 3_600_000
        stamps = np.arange(-(-start_ms // step) * step, end_ms + 1, step) + 2
        stamps = stamps[stamps <= end_ms]
        return pd.DataFrame({"timestamp": stamps, "funding_rate": np.full(len(stamps), 1e-4)})


def test_from_manager_loads_funding_and_keeps_failures_visible(tmp_path):
    bars = DataManager(SyntheticBars(), data_dir=str(tmp_path / "bars"))
    funding = FundingManager(EightHourlyFunding(), data_dir=str(tmp_path / "funding"))
    data = MarketData.from_manager(
        bars, ["BTC/USD", "BAD/USD"], "1h", "2024-01-01", "2024-01-03", funding=funding
    )
    assert data.symbols == ["BTC/USD", "BAD/USD"] and not data.failures
    hours = data.funding.index[data.funding["BTC/USD"] != 0].hour
    # le règlement du 3 janvier à 00:00:00.002 dépasse la fin demandée
    assert sorted(set(hours)) == [0, 8, 16] and len(hours) == 6
    assert data.funding["BTC/USD"].sum() == pytest.approx(6e-4)
    assert not data.funding["BAD/USD"].any()
    assert list(data.funding_failures) == ["BAD/USD"]
    assert "inconnu" in data.funding_failures["BAD/USD"]
    described = data.describe()
    assert described["funding"] is True and list(described["funding_failures"]) == ["BAD/USD"]

    result = run_backtest(data, BuyTwoAtBarZero(), BacktestConfig(benchmark=None))
    label = result.assumptions()["funding"]
    assert "6 barres avec règlement" in label and "BAD/USD" in label
    assert result.sim.engine == "orders"
    # sans funding demandé, rien ne change
    plain = MarketData.from_manager(bars, ["BTC/USD"], "1h", "2024-01-01", "2024-01-03")
    assert plain.funding is None and not plain.funding_failures


def test_experiment_funding_needs_an_explicit_ccxt_exchange(tmp_path):
    text = """
[data]
provider = "{provider}"
{exchange}
symbols = ["BTC/USDT"]
timeframe = "1h"
start = "2024-01-01"
end = "2024-02-01"
funding = true

[strategy]
name = "ZScoreReversion"

[backtest]
init_cash = 1000.0
fees = 0.001
slippage = 0.0005
execution = "next_open"
"""
    path = tmp_path / "funding.toml"
    for provider, exchange in (("ccxt", ""), ("yfinance", 'exchange = "binance"')):
        path.write_text(text.format(provider=provider, exchange=exchange), encoding="utf-8")
        with pytest.raises(ValueError, match="funding = true"):
            Experiment.from_toml(path)
    path.write_text(text.format(provider="ccxt", exchange='exchange = "binance"'), encoding="utf-8")
    assert Experiment.from_toml(path).data["funding"] is True
