from __future__ import annotations

import pandas as pd
import pytest
from data_manager import DataManager

pytest.importorskip("ccxt")
from data_manager.providers.ccxt_provider import CCXTProvider


class FakeExchange:
    def __init__(self, name, symbols, price):
        self.id = name
        self.markets = {symbol: {"active": True, "spot": True} for symbol in symbols}
        self.price = price
        self.fetches = []

    def load_markets(self):
        return self.markets

    def parse_timeframe(self, timeframe):
        return 1

    def fetch_ohlcv(self, symbol, timeframe, since, limit):
        assert symbol in self.markets
        self.fetches.append(symbol)
        return [
            [since + offset, self.price, self.price, self.price, self.price, 1]
            for offset in (0, 1000, 2000, 3000)
        ]


def automatic(monkeypatch):
    exchanges = {
        "alpha": FakeExchange("alpha", ["A/USD"], 10),
        "beta": FakeExchange("beta", ["B/USD"], 20),
    }
    built = []

    def build(name):
        built.append(name)
        return exchanges[name]

    # Les barres de test sont datees de 2027: horloge fixee apres elles, car une
    # barre non close n'est jamais ecrite dans le cache.
    monkeypatch.setattr(DataManager, "_now_ms", staticmethod(lambda: 1_800_000_100_000))
    monkeypatch.setattr(CCXTProvider, "FALLBACK_EXCHANGES", ["alpha", "beta"])
    monkeypatch.setattr(CCXTProvider, "_build", staticmethod(build))
    return CCXTProvider(), exchanges, built


def test_auto_keeps_supported_exchange_and_switches_before_fetch(monkeypatch):
    provider, exchanges, built = automatic(monkeypatch)
    provider.validate("A/USD")
    provider.validate("A/USD")
    assert built == ["alpha"]
    result = provider.fetch("B/USD", "1s", 1_800_000_000_000, 1_800_000_003_000)
    assert provider.name == "beta"
    assert result["close"].tolist() == [20] * 4
    assert exchanges["beta"].fetches == ["B/USD"]


def test_auto_cache_uses_each_symbols_exchange_in_get_many(monkeypatch, tmp_path):
    provider, _, _ = automatic(monkeypatch)
    manager = DataManager(provider, data_dir=str(tmp_path))
    start, end = 1_800_000_000_000, 1_800_000_003_000
    first = manager.get_many(["A/USD", "B/USD"], "1s", start, end, max_workers=2)
    assert first["A/USD"]["close"].tolist() == [10] * 4
    assert first["B/USD"]["close"].tolist() == [20] * 4
    assert sorted(path.name for path in tmp_path.glob("*.feather")) == [
        "A_USD_1s_alpha.feather",
        "B_USD_1s_beta.feather",
    ]
    second = manager.get_many(["A/USD", "B/USD"], "1s", start, end, max_workers=2)
    for symbol in first:
        pd.testing.assert_frame_equal(first[symbol], second[symbol])


def test_auto_resolves_before_cache_even_without_validation(monkeypatch, tmp_path):
    provider, _, _ = automatic(monkeypatch)
    provider.validate("B/USD")
    result = DataManager(provider, data_dir=str(tmp_path)).get(
        "A/USD",
        "1s",
        1_800_000_000_000,
        1_800_000_003_000,
        validate=False,
    )
    assert result["close"].tolist() == [10] * 4
    assert (tmp_path / "A_USD_1s_alpha.feather").exists()
    assert not (tmp_path / "A_USD_1s_beta.feather").exists()
