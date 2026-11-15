"""Les timestamps Alpaca doivent sortir en millisecondes quelle que soit la
résolution choisie par pandas (us par défaut en pandas 3)."""
from data_manager.providers.alpaca_provider import AlpacaProvider


def test_bars_to_df_milliseconds():
    bars = [
        {"t": "2017-03-01T14:30:00Z", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 10},
        {"t": "2017-03-01T14:31:00Z", "o": 1.5, "h": 2, "l": 1, "c": 1.8, "v": 5},
    ]
    start = 1488378600000  # 2017-03-01T14:30:00Z
    df = AlpacaProvider._bars_to_df(bars, start, start + 60_000)
    assert df["timestamp"].tolist() == [start, start + 60_000]
