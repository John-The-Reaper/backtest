"""Séries datées (`with_extra`) : une valeur n'est visible qu'après sa publication."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import BacktestConfig, MarketData, Signals, Strategy, run_backtest


def rows(*entries: tuple[str, str, float]) -> pd.DataFrame:
    return pd.DataFrame(entries, columns=["timestamp", "available_at", "value"])


@pytest.fixture(scope="module")
def data() -> MarketData:
    frames = make_frames(n_bars=96, n_assets=2)
    return MarketData.from_frames(frames, "1h")


def day(data, n: int, hour: float = 0) -> str:
    return (data.index[0].normalize() + pd.Timedelta(days=n, hours=hour)).isoformat()


def seen(data, table, **kwargs) -> pd.Series:
    """Valeur visible, indexée par l'heure de clôture des barres."""
    frame = data.with_extra("x", table, **kwargs).extra["x"]
    assert (frame.nunique(axis=1) <= 1).all()  # une série globale vaut pour tous les symboles
    return pd.Series(frame.iloc[:, 0].to_numpy(), index=frame.index + pd.Timedelta(hours=1))


def test_a_value_is_unknown_until_published(data):
    x = seen(data, rows((day(data, 0), day(data, 1, 12), 5.0)))
    published = pd.Timestamp(day(data, 1, 12))
    assert x[x.index < published].isna().all() and (x[x.index >= published] == 5.0).all()
    # publiée en cours de barre : pas avant la clôture de cette barre
    x = seen(data, rows((day(data, 0), day(data, 1, 12.5), 5.0)))
    assert np.isnan(x[pd.Timestamp(day(data, 1, 12))]) and x[pd.Timestamp(day(data, 1, 13))] == 5.0


def test_a_revision_applies_from_its_own_publication(data):
    table = rows(
        (day(data, 0), day(data, 1), 1.0),
        (day(data, 1), day(data, 2), 2.0),
        (day(data, 1), day(data, 2, 6), 2.5),  # correction de la dernière valeur
        (day(data, 0), day(data, 2, 12), 9.0),  # correction tardive d'une date dépassée
    )
    for shuffled in (table, table.iloc[::-1], table.sample(frac=1, random_state=3)):
        x = seen(data, shuffled)
        assert x[pd.Timestamp(day(data, 1, 5))] == 1.0
        assert x[pd.Timestamp(day(data, 2, 5))] == 2.0
        assert x[pd.Timestamp(day(data, 2, 6))] == 2.5
        assert x.iloc[-1] == 2.5


def test_a_stopped_source_goes_blank(data):
    x = seen(data, rows((day(data, 0), day(data, 1), 1.0)), max_age="12h")
    assert x[pd.Timestamp(day(data, 1, 12))] == 1.0
    assert x[x.index > pd.Timestamp(day(data, 1, 12))].isna().all()


def test_one_series_per_symbol(data):
    a, b = data.symbols
    extra = data.with_extra("x", {b: rows((day(data, 0), day(data, 1), 7.0))}).extra["x"]
    assert extra[a].isna().all() and extra[b].iloc[-1] == 7.0
    with pytest.raises(KeyError, match="GHOST"):
        data.with_extra("x", {"GHOST": rows()})


def test_bad_rows_are_refused(data):
    with pytest.raises(ValueError, match="available_at"):
        data.with_extra("x", rows().drop(columns="available_at"))
    with pytest.raises(ValueError, match="publiée avant"):
        data.with_extra("x", rows((day(data, 1), day(data, 0), 1.0)))
    with pytest.raises(ValueError, match="sans date de publication"):
        data.with_extra("x", rows((day(data, 1), None, 1.0)))
    assert data.with_extra("x", rows()).extra["x"].isna().all().all()


def test_extra_follows_the_panel(data):
    full = data.with_extra("x", rows(*[(day(data, d), day(data, d, 30), d) for d in range(3)]))
    pd.testing.assert_frame_equal(full.bars(0, 60).extra["x"], full.extra["x"].iloc[:60])
    assert list(full.select(data.symbols[:1]).extra["x"].columns) == data.symbols[:1]
    assert len(full.between(day(data, 1), day(data, 2)).extra["x"]) == 25
    coarse = full.resample("4h")
    # la barre de 4 h porte ce qui est connu à sa clôture, celle de sa dernière heure
    assert coarse.extra["x"].index.equals(coarse.index)
    np.testing.assert_array_equal(coarse.extra["x"], full.extra["x"].iloc[3::4])
    # et le résultat est le même que si la série avait été posée après l'agrégation
    direct = data.resample("4h").with_extra(
        "x", rows(*[(day(data, d), day(data, d, 30), d) for d in range(3)])
    )
    np.testing.assert_array_equal(coarse.extra["x"], direct.extra["x"])


def test_extra_is_part_of_the_fingerprint(data):
    one = data.with_extra("x", rows((day(data, 0), day(data, 1), 1.0)))
    two = data.with_extra("x", rows((day(data, 0), day(data, 1), 2.0)))
    assert data.extra == {}  # l'original n'est pas modifié
    assert len({p.fingerprint() for p in (data, one, two)}) == 3
    assert one.describe()["extra"]["x"] == pytest.approx(73 / 96)


@dataclass(frozen=True)
class WhenCheap(Strategy):
    """Long quand la série datée est sous 1."""

    def generate(self, data: MarketData) -> Signals:
        cheap = data.extra["mvrv"] < 1.0
        return Signals(cheap, ~cheap)


def test_a_strategy_trades_only_after_publication(data):
    table = rows((day(data, 0), day(data, 1, 12), 0.9), (day(data, 1), day(data, 2, 12), 1.5))
    panel = data.with_extra("mvrv", table)
    trades = run_backtest(panel, WhenCheap(), BacktestConfig(benchmark=None)).trades
    assert len(trades) == 2
    # connue à la clôture de la barre de 11 h, exécutée à l'ouverture de celle de 12 h
    assert (pd.to_datetime(trades["entry_time"]) == pd.Timestamp(day(data, 1, 12))).all()
    assert (pd.to_datetime(trades["exit_time"]) == pd.Timestamp(day(data, 2, 12))).all()
