"""Test des signaux : rendements après signal et comparaison au hasard."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest
from conftest import make_frames

from backtest_lib import BacktestConfig, MarketData, Signals, Strategy, Weights, run_backtest
from backtest_lib.evaluation.timing import _shift_output, forward_returns, random_timing

FREE = BacktestConfig(fees=0.0, slippage=0.0, benchmark=None)


def panel(n_bars=600, n_assets=3, seed=7) -> MarketData:
    return MarketData.from_frames(make_frames(n_bars, n_assets, seed), "1h")


def frame(data, values) -> pd.DataFrame:
    return pd.DataFrame(values, index=data.index, columns=data.close.columns)


def random_signals(data, seed, p=0.03) -> Signals:
    rng = np.random.default_rng(seed)
    shape = data.close.shape
    return Signals(frame(data, rng.random(shape) < p), frame(data, rng.random(shape) < 0.1))


@dataclass(frozen=True)
class Fixed(Strategy):
    output: object = None

    def generate(self, data):
        return self.output


@pytest.mark.parametrize("execution", ["next_open", "next_close", "same_close"])
def test_forward_returns_match_a_hand_calculation(execution):
    data = panel()
    signals = random_signals(data, 1, p=0.3)  # des suites de signaux vrais
    shorts = random_signals(data, 2, p=0.3)
    both = Signals(signals.entries, signals.exits, shorts.entries, shorts.exits)
    table = forward_returns(data, both, (1, 5), execution=execution)
    open_, close = data.open.to_numpy(), data.close.to_numpy()
    for side, sign, entries in (("long", 1, both.entries), ("short", -1, both.short_entries)):
        active = entries.to_numpy()
        for h in (1, 5):
            values, everything = [], {c: [] for c in range(active.shape[1])}
            cols = []
            for c in range(active.shape[1]):
                for t in range(len(active)):
                    entry_bar = t if execution == "same_close" else t + 1
                    exit_bar = entry_bar + h - (execution == "next_open")
                    if exit_bar >= len(active):
                        continue
                    price = open_ if execution == "next_open" else close
                    r = sign * (close[exit_bar, c] / price[entry_bar, c] - 1)
                    everything[c].append(r)
                    if active[t, c] and not (t and active[t - 1, c]):
                        values.append(r)
                        cols.append(c)
            row = table.loc[(side, h)]
            assert row["signals"] == len(values)
            assert row["mean"] == pytest.approx(np.mean(values))
            assert row["median"] == pytest.approx(np.median(values))
            assert row["hit_rate"] == pytest.approx(np.mean(np.array(values) > 0))
            assert row["baseline"] == pytest.approx(np.mean([np.mean(everything[c]) for c in cols]))
            assert row["excess"] == pytest.approx(row["mean"] - row["baseline"])


def test_forward_return_is_what_the_engine_earns():
    data = panel(n_assets=1)
    entries, exits = np.zeros((600, 1), bool), np.zeros((600, 1), bool)
    entries[100], exits[104] = True, True  # ouverture de 101 -> ouverture de 105
    signals = Signals(frame(data, entries), frame(data, exits))
    trade = run_backtest(data, Fixed(signals), FREE).trades.iloc[0]
    mean = forward_returns(data, signals, [4])["mean"].iloc[0]
    # la mesure sort à la clôture de 104, le moteur à l'ouverture qui suit
    gap = data.open.iloc[105, 0] / data.close.iloc[104, 0]
    assert (1 + mean) * gap - 1 == pytest.approx(trade["return"])


def test_forward_p_value_matches_every_shift_by_hand():
    data = panel(n_bars=80, n_assets=2)
    data.close.iloc[:30, 1] = np.nan  # actif coté plus tard
    data = MarketData.from_frames(
        {s: pd.DataFrame({f: getattr(data, f)[s] for f in ("open", "high", "low", "close",
         "volume")}).dropna() for s in data.symbols}, "1h")  # fmt: skip
    signals = random_signals(data, 4, p=0.1)
    row = forward_returns(data, signals, [3]).iloc[0]
    active = signals.entries.to_numpy()
    starts = active & ~np.vstack([np.zeros((1, 2), bool), active[:-1]])
    f = np.full(active.shape, np.nan)
    f[:-3] = data.close.to_numpy()[3:] / data.open.to_numpy()[1:-2] - 1
    f -= np.nanmean(f, axis=0)
    null = [np.nanmean(f[np.roll(starts, k, axis=0)]) for k in range(80)]
    assert row["excess"] == pytest.approx(null[0])
    assert row["p_value"] == pytest.approx(np.mean(np.array(null) >= null[0] - 1e-12))


def peek(data, horizon=4) -> Signals:
    """Signal qui triche : il connaît la hausse à venir."""
    future = data.close.shift(-horizon) / data.close - 1
    return Signals(future > 0.02, future < 0)


def test_both_tests_recognise_a_real_edge():
    data = panel()
    assert forward_returns(data, peek(data), [4])["p_value"].iloc[0] < 0.01
    out = random_timing(run_backtest(data, Fixed(peek(data)), FREE), n_random=199)
    assert out.table.loc["sharpe", "p_value"] == 1 / 200
    assert out.table.loc["total_return", "observed"] > out.table.loc["total_return", "random_q95"]


def test_noise_is_not_mistaken_for_an_edge():
    """Sous l'hypothèse nulle, les p-valeurs sont uniformes : 5 % sous 0,05."""
    study, replay = [], []
    for seed in range(200):
        data = panel(n_bars=300, n_assets=2, seed=1000 + seed)
        signals = random_signals(data, seed)
        study.append(forward_returns(data, signals, [4])["p_value"].iloc[0])
        run = run_backtest(data, Fixed(signals), FREE)
        replay.append(random_timing(run, n_random=39, workers=1).table.loc["sharpe", "p_value"])
    for p in (np.array(study), np.array(replay)):
        assert 0.42 < p.mean() < 0.58
        assert (p <= 0.05).mean() < 0.11


def test_a_rising_market_is_not_an_edge():
    """Un signal au hasard gagne dans un marché haussier, sans battre le hasard."""
    frames = make_frames(800, 2)
    drift = np.exp(np.arange(800) * 0.002)
    for f in frames.values():
        f[["open", "high", "low", "close"]] = f[["open", "high", "low", "close"]].mul(drift, axis=0)
    data = MarketData.from_frames(frames, "1h")
    study, replay, gains = [], [], []
    for seed in range(60):
        signals = random_signals(data, seed)
        row = forward_returns(data, signals, [4]).iloc[0]
        assert row["baseline"] > 0.003  # la dérive est dans la référence, pas dans l'écart
        study.append(row["p_value"])
        run = run_backtest(data, Fixed(signals), FREE)
        out = random_timing(run, n_random=39, workers=1).table
        replay.append(out.loc["total_return", "p_value"])
        gains.append(out.loc["total_return", "observed"])
    assert min(gains) > 0.05
    for p in (study, replay):
        assert 0.35 < np.mean(p) < 0.65


@pytest.mark.parametrize(
    "changes",
    [{}, {"portfolio": "shared"}, {"sl_stop": 0.02}, {"fees": 0.001}],
    ids=["independent", "shared", "stop", "fees"],
)
def test_a_draw_is_the_run_of_the_shifted_signals(changes):
    data = panel()
    config = BacktestConfig(**{"fees": 0.0, "slippage": 0.0, "benchmark": None} | changes)
    signals = random_signals(data, 5)
    out = random_timing(run_backtest(data, Fixed(signals), config), n_random=3, seed=2)
    for shift, row in out.samples.iterrows():
        moved = Signals(
            *(frame(data, np.roll(f.to_numpy(), shift, axis=0)) for f in
              (signals.entries, signals.exits))
        )  # fmt: skip
        again = run_backtest(data, Fixed(moved), config).summary()
        assert row["total_return"] == pytest.approx(again["total_return"])
        assert row["sharpe"] == pytest.approx(again["sharpe"])


def test_draws_are_reproducible_and_independent_of_threads():
    run = run_backtest(panel(), Fixed(random_signals(panel(), 5)), FREE)
    one, two = (random_timing(run, n_random=20, seed=1, workers=w) for w in (1, 4))
    pd.testing.assert_frame_equal(one.samples, two.samples)
    assert not one.samples.equals(random_timing(run, n_random=20, seed=2).samples)


def test_shift_stays_within_each_listing_and_after_trade_from():
    data = panel(n_bars=50, n_assets=2)
    marks = np.zeros((50, 2), bool)
    marks[[12, 20], 0], marks[35, 1] = True, True
    signals = Signals(frame(data, marks), frame(data, ~marks))
    moved = _shift_output(signals, 45, 10, [(10, 50), (30, 40)]).entries.to_numpy()
    assert list(np.flatnonzero(moved[:, 0])) == [17, 25]
    assert list(np.flatnonzero(moved[:, 1])) == [30]  # 35 + 45, modulo 10 barres cotées
    assert marks.sum() == 3 and marks[12, 0]  # l'original n'est pas modifié


def test_trade_from_measures_only_the_traded_bars():
    data = panel()
    run = run_backtest(data, Fixed(random_signals(data, 5)), FREE, trade_from=data.index[400])
    out = random_timing(run, n_random=10)
    assert out.table.loc["sharpe", "observed"] == pytest.approx(run.summary()["sharpe"])
    assert out.samples.index.max() < 200


def test_weights_move_together():
    data = panel()
    rng = np.random.default_rng(0)
    w = rng.normal(size=data.close.shape)
    w = 0.5 * (w - w.mean(axis=1, keepdims=True))
    moved = _shift_output(Weights(frame(data, w)), 17, 0, None).weights
    np.testing.assert_allclose(moved.sum(axis=1), 0.0, atol=1e-12)
    out = random_timing(run_backtest(data, Fixed(Weights(frame(data, w))), FREE), n_random=5)
    assert len(out.samples) == 5


def test_bad_inputs_are_refused():
    data = panel()
    signals = random_signals(data, 1)
    with pytest.raises(TypeError, match="Signals"):
        forward_returns(data, Weights(data.close))
    with pytest.raises(ValueError, match="horizons"):
        forward_returns(data, signals, [0])
    with pytest.raises(ValueError, match="symboles du panel"):
        forward_returns(data.bars(0, 100), signals)
    never = Signals(frame(data, False), frame(data, False))
    row = forward_returns(data, never, [4]).iloc[0]
    assert row["signals"] == 0 and np.isnan(row["p_value"])
    with pytest.raises(ValueError, match="aucun ordre"):
        random_timing(run_backtest(data, Fixed(never), FREE))
