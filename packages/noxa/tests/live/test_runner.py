"""Parité : la même stratégie, barre par barre via `LiveRunner` et un broker papier, donne
les mêmes ordres que `run_backtest`, aux mêmes barres, et le même capital à l'arrondi
des quantités près (le runner dimensionne sur la clôture, le moteur sur l'ouverture)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_frames

from backtest_lib import BacktestConfig, MarketData, run_backtest
from backtest_lib.live import LiveRunner, PaperBroker
from backtest_lib.strategies import CrossSectionalMomentum, ZScoreReversion


def replay(data: MarketData, strategy, config: BacktestConfig, cash: float):
    broker = PaperBroker(cash, fees=config.fees, slippage=config.slippage)
    runner = LiveRunner(strategy, broker, config, send=True)
    for t in range(len(data)):
        bar = data.bars(t, t + 1)
        broker.on_bar(
            int(data.index[t].value // 1_000_000),
            {
                s: (
                    bar.open[s].iloc[0],
                    bar.high[s].iloc[0],
                    bar.low[s].iloc[0],
                    bar.close[s].iloc[0],
                )
                for s in data.symbols
            },
        )
        runner.step(data.bars(0, t + 1))
    return broker, runner


def fills_by_bar(broker: PaperBroker, data: MarketData) -> list[tuple[int, str, int]]:
    position = {int(t.value // 1_000_000): i for i, t in enumerate(data.index)}
    return [(position[f["time"]], f["symbol"], int(np.sign(f["quantity"]))) for f in broker.fills]


def engine_fills(result) -> list[tuple[int, str, int]]:
    orders = result.orders
    return [
        (int(result.data.index.get_loc(t)), str(s), 1 if side == "buy" else -1)
        for t, s, side in zip(orders["time"], orders["symbol"], orders["side"], strict=True)
    ]


@pytest.fixture(scope="module")
def data():
    return MarketData.from_frames(make_frames(n_bars=260, n_assets=3, seed=5), "1h", source="t")


def test_independent_signals_match_the_engine(data):
    config = BacktestConfig(init_cash=1000.0, fees=0.001, slippage=0.0005, benchmark=None)
    strategy = ZScoreReversion(window=12, entry=1.5)
    result = run_backtest(data, strategy, config)
    broker, _ = replay(data, strategy, config, cash=1000.0 * len(data.symbols))
    assert len(result.orders) > 10
    assert sorted(fills_by_bar(broker, data)) == sorted(engine_fills(result))
    assert broker.equity() == pytest.approx(result.equity.iloc[-1], rel=2e-3)


def test_shared_weights_match_the_engine(data):
    config = BacktestConfig(init_cash=10_000.0, fees=0.001, slippage=0.0, benchmark=None)
    strategy = CrossSectionalMomentum(lookback=24, top=0.34, rebalance_every=24, long_short=False)
    result = run_backtest(data, strategy, config)
    broker, _ = replay(data, strategy, config, cash=10_000.0)
    assert len(result.orders) > 4
    assert sorted(fills_by_bar(broker, data)) == sorted(engine_fills(result))
    assert broker.equity() == pytest.approx(result.equity.iloc[-1], rel=5e-3)


def test_runner_sends_nothing_by_default_and_rejects_same_close(data):
    broker = PaperBroker(1000.0)
    runner = LiveRunner(ZScoreReversion(window=12, entry=0.5), broker)
    for t in range(40):
        runner.step(data.bars(0, t + 1))
    assert runner.journal and not broker.orders
    with pytest.raises(ValueError, match="next_open"):
        LiveRunner(ZScoreReversion(), broker, BacktestConfig(execution="same_close"))
