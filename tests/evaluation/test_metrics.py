"""Tests hors ligne de backtest_lib.evaluation.metrics (valeurs vérifiées par formules indépendantes)."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from backtest_lib import metrics

NAN = float("nan")


def _series(values, start="2024-01-01", freq="D", name=None) -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=idx, dtype=float, name=name)


@pytest.fixture
def rng_returns() -> pd.Series:
    rng = np.random.default_rng(42)
    return _series(rng.normal(0.001, 0.02, 500))


def test_periods_per_year():
    assert metrics.periods_per_year("1h", "crypto") == 8760
    assert metrics.periods_per_year("1d", "crypto") == 365
    assert metrics.periods_per_year("1d", "equity") == 252
    assert metrics.periods_per_year("1h", "equity") == pytest.approx(252 * 6.5)
    assert metrics.periods_per_year("1w", "equity") == 52
    assert metrics.periods_per_year("15m", "crypto") == pytest.approx(365 * 24 * 4)
    assert metrics.periods_per_year("4h", "crypto") == pytest.approx(365 * 6)
    for bad in [("2x", "crypto"), ("1d", "forex"), ("h", "crypto"), ("0h", "crypto")]:
        with pytest.raises(ValueError):
            metrics.periods_per_year(*bad)


def test_constant_returns():
    r = _series([0.01] * 10)
    assert metrics.total_return(r) == pytest.approx(1.01**10 - 1)
    assert metrics.cagr(r, 10) == pytest.approx(0.01 * 0 + 1.01**10 - 1)
    assert metrics.cagr(r, 5) == pytest.approx(1.01**5 - 1)
    assert metrics.volatility(r, 252) == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(metrics.sharpe(r, 252))
    assert math.isnan(metrics.sortino(r, 252))
    assert math.isnan(metrics.max_drawdown(r))
    assert math.isnan(metrics.max_drawdown_duration(r))
    assert math.isnan(metrics.calmar(r, 252))
    assert metrics.hit_rate(r) == 1.0


def test_equity_curve_and_drawdown_series():
    r = _series([0.1, -0.5, 0.2])
    eq = metrics.equity_curve(r, start=100.0)
    np.testing.assert_allclose(eq.to_numpy(), [110.0, 55.0, 66.0])
    dd = metrics.drawdown_series(r)
    np.testing.assert_allclose(dd.to_numpy(), [0.0, -0.5, -0.4])
    assert (dd <= 0).all()


def test_equity_curve_nan_handling():
    r = _series([NAN, NAN, 0.1, NAN, 0.1])
    eq = metrics.equity_curve(r)
    assert eq.iloc[:2].isna().all()
    np.testing.assert_allclose(eq.iloc[2:].to_numpy(), [1.1, 1.1, 1.21])


def test_max_drawdown_and_duration():
    r = _series([0.1, -0.5, 0.2, 0.5, 0.1, 0.1])
    # equity : 1.1, 0.55, 0.66, 0.99, 1.089, 1.1979 ; sous le sommet 1.1 aux barres 2 à 5
    assert metrics.max_drawdown(r) == pytest.approx(-0.5)
    assert metrics.max_drawdown_duration(r) == 4
    assert metrics.calmar(r, 6) == pytest.approx(metrics.cagr(r, 6) / 0.5)


def test_drawdown_from_initial_capital():
    r = _series([-0.2, 0.1])
    assert metrics.max_drawdown(r) == pytest.approx(-0.2)
    assert metrics.max_drawdown_duration(r) == 2


def test_longest_of_several_drawdowns():
    r = _series([-0.1, 0.2, -0.05, -0.05, -0.05, 0.5])
    assert metrics.max_drawdown_duration(r) == 3


def test_sharpe_matches_numpy(rng_returns):
    x = rng_returns.to_numpy()
    ppy = 365.0
    expected = x.mean() / x.std(ddof=1) * np.sqrt(ppy)
    assert metrics.sharpe(rng_returns, ppy) == pytest.approx(expected)
    rf = 0.03
    ex = x - rf / ppy
    assert metrics.sharpe(rng_returns, ppy, rf) == pytest.approx(
        ex.mean() / ex.std(ddof=1) * np.sqrt(ppy)
    )
    assert metrics.volatility(rng_returns, ppy) == pytest.approx(x.std(ddof=1) * np.sqrt(ppy))


def test_sortino_formula():
    r = _series([0.02, -0.01, 0.03, -0.02, 0.01])
    x = r.to_numpy()
    dd = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    assert metrics.sortino(r, 252) == pytest.approx(x.mean() / dd * np.sqrt(252))
    assert math.isnan(metrics.sortino(_series([0.01, 0.02, 0.03]), 252))


def test_distribution_metrics_against_numpy(rng_returns):
    x = rng_returns.to_numpy()
    c = x - x.mean()
    assert metrics.skewness(rng_returns) == pytest.approx(np.mean(c**3) / np.mean(c**2) ** 1.5)
    assert metrics.excess_kurtosis(rng_returns) == pytest.approx(
        np.mean(c**4) / np.mean(c**2) ** 2 - 3
    )
    var = np.quantile(x, 0.05)
    assert metrics.value_at_risk(rng_returns) == pytest.approx(var)
    assert var < 0
    assert metrics.conditional_value_at_risk(rng_returns) == pytest.approx(x[x <= var].mean())
    assert metrics.conditional_value_at_risk(rng_returns) <= metrics.value_at_risk(rng_returns)
    assert metrics.tail_ratio(rng_returns) == pytest.approx(
        abs(np.quantile(x, 0.95)) / abs(np.quantile(x, 0.05))
    )


def test_hit_rate_and_profit_factor():
    r = _series([0.02, -0.01, 0.0, 0.03, -0.01])
    assert metrics.hit_rate(r) == pytest.approx(0.5)  # 2 gains sur 4 barres non nulles
    assert metrics.profit_factor(r) == pytest.approx(0.05 / 0.02)
    assert math.isnan(metrics.profit_factor(_series([0.01, 0.02])))
    assert math.isnan(metrics.hit_rate(_series([0.0, 0.0])))


def test_beta_alpha_tracking_error():
    rng = np.random.default_rng(1)
    b = _series(rng.normal(0.0005, 0.01, 300))
    r = 2 * b
    assert metrics.beta(r, b) == pytest.approx(2.0)
    assert metrics.alpha(r, b, 252) == pytest.approx(0.0, abs=1e-12)
    assert metrics.tracking_error(r, b, 252) == pytest.approx(b.std(ddof=1) * np.sqrt(252))
    assert metrics.information_ratio(r, b, 252) == pytest.approx(
        b.mean() / b.std(ddof=1) * np.sqrt(252)
    )
    # alpha constant ajouté : récupéré à l'annualisation près
    shifted = r + 0.0004
    assert metrics.alpha(shifted, b, 252) == pytest.approx(0.0004 * 252)
    assert metrics.beta(shifted, b) == pytest.approx(2.0)


def test_beta_aligns_on_index():
    b = _series([0.01, -0.02, 0.03, 0.01, -0.01, 0.02])
    r = 2 * b.iloc[1:5]  # sous-ensemble, autre index
    assert metrics.beta(r, b) == pytest.approx(2.0)
    assert math.isnan(metrics.beta(r, _series([0.01] * 6)))


def test_dataframe_matches_series(rng_returns):
    df = pd.DataFrame({"a": rng_returns, "b": rng_returns * 0.5 + 0.0002})
    for name in ["sharpe", "volatility", "cagr", "sortino", "calmar", "max_drawdown_duration"]:
        fn = getattr(metrics, name)
        args = () if name in ("max_drawdown_duration",) else (252.0,)
        res = fn(df, *args)
        assert isinstance(res, pd.Series)
        assert list(res.index) == ["a", "b"]
        for col in df:
            assert res[col] == pytest.approx(fn(df[col], *args))
    for name in ["total_return", "max_drawdown", "skewness", "excess_kurtosis", "tail_ratio"]:
        fn = getattr(metrics, name)
        res = fn(df)
        for col in df:
            assert res[col] == pytest.approx(fn(df[col]))
    bench = rng_returns * 0.3
    res = metrics.beta(df, bench)
    assert res["a"] == pytest.approx(metrics.beta(df["a"], bench))
    assert isinstance(metrics.sharpe(rng_returns, 252.0), float)


def test_column_starting_with_nan(rng_returns):
    short = rng_returns.iloc[100:]
    df = pd.DataFrame(
        {"full": rng_returns, "late": rng_returns.where(rng_returns.index >= short.index[0])}
    )
    assert df["late"].isna().sum() == 100
    for fn in (metrics.sharpe, metrics.cagr, metrics.volatility):
        assert fn(df, 365.0)["late"] == pytest.approx(fn(short, 365.0))
    assert metrics.total_return(df)["late"] == pytest.approx(metrics.total_return(short))
    assert metrics.max_drawdown(df)["late"] == pytest.approx(metrics.max_drawdown(short))
    assert metrics.max_drawdown_duration(df)["late"] == metrics.max_drawdown_duration(short)


def test_degenerate_cases_return_nan():
    empty = pd.Series([], dtype=float)
    one = _series([0.01])
    allnan = _series([NAN, NAN, NAN])
    for s in (empty, one, allnan):
        assert math.isnan(metrics.sharpe(s, 252))
        assert math.isnan(metrics.sortino(s, 252))
        assert math.isnan(metrics.volatility(s, 252))
        assert math.isnan(metrics.cagr(s, 252))
        assert math.isnan(metrics.max_drawdown(s))
        assert math.isnan(metrics.skewness(s))
        assert math.isnan(metrics.excess_kurtosis(s))
        assert math.isnan(metrics.value_at_risk(s))
        assert math.isnan(metrics.probabilistic_sharpe_ratio(s, 252))
    assert math.isnan(metrics.beta(one, one))
    assert math.isnan(metrics.tracking_error(one, one, 252))
    zeros = _series([0.0] * 5)
    assert math.isnan(metrics.sharpe(zeros, 252))
    assert math.isnan(metrics.skewness(zeros))


def test_psr_properties():
    rng = np.random.default_rng(7)
    x = rng.normal(0.002, 0.01, 400)
    r = _series(x)
    ppy = 252.0
    sr_obs = metrics.sharpe(r, ppy)
    assert metrics.probabilistic_sharpe_ratio(r, ppy, sr_obs) == pytest.approx(0.5)
    p0 = metrics.probabilistic_sharpe_ratio(r, ppy)
    assert 0.0 <= p0 <= 1.0
    assert metrics.probabilistic_sharpe_ratio(r, ppy, sr_obs + 1.0) < p0
    # croissant avec le Sharpe observé
    low = metrics.probabilistic_sharpe_ratio(_series(x - 0.0008), ppy)
    high = metrics.probabilistic_sharpe_ratio(_series(x + 0.0008), ppy)
    assert low < p0 < high
    # formule indépendante
    sr = x.mean() / x.std(ddof=1)
    c = x - x.mean()
    g3 = np.mean(c**3) / np.mean(c**2) ** 1.5
    g4 = np.mean(c**4) / np.mean(c**2) ** 2
    z = sr * np.sqrt(len(x) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    assert p0 == pytest.approx(NormalDist().cdf(z))


def test_expected_max_sharpe_and_dsr(rng_returns):
    values = [metrics.expected_max_sharpe(n, 0.5) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)
    assert values[0] > 0
    assert metrics.expected_max_sharpe(1, 0.5) == 0.0
    assert metrics.expected_max_sharpe(100, 1.0) == pytest.approx(
        2 * metrics.expected_max_sharpe(100, 0.5)
    )
    n, g = 100, 0.5772156649015329
    nd = NormalDist()
    assert metrics.expected_max_sharpe(n, 1.0) == pytest.approx(
        (1 - g) * nd.inv_cdf(1 - 1 / n) + g * nd.inv_cdf(1 - 1 / (n * math.e))
    )
    with pytest.raises(ValueError):
        metrics.expected_max_sharpe(0, 1.0)
    psr0 = metrics.probabilistic_sharpe_ratio(rng_returns, 365.0)
    dsr = metrics.deflated_sharpe_ratio(rng_returns, 365.0, n_trials=50, sr_std=0.5)
    assert dsr <= psr0
    assert metrics.deflated_sharpe_ratio(rng_returns, 365.0, 1, 0.5) == pytest.approx(psr0)


def test_summary_series_and_dataframe(rng_returns):
    base_keys = [
        "total_return", "cagr", "volatility", "sharpe", "sortino", "calmar", "max_drawdown",
        "max_drawdown_duration", "skew", "excess_kurtosis", "var_5", "cvar_5", "tail_ratio",
        "hit_rate", "profit_factor", "psr", "n_bars",
    ]  # fmt: skip
    bench_keys = ["beta", "alpha", "information_ratio", "tracking_error", "benchmark_total_return"]
    s = metrics.summary(rng_returns, 365.0)
    assert isinstance(s, pd.Series)
    assert list(s.index) == base_keys
    assert s["n_bars"] == 500
    assert s["sharpe"] == pytest.approx(metrics.sharpe(rng_returns, 365.0))

    bench = rng_returns * 0.5
    sb = metrics.summary(rng_returns, 365.0, benchmark=bench)
    assert list(sb.index) == base_keys + bench_keys
    assert sb["beta"] == pytest.approx(2.0)
    assert sb["benchmark_total_return"] == pytest.approx(metrics.total_return(bench))

    df = pd.DataFrame({"a": rng_returns, "b": -rng_returns})
    sd = metrics.summary(df, 365.0, benchmark=bench)
    assert isinstance(sd, pd.DataFrame)
    assert list(sd.index) == ["a", "b"]
    assert list(sd.columns) == base_keys + bench_keys
    assert sd.loc["a", "sharpe"] == pytest.approx(s["sharpe"])
    assert sd.loc["b", "beta"] == pytest.approx(-2.0)


def test_trade_stats():
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    trades = pd.DataFrame(
        {
            "pnl": [100.0, -50.0, 30.0, -20.0],
            "return": [0.10, -0.05, 0.03, -0.02],
            "entry_time": [t0 + pd.Timedelta(days=i) for i in range(4)],
            "exit_time": [
                t0 + pd.Timedelta(days=i, hours=h) for i, h in zip(range(4), (6, 12, 6, 12))
            ],
        }
    )
    st = metrics.trade_stats(trades)
    assert st["n_trades"] == 4
    assert st["win_rate"] == 0.5
    assert st["avg_return"] == pytest.approx(0.015)
    assert st["avg_win"] == pytest.approx(0.065)
    assert st["avg_loss"] == pytest.approx(-0.035)
    assert st["payoff_ratio"] == pytest.approx(0.065 / 0.035)
    assert st["profit_factor"] == pytest.approx(130 / 70)
    assert st["expectancy"] == pytest.approx(15.0)
    assert st["best_return"] == 0.10
    assert st["worst_return"] == -0.05
    assert st["avg_duration"] == pd.Timedelta(hours=9)

    assert pd.isna(metrics.trade_stats(trades[["pnl", "return"]])["avg_duration"])


def test_trade_stats_empty():
    st = metrics.trade_stats(pd.DataFrame({"pnl": [], "return": []}))
    assert st["n_trades"] == 0
    assert math.isnan(st["win_rate"]) and math.isnan(st["profit_factor"])
    assert pd.isna(st["avg_duration"])


def test_all_exports_exist():
    for name in metrics.__all__:
        assert callable(getattr(metrics, name))


def test_minimum_track_record_length_inverts_psr():
    """Le PSR d'une série dépasse `confidence` exactement quand sa longueur dépasse MinTRL."""
    rng = np.random.default_rng(3)
    agree = 0
    for seed in range(200):
        n = int(rng.integers(30, 400))
        x = _series(np.random.default_rng(seed).standard_t(5, n) * 0.01 + 0.002)
        mintrl = metrics.minimum_track_record_length(x, 252, sr_benchmark=0.5, confidence=0.9)
        psr = metrics.probabilistic_sharpe_ratio(x, 252, sr_benchmark=0.5)
        assert (psr >= 0.9) == (n >= mintrl)
        agree += math.isfinite(mintrl)
    assert agree > 100  # le cas fini est bien exercé
    # formule recalculée à la main avec les moments empiriques
    flat = _series([0.01, -0.01] * 50 + [0.012])
    sr = flat.mean() / flat.std()
    g3 = float(((flat - flat.mean()) ** 3).mean() / flat.std(ddof=0) ** 3)
    g4 = float(((flat - flat.mean()) ** 4).mean() / flat.std(ddof=0) ** 4)
    z = NormalDist().inv_cdf(0.95)
    expected = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (z / sr) ** 2
    assert metrics.minimum_track_record_length(flat, 252) == pytest.approx(expected)
    losing = _series(np.random.default_rng(0).normal(-0.001, 0.01, 300))
    assert metrics.minimum_track_record_length(losing, 252) == math.inf
    frame = pd.DataFrame({"a": flat.to_numpy(), "b": flat.to_numpy()[::-1]})
    assert metrics.minimum_track_record_length(frame, 252).index.tolist() == ["a", "b"]
    with pytest.raises(ValueError):
        metrics.minimum_track_record_length(flat, 252, confidence=1.0)
