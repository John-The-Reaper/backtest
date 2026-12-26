"""Tests hors-ligne de backtest_lib.research (graine fixée)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_lib.research import (
    PairScanConfig,
    half_life,
    hurst_exponent,
    kalman_hedge_ratio,
    ols_hedge_ratio,
    rolling_hedge_ratio,
    scan_pairs,
    spread,
    train_test_split,
    variance_ratio,
    zscore,
)


def _ar1(n: int, phi: float, rng: np.random.Generator, sd: float = 1.0) -> np.ndarray:
    eps = rng.normal(0.0, sd, n)
    out = np.empty(n)
    out[0] = eps[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _idx(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")


# --- stats -----------------------------------------------------------------------------


def test_half_life_known_ar1() -> None:
    rng = np.random.default_rng(0)
    s = _ar1(20_000, 0.95, rng)
    expected = -np.log(2) / np.log(0.95)
    assert half_life(s) == pytest.approx(expected, rel=0.15)
    assert half_life(pd.Series(s)) == pytest.approx(expected, rel=0.15)


def test_half_life_nan_without_mean_reversion() -> None:
    rng = np.random.default_rng(1)
    assert np.isnan(half_life(_ar1(2_000, 1.02, rng)))  # explosive
    assert np.isnan(half_life(np.ones(100)))  # constante
    assert np.isnan(half_life(np.arange(10.0)))  # trop court


def test_hurst_random_walk_and_stationary() -> None:
    rng = np.random.default_rng(2)
    walk = np.cumsum(rng.normal(size=5_000))
    assert hurst_exponent(walk) == pytest.approx(0.5, abs=0.1)
    assert hurst_exponent(_ar1(5_000, 0.5, rng)) < 0.3


def test_variance_ratio() -> None:
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.normal(size=20_000))
    assert variance_ratio(walk, 4) == pytest.approx(1.0, abs=0.1)
    assert variance_ratio(_ar1(20_000, 0.5, rng), 4) < 0.5
    with pytest.raises(ValueError):
        variance_ratio(walk, 1)


def test_zscore_matches_direct_computation() -> None:
    rng = np.random.default_rng(4)
    s = pd.Series(rng.normal(size=100), index=_idx(100))
    z = zscore(s, 20)
    w = s.iloc[30:50].to_numpy()
    assert z.iloc[49] == pytest.approx((w[-1] - w.mean()) / w.std())
    assert z.iloc[:19].isna().all()
    df = pd.DataFrame({"a": s, "b": 2 * s + 1})
    out = zscore(df, 20)
    assert isinstance(out, pd.DataFrame)
    np.testing.assert_allclose(out["a"].dropna(), out["b"].dropna())
    const = pd.Series(3.0, index=_idx(50))
    assert zscore(const, 10).isna().all()


def test_adf_pvalue() -> None:
    pytest.importorskip("statsmodels")
    from backtest_lib.research import adf_pvalue

    rng = np.random.default_rng(5)
    assert adf_pvalue(_ar1(1_000, 0.5, rng)) < 0.01
    assert adf_pvalue(np.cumsum(rng.normal(size=1_000))) > 0.05


# --- hedge -----------------------------------------------------------------------------


def _xy(n: int, seed: int, alpha: float = 0.3, beta: float = 1.2, noise: float = 0.02):
    rng = np.random.default_rng(seed)
    x = pd.Series(np.cumsum(rng.normal(0, 0.02, n)), index=_idx(n))
    y = alpha + beta * x + rng.normal(0, noise, n)
    return y, x


def test_ols_recovers_parameters_and_ignores_nan() -> None:
    y, x = _xy(2_000, 6, noise=0.001)
    y.iloc[10] = np.nan
    x.iloc[20] = np.nan
    alpha, beta = ols_hedge_ratio(y, x)
    assert alpha == pytest.approx(0.3, abs=0.01)
    assert beta == pytest.approx(1.2, abs=0.01)
    assert all(np.isnan(v) for v in ols_hedge_ratio(y.iloc[:1], x.iloc[:1]))


def test_rolling_matches_polyfit_and_has_no_lookahead() -> None:
    y, x = _xy(400, 7)
    w = 60
    res = rolling_hedge_ratio(y, x, w)
    assert list(res.columns) == ["alpha", "beta"]
    assert res.iloc[: w - 1].isna().all().all()
    slope, intercept = np.polyfit(x.iloc[-w:], y.iloc[-w:], 1)
    assert res["beta"].iloc[-1] == pytest.approx(slope, abs=1e-6)
    assert res["alpha"].iloc[-1] == pytest.approx(intercept, abs=1e-6)

    t = 250
    y2, x2 = y.copy(), x.copy()
    y2.iloc[t + 1 :] += 5.0
    x2.iloc[t + 1 :] *= -3.0
    res2 = rolling_hedge_ratio(y2, x2, w)
    pd.testing.assert_frame_equal(res.iloc[: t + 1], res2.iloc[: t + 1])
    assert not np.allclose(res["beta"].iloc[-1], res2["beta"].iloc[-1])


def test_kalman_converges_to_constant_beta() -> None:
    y, x = _xy(3_000, 8, noise=0.03)
    res = kalman_hedge_ratio(y, x, delta=1e-5, obs_var=9e-4)
    assert list(res.columns) == ["alpha", "beta"]
    assert res["beta"].iloc[-1] == pytest.approx(1.2, abs=0.1)
    assert res["alpha"].iloc[-1] == pytest.approx(0.3, abs=0.1)


def test_kalman_tracks_changing_beta() -> None:
    n = 4_000
    rng = np.random.default_rng(9)
    x = pd.Series(np.cumsum(rng.normal(0, 0.02, n)), index=_idx(n))
    beta_true = np.where(np.arange(n) < n // 2, 1.0, 2.0)
    y = 0.5 + beta_true * x + rng.normal(0, 0.03, n)
    res = kalman_hedge_ratio(y, x, delta=1e-3, obs_var=9e-4)
    assert res["beta"].iloc[n // 2 - 1] == pytest.approx(1.0, abs=0.3)
    assert res["beta"].iloc[-1] == pytest.approx(2.0, abs=0.3)


def test_kalman_no_lookahead_and_nan_handling() -> None:
    y, x = _xy(500, 10)
    res = kalman_hedge_ratio(y, x)
    t = 300
    y2, x2 = y.copy(), x.copy()
    y2.iloc[t + 1 :] += 7.0
    x2.iloc[t + 1 :] -= 2.0
    res2 = kalman_hedge_ratio(y2, x2)
    pd.testing.assert_frame_equal(res.iloc[: t + 1], res2.iloc[: t + 1])
    y3 = y.copy()
    y3.iloc[100] = np.nan
    res3 = kalman_hedge_ratio(y3, x)
    assert res3.notna().all().all()  # une barre NaN ne casse pas l'état


def test_spread_scalar_and_series() -> None:
    y, x = _xy(50, 11)
    np.testing.assert_allclose(spread(y, x, 1.2, 0.3), y - 0.3 - 1.2 * x)
    beta = pd.Series(1.2, index=y.index)
    np.testing.assert_allclose(spread(y, x, beta), y - 1.2 * x)


# --- pairs -----------------------------------------------------------------------------


def _universe(n: int = 1_000, seed: int = 12) -> pd.DataFrame:
    """6 marches indépendantes + paire cointégrée (AAA/BBB, beta>0) + CCC (beta<0)
    + NANS (trop peu de barres communes)."""
    rng = np.random.default_rng(seed)
    idx = _idx(n)
    logs: dict[str, np.ndarray] = {}
    for i in range(6):
        logs[f"R{i}"] = 4.0 + np.cumsum(rng.normal(0, 0.01, n))
    base = 4.0 + np.cumsum(rng.normal(0, 0.01, n))
    logs["BBB"] = base
    logs["AAA"] = 0.5 + 0.8 * base + _ar1(n, 0.9, rng, 0.01)
    logs["CCC"] = 9.0 - 0.8 * base + _ar1(n, 0.9, rng, 0.01)
    prices = pd.DataFrame({k: np.exp(v) for k, v in logs.items()}, index=idx)
    prices["NANS"] = np.exp(4.0 + np.cumsum(rng.normal(0, 0.01, n)))
    prices.iloc[:600, prices.columns.get_loc("NANS")] = np.nan
    return prices


def test_train_test_split_is_chronological() -> None:
    p = _universe(100)
    tr, te = train_test_split(p, 0.7)
    assert len(tr) == 70 and len(te) == 30
    assert tr.index[-1] < te.index[0]
    with pytest.raises(ValueError):
        train_test_split(p, 1.0)


def test_scan_pairs_finds_cointegrated_pair_and_keeps_exclusions() -> None:
    pytest.importorskip("statsmodels")
    prices = _universe()
    res = scan_pairs(prices)
    assert res.attrs["n_tested"] > 20
    assert res.attrs["train_end"] == prices.index[699]
    best = res.iloc[0]
    assert (best["y"], best["x"]) == ("AAA", "BBB")
    assert bool(best["eligible"]) and best["reason"] == ""
    assert best["beta"] == pytest.approx(0.8, abs=0.1)
    assert best["pvalue_adj"] < 0.05
    assert best["hurst"] < 0.4
    assert 1 <= best["half_life"] <= 250
    # éligibles d'abord, puis pvalue_adj croissante
    elig = res["eligible"].to_numpy()
    assert (np.diff(elig.astype(int)) <= 0).all()
    assert res["pvalue_adj"][res["eligible"]].is_monotonic_increasing
    # les exclues restent visibles avec une raison
    assert (res.loc[~res["eligible"], "reason"] != "").all()
    neg = res[
        ((res["y"] == "BBB") & (res["x"] == "CCC")) | ((res["y"] == "AAA") & (res["x"] == "CCC"))
    ]
    assert neg["reason"].str.contains("beta <= 0").all()
    nans = res[(res["y"] == "NANS") | (res["x"] == "NANS")]
    assert len(nans) == 7 + 2
    assert (nans["reason"] == "insufficient common train bars").all()
    assert nans["pvalue"].isna().all()


def test_scan_selection_ignores_test_period() -> None:
    pytest.importorskip("statsmodels")
    prices = _universe()
    shocked = prices.copy()
    shocked.iloc[800:, shocked.columns.get_loc("AAA")] *= 3.0
    shocked.iloc[750:, shocked.columns.get_loc("R0")] *= 0.2
    a, b = scan_pairs(prices), scan_pairs(shocked)
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs == b.attrs


def test_scan_prefilter_reduces_n_tested_and_max_pairs() -> None:
    pytest.importorskip("statsmodels")
    prices = _universe()
    full = scan_pairs(prices)
    filt = scan_pairs(prices, PairScanConfig(min_abs_corr=0.3))
    assert filt.attrs["n_tested"] < full.attrs["n_tested"]
    assert filt.attrs["n_prefiltered"] > 0
    assert ((filt["y"] == "AAA") & (filt["x"] == "BBB")).any()
    capped = scan_pairs(prices, PairScanConfig(max_pairs=0))
    assert not capped["eligible"].any()
    assert capped["reason"].str.contains("max_pairs").any()


def test_scan_validates_input() -> None:
    pytest.importorskip("statsmodels")
    bad = _universe(400)
    bad.iloc[5, 0] = -1.0
    with pytest.raises(ValueError):
        scan_pairs(bad)
    with pytest.raises(ValueError):
        scan_pairs(_universe(200))  # train < min_train_bars
