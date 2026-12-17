"""Tests hors ligne du module de rapport (données synthétiques, graine fixée)."""

from __future__ import annotations

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from backtest_lib import report

PNG = b"\x89PNG"
PPY = 252.0


@pytest.fixture(scope="module")
def returns() -> pd.Series:
    rng = np.random.default_rng(42)
    idx = pd.date_range("2022-01-03", periods=400, freq="B", tz="UTC")
    return pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx, name="ret")


@pytest.fixture(scope="module")
def equity(returns: pd.Series) -> pd.Series:
    return 10_000 * (1 + returns).cumprod()


@pytest.fixture(scope="module")
def per_asset() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = [f"A{i}" for i in range(12)]
    return pd.DataFrame(
        {
            "total_return": rng.normal(0.1, 0.2, 12),
            "sharpe": rng.normal(0.5, 0.8, 12),
            "max_drawdown": -rng.uniform(0.05, 0.4, 12),
            "n_trades": rng.integers(5, 50, 12),
        },
        index=pd.Index(idx, name="symbol"),
    )


def _assert_png(path, expected) -> None:
    assert path == expected
    assert path.is_file()
    data = path.read_bytes()
    assert len(data) > 500
    assert data[:4] == PNG
    assert plt.get_fignums() == []


def test_plot_equity_series_with_benchmark(tmp_path, equity):
    target = tmp_path / "sub" / "dir" / "equity.png"
    out = report.plot_equity(equity, target, benchmark=equity * 0.5, log_scale=True)
    _assert_png(out, target)


def test_plot_equity_dataframe_many_columns(tmp_path, equity):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {f"S{i}": equity * (1 + rng.normal(0, 0.05, len(equity)).cumsum() / 100) for i in range(3)}
    )
    _assert_png(report.plot_equity(frame, tmp_path / "a.png"), tmp_path / "a.png")
    big = pd.DataFrame({f"S{i}": equity * (1 + i / 100) for i in range(40)})
    _assert_png(report.plot_equity(big, tmp_path / "b.png"), tmp_path / "b.png")


def test_plot_drawdown_and_distribution(tmp_path, equity, returns):
    _assert_png(report.plot_drawdown(equity, tmp_path / "d" / "dd.png"), tmp_path / "d" / "dd.png")
    p = tmp_path / "dist.png"
    _assert_png(report.plot_returns_distribution(returns, p, bins=30), p)


def test_plot_monthly_and_rolling(tmp_path, returns):
    p = tmp_path / "m.png"
    _assert_png(report.plot_monthly_returns(returns, p), p)
    q = tmp_path / "r.png"
    _assert_png(report.plot_rolling_sharpe(returns, q, window=60, ppy=PPY), q)


def test_asset_functions(tmp_path, per_asset):
    p1, p2, p3 = tmp_path / "b.png", tmp_path / "s.png", tmp_path / "h.png"
    _assert_png(report.plot_asset_bars(per_asset, p1), p1)
    _assert_png(report.plot_risk_scatter(per_asset, p2), p2)
    _assert_png(report.plot_metrics_heatmap(per_asset, p3), p3)
    p4 = tmp_path / "h2.png"
    _assert_png(report.plot_metrics_heatmap(per_asset, p4, columns=["sharpe"]), p4)


def test_asset_functions_forty_assets(tmp_path):
    rng = np.random.default_rng(3)
    big = pd.DataFrame(
        {
            "total_return": rng.normal(0, 0.3, 40),
            "sharpe": rng.normal(0, 1, 40),
            "max_drawdown": -rng.uniform(0.1, 0.5, 40),
        },
        index=[f"X{i}" for i in range(40)],
    )
    _assert_png(report.plot_asset_bars(big, tmp_path / "b.png"), tmp_path / "b.png")
    _assert_png(report.plot_risk_scatter(big, tmp_path / "s.png"), tmp_path / "s.png")
    _assert_png(report.plot_metrics_heatmap(big, tmp_path / "h.png"), tmp_path / "h.png")


def test_sweep_heatmap_3x3(tmp_path):
    rng = np.random.default_rng(5)
    grid = pd.DataFrame(
        [(a, b, s) for a in (1, 2, 3) for b in (10, 20, 30) for s in range(2)],
        columns=["entry_z", "window", "seed"],
    )
    grid["sharpe"] = rng.normal(0.3, 0.5, len(grid))
    p = tmp_path / "sweep.png"
    _assert_png(report.plot_sweep_heatmap(grid, p, x="window", y="entry_z"), p)
    with pytest.raises(ValueError):
        report.plot_sweep_heatmap(grid, p, x="window", y="absent")


def test_empty_or_nan_inputs_raise(tmp_path, returns):
    p = tmp_path / "x.png"
    empty = pd.Series(dtype=float)
    nan = pd.Series(np.nan, index=returns.index)
    for bad in (empty, nan):
        with pytest.raises(ValueError):
            report.plot_equity(bad, p)
        with pytest.raises(ValueError):
            report.plot_drawdown(bad, p)
        with pytest.raises(ValueError):
            report.plot_returns_distribution(bad, p)
        with pytest.raises(ValueError):
            report.plot_monthly_returns(bad, p)
        with pytest.raises(ValueError):
            report.plot_rolling_sharpe(bad, p, window=20, ppy=PPY)
    with pytest.raises(ValueError):
        report.plot_equity(pd.DataFrame(), p)
    for fn in (report.plot_asset_bars, report.plot_risk_scatter, report.plot_metrics_heatmap):
        with pytest.raises(ValueError):
            fn(pd.DataFrame(), p)
    with pytest.raises(ValueError):
        report.plot_sweep_heatmap(pd.DataFrame(), p, x="a", y="b")
    assert not p.exists()
    assert plt.get_fignums() == []


def test_rolling_window_too_long_and_short_history(tmp_path, returns):
    with pytest.raises(ValueError, match="Fenêtre"):
        report.plot_rolling_sharpe(returns.iloc[:30], tmp_path / "r.png", window=60, ppy=PPY)
    with pytest.raises(ValueError, match="2 mois"):
        report.plot_monthly_returns(returns.iloc[:10], tmp_path / "m.png")


def test_metrics_table_markdown(per_asset):
    md = report.metrics_table_markdown(per_asset, floatfmt=".2f")
    lines = md.splitlines()
    assert len(lines) == 2 + len(per_asset)
    assert lines[0] == "| symbol | total_return | sharpe | max_drawdown | n_trades |"
    assert lines[1] == "|---|---|---|---|---|"
    assert re.fullmatch(r"\| A0 \| -?\d+\.\d{2} \| .*", lines[2])
    series = pd.Series({"sharpe": 1.23456, "n": 3, "note": "a|b"})
    lines = report.metrics_table_markdown(series).splitlines()
    assert lines[0] == "| Métrique | Valeur |"
    assert "| sharpe | 1.235 |" in lines
    assert "| n | 3 |" in lines
    assert "| note | a\\|b |" in lines


def test_write_tearsheet_full(tmp_path, equity, returns, per_asset):
    summary = pd.Series({"total_return": 0.1234, "sharpe": 0.87})
    out = tmp_path / "rep"
    path = report.write_tearsheet(
        out,
        equity=equity,
        returns=returns,
        summary=summary,
        per_asset=per_asset,
        benchmark=equity * 0.9,
        ppy=PPY,
        title="Mon test",
        assumptions={"frais": "10 bps", "exécution": "close suivant"},
    )
    assert path == out / "report.md"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Mon test")
    assert "- frais : 10 bps" in text and "- exécution : close suivant" in text
    assert "| total_return | 0.123 |" in text
    assert "| A0 |" in text
    assert "Graphiques non produits" not in text
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert len(links) == 8
    for link in links:
        assert (out / link).read_bytes()[:4] == PNG
    assert plt.get_fignums() == []


def test_write_tearsheet_skips_short_series(tmp_path, equity, returns):
    short_r = returns.iloc[:10]
    path = report.write_tearsheet(
        tmp_path,
        equity=equity.iloc[:10],
        returns=short_r,
        summary=pd.Series({"sharpe": 1.0}),
        ppy=PPY,
        assumptions={"a": 1},
    )
    text = path.read_text(encoding="utf-8")
    assert "## Graphiques non produits" in text
    assert "Rendements mensuels" in text and "Sharpe glissant" in text
    assert not (tmp_path / "monthly_returns.png").exists()
    assert not (tmp_path / "rolling_sharpe.png").exists()
    assert (tmp_path / "equity.png").exists()
    assert "asset_bars.png" not in text
