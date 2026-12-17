"""Reproducible, exploratory Engle-Granger pair research with a held-out test.

This is NOT a live trading engine or an investment recommendation.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, coint

# statsmodels 0.15 can explicitly preserve the tuple API; 0.14 lacks this flag.
ADF_OPTIONS = (
    {"result_object": False} if "result_object" in inspect.signature(adfuller).parameters else {}
)


def load_prices(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        raw = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        raw = pd.read_csv(path)
    else:
        raise ValueError("Expected .csv or .parquet input")
    if raw.empty:
        raise ValueError("Input is empty")
    rename = {str(col): str(col).strip() for col in raw.columns}
    raw = raw.rename(columns=rename)
    lower = {str(c).lower(): c for c in raw.columns}
    dt_col = lower.get("date", lower.get("timestamp"))
    if dt_col is None:
        raise ValueError("Need a date or timestamp column")
    dates = pd.to_datetime(raw[dt_col], utc=True, errors="coerce")
    if dates.isna().any():
        raise ValueError("Unparseable date/timestamp values")
    if "symbol" in lower:
        price_col = lower.get("adj_close", lower.get("close"))
        if price_col is None:
            raise ValueError("Long input requires symbol and close (or adj_close)")
        rows = pd.DataFrame(
            {
                "date": dates,
                "symbol": raw[lower["symbol"]].astype(str),
                "price": pd.to_numeric(raw[price_col], errors="coerce"),
            }
        )
        if rows[["date", "symbol"]].duplicated().any():
            raise ValueError("Duplicate date/symbol rows: aggregate explicitly before analysis")
        prices = rows.pivot(index="date", columns="symbol", values="price")
    else:
        if dates.duplicated().any():
            raise ValueError("Duplicate timestamps: aggregate explicitly before analysis")
        prices = raw.drop(columns=[dt_col]).copy()
        if prices.shape[1] < 2:
            raise ValueError("Need at least two price series")
        for col in prices:
            prices[col] = pd.to_numeric(prices[col], errors="coerce")
        prices.index = pd.DatetimeIndex(dates, name="date")
    prices = prices.sort_index()
    prices.columns = [str(x).strip() for x in prices.columns]
    if len(set(prices.columns)) != len(prices.columns):
        raise ValueError("Duplicate symbol names")
    if prices.shape[1] < 2:
        raise ValueError("Need at least two price series")
    finite_values = prices.to_numpy(dtype=float)
    if np.isinf(finite_values).any() or (finite_values[~np.isnan(finite_values)] <= 0).any():
        raise ValueError("Prices must be finite and strictly positive; missing cells can be NaN")
    if len(prices) < 20:
        raise ValueError("Insufficient timestamps")
    return prices


def adf_diagnostics(prices: pd.DataFrame, train_stop: int, alpha: float) -> pd.DataFrame:
    rows = []
    for symbol in prices.columns:
        p = prices[symbol].iloc[:train_stop]
        out = {
            "symbol": symbol,
            "train_count": int(p.notna().sum()),
            "train_missing": int(p.isna().sum()),
            "adf_level_p": np.nan,
            "adf_diff_p": np.nan,
            "i1_compatible": False,
        }
        if not p.isna().any() and len(p) >= 30 and p.std() > 1e-10:
            logp = np.log(p.to_numpy(dtype=float))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    out["adf_level_p"] = float(
                        adfuller(logp, regression="c", autolag="AIC", **ADF_OPTIONS)[1]
                    )
                    out["adf_diff_p"] = float(
                        adfuller(np.diff(logp), regression="c", autolag="AIC", **ADF_OPTIONS)[1]
                    )
                out["i1_compatible"] = bool(
                    out["adf_level_p"] > alpha and out["adf_diff_p"] < alpha
                )
            except (ValueError, np.linalg.LinAlgError):
                pass
        rows.append(out)
    return pd.DataFrame(rows)


def estimate_half_life(spread: np.ndarray) -> float:
    lag, delta = spread[:-1], np.diff(spread)
    if len(lag) < 20 or np.std(lag) < 1e-12:
        return float("nan")
    fit = sm.OLS(delta, sm.add_constant(lag)).fit()
    rho = 1.0 + float(fit.params[1])
    if not 0 < rho < 1:
        return float("nan")
    return float(-math.log(2) / math.log(rho))


def fit_pair(a: str, b: str, train: pd.DataFrame) -> dict:
    y = np.log(train[a].to_numpy(dtype=float))
    x = np.log(train[b].to_numpy(dtype=float))
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    alpha, beta = map(float, fit.params)
    spread = y - (alpha + beta * x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stat, pval, critical = coint(y, x, trend="c", autolag="aic")
    if not np.isfinite(pval) or not np.isfinite(stat):
        raise ValueError("Non-finite cointegration result (possible near-perfect collinearity)")
    if np.std(spread, ddof=1) < 1e-9:
        raise ValueError("Degenerate residual variance")
    return {
        "a": a,
        "b": b,
        "alpha": alpha,
        "beta": beta,
        "coint_stat": float(stat),
        "p_value": float(pval),
        "coint_critical_5pct": float(critical[1]),
        "spread_train_mean": float(np.mean(spread)),
        "spread_train_std": float(np.std(spread, ddof=1)),
        "half_life_bars": estimate_half_life(spread),
        "train_return_corr": float(np.corrcoef(np.diff(y), np.diff(x))[0, 1]),
    }


def discover(
    prices: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    train_stop = int(len(prices) * args.train_fraction)
    if train_stop < args.min_train or len(prices) - train_stop < args.min_test:
        raise ValueError("Not enough observations for requested train/test sizes")
    n_pairs = prices.shape[1] * (prices.shape[1] - 1) // 2
    if n_pairs > args.max_pairs:
        raise ValueError(
            f"{n_pairs} combinations exceed --max-pairs {args.max_pairs}; narrow universe"
        )
    diag = adf_diagnostics(prices, train_stop, args.alpha).set_index("symbol")
    rows = []
    for a, b in itertools.combinations(sorted(prices.columns), 2):
        out = {"a": a, "b": b, "status": "excluded", "reason": ""}
        train = prices[[a, b]].iloc[:train_stop]
        if train.isna().any().any():
            out["reason"] = "missing training observations; do not impute prices"
        elif train[a].std() <= 1e-10 or train[b].std() <= 1e-10:
            out["reason"] = "constant or near-constant price"
        elif not args.allow_non_i1 and not (
            diag.loc[a, "i1_compatible"] and diag.loc[b, "i1_compatible"]
        ):
            out["reason"] = "I(1) assumption not supported by train-only ADF screen"
        else:
            try:
                out.update(fit_pair(a, b, train))
                if out["beta"] <= 0 or out["beta"] > args.max_beta:
                    out["reason"] = "hedge beta outside allowed positive range"
                else:
                    out["status"] = "tested"
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                out["reason"] = f"estimation failed: {exc}"
        rows.append(out)
    candidates = pd.DataFrame(rows)
    # A fully excluded universe is a valid negative result, not a schema error.
    for column in ("p_value", "half_life_bars"):
        if column not in candidates:
            candidates[column] = np.nan
    tested = candidates["status"].eq("tested")
    candidates["q_value"] = np.nan
    candidates["selected"] = False
    if tested.any():
        _, corrected, _, _ = multipletests(
            candidates.loc[tested, "p_value"].to_numpy(), alpha=args.alpha, method=args.fdr_method
        )
        candidates.loc[tested, "q_value"] = corrected
        valid_hl = candidates["half_life_bars"].between(args.min_half_life, args.max_half_life)
        candidates["selected"] = tested & valid_hl & candidates["q_value"].le(args.alpha)
        candidates.loc[tested & ~candidates["selected"], "reason"] = "fails FDR or half-life gate"
        candidates.loc[candidates["selected"], "reason"] = "train-only selection criteria passed"
    candidates = candidates.sort_values(
        ["selected", "q_value", "half_life_bars", "a", "b"],
        ascending=[False, True, True, True, True],
        na_position="last",
    )
    return candidates.reset_index(drop=True), diag.reset_index(), train_stop


def signals(z: np.ndarray, entry: float, exit_z: float, stop: float, max_hold: int) -> np.ndarray:
    state, age = 0, 0
    target = np.zeros(len(z), dtype=int)
    for i, value in enumerate(z):
        if not np.isfinite(value):
            state, age = 0, 0
        elif state:
            age += 1
            if abs(value) <= exit_z or abs(value) >= stop or age >= max_hold:
                state, age = 0, 0
        elif entry <= abs(value) < stop:
            state = -1 if value > 0 else 1
            age = 0
        target[i] = state
    return target


def backtest_pair(
    prices: pd.DataFrame, row: pd.Series, train_stop: int, args: argparse.Namespace
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    a, b = str(row["a"]), str(row["b"])
    oos = prices[[a, b]].iloc[train_stop:].copy()
    if oos.isna().any().any():
        raise ValueError(
            "OOS data contain missing prices; not backtested (selection remains unchanged)"
        )
    log_a = np.log(oos[a].to_numpy(dtype=float))
    log_b = np.log(oos[b].to_numpy(dtype=float))
    beta = float(row["beta"])
    spread = log_a - (float(row["alpha"]) + beta * log_b)
    z = (spread - float(row["spread_train_mean"])) / float(row["spread_train_std"])
    targets = signals(z, args.entry_z, args.exit_z, args.stop_z, args.max_hold)
    pa, pb = oos[a].to_numpy(dtype=float), oos[b].to_numpy(dtype=float)
    n = len(oos)
    equity = 1.0
    qty_a, qty_b = 0.0, 0.0
    live_side = 0
    cost_rate = (args.fee_bps + args.slippage_bps) / 10000.0
    eq_series = np.ones(n, dtype=float)
    bar_returns = np.zeros(n, dtype=float)
    pos_series = np.zeros(n, dtype=int)
    turnover_series = np.zeros(n, dtype=float)
    cost_series = np.zeros(n, dtype=float)
    borrow_series = np.zeros(n, dtype=float)
    transactions = []
    entries = 0
    for t in range(n):
        prev_equity = equity
        if t > 0:
            market_pnl = qty_a * (pa[t] - pa[t - 1]) + qty_b * (pb[t] - pb[t - 1])
            short_notional = max(0, -qty_a * pa[t - 1]) + max(0, -qty_b * pb[t - 1])
            borrow_fee = short_notional * args.borrow_bps_year / 10000.0 / args.bars_per_year
            equity += market_pnl - borrow_fee
            borrow_series[t] = borrow_fee
        # The close[t-1] signal executes at close[t], after mark-to-market.
        requested_side = int(targets[t - 1]) if t > 0 else 0
        if requested_side != live_side:
            old_side = live_side
            closed_notional = abs(qty_a * pa[t]) + abs(qty_b * pb[t])
            close_cost = closed_notional * cost_rate
            equity -= close_cost
            turnover_series[t] += closed_notional
            cost_series[t] += close_cost
            qty_a, qty_b = 0.0, 0.0
            if requested_side:
                if equity <= 0:
                    raise ValueError("Nonpositive equity before entry")
                # Solve for gross exposure E_new after charging its opening cost.
                gross_new = equity / (1 + cost_rate)
                open_cost = gross_new * cost_rate
                equity -= open_cost
                w_a, w_b = 1 / (1 + beta), beta / (1 + beta)
                qty_a = requested_side * gross_new * w_a / pa[t]
                qty_b = -requested_side * gross_new * w_b / pb[t]
                turnover_series[t] += gross_new
                cost_series[t] += open_cost
                entries += 1
            live_side = requested_side
            transactions.append(
                {
                    "date": oos.index[t].isoformat(),
                    "from_side": old_side,
                    "to_side": live_side,
                    "turnover_notional": float(turnover_series[t]),
                    "trading_cost": float(cost_series[t]),
                    "equity_after": float(equity),
                }
            )
        if equity <= 0:
            raise ValueError("Nonpositive equity: simulation terminated")
        eq_series[t] = equity
        bar_returns[t] = equity / prev_equity - 1 if prev_equity > 0 else float("nan")
        pos_series[t] = live_side
    peak = np.maximum.accumulate(np.r_[1.0, eq_series])[1:]
    dd = eq_series / peak - 1
    rets = bar_returns[1:]
    vol = float(np.std(rets, ddof=1)) if len(rets) > 1 else float("nan")
    sharpe = (
        float(np.mean(rets)) / vol * math.sqrt(args.bars_per_year)
        if np.isfinite(vol) and vol > 1e-12
        else float("nan")
    )
    periods = max(1, n - 1)
    stats = {
        "a": a,
        "b": b,
        "oos_bars": n,
        "oos_start": oos.index[0].isoformat(),
        "oos_end": oos.index[-1].isoformat(),
        "oos_return": float(eq_series[-1] - 1),
        "oos_cagr_proxy": float(eq_series[-1] ** (args.bars_per_year / periods) - 1),
        "oos_sharpe_proxy": sharpe,
        "oos_max_drawdown": float(dd.min()),
        "entries": entries,
        "executions": len(transactions),
        "oos_exposure_fraction": float(np.mean(pos_series != 0)),
        "total_trading_cost_units": float(np.sum(cost_series)),
        "total_borrow_cost_units": float(np.sum(borrow_series)),
        "total_turnover_units": float(np.sum(turnover_series)),
        "ending_position": int(live_side),
    }
    ts = oos.copy()
    ts["spread_log"] = spread
    ts["z_score"] = z
    ts["signal_close"] = targets
    ts["executed_position_close"] = pos_series
    ts["equity"] = eq_series
    ts["daily_return"] = bar_returns
    ts["turnover_notional"] = turnover_series
    ts["trading_cost"] = cost_series
    ts["borrow_cost"] = borrow_series
    return ts, pd.DataFrame(transactions), stats


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:80]


def save_chart(ts: pd.DataFrame, row: pd.Series, path: Path, args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axs[0].plot(ts.index, ts["z_score"], linewidth=1)
    for val in (-args.entry_z, args.entry_z):
        axs[0].axhline(val, linestyle="--", linewidth=0.75)
    axs[0].axhline(0, linewidth=0.5)
    axs[0].set_ylabel("Out-of-sample z-score")
    axs[0].set_title(
        f"{row['a']} / {row['b']}  |  train p={row['p_value']:.4g} q={row['q_value']:.4g}"
    )
    axs[1].plot(ts.index, ts["equity"], linewidth=1)
    axs[1].axhline(1, linewidth=0.5)
    axs[1].set_ylabel("Account equity (start=1)")
    axs[1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(path, dpi=135)
    plt.close(fig)


def write_report(
    outdir: Path,
    args: argparse.Namespace,
    prices: pd.DataFrame,
    candidates: pd.DataFrame,
    train_stop: int,
    backtests: list[dict],
) -> None:
    tested = int(candidates["status"].eq("tested").sum())
    selected = int(candidates["selected"].sum())
    lines = [
        "# Pairs and cointegration research report",
        "",
        "**Purpose:** exploratory research, NOT validated live-trading performance.",
        "",
        f"- Symbols: {prices.shape[1]}; timestamps: {len(prices)}.",
        (
            f"- Training: {prices.index[0].date()} through {prices.index[train_stop - 1].date()}; "
            f"holdout: {prices.index[train_stop].date()} through {prices.index[-1].date()}."
        ),
        f"- Eligible Engle-Granger tests: {tested}; selected in-sample: {selected}; backtested: {len(backtests)}.",
        f"- Multiple-testing adjustment: {args.fdr_method} at alpha={args.alpha} (does not eliminate data snooping).",
        f"- Entry/exit/stop z: {args.entry_z}/{args.exit_z}/{args.stop_z}; max hold {args.max_hold} bars.",
        f"- Per-leg fees+slippage: {args.fee_bps}+{args.slippage_bps} bps; borrow {args.borrow_bps_year} bps/year.",
        "",
        "## In-sample chosen pairs and held-out results",
        "",
    ]
    if not backtests:
        lines.append("No pairs passed all **training-only** gates; no OOS backtests were run.")
    else:
        lines.append(
            "| Pair | Train q | Half-life (bars) | OOS total return | OOS max DD | OOS Sharpe proxy |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for record in backtests:
            lines.append(
                f"| {record['a']}/{record['b']} | {record['q_value']:.4g} | "
                f"{record['half_life_bars']:.1f} | {record['oos_return']:.2%} | "
                f"{record['oos_max_drawdown']:.2%} | {record['oos_sharpe_proxy']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Non-negotiable interpretation limits",
            "",
            "- Adjusted prices may not be directly tradable; dividends, short recalls, taxes, financing, FX, and execution details are not fully modeled.",
            "- The simple ADF screen supports, but cannot prove, an I(1) assumption. EG p-value tests the **null of no cointegration**, not profitability.",
            "- Engle-Granger is asymmetric. Alphabetic Y-on-X direction is fixed **before** estimation to avoid picking the lower p-value.",
            "- Model selection uses **train data only**. No pair is selected by its OOS Sharpe or return.",
            "- One holdout is insufficient to establish a robust edge. Require rolling-origin refits, fresh unseen periods, regime/structural-break tests, and cost stress tests.",
            "- Mean and standard deviation, alpha and beta remain fixed through the holdout; this baseline does not recalibrate or claim live readiness.",
            "- Pair selection checks training data only. OOS gaps prevent that pair's backtest without changing selection (no silent forward filling).",
            "- Close[t] signals execute at close[t+1]; holdings begin earning PnL at close[t+2]. No same-bar fills.",
            "- PnL uses fixed shares between entry and exit, mark-to-market, and a gross exposure close to current equity at entry.",
            "- FDR adjustment is an exploratory defense, not a guarantee under dependent tests or repeated experimentation.",
            "- Annualized metrics are **proxies** dependent on bars_per_year. Costs are configurable assumptions; inspect actual broker fills.",
            "",
            "## Files",
            "",
            "- `candidates.csv`: all pair trials, reasons, p/q values and training estimates.",
            "- `asset_diagnostics.csv`: train-only ADF checks and missing-data checks.",
            "- `pair_backtests.csv`: held-out summary of only training-selected pairs.",
            "- `backtest_failures.csv`: preselected pairs not backtested, with exact reason (including OOS gaps).",
            "- `pair_*_timeseries.csv`, `pair_*_transactions.csv`, `pair_*.png`: per-pair evidence.",
            "- `run_config.json`: exact parameters and split date.",
        ]
    )
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Wide or long CSV/Parquet of adjusted close prices",
    )
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--min-train", type=int, default=250)
    p.add_argument("--min-test", type=int, default=60)
    p.add_argument("--max-pairs", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument(
        "--fdr-method",
        choices=["fdr_bh", "fdr_by"],
        default="fdr_by",
        help="BY is conservative under arbitrarily dependent tests",
    )
    p.add_argument(
        "--allow-non-i1", action="store_true", help="Exploratory override of ADF I(1) gate"
    )
    p.add_argument("--max-beta", type=float, default=8)
    p.add_argument("--min-half-life", type=float, default=0.5)
    p.add_argument("--max-half-life", type=float, default=60)
    p.add_argument("--top", type=int, default=3, help="Top train-only pairs to show OOS")
    p.add_argument("--entry-z", type=float, default=2.0)
    p.add_argument("--exit-z", type=float, default=0.5)
    p.add_argument("--stop-z", type=float, default=4.0)
    p.add_argument("--max-hold", type=int, default=30)
    p.add_argument(
        "--fee-bps", type=float, required=True, help="Explicit per-leg fee assumption, basis points"
    )
    p.add_argument(
        "--slippage-bps",
        type=float,
        required=True,
        help="Explicit per-leg slippage assumption, basis points",
    )
    p.add_argument(
        "--borrow-bps-year",
        type=float,
        default=0,
        help="Short borrow annual fee; enter actual estimate",
    )
    p.add_argument("--bars-per-year", type=int, default=252)
    p.add_argument("--no-charts", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not all(
        math.isfinite(value)
        for value in (
            args.train_fraction,
            args.alpha,
            args.max_beta,
            args.min_half_life,
            args.max_half_life,
            args.entry_z,
            args.exit_z,
            args.stop_z,
            args.fee_bps,
            args.slippage_bps,
            args.borrow_bps_year,
        )
    ):
        raise ValueError("Numerical parameters must be finite")
    if not 0 < args.train_fraction < 1:
        raise ValueError("train-fraction must be between 0 and 1")
    if args.min_train < 30 or args.min_test < 5 or args.max_pairs < 1 or args.top < 1:
        raise ValueError("Invalid counts for train/test/pairs/top")
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not 0 <= args.exit_z < args.entry_z < args.stop_z:
        raise ValueError("Require 0 <= exit-z < entry-z < stop-z")
    if args.max_hold < 1 or args.bars_per_year < 1 or args.max_beta <= 0:
        raise ValueError("Invalid hold/annualization/beta")
    if any(x < 0 for x in [args.fee_bps, args.slippage_bps, args.borrow_bps_year]):
        raise ValueError("Costs cannot be negative")
    prices = load_prices(args.input)
    candidates, diag, train_stop = discover(prices, args)
    args.outdir.mkdir(parents=True, exist_ok=False)
    candidates.to_csv(args.outdir / "candidates.csv", index=False)
    diag.to_csv(args.outdir / "asset_diagnostics.csv", index=False)
    results = []
    failures = []
    for _, row in candidates[candidates["selected"]].head(args.top).iterrows():
        try:
            ts, transactions, record = backtest_pair(prices, row, train_stop, args)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            failures.append({"a": row["a"], "b": row["b"], "error": str(exc)})
            continue
        record.update(
            {
                "p_value": float(row["p_value"]),
                "q_value": float(row["q_value"]),
                "beta": float(row["beta"]),
                "half_life_bars": float(row["half_life_bars"]),
            }
        )
        results.append(record)
        stem = f"pair_{safe_name(str(row['a']))}__{safe_name(str(row['b']))}"
        ts.to_csv(args.outdir / f"{stem}_timeseries.csv", index_label="date")
        transactions.to_csv(args.outdir / f"{stem}_transactions.csv", index=False)
        if not args.no_charts:
            save_chart(ts, row, args.outdir / f"{stem}.png", args)
    pd.DataFrame(failures, columns=["a", "b", "error"]).to_csv(
        args.outdir / "backtest_failures.csv", index=False
    )
    pd.DataFrame(
        results,
        columns=[
            "a",
            "b",
            "p_value",
            "q_value",
            "beta",
            "half_life_bars",
            "oos_bars",
            "oos_start",
            "oos_end",
            "oos_return",
            "oos_cagr_proxy",
            "oos_sharpe_proxy",
            "oos_max_drawdown",
            "entries",
            "executions",
            "oos_exposure_fraction",
            "total_trading_cost_units",
            "total_borrow_cost_units",
            "total_turnover_units",
            "ending_position",
        ],
    ).to_csv(args.outdir / "pair_backtests.csv", index=False)
    config = vars(args).copy()
    config["input"] = str(config["input"])
    config["outdir"] = str(config["outdir"])
    config["train_end"] = prices.index[train_stop - 1].isoformat()
    config["test_start"] = prices.index[train_stop].isoformat()
    config["symbols"] = list(prices.columns)
    config["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    config["engine"] = "exploratory_fixed_share_two_leg_prototype"
    config["status"] = "completed_with_errors" if failures else "complete"
    config["costs"] = "explicit assumptions, not verified account costs"
    (args.outdir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_report(args.outdir, args, prices, candidates, train_stop, results)
    print(
        f"Tested: {int(candidates['status'].eq('tested').sum())}; selected: "
        f"{int(candidates['selected'].sum())}; backtested: {len(results)}"
    )
    print(f"Results: {args.outdir / 'report.md'}")
    return 2 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
