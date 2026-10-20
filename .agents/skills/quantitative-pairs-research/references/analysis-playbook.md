# General data analysis playbook for AI

Use this when the user requests broad data analysis, exploratory research, market signal interpretation, feature engineering, machine learning, regressions or any non-pair-specific analytical question.

## Core protocol

1. **Question -> estimand:** state the decision to support, target variable, hypothesis, unit of observation, business/financial cost of false positives and expected deliverables. Do not run statistical tests without identifying their assumptions.
2. **Source audit:** inventory attachments, connector sources or APIs. Confirm access scope, snapshots, extraction timestamp, as-of timestamps and data licensing. Distinguish observations from revisions and unpublished future information.
3. **Reproducible loading:** use pandas, Polars, DuckDB/SQL or PyArrow depending on size; save data types, dimensions, hashes if feasible, column definitions and code versions. Do not use screenshots where source tables are accessible.
4. **Integrity checks:** nulls, duplicate keys, timestamp ordering, type coercion losses, categorical cardinality, inconsistencies, impossible values, outlier provenance, non-finite and stale values, market halts/calendar effects, units/currencies and revised releases. Explain every transformation, do not silently remove inconvenient data.
5. **EDA:** appropriate grouped summary statistics, percentiles, skew/tails, box or time-series plots, missingness by date/category, seasonal patterns and dependence diagnostics. Distinguish levels from changes/returns; use log returns only on strictly positive values. Never claim correlation implies causation.
6. **Modeling:** start with a null/random and simple baseline, document why each test is appropriate, handle nonstationarity, autocorrelation, heteroskedasticity, overlapping observations, multicollinearity and clustered dependence. Avoid p-value hunting. Quantify uncertainty with valid confidence intervals or time-aware bootstrap when justified.
7. **Temporal evaluation:** split chronologically; scale or select features *after* the split on training only; keep a final untouched holdout. Walk-forward for nonstationary environments. For time dependent targets respect prediction horizon, embargo/purge overlapping outcomes and point-in-time availability.
8. **Interpretation:** distinguish in-sample fit, cross-validation, OOS results and prospective live performance. Consider selection bias, repeated testing, base rates, execution constraints, economic materiality, and alternative explanations.
9. **Deliverables:** structured data dictionary, clean-data recipe, quality findings, plots, assumptions, runnable scripts/notebook, uncertainty and concrete next experiments; when no meaningful result, say so.

## Decision prompts for choosing tools

- Small/medium CSV or Parquet and generic EDA: `scripts/profile_data.py`, pandas/statistical tests.
- Wide time-series matrices: vectorized Python plus diagnostic plots and explicit timestamp alignment.
- Large relational tables: SQL/DuckDB, partitioned Parquet, query pushdown; profile before exporting.
- High-frequency event-level trading data: event time vs receipt time, quote updates/trade prints, order-book snapshots, bid/ask, venue clocks, latencies and queue position. Bar-close backtests are insufficient.
- Portfolio/risk: covariance estimation, factor exposures, concentration, volatility clustering, drawdown and worst-case constraints. State the risk model horizon.
- ML: leakage-proof feature pipelines, rolling-origin CV and comparison to simple baseline; never treat prediction AUC alone as proof of trading edge.

## AI integrity

Never hallucinate data, success metrics, plots or execution logs. When code execution is available, run it and inspect outputs; otherwise mark calculations as unexecuted. Show assumptions in a configuration file. If connection is unavailable, use user-provided files or a mock schema **clearly marked synthetic**. Do not use synthetic demonstrations to claim predictive success.
