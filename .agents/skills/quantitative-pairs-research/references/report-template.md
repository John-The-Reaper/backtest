# Standard research report template

## 1. Scope and data lineage

- Hypothesis and decision: ...
- As-of date and whether values are live/historical: ...
- Instruments, currency, venue, date range, granularity, adjustments, provider: ...
- Source rows/symbols, dropped data or missing fields, corporate action rules: ...
- Risks of selection/survivorship and time-availability bias: ...

## 2. Data quality and assumptions

- Duplicates, missingness by ticker/date, non-positive prices, stale observations, irregular trading calendar, known gaps.
- Price adjustment and actual tradability.
- Training/validation/holdout dates and **selection** policy.

## 3. Statistics and pair selection

Per pair: orientation, alpha, beta, Engle-Granger p, multiple-test adjusted q, log spread mean/std, half-life bars, sample count, stability/structural-break notes. Explain null and interpretation. Report number of total tests and rejected/failed hypotheses, including no-selection outcomes.

## 4. Backtest method and economics

Explicit z-score, entry, exit, stop, max hold; signal timestamp vs execution timestamp; position units; execution cost per leg; slippage; short borrow; portfolio leverage and sizing; valid time periods; OOS performance metrics and drawdown; number of trades and turnover; corporate-action and FX limitations. Give gross vs net or clear cost scenarios where possible.

## 5. Robustness and decision

- Evidence **for** hypothesis.
- Counter-evidence and alternative explanations.
- Sensitivity to formation window, trend, fit orientation, stop parameters, costs and historical regimes.
- Whether result is descriptive, exploratory, OOS tested, paper traded or live validated.
- Most efficient next falsification test.

## 6. Reproducibility

Command line, package versions, configuration file path, input snapshot, outputs with chart/data links, whether code was actually executed. Never print secrets. Distinguish outputs derived from synthetic data with prominent notice.

## Severity language

- `BLOCKER`: lookahead, missing source verification, impossible trade execution, unbounded account exposure, invalid timestamps.
- `MAJOR`: repeated hypothesis fishing, price series not total-return consistent, invalid EG I(1) assumptions, poor OOS, unexplained breaks.
- `LIMITATION`: partial borrowing cost model, one holdout, small sample, uncertain parameter fit, incomplete dividend/carry accounting.
- `PASS`: a check verified from actual data or running code, not inferred.
