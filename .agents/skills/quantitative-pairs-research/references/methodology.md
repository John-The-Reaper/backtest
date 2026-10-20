# Quantitative pairs / cointegration methodology

## Contents

1. Hypothesis, equilibrium and test validity
2. Screening, multiplicity and train/holdout design
3. Mean reversion and trading interpretation
4. OOS backtest semantics
5. Robustness roadmap and kill criteria
6. Sources

## 1. Hypothesis, equilibrium and test validity

A cointegrating pair can satisfy `y_t - alpha - beta*x_t = u_t`, with `y=log(P_A)`, `x=log(P_B)`, and `u` behaving as I(0) if both inputs are I(1). Engle-Granger's null is **no cointegration**; a small p-value is evidence *against the null* conditional on model assumptions. An ADF level p-value above alpha does not prove I(1), and difference-stationarity plus visual evidence is only a heuristic; deterministic trends, structural breaks and fractional integration complicate inference. Note that crypto/futures/funding and corporate actions change the economic relationship.

Estimate OLS `log(A)` on `log(B)` with intercept **on training only**. In two-step EG the usual ordinary ADF critical values cannot be used on the fitted residual; use the EG test's regression-adjusted distribution. Do not use a naive residual ADF p-value as a second cointegration proof. EG depends on dependent-variable orientation. Fix orientation ex ante (script: alphabetical symbol A on B) and evaluate orientation sensitivity in later robustness checks; do not choose smaller p opportunistically.

For >2 variables or multiple stochastic trends consider Johansen VECM; for time-varying relations use state-space/Kalman models with honest training and no hindsight filtering. Never replace tests with price correlation alone. Investigate potentially spuriously cointegrated stocks with common stochastic drivers.

## 2. Screening and multiple testing

- Define universe on historical dates, account for survivorship and realistic securities borrow constraints.
- Fit and select **only** in train, never on untouched holdout.
- Use level ADF and differenced ADF as I(1)-compatibility screens, not definitive classification.
- Scan candidates with EG test; adjust repeated testing. Baseline uses Benjamini-Yekutieli (`fdr_by`), which is conservative under general dependence. Optional `fdr_bh` relies on more restrictive dependence assumptions. Repeatedly tuning the universe, formation period, model and alpha based on results still adds data snooping not removed by these procedures.
- Require stable estimates and practical economics; report half-life as an estimated feature, not a guarantee. Reject near-perfect collinearity, degenerate residual, negative hedge beta for opposing-leg trading, and missing price series.
- Rank only by prespecified **train** metrics. Report OOS for the prespecified shortlist, never rank by OOS return as if unbiased.
- For rigorous research, split into discovery/train, validation/tuning and untouched final test. Use purged or embargoed cross-validation when labels or holding periods overlap.

## 3. Mean reversion and trade mapping

`spread_t = log(P_A,t) - alpha - beta*log(P_B,t)`.

`z_t = (spread_t - train_mean) / train_std` is a normalized residual, not a return forecast. Default illustrative rules:

- `z <= -2`: long A, short B; `z >= +2`: short A, long B.
- Exit when `|z| <= 0.5`; force flatten if `|z| >= 4` or 30 signal bars have elapsed.
- Enter only if `|z| < 4`; signal formed from observed close, filled one close later.
- When `beta > 0`, use log-regression exposure weights `w_A=1/(1+beta)`, `w_B=beta/(1+beta)` with opposing directions. These represent approximate **dollar** hedge at entry, not the exact replicating cointegration portfolio and not perfect factor neutrality.
- Size exposure to equity; monitor borrow, leverage, market beta, sector/factor risk, base currency and concentration. Never label an unhedged pair 'risk free'.

Half-life: fit `Delta u_t = a + b u_(t-1) + eps_t`, implying AR(1) rho `1+b`. If `0 < rho < 1`, estimated half-life `-ln(2)/ln(rho)` bars; otherwise treat half-life as undefined. Regime breaks can invalidate it immediately.

## 4. OOS baseline mechanics

The script uses one train/holdout split and freezes the learned alpha, beta, mean and standard deviation for all holdout bars. A signal based on close t becomes an intended position; execution occurs **at close t+1**, and first market-price PnL accrues on t+1 to t+2. A position's entry shares remain fixed until exit/reversal. Daily mark-to-market uses instrument price changes times actual share counts. It charges `fee_bps + slippage_bps` on BOTH legs at each entry/exit and an annualized borrow fee on the market value of the short leg held overnight. Capital initially 1, new gross exposure based on account equity at trade entry. End-of-holdout unrealized PnL is included in marked equity.

**Important limitation:** daily adjusted closes act as executable proxies here. Adjusted time series may include dividends/corporate action reconstructions unsuitable for raw share-count PnL. To use real capital, build a corporate-action-aware accounting engine that books dividends/cash events, borrow, financing, actual bid/ask and execution latency separately. No live readiness is implied.

Evaluate gross and net sensitivity, turnover, number of independent trades, drawdown, negative excursions, trade duration distribution, daily revaluation, factor exposures, risk-adjusted returns and probability of ruin. With low trade count or highly serially correlated outcomes, annualized Sharpe can be deceptive.

## 5. Robustness roadmap

The bundled script is a **baseline**, not a complete institutional validation engine. Required extensions before deploying capital:

- Walk-forward formation windows and periodic refitting with sequential train/validate/trade splits, strict event-time availability.
- Beta and intercept stability, rolling residual stationarity, CUSUM/structural-break diagnostics, and crisis/subsector regime segmentation.
- Pair selection across multiple universe vintages; carry, splits, delistings, halted or unborrowable securities.
- Bid/ask/slippage stress, spread widening, legging risk, latency, borrow recalls and restricted liquidity.
- Parameter uncertainty and realistic multiple-test corrections; randomized baselines, stationary/block bootstrap where justified, White reality-check/deflated Sharpe considerations for broad searches.
- Exposure aggregation if multiple pairs share tickers; sector neutrality, factor exposure, capital limits, joint drawdown, tail risk and portfolio constraints.
- Live/paper-trading parity, drift monitoring and predefined **kill criteria** (failed stationarity, structural break, borrow unavailable, bad ticks, unexpected turnover, excessive drawdown).

## 6. Sources

- statsmodels Engle-Granger API: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.coint.html
- statsmodels multiple-test API: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
- Engle, R. F. and Granger, C. W. J. (1987), Cointegration and Error Correction: Representation, Estimation, and Testing.
- Johansen, S. (1988), Statistical Analysis of Cointegration Vectors.

Check current library documentation when upgrading code: interfaces and defaults can change.
