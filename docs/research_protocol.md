# Research protocol v0.1

Status: STR-001 specification for owner review, incorporating conditional STR-000 approval. No final experiment has run. Changes to material rules require owner approval, Codex review, and a versioned decision record. This is a project preregistration process, not a claim of external preregistration.

## Framing and estimands

Study price-based cross-sectional factor investing in a fixed ETF universe. Test whether combined momentum and risk signals improve rankings and portfolio outcomes relative to momentum alone. Do not describe the inputs as fundamental factors, the results as causal, or positive backtest returns as proof of robustness.

Primary endpoints are (1) mean monthly Spearman rank IC of Ridge minus momentum, and (2) annualized net Sharpe of Ridge minus momentum. Report both even if they disagree. Equal-weight and SPY are contextual comparisons. No economic or statistical superiority claim follows from a positive point estimate alone.

## Universe and data

Universe, fixed alphabetically: XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY. SPY is the market benchmark, not a candidate holding in the ranking universe. Use USD daily regular-session close, adjusted close, distributions, and splits from an explicit yfinance acquisition adapter. Start requests in December 1998, retain actual observed inception/listing history, and never synthesize pre-inception prices.

Warm-up observations precede the first January 2000 entry. Require the stated windows rather than assuming inception date equals first tradable session. Use adjusted-close ratios as total-return proxies, with all adjustment options explicit and repairs disabled unless separately approved and logged. Preserve raw fields and actions for audit. Do not add dividend cash flows to already adjusted returns.

Use the Kenneth French US daily Fama/French factor file's RF column only for evaluation. Convert published percentages to decimal returns and compound RF over exactly the holding interval. Do not use it as a predictor. Detect its missing-value sentinels and fail on missing required dates; do not substitute a zero risk-free rate.

Freeze provider payloads/tables, retrieval timestamp, requested dates, provider options/version, source identifiers, schema version, calendar version, and SHA-256 hashes. A repeat download is a new snapshot. Frozen retrospective data is reproducible but is not a point-in-time archive of what the vendor published historically.

Validate against a pinned XNYS session calendar using exchange-local dates and actual close times, including holidays and early closes. Require common valid session coverage across all candidate ETFs and SPY in feature/evaluation windows. Do not infer the calendar only from whichever vendor rows happen to exist. Missing values, duplicates, and unexplained discontinuities stop the run; no automatic forward/backward filling or universe substitution. Human integrity checks of holdout input quality are permitted, but strategy-dependent selection or performance analysis is not.

## Timing and label eligibility

For signal month t:

1. Feature cutoff is 18:00 America/New_York on the last exchange session of t. All signal inputs must refer to sessions at or before that day. This assumes daily bars are available by that time; it is not historically verified publication metadata.
2. Refit and predict after the cutoff, with no use of the following execution price. Log the training cutoff and selected configuration.
3. Execute target weights at the regular-session close of the first exchange session of t+1.
4. Exit/rebalance at the corresponding first-session close of t+2. Hold existing positions until this boundary, including the first session's return before the trade.
5. Label availability is conservatively 18:00 New York time on the exit session. Its entry/exit prices are evaluation inputs, never prediction-time inputs.

An observation can enter training only if `label_available_at < current_feature_asof`, its own features were valid, and its decision month precedes the prediction decision month. Features/labels of all nine ETFs in a month stay together. Calendar month membership alone never establishes eligibility.

### January 2010 worked example

The January 2010 entry prediction uses features through Thursday December 31, 2009, with a cutoff at 18:00 EST. Its entry is Monday January 4, 2010 at 16:00 EST, its exit is Monday February 1, 2010 at 16:00 EST, and its label becomes available February 1 at 18:00 EST.

| Entry cohort | Features available | Entry close | Exit close / label availability | Eligible at Dec 31, 2009 18:00? |
|---|---|---|---|---|
| October 2009 | Sep 30, 2009 18:00 EDT | Oct 1 | Nov 2 / Nov 2 18:00 EST | Yes |
| November 2009 | Oct 30, 2009 18:00 EDT | Nov 2 | Dec 1 / Dec 1 18:00 EST | Yes; latest eligible cohort |
| December 2009 | Nov 30, 2009 18:00 EST | Dec 1 | Jan 4, 2010 / Jan 4 18:00 EST | No; unresolved at cutoff |
| January 2010 | Dec 31, 2009 18:00 EST | Jan 4, 2010 | Feb 1, 2010 / Feb 1 18:00 EST | Prediction cohort; not training |

Thus the January 2010 fit uses eligible January 2000-November 2009 entry cohorts (119 months, 1,071 rows if all required history validates). It does not use the December 2009 or January 2010 labels. The following refit uses the January 29, 2010 cutoff for February entry; December's label is then available, but January's remains unresolved until February 1. Monthly refitting and label maturity are consistent without a guessed row gap.

## Features and labels

Let P[t] be adjusted close on signal month t's last exchange session. Six fixed features:

| Feature | Definition |
|---|---|
| mom_12_skip1 | P[t-1] / P[t-12] - 1 (exactly 11 monthly return intervals) |
| mom_6_skip1 | P[t-1] / P[t-6] - 1 (exactly 5 intervals) |
| return_3m | P[t] / P[t-3] - 1 |
| return_1m | P[t] / P[t-1] - 1 |
| volatility_63 | Sample standard deviation, ddof=1, of last 63 daily simple adjusted returns ending at t's final session, times sqrt(252); requires 64 closes |
| distance_high_252 | Last close / maximum of last 252 session closes, including current close, minus 1 |

No full-sample normalization, winsorization, missing-value imputation, feature selection, ticker encoding, or extra interactions. Scaling belongs inside the training pipeline.

Realized ETF return R[i,m] = adjusted_close[i,exit_m] / adjusted_close[i,entry_m] - 1. Regression label y[i,m] = R[i,m] - mean_i R[i,m] over all nine ETFs. Subtracting a common contemporaneous value preserves realized rank. This is supervised relative-return regression; the future cross-sectional mean is a label component, not a feature.

## Chronological development and selection

- Initial estimation: entry cohorts January 2000-December 2009, with unavailable labels removed at each prediction cutoff as above.
- Development predictions: January 2010-December 2017 entries. Report consecutive blocks 2010-2011, 2012-2013, 2014-2015, 2016-2017. These are chronological reporting blocks, not shuffled folds.
- Final holdout: January 2018-December 2025 entries, 96 holding intervals, with final exit at the first session close of January 2026. No January 2026 entry or return interval is evaluated.
- Each model refits monthly on every eligible earlier observation in an expanding window. The month group is indivisible. Never randomly split panel rows.

Primary model: scikit-learn Pipeline(StandardScaler, Ridge with intercept), alpha in {1, 10, 100}. For each fixed alpha, produce all development predictions under identical monthly eligibility rules. Select greatest unrounded mean monthly IC; values within 1e-12 are a tie, broken by larger alpha. Freeze the selected alpha before final evaluation. Portfolio returns, Sharpe, SPY performance, and holdout statistics cannot select alpha. All three candidates and failures are logged; do not silently select over a candidate with incomplete predictions.

Ridge uses all six features. Once frozen, final monthly fits may incorporate earlier holdout labels only after they mature. This is a fixed adaptive learning procedure, not a permanently frozen coefficient vector. No features, alpha, targets, costs, windows, or reporting choices change based on holdout outcomes.

## Portfolios, costs, and baselines

Rank predicted relative returns descending and invest one third in each of the highest three ETFs. Momentum uses mom_12_skip1 directly, with the same top-three rule. Break score ties by ascending ticker. Equal-weight holds all nine at 1/9, resetting monthly. SPY is buy-and-hold, with only initial purchase and final sale. No shorts, leverage, tactical cash, or external funding.

The exact mandatory accounting contract and worked fixtures are in [portfolio_accounting.md](portfolio_accounting.md). Use 10 bps per dollar of actual purchases/sales, including entry and liquidation. Report independently recomputed runs at 0, 5, and 25 bps as predefined sensitivity results, not model selection. Cost-funded target holdings change slightly with cost rate, so do not subtract a constant drag from the primary return series.

Run each development candidate continuously from January 2010 to the January 2018 exit, with no resets between reporting blocks. Final evaluation starts independently in cash at its January 2018 entry and ends in cash at its January 2026 exit. Development positions are not inherited by the holdout portfolio. Gross and each net cost scenario have independent holdings ledgers on the same boundaries.

## Mandatory metrics

Compute monthly IC using average ranks for score/label ties. Demeaning does not change realized ranks. If either rank vector is constant, record IC=0 and flag the no-information month; do not silently remove it. Reject nonfinite inputs.

Monthly net returns include entry-boundary costs and the final liquidation as defined in the accounting contract. With h[m] = product(1 + daily_RF[d]) - 1 for entry < d <= exit, define e[m] = r_net[m] - h[m]. Annualized Sharpe = sqrt(12) * mean(e) / sample_std(e, ddof=1). Annualized volatility = sqrt(12) * sample_std(r_net, ddof=1). These are conventional monthly annualizations despite small differences in interval lengths.

CAGR = (final_cash / initial_cash) ** (365.25 / elapsed_calendar_days) - 1, measuring entry-to-exit closes. Maximum drawdown uses the daily event NAV path, including initial and final costs, from a pre-entry cash anchor. Also report final wealth, gross/net returns, annual entry-cohort compounded returns, cost totals, and total/mean traded-notional ratio. Entry-cohort year totals need that label because their boundaries are first-session closes, not calendar year-end closes.

SPY-relative information ratio uses a[m] = strategy_net[m] - SPY_net[m], sqrt(12) * mean(a) / sample_std(a, ddof=1). Report units, annualization, and sample window. A zero denominator or fewer than two intervals produces an explicitly unavailable metric with a reason, never infinity or silent omission. Ranking metrics do not apply to equal-weight or SPY because they do not predict cross-sectional ranks.

## Optional registered enhancements

- STR-010 random forest: 200 trees, max_depth=3, min_samples_leaf=27, max_features=1.0, bootstrap=True, squared-error criterion, seed=42; no tuning. Secondary, not a replacement primary model.
- STR-015 momentum-only Ridge: same alpha grid, eligibility, and IC selection rule; diagnostic ablation, not an alternative selected on final outcomes.
- STR-016 uncertainty: paired circular moving-block bootstrap on all aligned monthly strategy returns, RF, and IC values, length=12, 5,000 replicates, seed=42; truncate concatenated blocks to the original sample length. Recompute both primary differences and report 2.5/97.5 percentile intervals. Count undefined replicates and make an interval unavailable if fewer than 95% are valid. It describes uncertainty conditional on the frozen procedure, not full model-search or universe-selection uncertainty.

These remain optional and need separate authorization. If absent, state that the mandatory report supplies descriptive evidence without inferential certainty. If added after final results, label exploratory and do not present them as prespecified confirmatory analyses.

## Experiment register and final gate

Before computation, register experiment ID, purpose (development/final/exploratory), ticket, code revision and dirty-state hash, data/configuration/lock hashes, seeds, candidate settings, and intended metrics. Complete the record with status, outputs, failures, and deviations; preserve unsuccessful attempts. Do not erase inconvenient runs.

STR-013 freezes a clean code revision, reviewed implementation, input hashes, protocol/configuration version, selected Ridge alpha with development evidence, report specification, and any approved optional analyses. STR-014 requires explicit owner authorization. The final command must require an explicit final-evaluation mode rather than opening the holdout by default.

Confirmatory means execution of the frozen project protocol on the reserved holdout, not proof of statistical significance or absence of hindsight. Prespecified cost sensitivities are reported as such. Any outcome-driven change is exploratory. If a defect invalidates the final run, retain it, document impact and correction, obtain owner approval to rerun, and disclose prior holdout exposure.

## Sources and limits

- [State Street historical sector fund comparison](https://www.ssga.com/library-content/pdfs/etf/us/target-a-lower-cost-of-ownership-with-sector-etfs.pdf): original fund histories and later XLRE/XLC inception.
- [S&P sector changes](https://www.indexologyblog.com/2018/12/04/lets-talk-about-communication/): changing sector definitions.
- [yfinance download reference](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html): explicit provider options.
- [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls): fit preprocessing only on training subsets.
- [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/data_library.html): evaluation RF input, subject to historical revisions.
- [Bailey et al., Statistical Overfitting and Backtest Performance](https://sdm.lbl.gov/oapapers/ssrn-id2507040-bailey.pdf): repeated selection can overfit backtests.

See [risks.md](risks.md) for how these limitations constrain conclusions.
