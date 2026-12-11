# Strata

Strata is a university AI research project studying price-based cross-sectional factor investing. It asks whether combining momentum and risk signals improves out-of-sample sector-ETF rankings and net risk-adjusted portfolio performance relative to momentum alone.

The MVP is an offline Python research pipeline for nine established US sector ETFs with monthly decisions. It does not study fundamental value or quality factors, and positive backtest returns do not establish a robust investment strategy.

## Status

STR-000 received conditional design approval. STR-001 through STR-008 passed review and are merged into `main`. STR-009 is implemented on a dedicated feature branch under explicit owner authorization and awaits Codex's independent review and owner-approved merge.

STR-005 added the six backward-looking features and the separate execution-aligned labels, STR-006 added chronological monthly groups and strict label eligibility, STR-007 added the exact self-financing portfolio accounting engine, and STR-008 added the three baseline strategies that run through it. STR-009 adds the primary Ridge candidates, the monthly rank IC, and the fixed development alpha-selection rule.

**No experiment has been run.** STR-009 implements and verifies the procedure on synthetic inputs only; an actual 2010-2017 development candidate experiment needs STR-011's complete experiment register and accepted STR-004 inputs, and is not authorized yet. No performance metric or backtest report is implemented, and no final holdout performance has been evaluated.

## Design and workflow

- [Project brief and priorities](docs/brief.md)
- [Research protocol and January 2010 eligibility example](docs/research_protocol.md)
- [Exact self-financing accounting and worked examples](docs/portfolio_accounting.md)
- [Architecture and technology choices](docs/architecture.md)
- [Data contracts](docs/data_dictionary.md)
- [Milestone acceptance gates](docs/validation.md)
- [Research risks and limitations](docs/risks.md)
- [Decision record](docs/decisions/ADR-001-research-design.md)
- [Implementation backlog](docs/tickets/README.md)
- [STR-002: Python package and offline checks ticket](docs/tickets/STR-002.md)
- [STR-003: data contracts and synthetic fixtures ticket](docs/tickets/STR-003.md)
- [STR-004: explicit acquisition and frozen snapshots ticket](docs/tickets/STR-004.md)
- [STR-005: six factors and execution-aligned labels ticket](docs/tickets/STR-005.md)
- [STR-006: chronological groups and label eligibility ticket](docs/tickets/STR-006.md)
- [STR-007: exact self-financing portfolio engine ticket](docs/tickets/STR-007.md)
- [STR-008: momentum and benchmark strategies ticket](docs/tickets/STR-008.md)
- [STR-009: primary Ridge and fixed development selection ticket](docs/tickets/STR-009.md)

[AGENTS.md](AGENTS.md) defines shared authority and engineering rules. [CLAUDE.md](CLAUDE.md) defines the application implementer's workflow. Codex owns architecture documentation and independent implementation review; Claude Code owns STR-002 onward application implementation. The owner approves scope, research decisions, and merges.

## Reproduction

### Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync --locked
```

Initial synchronization may fetch packages from PyPI; the checks below perform no network I/O.

### Offline checks

```
uv run --locked python -c "import strata; print(strata.__file__)"
uv run --locked --offline ruff check .
uv run --locked --offline ruff format --check .
uv run --locked --offline pytest
```

`pytest` runs the offline suite only. Network-dependent integration tests are marked `network` and excluded by default; run them deliberately with `uv run --locked pytest -m network`.

Model fitting, backtesting, and reporting commands are not implemented yet. Data snapshots and generated artifacts are local and ignored by Git; committed synthetic fixtures support offline verification.

## Features and labels

[src/strata/features.py](src/strata/features.py) implements the `features.py` module contract: the six fixed backward-looking features and, separately, forward label construction. It fits nothing, imputes nothing, selects nothing, and never joins future prices into predictors. Training eligibility and decision-month splits are [below](#training-eligibility-and-chronological-groups).

Every boundary comes from the pinned XNYS calendar. For signal month `t`, `decision_timing` derives the whole chain, and the January 2010 reference cohort resolves exactly as the protocol specifies:

| Boundary | January 2010 cohort |
|---|---|
| feature cutoff (`feature_asof`) | 2009-12-31 18:00 America/New_York |
| entry (`execution_at`) | 2010-01-04 close, 16:00 |
| exit (`label_end`) | 2010-02-01 close, 16:00 |
| label availability (`label_available_at`) | 2010-02-01 18:00 |

`build_features(prices, calendar=..., entry_months=..., tickers=...)` returns one row per ticker and entry month, keyed `(ticker, entry_month)`, carrying `signal_month`, `signal_session`, `feature_asof`, `entry_session`, `execution_at`, and the six values. `P[t-k]` is the adjusted close on the last exchange session of the month `k` months before the signal month, so `mom_12_skip1` spans exactly 11 monthly intervals and `mom_6_skip1` exactly 5. `volatility_63` takes 63 daily simple returns from 64 consecutive closes, uses `ddof=1`, and annualizes by `sqrt(252)`. `distance_high_252` divides by the maximum of the trailing 252 closes including the signal session's own.

A short history or an interior gap inside a daily window is an error, never a window silently stretched further back: the observed sessions must be exactly the pinned calendar's last *N* sessions at or before the cutoff.

`build_labels` is a separate function producing a separate table: `raw_return` is the entry-close to exit-close adjusted ratio minus one, and `relative_label` subtracts the cross-sectional mean over the complete nine-ETF cohort. A cohort missing any member is rejected, so the mean is never formed over a silently reduced set. SPY is the benchmark and receives neither features nor labels.

Feature and label access are separable, as the data dictionary requires. `predictor_matrix` is the only supported way to obtain model inputs and returns the keys plus the six values alone; `assert_no_future_columns` rejects any frame carrying a label or exit timestamp; `join_observations` builds the joined audit view for inspection only and is itself rejected as a predictor input.

`load_research_inputs(path)` is the gate for computing on real data: it requires an **accepted, content-bound format 2** snapshot, so a rejected attempt and a legacy format 1 vintage are both refused rather than silently loaded. It reads only local files, never downloads, and never modifies the snapshot.

## Training eligibility and chronological groups

[src/strata/splits.py](src/strata/splits.py) implements the `splits.py` module contract: decision-month groups and label-availability masks. It never divides a month's ETF rows, never infers eligibility from row positions or a guessed month gap, and fits, imputes, and selects nothing.

`training_split(features, labels, prediction_month=...)` returns a `TrainingSplit` holding the eligible training features, the matching eligible labels, the prediction month's nine feature rows, the eligible month IDs, the latest eligible `label_available_at`, and the eligibility trace. A month enters training only when **all** of the following hold, in instants rather than calendar labels:

1. `label_available_at < feature_asof(prediction_month)` -- strictly earlier; an equal instant is **not** eligible, because at the cutoff the exit close has only just been observed;
2. its own `feature_asof < feature_asof(prediction_month)`, so its predictors were themselves computable before the prediction cutoff;
3. its entry month precedes the prediction month;
4. its six feature values are finite;
5. its complete nine-ETF cohort is present in both tables.

Both halves of availability are enforced: a matured label does not admit a cohort whose own features postdate the cutoff. All nine rows of a month are admitted or excluded together. Timestamps are compared as UTC instants, so the same instant written in another offset decides identically, and the 18:00 America/New_York cutoff moves with daylight saving time without any special case.

A caller's pandas index is incidental data and is never used to identify a row: concatenated monthly cohorts that each repeat indexes 0-8 are valid input, and no public function requires a reset index. `(ticker, entry_month)` is the identity, and it is validated.

`TrainingSplit.training_predictors()` and `prediction_predictors()` return model inputs through STR-005's `predictor_matrix`, so a label cannot reach a fit through this path; `training_targets()` returns the labels row-aligned with the training predictors. The prediction batch needs no prediction-period label: an unresolved label never blocks constructing it.

`monthly_feature_groups` and `monthly_label_groups` validate and summarize a table as one row per entry month; `entry_months` and `month_group` are the small chronological accessors. `eligibility_trace` returns the trace alone for auditing a cutoff.

### Eligibility trace

Six of the 124 trace rows for the January 2010 and February 2010 refits, with instants shown in exchange-local time. The table deliberately contains labels from after the prediction month, and they stay out:

| month | feature_asof | label_available_at | rows | eligible | reason |
|---|---|---|---|---|---|
| 2000-01 | 1999-12-31 18:00 -05:00 | 2000-02-01 18:00 -05:00 | 9 / 9 | yes | eligible |
| 2009-10 | 2009-09-30 18:00 -04:00 | 2009-11-02 18:00 -05:00 | 9 / 9 | yes | eligible |
| 2009-11 | 2009-10-30 18:00 -04:00 | 2009-12-01 18:00 -05:00 | 9 / 9 | yes | eligible; latest admitted in January |
| 2009-12 | 2009-11-30 18:00 -05:00 | 2010-01-04 18:00 -05:00 | 9 / 9 | no | `label_not_available_at_cutoff` |
| 2010-01 | 2009-12-31 18:00 -05:00 | 2010-02-01 18:00 -05:00 | 9 / 9 | no | `prediction_month` |
| 2010-02 | 2010-01-29 18:00 -05:00 | 2010-03-01 18:00 -05:00 | 9 / 9 | no | `not_before_prediction_month` |

At the January 2010 cutoff of 2009-12-31 18:00 EST the eligible set is the January 2000 through November 2009 cohorts: **119 months, 1,071 observations**, with the latest eligible label available 2009-12-01 18:00 EST. The February 2010 refit uses the 2010-01-29 18:00 EST cutoff, which admits December 2009 and makes **120 months, 1,080 observations**, while January 2010's label -- available 2010-02-01 -- remains excluded. The window therefore expands as labels mature, with no fixed one- or two-month gap assumed anywhere.

If a month's label does not exist in the supplied vintage at all, it is excluded as `label_unresolved` instead, and the trace carries `NaT` in its place. Either way it stays out of training and the reason is in the trace. A label cohort that *is* supplied but carries an absent timestamp is a different thing: that is malformed data and raises, rather than being reported as unresolved or immature.

With `allow_empty_training=True`, a correctly typed but genuinely empty label table is also accepted -- the state before any cohort's exit has resolved. The prediction features are returned, the training tables are empty but correctly typed, there are no training months, the latest eligible timestamp is `None`, and the trace reports the whole history as `label_unresolved`. The schema is still validated, so a malformed table fails whether it is empty or not.

### Maturity is traced; invalid data is an error

Legitimate ineligibility and invalid data are deliberately different outcomes. A month that is merely not yet mature, is unresolved, lacks features, or is not earlier than the prediction month is **excluded and recorded** in the trace with its reason. Invalid data **raises** `DataContractError` under an explicit rule, so no required history is quietly shortened and no value is manufactured:

| Rule | Rejected input |
|---|---|
| `features.cohort_membership` / `labels.cohort_membership` | a month group that is not exactly the approved nine ETFs, naming each missing and unexpected ticker |
| `features.duplicate_key` / `labels.duplicate_key` | a repeated `(ticker, entry_month)` |
| `features.nonfinite_value` / `labels.nonfinite_value` | a missing or infinite feature or label value |
| `features.inconsistent_month_metadata` / `labels.inconsistent_month_metadata` | two cutoffs, or two availability instants, inside one month |
| `features.naive_timestamp` / `labels.naive_timestamp` | a timestamp column without a timezone, which cannot express an instant |
| `features.missing_timestamp` / `labels.missing_timestamp` | an absent (`NaT`) required decision timestamp, on one row or on a whole cohort, naming each offending ticker, month and column |
| `features.month_label_dtype` / `features.unnormalized_month` / `features.missing_month_label` | an `entry_month` that is not a present, timezone-naive month label |
| `splits.feature_not_available_at_cutoff` | an earlier month whose own `feature_asof` is at or after the prediction cutoff, which the pinned calendar makes impossible |
| `observations.shared_timestamp_conflict` | features and labels disagreeing on a month's `entry_session` or `execution_at` |
| `splits.prediction_cohort_missing` | a prediction month without a complete nine-ETF feature cohort |
| `splits.no_eligible_training_month` | nothing eligible at the cutoff, unless `allow_empty_training=True` |
| `features.future_column_leak` | a feature table carrying label or exit columns, including the joined audit view |

### Development chronology

`development_entry_months()` enumerates the protocol's 96 development entry cohorts, January 2010 through December 2017, and `REPORTING_BLOCKS` holds the four consecutive reporting blocks -- 2010-2011, 2012-2013, 2014-2015, 2016-2017 -- which tile that period exactly. They are chronological reporting blocks, never shuffled cross-validation folds, and no boundary is chosen from an outcome. `reporting_block(entry_month)` maps a month to its block and `require_development_entry_month` refuses a month outside the period, naming a reserved final-holdout month as reserved.

This module computes eligibility and returns inputs. It evaluates no model, no portfolio, and no performance, so it cannot report a holdout outcome; the reserved 2018-2025 cohorts remain unevaluated.

## Self-financing portfolio accounting

[src/strata/portfolio.py](src/strata/portfolio.py) implements [docs/portfolio_accounting.md](docs/portfolio_accounting.md) as written: the half of the `portfolio.py` module contract that marks holdings to daily adjusted closes, solves post-cost target weights, funds every fee from inside the portfolio, and keeps a reconciliable ledger. The engine fits no model and computes no performance metric, and it knows nothing of momentum, benchmarks, or where a weight came from — ranking and target construction are [below](#baseline-strategies).

### The exact rebalance equation

Targets are fractions of the **post-cost** NAV, so the fee and the trades that pay it are solved together:

```
V_plus + c * sum_i |w_i * V_plus - v_i| = V_minus
```

`solve_rebalance(pre_values, target_weights, cash=..., cost_rate=...)` returns a `RebalanceSolution` with the post-cost NAV, the signed dollar trade per ticker (`w_i * V_plus - v_i`), the actual traded notional `D = sum |trade_i|`, the fee `c * D`, and both the root and cash residuals. Buying `V_minus` of targets and deducting the fee afterwards is invalid and is not what happens.

The left side is piecewise linear in `V_plus`, bending only where an asset switches between being bought and being sold, at `V = v_i / w_i`. The solver enumerates those breakpoints and solves each segment in closed form, choosing the segment whose root actually lies inside it: the root is **solved**, not iterated to a tolerance, and deterministic — no optimizer, no starting guess, no search order. Zero cost collapses the equation to `V_plus = V_minus`, and a portfolio already at its targets solves to zero trades and zero fees.

Each segment is arranged so that no step subtracts two nearly equal quantities:

```
V = [B + (1 + c) * sum_buys v_i + (1 - c) * sum_sells v_i]
    / [(1 - c * sum_sells w_i) + c * sum_buys w_i]
```

Both lines accumulate only nonnegative terms, so the quotient keeps a relative accuracy of a few ulps however small the root becomes. This matters because the equation's slope falls towards `1 - c`: near the cost limit a root wrong by orders of magnitude still satisfies the equation to well within the conservation tolerance, so **the residual cannot speak for the root's accuracy**. Two further gates do. The solver refuses to return a value when the slope at or beside the root has fallen to the noise floor of the target weights themselves, because there the root is not determined by the inputs in double precision; and it re-derives the root from its own buy/sell pattern, since the true root is a fixed point of that solve and a root taken from the wrong branch does not come back. `RebalanceSolution.slope` reports the conditioning and `root_accuracy_bound` the dollars of accuracy that conditioning allows.

Targets are always compared against **drifted current holdings**, never against the previous target vector, so unchanged target percentages still require trades after prices move. `solve_liquidation` is a separate sell-to-cash event rather than a fully invested solve: `x_i = -v_i`, `B_plus = B + (1 - c) * sum v_i`, no second fee on the resulting cash, and no replacement portfolio.

### Event order

`run_ledger(prices, calendar=..., boundaries=..., liquidation_session=..., cost_rate=..., initial_cash=..., strategy_id=...)` walks every pinned-calendar session from the first boundary through the terminal exit. On each session:

1. every existing holding is marked to that session's adjusted close, so **the execution day's return belongs to the old holdings**;
2. a boundary session then records its pre-trade state, solves, debits the fee, and sets the targets — newly bought holdings start earning only after that close;
3. other sessions only mark: no target reset, no fee, and weight drift is preserved until the next scheduled boundary;
4. the terminal session marks, sells everything to cash, and opens nothing.

A `Boundary(entry_month, session_date, weights)` is the engine's trading schedule, so a caller with no monthly trading — a buy-and-hold benchmark — supplies exactly one boundary. An execution session must be a real calendar session; a missing session or price is an error, never forward-filled, and the adjusted-close proxy is never also credited with dividend cash.

`reporting_boundaries` is an optional second schedule of `ReportingBoundary(entry_month, session_date)`, for a strategy whose reporting cadence is finer than its trading cadence. Each one opens an `interval_returns` row at that session **without** trading: the session stays an ordinary `mark`, carries no fee, resets no target, and appears in no trade. Supplying none — the default — leaves exactly one interval per trading boundary, which is what a monthly strategy wants. The engine refuses a reporting boundary that falls on an execution boundary, outside the held window, twice, or out of month order, so a report can never be mistaken for a trade.

### Ledger outputs

`Ledger` carries the five tables [docs/data_dictionary.md](docs/data_dictionary.md) describes:

| Table | Key | What it records |
|---|---|---|
| `daily_nav` | strategy_id, cost_rate, session_date | one row per session: `event_type`, marked pre-trade NAV, post-event NAV, cash, risky value, and that session's fee. The first row's `marked_nav` is the pre-trade cash anchor |
| `holdings` | + event_phase, ticker | both phases of every session: adjusted close, fractional units, value and weight |
| `trades` | strategy_id, cost_rate, boundary, ticker | every holding and target at a boundary: `pre_value`, `target_weight`, `signed_trade`, `post_value` |
| `cost_events` | strategy_id, cost_rate, boundary | per boundary: event type, pre/post NAV, cash before and after, traded notional, `traded_notional_ratio`, `half_turnover_ratio`, fee, and the root and cash residuals |
| `interval_returns` | strategy_id, cost_rate, entry_month | per cohort: entry/exit sessions and close instants, start and end NAV, net return, risk-free holding return, and the terminal flag |

Keeping the marked and post-event NAV side by side at one timestamp is what lets a later drawdown calculation see a fee, and what stops a fee being charged into two adjacent intervals. `traded_notional_ratio` is the full two-sided `D / V_minus`; half-turnover is a separate, explicitly named field, and the two are never both called turnover.

Nothing is rounded: holdings stay fractional and no internal value is rounded to cents or shares. `tolerance(scale)` is the contract's `1e-12 * max(scale, 1)`, and it is applied **at each event's own NAV** — for every session's NAV conservation and holdings sum, and for every boundary's root residual, cash residual and fee netting — so a large opening or closing portfolio cannot hide an unacceptable error at a small intermediate boundary. Diagnostics name the failing event, its scale, its residual and the tolerance it had to meet.

A funded rebalance carries the contract's exact zero cash once the measured residual has been checked at that event's NAV; `cost_events.cash_after` records the cash actually carried, so it agrees with `daily_nav.cash`, while the measured signed residual stays in `cost_events.cash_residual`.

`WEIGHT_SUM_TOLERANCE` is `1e-13`, deliberately tighter than the conservation tolerance it feeds: a target sum that misses 1 by `eps` leaves `eps * V_plus` of cash behind, so any sum the gate accepts stays inside `1e-12 * max(V, 1)` at every NAV, with a tenfold margin. Ordinary float sums of thirds or ninths are three orders inside it. Weights are validated, never normalized.

### Interval attribution

`start_nav` is the NAV immediately before that cohort's entry or rebalance; `end_nav` is the NAV at its exit **before** the next cohort's fee, or the cash realized after terminal liquidation for the last one. Because one cohort's exit NAV is the next one's start NAV, the reported returns telescope: `Ledger.compounded_interval_return` equals `Ledger.wealth_return` (`final_cash / initial_cash - 1`), and `interval_reconciliation_residual` reports the gap, which `run_ledger` has already enforced to be within tolerance. Each internal boundary fee therefore belongs to the new cohort and is counted exactly once.

`risk_free` is optional. Given a `daily_rf` table, each interval's risk-free holding return compounds over `entry < session <= exit`; without one the column is left unavailable (`NaN`) rather than assumed to be zero. Sharpe, CAGR, drawdown and the other metrics are STR-012's, not this module's.

A risk-free table passed here is **expected to have already passed STR-003 validation** through `validate_daily_rf`. This module's own check covers only what compounding reads: the two columns and their dtypes, unique sessions, finite decimal rates above −1, and coverage of every session each interval needs. It does **not** certify the full `daily_rf` contract — it does not check the maximum plausible decimal rate, source sentinels, or calendar coverage outside the run window — so it is a guard against misreading a table, not a substitute for validating one.

### Cost scenarios

`COST_SCENARIOS` is the protocol's `(0, 5, 10, 25)` bps, with 10 bps primary. Each rate runs its own independently funded ledger over the same boundaries and targets, because costs change the funded holdings: a net result is never the gross equity curve minus a constant drag.

`Ledger.total_fees` reports dollars actually paid, which is **not** the same quantity as the gap between a net run's terminal wealth and the gross run's. The dollars paid out also stop earning, so the gap depends on the returns that follow each fee and can be either larger or smaller than the fees themselves: larger on a rising path, where the fee forgoes gains, and smaller on a falling one, where it forgoes losses. Neither ordering may be assumed, and the difference between two runs is never a restatement of what was paid.

The engine reads no holdout outcome and reports no performance figure. The three baselines that drive it are [below](#baseline-strategies); the reserved 2018-2025 cohorts remain unevaluated.

## Baseline strategies

[src/strata/portfolio.py](src/strata/portfolio.py) also implements the three baselines the protocol fixes. They are ranking and bookkeeping only: the ranking and target functions are pure table transformations that know nothing of fees, NAV, or the solver, and every trade they imply is priced by the one accounting engine [above](#self-financing-portfolio-accounting). There is no second solver, and no cost adjustment is ever subtracted from a gross return.

| Strategy | `strategy_id` | Definition |
|---|---|---|
| Momentum top-three | `momentum_top3` | Rank the nine ETFs by `mom_12_skip1` descending, break exact ties by ascending ticker, hold the top three at `1/3` each and the other six at zero, restated every month |
| Equal-weight nine | `equal_weight_nine` | All nine ETFs at `1/9`, restated every month |
| SPY buy-and-hold | `spy_buy_and_hold` | One fully funded purchase of SPY, daily marking, no monthly trade, one terminal sale |

SPY is the market benchmark. It is never a tenth ranking candidate: it has no features, no score, and a cohort containing it is refused by name.

### Target generation

```python
targets = portfolio.momentum_targets(features_table, calendar=calendar, entry_months=months)

# the same path, in its three steps
scores  = portfolio.momentum_scores(features_table, calendar=calendar, entry_months=months)
ranking = portfolio.rank_cross_section(scores, strategy_id=portfolio.STRATEGY_MOMENTUM)
targets = portfolio.targets_from_ranking(ranking)

targets = portfolio.equal_weight_targets(entry_months)
targets = portfolio.spy_targets(entry_months)
```

`momentum_scores` is the **one validated path** into the momentum strategy: `momentum_targets` and `momentum_plan` both go through it, so their rules cannot diverge. It reads `mom_12_skip1` as STR-005 computed it and recomputes nothing; `MOMENTUM_SCORE_COLUMN` names it once, so there is exactly one momentum window in the implementation.

`calendar` is required. Each decision's cutoff must be the pinned calendar's own 18:00 America/New_York instant on the last exchange session of the preceding month, and its execution the **actual** close of the first session of the entry month — 13:00 on an early close, and never a holiday. There is no weaker check to fall back on when the calendar is absent: a cutoff that merely precedes execution is refused, including one a second before it.

`entry_months` names the cohorts a run requests. They are selected **first** and validated afterwards, so a defect in a month the run does not use can neither fail it nor change its targets, while a requested month absent from the table is a separate, explicit error — nothing is skipped, filled, or excluded automatically. Omitting the argument requests every month the table carries, each then validated just as strictly.

Validation refuses a frame carrying any future-dependent column — a label, a forward return, an exit timestamp — so a ranking decision cannot depend on information the cutoff had not produced; a requested month that is incomplete, duplicated, substituted, or holds a nonfinite score; a cohort containing SPY; and a month whose signal does not precede its own execution.

`rank_cross_section` sorts by `(-score, ticker)` and nothing else. Because a ticker appears once per month that key is unique, so **the input's row order cannot change the ranking or the selection**. It is the shared allocation rule the protocol gives momentum and, later, Ridge: the same top-three rule applied to whichever score table is supplied. `targets_from_ranking` then assigns `1/k` to each selected ETF and zero to the rest, and validates that each month's weights sum to one — they are never normalized to make that true.

**The approved strategy cannot be redefined.** Neither `momentum_targets` nor `momentum_plan` takes a selection size: momentum is three equally weighted holdings, and a differently sized portfolio is a different strategy rather than the same one under another setting. `rank_cross_section` keeps its configurable `top_k` for a future legitimate use, but `APPROVED_SELECTION_SIZE` pins every reserved identifier, and the pin is enforced both there and in `targets_from_ranking` — so a hand-edited `selected` column cannot publish a one-name portfolio as `momentum_top3` either.

### Execution schedule

```python
plan = portfolio.momentum_plan(features_table, calendar=calendar, entry_months=months)
plan = portfolio.equal_weight_plan(calendar=calendar, entry_months=months)
plan = portfolio.spy_plan(calendar=calendar, entry_months=months)
```

A `BaselinePlan` states what a strategy intends, before any cost rate is chosen: its `targets`, the `boundaries` those targets execute on, any read-only `reporting` boundaries, the `liquidation_session`, and for a ranking strategy its `ranking` audit table. Every date comes from the pinned XNYS calendar through `features.decision_timing`, never from whichever vendor price rows exist:

- signal cutoff: 18:00 America/New_York on the last exchange session of the preceding month;
- entry: the first exchange-session close of the entry month;
- internal rebalance or exit: the first exchange-session close of the following month, so existing positions earn the execution session's return before any trade;
- terminal exit: the first exchange-session close of the month after the last entry month, where the final cohort is liquidated and nothing is opened.

`momentum_plan` validates exactly the months it runs, through the shared path above, so a table whose timestamps disagree with the calendar is refused rather than ranked on information that was unavailable. Like `momentum_targets`, it takes no selection size.

`entry_months` is always explicit; there is no default window, so nothing here opens the reserved holdout by itself. The months must be consecutive, ascending, and unique: a continuous portfolio holds through every month of its window, and a gap is an error rather than a silently shortened evaluation. Development is therefore one continuous portfolio from the January 2010 entry to the January 2018 exit, with no reset at the 2012, 2014, or 2016 reporting-block boundaries — those are reporting labels, not new portfolios. The final window starts independently in cash and inherits no development position.

```python
ledger   = portfolio.run_baseline(plan, prices, calendar=calendar, cost_rate=0.0010)
ledgers  = portfolio.run_cost_scenarios(plan, prices, calendar=calendar)   # 0, 5, 10, 25 bps
combined = portfolio.aligned_interval_returns(list(ledgers.values()))
```

`run_baseline` selects the plan's own tickers from the price table and hands the schedule to `run_ledger`; it adds no accounting of its own. `run_cost_scenarios` runs each predefined rate as an independent self-financing ledger over the same targets and boundaries, because a fee changes what the portfolio can afford to hold. `aligned_interval_returns` stacks several ledgers' monthly traces **after** checking they report the same months on the same sessions — comparability is verified, not assumed — and computes no metric.

### SPY reports monthly without trading monthly

SPY's `targets` table holds exactly one row: all of the portfolio in SPY at the first entry month. A repeated monthly SPY target would read as a rebalance instruction, which it is not.

Monthly comparability instead comes from a separate, read-only schedule. `spy_plan` makes the first entry month the only trading boundary and turns every later month into a `ReportingBoundary` at that month's first-session close. Each one opens an interval without a trade, a fee, or a target reset, so SPY's `interval_returns` carry the same entry months, entry sessions, and exit sessions as the monthly strategies while its `trades` table holds exactly two rows. Attribution is unchanged: the entry cost belongs to the first interval, no internal fee exists, the terminal liquidation fee belongs to the final interval, and the monthly returns still compound to `final_cash / initial_cash`. This was added as an optional second argument to `run_ledger`; omitting it reproduces STR-007's behavior exactly.

### Output schemas

| Table | Key | What it records |
|---|---|---|
| scores | entry_month, ticker | the ranking input: one finite score per candidate per month. Built from a feature table that must also carry `feature_asof`, `entry_session` and `execution_at` for the pinned-calendar cutoff check |
| ranking | strategy_id, entry_month, ticker | `score`, `rank` (1 is best), `selected` — the audit trail of how the targets were chosen |
| targets | strategy_id, ticker, entry_month | `weight >= 0`, all nine candidate rows including the zeros, summing to one for an invested portfolio, with the tie order documented above |

Ledger outputs are the engine's five tables, unchanged, keyed by `strategy_id` and `cost_rate`. Rows are sorted chronologically then by ticker for reading; the keys above are the data dictionary's.

### Synthetic reproduction

```
uv run --locked --offline pytest tests/unit/test_baselines.py -q
```

A hundred and nine offline tests drive the baselines on committed synthetic fixtures with independently derived expectations: the entry equation for nine and for three holdings, a complete-replacement chain of `V0 (1-c)^3 / (1+c)^3`, a flat SPY round trip of `V0 (1-c)/(1+c)`, a `+10%` single interval of `1.10 (1-c)/(1+c) - 1`, and an equal-weight drift boundary solved by hand from the rebalance equation for a stated buy/sell pattern whose self-consistency the test then checks. Ranking is tested against score vectors whose winners can be read off by eye, including a three-way tie across the selection boundary.

Both momentum entry points are exercised against the same cases, so their validation cannot drift apart: a cutoff a second before execution, a second either side of the approved instant, a January 1 holiday, and the July 3, 2017 early close — a session that both opened its month and closed at 13:00. A separate group shows that a defective, rewritten, or absent cohort outside the requested window leaves a run's targets, ranking, boundaries and terminal session bit-identical, while the same defect inside the window fails.

### Known limitations

- These are baselines, not findings. Nothing here computes a return statistic, and no claim about any strategy's performance or superiority follows from running it. Rank IC, Sharpe, information ratio, drawdown, and the report are STR-012's.
- Momentum ranks one fixed feature with no model, no tuning, and no alternative window. Ridge is STR-009's and experiment orchestration is STR-011's; neither is implemented.
- A monthly SPY reporting boundary carries the `mark` event type in `daily_nav`, like any other non-trading session. Which sessions were reporting boundaries is recoverable from `interval_returns.entry_session`, not from a distinct event type; no new event type was introduced, because nothing happened to the portfolio there.
- `aligned_interval_returns` checks that boundaries match. It cannot check that two runs used the same prices or the same initial cash beyond what the ledgers themselves record.
- The reserved 2018-2025 holdout is not evaluated. One synthetic fixture uses calendar dates in that window to show that an independently started portfolio begins in cash; its prices are synthetic and no real holdout price, return, or outcome is read anywhere in the suite.

## Primary Ridge candidates and alpha selection

[src/strata/models.py](src/strata/models.py) implements the `models.py` module contract: a training-only pipeline, monthly predictions, and the protocol's fixed candidate settings. It acquires no data, sets no portfolio cost, computes no portfolio metric, and selects nothing using a holdout outcome.

**No experiment has been run.** This is the procedure and its verification on synthetic inputs. A real development run needs STR-011's experiment register and accepted STR-004 inputs.

### One pipeline, three candidates

```python
Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha, fit_intercept=True))])
```

`build_pipeline(alpha)` returns a **new, unfitted** pipeline each time, so no state survives from one month's refit into the next. `ALPHA_GRID` is `(1.0, 10.0, 100.0)` and nothing here searches, tunes or extends it: an alpha outside the grid is refused by name. `model_id(alpha)` gives each candidate one unambiguous identity — `ridge_alpha_1`, `ridge_alpha_10`, `ridge_alpha_100` — and a predictions or IC row whose `model_id` does not name its own `alpha` is refused.

`PREDICTOR_COLUMNS` is STR-005's `FEATURE_NAMES`, taken rather than restated, so the six approved predictors and their order cannot drift from the feature definitions: `mom_12_skip1`, `mom_6_skip1`, `return_3m`, `return_1m`, `volatility_63`, `distance_high_252`. The response is `relative_label`. `raw_return` is never a fitting target, and a features table carrying any future-dependent column is refused by STR-005's own check rather than quietly trimmed.

### Training-only preprocessing

```python
fit = models.fit_month(features, labels, prediction_month="2010-01", alpha=10, experiment_id=...)
```

The eligible history is STR-006's, from `splits.training_split`: every month whose label was available **strictly** before this month's feature cutoff, whose own cutoff was earlier, whose entry month is earlier, whose features are finite and whose nine-ETF cohort is complete. This module does not restate that rule — it calls it and records the trace it returns. Nothing is imputed and no fold is shuffled.

The scaler is fitted on those observations alone, and the prediction cohort is *transformed* by it. `MonthlyFit` exposes `scaler_mean`, `scaler_scale`, `ridge_coefficients` and `ridge_intercept`, so a reviewer can read the preprocessing that produced a score rather than take it on trust.

`aligned_training_matrix(predictors, targets)` pairs X and y by their validated `(entry_month, ticker)` keys, never by row order: a key in one table and not the other is an error, not a row to drop, and a duplicated key is refused. Shuffling either table changes nothing; reassigning a label to a different ticker is a different dataset and is seen as one.

The prediction month's own label can never enter a fit. STR-006 excludes the prediction month from training and re-checks the admitted set, so the fit is **identical** whether or not that label has resolved — a property the tests assert directly, including with a deliberately poisoned prediction-month label.

### Auditable prediction records

`predictions` carries the data dictionary's fields: `model_id`, `ticker`, `entry_month`, `score`, `alpha`, `feature_asof`, `training_cutoff`, `latest_training_label_available_at`, `experiment_id`, plus `training_months` and `training_observations` as audit metadata. `feature_asof` and `training_cutoff` are the same instant here, and necessarily so: the refit happens at the prediction month's cutoff, and that instant is also what bounds the training set.

`validate_predictions` checks key uniqueness, that each candidate-month publishes exactly nine finite scores one per approved ETF, that each `model_id` names its own alpha, and that the nine rows of one candidate-month agree on their shared metadata — it describes one refit, so nine rows disagreeing about their own training cutoff is an error.

The `experiment_id` is an opaque label this module carries through. STR-011 registers experiments; STR-009 does not.

### Monthly rank information coefficient

`rank_ic(scores, labels)` returns `(ic, no_information)`. Both vectors become **average ranks**, so tied values share the mean of the ranks they span, and the Pearson correlation of those ranks is returned. Deviations are formed about each vector's own mean and summed with `math.fsum`, so perfectly increasing and perfectly reversed ranks give exactly `+1` and `-1`.

If either rank vector is constant the correlation is undefined. The protocol's answer is `IC = 0` with the month **flagged**, and that month stays in the candidate's monthly table and in its arithmetic mean. It is not dropped: a candidate that silently dropped its uninformative months would look better than it is, which a test demonstrates numerically. Nonfinite scores or labels are rejected rather than ranked.

`score_candidate(run, labels)` is the only place a realized label meets a prediction, and it happens after the predictions exist. Scores and labels align by `(ticker, entry_month)`; a month missing any of its nine labels is not scored, and nothing is imputed to make it scorable.

**A count is read, never rounded.** `observations`, `training_months` and `training_observations` must each be a finite, nonnegative, exactly integral number that survives conversion to an integer. `astype("int64")` truncates — it turns `9.75` into `9`, which would let a fractional count pass as a whole nine-ETF cohort, and `True` into `1` — so a fractional, negative, nonfinite, boolean, missing or non-numeric value is refused while the original is still visible. `9` and an exact `9.0` are the same count and both keep their value. A count of **eight** is valid evidence and is accepted: it is an exact integer, and it is the cohort-coverage rule that then reports it incomplete, not the constructor.

**An IC record is validated before any dtype is applied.** `typed_ic_table` applies the rules, so the public construction path and the validation path cannot disagree about what a legitimate record is. `no_information` must be a genuine boolean — a missing value, a number or a string is refused, not coerced, because `astype(bool)` would turn a missing value into `True` and hide the original. Every `ic` must be finite and lie in `[-1, 1]`, since a rank correlation outside that is fabricated or corrupted rather than a result. And when `no_information` is set, `ic` must be **exactly** zero: that pairing is the protocol's record of an undefined month, so a flagged non-zero IC is contradictory evidence and is refused rather than quietly rewritten to zero. A valid flagged zero is accepted and counts toward the mean.

### Fixed alpha selection

```python
runs      = [models.run_candidate(f, l, prediction_months=months, alpha=a, experiment_id=e)
             for a in models.ALPHA_GRID]
tables    = [models.score_candidate(run, labels) for run in runs]
selection = models.select_alpha(tables, required_months=months,
                                failures=pd.concat([r.failures for r in runs]))
```

`select_alpha` reads monthly IC tables and nothing else. It is not given a fitted model, a portfolio return, a fee, a Sharpe ratio or any holdout quantity, so none of those can influence it — and a test pins its parameter list to make that structural rather than a promise.

**The candidate grid is not configurable.** A selection is a comparison of all three approved candidates, so there is no argument for narrowing or substituting it: fewer than three withholds, and an alpha outside `ALPHA_GRID` is refused wherever it appears — in an IC table, in a failure record, or in a `model_id`. `required_months` stays configurable, because a synthetic fixture legitimately covers a few months rather than 96.

The rule, on unrounded means:

1. each candidate's arithmetic mean monthly IC over the required months, summed with `math.fsum` so the result is independent of month order;
2. the greatest of those means;
3. every candidate within `IC_TIE_TOLERANCE` (`1e-12`) of that **maximum** — each compared with the maximum itself, not pairwise with the others;
4. the largest alpha among those kept.

Selection is **withheld** unless all three candidates cover exactly the required months, without duplication, each month with a whole nine-ETF cohort, and no candidate-month failed. An incomplete candidate is never dropped to leave a winner. When it is withheld, `AlphaSelection.alpha` and `best_mean_ic` are `None`, `withheld_reasons` names each cause against its alpha — `missing_candidate`, `duplicate_candidate`, `incomplete_month_coverage`, `incomplete_cohort_coverage`, `failed_candidate_month` — and `candidates` is still returned with each mean that could be computed. A withheld decision leaves evidence, never nothing.

The summary and the reasons come from **one** derivation per candidate, so they cannot contradict each other: `complete` is true only when that candidate's own evidence raises none of those causes, and `failed_months` counts recorded failures even when the candidate reported no IC table at all — a candidate that failed is not the same as one that was never run, and the summary shows both facts. A test asserts the equivalence directly: every alpha named in a reason reports `complete=False`, and every alpha not named reports `complete=True`.

`development_schedule()` is the protocol's 96 consecutive months, January 2010 to December 2017. The four `splits.REPORTING_BLOCKS` partition them **for reporting only**: they are not training resets and not cross-validation folds, because each month refits on the whole eligible history before it, so a block boundary changes nothing about the expanding window.

### Failures are recorded, never skipped

`run_candidate` refits one candidate at each requested month. A month whose contracts fail is recorded in `failures` with its stage (`training_split` or `fit`), the precise contract rule, and the detail — and it publishes **no** prediction, because a manufactured score is worse than a recorded failure. The pass continues, so one bad month neither hides the rest nor quietly disappears. Only invalid-input errors are captured; anything else propagates, because an unexpected exception is a defect to fix rather than a research result to record.

`CandidateRun.trace` stacks STR-006's eligibility record for every month attempted, a failed month included where one can still be built, so the expanding window stays auditable month by month.

### Output schemas

| Table | Key | What it records |
|---|---|---|
| `predictions` | model_id, ticker, entry_month | `score`, `alpha`, the cutoffs, the training extent, `experiment_id` |
| monthly IC | model_id, entry_month | `ic`, `no_information`, `observations`, `alpha`, `experiment_id` |
| failures | model_id, entry_month, stage | `rule`, `detail`, `alpha`, `experiment_id` |
| candidate summary | model_id | months requested and scored, `mean_ic`, `complete`, `within_tie_tolerance`, `selected` |

`typed_predictions`, `typed_ic_table` and `typed_failures` build them. `typed_ic_table` is public because selection reads IC tables and nothing else, so stating a table outright is how the selection rule is tested — and reviewed — on its own.

### Synthetic reproduction

```
uv run --locked --offline pytest tests/unit/test_models.py -q
```

A hundred and forty-one offline tests. The fitted scaler statistics are checked against exact `Fraction` arithmetic over the fixture's own integer ladder: at the January 2010 cutoff the eligible history is two complete cohorts, so every feature column holds the integers 1..18 and the scaler's mean and population standard deviation must be those of 1..18 — `19/2` and `sqrt(323/12)`, matched to the last bit. The rank IC is checked against rank vectors written out by hand and correlated with a formula spelled out in the test. The selection rule is exercised on monthly IC tables stated outright, including an exact tie, a difference of `5e-13`, and one of `2e-12`, with each case's premise asserted before its outcome.

### Numerical tolerances and limitations

- `IC_TIE_TOLERANCE` is `1e-12`, applied to unrounded means. `REPRODUCIBILITY_TOLERANCE` is `1e-12`: the Ridge solve is a deterministic dense factorization, so repeated execution on identical inputs agrees exactly in practice on one build, and the tests assert exact equality of scores. The declared tolerance is the contract, not a measured error, and it is not a claim of bitwise equality across BLAS or platform combinations.
- The scaler reports the **population** standard deviation (`ddof=0`), which is scikit-learn's definition and not the sample standard deviation used elsewhere in the protocol for volatility.
- **Nothing after December 2017 is reachable through this module.** The boundary is `DEVELOPMENT_LAST_PREDICTION_MONTH`, the end of the *development period* — not the start of the named holdout. Refusing only January 2018 to December 2025 would not be enough: a later prediction month such as January 2026 lies outside that window, yet its expanding training history reaches back into the protected period and would fit on those labels. `refuse_post_development_months` is the single guard behind every public entry point that fits, predicts, scores, selects, or builds one of this module's tables — `fit_month`, `run_candidate`, `validate_predictions`, `score_candidate`, `mean_ic`, `select_alpha`, `typed_predictions`, `typed_ic_table` and `typed_failures`. There is deliberately no override: no flag, no keyword, no environment variable. The diagnostic distinguishes a month inside the named holdout from one beyond it, because they are different facts. There is no lower bound, so a pre-2010 prediction month stays available for exercising chronological training on synthetic fixtures. This is **not** the final-evaluation gate and does not stand in for it: an authorized final run is implemented under STR-013's freeze manifest and STR-014's explicit mode and owner authorization, reaching the protected period through that ticket's own guarded entry point rather than by relaxing this one.
- The monthly rank IC lives here because it is the selection criterion. STR-012 owns the mandatory reporting metrics and should reuse this definition rather than restate it; Sharpe, CAGR, information ratio and drawdown are not implemented.
- No random forest, momentum-only ablation, additional alpha, new feature, feature selection, random cross-validation, experiment registration, freeze logic or final evaluation is implemented. Those are STR-010 through STR-016.
- The reserved holdout has not been evaluated, and no development candidate experiment has been run.

## Explicit data acquisition

Acquisition is a separate, explicitly invoked operation: no import or computation reaches a provider, and the offline test suite never touches the network.

```
uv run --locked python -m strata acquire                      # download and freeze a snapshot
uv run --locked --offline python -m strata verify <snapshot>  # check hashes and contracts offline
uv run --locked --offline python -m strata inspect-actions <snapshot> --ticker XLF
```

`acquire` downloads prices and corporate actions through the explicit yfinance adapter (`auto_adjust=False`, `actions=True`, `repair=False`, `back_adjust=False`, every option stated and recorded), downloads the Kenneth French daily factor archive with the standard library, converts published RF percentages to decimal returns, normalizes to the STR-003 contracts, validates, and writes an immutable snapshot under `data/snapshots/<snapshot_id>/`:

```
manifest.json                          schema, sources, options, versions, hashes, coverage, validation
raw/prices_provider.parquet            the exact provider-returned table
raw/risk_free_source.zip               the original source payload bytes
normalized/daily_prices.parquet        the daily_prices contract table
normalized/daily_rf.parquet            the daily_rf contract table
normalized/calendar.parquet            the pinned XNYS calendar
```

A snapshot is never overwritten: a repeat acquisition records a new vintage. Payloads are staged, hashed, bound into the identity, and only then published atomically under the derived `snapshot_id`.

### Snapshot identity and integrity (format 2)

Identity and integrity are derived in one strictly linear pass, so nothing depends on anything computed after it:

1. **Payload digests** — each stored payload is digested: the original risk-free bytes directly, and each table through a canonical CSV rendering. The two normalized digests exclude only the `snapshot_id` column, which is the one column whose value derives from these digests; every other column, and so every observation, is bound.
2. **`content_digest`** — a digest of the canonical JSON of those per-payload digests.
3. **`snapshot_id`** — `<retrieval instant>-v2-<16 hex>`, where the hex is a prefix of `identity_digest`, itself a digest of the format version, the retrieval instant, the source provenance (library, version, every provider option, source URL and column, request parameters, calendar identity) and `content_digest`. Two acquisitions whose retrieval metadata matches but whose contents differ therefore cannot share an identity.
4. **`manifest_digest`** — a digest of the entire manifest except itself. Because the `files` block is inside it, every recorded SHA-256 **and byte size** is protected.

`verify` checks these in order: manifest digest, then each file's SHA-256 and size, then each normalized table's embedded `snapshot_id`, then the payload digests recomputed from the stored files, then the identity re-derived from provenance plus content. Each layer catches a different edit: changing a payload fails the file hash; changing a payload and its checksum record fails the manifest digest; doing both and re-digesting the manifest fails the content and identity digests, because the contents no longer yield the stored `snapshot_id`.

The `snapshot_id` column is the one stored value the content digests cannot bind, since excluding it is what keeps the derivation non-circular. It is therefore checked directly: every normalized table must embed exactly the manifest's `snapshot_id`, so re-tagging rows is rejected even when the file checksums and the manifest digest have both been recomputed to match.

This is reliable content binding and tamper detection, **not authentication**. An actor able to rewrite the whole directory — payloads, manifest and directory name together — can still produce a self-consistent snapshot. The digests are reproducible for a fixed environment, which is the standard `docs/architecture.md` declares, not a claim of stability across arbitrary pandas versions.

**Backward compatibility.** Snapshots written before this scheme have no `snapshot_format` field and an id of the form `<instant>-<12 hex>`; they are treated as format 1. They remain readable and are still checked against their recorded file hashes and their legacy body digest, and verification never rewrites them — but their identity does not bind payload contents, and their legacy digest never covered the recorded checksums, so a format 1 snapshot cannot be trusted to detect a payload edit whose checksum record was updated to match. Re-acquire to obtain a content-bound snapshot, or pass `--require-content-binding` to reject format 1 outright.

### Rejected attempts

Acquisition evidence is preserved before anything can discard it. The provider table and the original source bytes are captured first; the archive is not even probed during the fetch, so a malformed payload still survives. If parsing, normalization, or validation then fails, the attempt is still frozen with that raw evidence plus a structured `failure` record naming the stage, the exception category, the violated rules, and the offending keys. `outcome` is `accepted` or `rejected`, and the three stages are kept distinct:

| Stage | Meaning | Normalized tables |
|---|---|---|
| `acquisition` | the download itself failed or returned nothing | absent |
| `source_schema` | the payload could not be parsed or normalized | absent |
| `normalized_validation` | normalization succeeded; the data contracts rejected the result | present |

A rejected attempt never fabricates a normalized table: its missing tables are absent from disk, absent from the manifest's `files`, and `None` when reopened, with `validation.status` recorded as `not_evaluated`. Rejected attempts get the same content-bound identity and verify offline like any other, and they never overwrite an existing vintage.

Expected schema, decoding, conversion, and parsing failures all raise a named rule so the recorded failure is actionable — `provider_rf.nonnumeric_value` for an unparseable rate, `provider_rf.unreadable_encoding` for a payload that is not valid UTF-8 (never decoded with replacement characters, which would silently corrupt observations), `provider_rf.invalid_session_date`, `provider_rf.unexpected_schema`, `provider_prices.unexpected_schema`. A broad `except Exception` at the acquisition boundary is the safety net so an unforeseen parse error still preserves the payloads already in hand; `KeyboardInterrupt` and `SystemExit` are not subclasses of `Exception` and so always propagate rather than being recorded as a provider failure.

When no payload was acquired at all — a transport timeout, or an empty provider response — the attempt is **manifest-only**: `files` is empty, and verification accepts that state for a rejected attempt while still checking its identity, manifest integrity, provenance, and structured failure record. An accepted snapshot may never be manifest-only.

### Accepted means fully validated

`accepted` is an invariant, enforced independently at both boundaries rather than trusted from the manifest:

- **Writing** — an accepted snapshot must carry normalized prices, normalized RF, and the calendar. A caller that supplies partial inputs without declaring a failure gets an actionable `snapshot.incomplete_accepted` error, and nothing is published.
- **Reopening** — every format 2 manifest must declare an explicit `outcome` of `accepted` or `rejected`; a missing, null, empty, or unrecognized value is rejected (`snapshot.missing_outcome`, `snapshot.invalid_outcome`) before any file-level check, so the failure is attributable to the outcome contract rather than an incidental checksum error. `verify_snapshot` then rejects any accepted manifest whose `validation.status` is not `accepted`, which carries a failure record, which omits a required normalized dataset from `files`, or which reports no observed coverage. `open_snapshot` additionally rejects an accepted snapshot that does not actually yield all three tables.

  Because the outcome is mandatory, it is also the only thing that can speak for a format 2 snapshot's status: `Snapshot.status` reads `outcome` directly. The legacy `validation.status` fallback applies to format 1 alone, which predates the field. Without that restriction, stripping `outcome` and `failure` from a raw-only rejected attempt and rewriting its validation status would have presented it as accepted with no normalized data.

There is no bypass: incomplete data is either an explicit rejection with a failure record, or an error. Rejected attempts may legitimately be incomplete, precisely because their failure state is explicit.

### Data use

Snapshots hold vendor data and are never committed: `/data/` is gitignored. Yahoo Finance data reached through `yfinance` is unofficial and intended for personal research use, not redistribution. The Kenneth French daily factor file carries the notice `Copyright 2026 Eugene F. Fama and Kenneth R. French`, and its data library page states no explicit permitted-use, redistribution, or citation terms. Treat both as local research inputs, cite the sources in any write-up, and confirm the current terms before publishing any derived dataset.

## Input data contracts

[src/strata/data.py](src/strata/data.py) implements the STR-003 input validation half of the `data.py` module contract. Acquisition and snapshot I/O belong to STR-004.

- `build_session_calendar(start, end)` builds the pinned XNYS session table (session date, UTC open/close instants, calendar name and version) from the locally bundled `exchange_calendars` schedules. Expected sessions always come from this calendar, never from whichever vendor rows exist, so a missing vendor record can never be mistaken for a market holiday. `PINNED_CALENDAR_VERSION` is asserted against the installed library, so a calendar upgrade fails loudly instead of silently moving sessions or close times.
- `validate_daily_prices(frame, calendar=..., window=..., expected_tickers=...)` and `validate_daily_rf(frame, calendar=..., window=...)` validate schema, dtypes, key uniqueness, finiteness, positivity, corporate-action metadata, decimal risk-free units, source missing-value sentinels, session membership, and declared coverage. They return the caller's table unchanged, or raise `DataContractError` listing every violated `table.rule` with the offending keys. Nothing is filled, dropped, deduplicated, or reordered.
- `CoverageWindow(required_start, required_end, warmup_end=None)` declares expected coverage. Absences inside the declared warm-up window are reported as warm-up gaps; absences inside the required evaluation window are errors. Warm-up incompleteness is never resolved by imputation.
- Session dates are timezone-naive exchange-local calendar labels; event timestamps are timezone-aware UTC instants. `feature_cutoff_at(session)` returns the protocol's 18:00 America/New_York cutoff instant.

`inspect_corporate_actions` reports unusual distributions, splits, and raw/adjusted divergences for human inspection before a snapshot is accepted for research; it never repairs, excludes, or re-dates an observation.

Committed synthetic fixtures and provider mocks, with their construction rules, deviations, and expected violated rules, are documented in [tests/fixtures/README.md](tests/fixtures/README.md). They contain no vendor data and require no network access.
