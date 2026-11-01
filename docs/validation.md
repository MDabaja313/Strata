# Validation and acceptance gates

STR-001 verifies design consistency only. Application tests below are future Claude implementation requirements, not tests claimed to exist or pass today. Use independent arithmetic and synthetic fixtures rather than downloading real data in CI.

| Milestone | Mandatory tickets | Acceptance gate |
|---|---|---|
| M0 design | STR-001 | Owner reviews protocol, exact accounting, roles, priorities, and STR-002 scope; links and worked examples are consistent |
| M1 validated inputs | STR-002-004 | Locked environment; offline checks; schemas reject invalid data; frozen snapshots with source/options/hashes and complete expected sessions |
| M2 temporal correctness | STR-005-006 | Six factors match hand calculations; execution labels use correct boundaries; January 2010 cohort eligibility is explicit and tested; no future-dependent features or preprocessing |
| M3 baseline accounting | STR-007-008 | All worked self-financing fixtures pass; drift, entry/exit, daily event ordering, and benchmark treatments reconcile |
| M4 mandatory research pipeline | STR-009, STR-011-012 | Development-only Ridge selection, experiment log, reproducible outputs, mandatory metrics/report and cost sensitivities work end to end |
| M5 frozen final evaluation | STR-013-014 | Independent Codex audit and owner authorization precede final run; final report retains all comparisons, prior exposure, and limitations |

Optional STR-010/015/016 cannot block mandatory M4 or substitute for a missing mandatory gate. STR-013 may freeze an MVP without them. They cannot be smuggled into STR-014 after results are visible.

## Temporal and data test requirements

- Independently assert January 4/February 1, 2010 execution boundaries, December 31/January 29 feature cutoffs, and holiday/early-close behavior.
- At the January 2010 cutoff, include November 2009 labels and exclude December 2009/January 2010 labels; at the February cutoff, December becomes eligible but January remains excluded.
- Include all nine rows of eligible months or fail; never split a month by row count.
- Alter prices strictly after a feature cutoff and show earlier features, training preprocessing, and predictions are unchanged for a fixed source vintage. Expected forward labels may change.
- Reject missing sessions/tickers, duplicates, nonfinite/nonpositive prices, invalid RF units/sentinels, insufficient windows, and incomplete label cohorts. Exempt declared warm-up incompleteness from evaluated windows, not by imputation.
- Verify 63 returns need 64 closes and exact monthly skip conventions; no accidental 12-return versus 11-return substitution.
- Verify StandardScaler statistics equal eligible training statistics, with extreme future values unable to change them.

## Accounting test requirements

Implement fixtures A-E from [portfolio_accounting.md](portfolio_accounting.md), using independent expected cash/holding values. Cover zero-cost/no-trade roots, partial overlap, complete replacement, all fees funded internally, scale invariance, and invalid input rejection.

Verify execution-day returns accrue to old holdings; interval returns telescope to final cash; internal fees appear once; terminal liquidation is not followed by a new entry. Verify SPY has only two trade events, equal-weight rebalances after drift, and final holdout starts from cash rather than development positions. Show an execution fee can cause drawdown even on flat prices.

## Model, metrics, and reproduction test requirements

- Ridge candidates all use the same development months; exact predefined alpha grid and strongest-regularization tie rule; no performance-based grid expansion.
- Constant score/label vectors produce flagged IC=0; zero metric denominators produce unavailable results with reasons.
- Hand-worked return/NAV paths verify Sharpe, volatility, RF compounding, CAGR duration, information ratio, and event-path drawdown.
- Register experiments before fitting; preserve failures; changed input hashes fail deterministic re-execution. Reproduce a synthetic end-to-end result offline.
- Development defaults reject final mode/dates. Final mode rejects absent/mismatched freeze metadata. Test guards using synthetic dates/data without evaluating reserved real holdout performance.
- Compare selected development alpha and exact run inputs to the freeze; Codex reviews eligibility and accounting independently of Claude's green test suite.

No minimum return, Sharpe, or rank IC is an engineering acceptance criterion. Broader statistical confidence is not promised by the mandatory MVP.
