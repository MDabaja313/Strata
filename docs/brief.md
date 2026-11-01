# Project brief

## Purpose and research question

Strata is a price-based cross-sectional factor investing study for a university Artificial Intelligence course. On a fixed universe of nine established US sector ETFs, does combining price-derived momentum and risk signals improve next-period rankings and net portfolio Sharpe relative to a single momentum signal?

The primary model is standardized Ridge regression. The primary baseline ranks by longer momentum, excluding the latest month. Both form the same equal-weight top-three portfolio on the same dates with identical costs. Equal-weight nine-ETF exposure and SPY buy-and-hold provide context.

The two prespecified primary comparisons are mean monthly rank-IC difference and annualized net Sharpe difference, Ridge minus momentum, on the final 2018-2025 entry cohorts. These are descriptive out-of-sample comparisons, not promises of statistical certainty, causal inference, or deployable alpha. A null, negative, or inconclusive finding is an acceptable academic outcome.

## Mandatory academic MVP

- Validated, frozen price and risk-free input snapshots with provenance and explicit adjusted-price assumptions.
- Six defined price-derived factors and execution-aligned labels with verified timestamps.
- Chronological expanding-window evaluation and training-only preprocessing.
- Momentum, equal-weight nine-ETF, and SPY baselines.
- Ridge with the predefined three-value alpha selection process.
- Exact self-financing portfolio accounting, costs, initial entry, and final liquidation.
- Deterministic offline runs, experimental logging, input/code/configuration provenance, and synthetic correctness tests.
- Gross/net results, ranking and risk-adjusted metrics, cost sensitivities, basic equity/drawdown figures, limitations, and a reproducible academic report.
- Independent audit, owner-approved freeze, and separately authorized final evaluation.

## Optional enhancements

Random forest (STR-010), momentum-only Ridge ablation (STR-015), and paired block-bootstrap uncertainty analysis (STR-016) are optional. They must not delay the validated baseline/Ridge pipeline. None is authorized by being listed here. Any intended confirmatory optional analysis must be approved and frozen before final holdout results are opened; additions afterward are exploratory.

## Out of scope

Fundamental value/quality factors, historical holdings reconstruction, individual-stock selection, macroeconomic predictors, live trading, brokerage integration, tactical cash, shorting, leverage, dashboards, cloud infrastructure, and optimization platforms are excluded. A later proposal may address them separately.

## Academic completion

Completion means the frozen method can be reproduced and audited, the temporal/accounting tests pass, all required comparisons are reported without selective omission, and limitations support appropriately narrow conclusions. It does not require a profitable or superior ML strategy.

The owner approves research decisions and merges. Codex owns architecture and independent review; Claude Code implements approved application tickets. See [milestone gates](validation.md) and [backlog](tickets/README.md).
