# Technical and methodological risks

| Risk | Consequence | Control / residual limitation |
|---|---|---|
| Only nine correlated assets | Thousands of panel rows exaggerate independent information | Group by month; emphasize roughly monthly independent opportunity count; 96 final intervals do not guarantee power |
| Historical universe chosen retrospectively | Selection and survivorship limitations | Fix original-nine rule before results; do not claim a survivor-free investable-universe reconstruction |
| Sector classifications change | Same ticker represents different economic exposure over time | Document 2016/2018 changes and fund distributions; nine tickers are not today's full sector set |
| Retrospective adjusted prices | Revised history or incorrect corporate-action adjustments | Freeze raw/adjusted/action snapshots; inspect discontinuities; ratios do not establish point-in-time vendor availability |
| Unofficial data service | Missing or changed data, rate limits | Explicit acquisition, immutable snapshots, fail closed; any provider change requires reviewed semantics and provenance |
| Temporal leakage | Overstated predictive ability | Timestamp eligibility, complete monthly groups, training-only transforms, independent tests and review |
| Incorrect costs or weight drift | Unfunded trades inflate NAV | Exact post-cost solve; drifted holdings; independent entry/rebalance/exit fixtures |
| Simplified fills/reinvestment | Results exceed realizable execution | Next-session close assumption, predefined cost sensitivities, adjusted total-return approximation; no capacity claim |
| Concentration and broad market exposure | Apparent ML gain can reflect a few sector bets | Common top-three rule; equal-weight/SPY context, volatility/drawdown, annual cohort results |
| Regime shifts and nonstationarity | Historical average fails elsewhere | Long chronological windows, narrow conclusions; no claim of universal persistence |
| Repeated model/research selection | Holdout loses independence | Small fixed alpha grid, log all attempts, preserve holdout, freeze and disclose any prior access |
| Historical RF revisions/conventions | Sharpe changes with evaluation input vintage | Freeze source and units; compound aligned dates; RF is not a trading feature |
| Monthly annualization / limited sample | Conventional metrics may be noisy or biased under dependence | State formulas and sample size; optional block bootstrap is conditional and not a cure |
| Implementation review shares the same specification | Both agents can miss a flawed assumption | Owner approves research choices; Codex independently checks equations and fixtures; document residual limitations |
| Optional work consumes course time | Complete validated MVP never finishes | Prioritize mandatory pipeline; forest, ablation, and bootstrap remain optional |

## Open decisions and bounded uncertainties

- STR-001 documents await owner review; STR-002 execution is not yet authorized. Later commits, publication, and merges remain separately controlled.
- Python/tool availability and exact compatible dependency versions are verified in STR-002. During STR-001, `python` was not available by that command name; no environment was installed. This does not establish that no interpreter exists elsewhere.
- Provider coverage, corporate-action integrity (including unusual distributions), RF date coverage, and data-use terms must be verified in STR-004 before accepting a snapshot. The long date range is a requirement, not a claim that it has already been obtained.
- Optional STR-010/015/016 inclusion is undecided. Mandatory reporting is descriptive; do not imply statistical certainty when uncertainty analysis is omitted.
- Selected Ridge alpha remains unknown until authorized development evaluation. It must be derived by the fixed rule, not chosen in this document.

These uncertainties do not require changing the mandatory design now. If input validation or dependency compatibility invalidates a contract, Claude reports it for Codex/owner resolution rather than silently changing dates, sources, methods, or metrics.
