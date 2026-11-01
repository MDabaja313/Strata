# ADR-001: bounded price-based ETF research system

Date: 2026-11-01 (America/New_York)

Status: STR-000 direction conditionally approved by owner; revised STR-001 documentation submitted for review. This record does not authorize STR-002 execution or a final run.

## Context and decision

The course project needs a complete, reproducible AI research comparison rather than a trading platform. Use the original nine sector ETFs, monthly decisions, six price-derived momentum/risk factors, standardized Ridge as primary model, and momentum/equal-weight/SPY comparisons.

Use prior month-end information, execute at next month's first-session close, and label through the following first-session close. Refit monthly using only matured labels. For January 2010 entry, November 2009 is the latest eligible label cohort; December 2009 is unresolved at the December 31 cutoff.

Use exact self-financing post-cost target holdings, drifted pre-trade values, actual bought/sold notional, cost-funded entry, and terminal sale to cash. Benchmarks share boundaries and per-dollar costs; SPY remains buy-and-hold.

Separate mandatory baseline/Ridge/data/accounting/reproduction work from optional forest, ablation, and bootstrap analyses. Preserve development 2010-2017, final 2018-2025 entry cohorts, the three-value Ridge alpha grid, experimental logging, and an owner-authorized freeze/final gate. Final results are descriptive evidence with acknowledged limits; later outcome-driven analyses are exploratory.

Codex owns STR-001, architecture, protocol, contracts, and independent review. Claude implements approved STR-002 onward application tickets. The owner approves scope, research decisions, and merges.

## Alternatives and consequences

- Adding later sector funds shortens common history; keep them excluded and acknowledge evolving exposures and universe-selection limitations.
- Using same-close features/trades obscures information availability; accept next-session execution and matching labels instead.
- Charging fees on hypothetical pre-cost target changes can violate funding constraints; accept a small scalar solve for exact accounting.
- Adding fundamentals requires point-in-time holdings and statements; limit claims to price-based cross-sectional signals.
- Random search, large model families, and early holdout access increase selection risk; retain one primary model and bounded development selection.
- Complex deployment infrastructure does not answer the research question; use a local package and static report.

The complete specifications in the protocol and accounting document take precedence over this abbreviated rationale. Material revisions require a new or superseding decision record with owner approval and Codex review.
