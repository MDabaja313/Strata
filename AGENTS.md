# Strata shared engineering contract

## Authority and ownership

- The Project Owner approves scope, research decisions, ticket execution, and merges.
- Codex owns architecture, research protocol, engineering contracts, STR-001 documentation, and independent implementation review. Codex does not take over application implementation from Claude Code.
- Claude Code owns application implementation for approved STR-002 onward tickets, including implementation tests, validation, and review handoffs.
- ChatGPT is a research and project advisor. Advice becomes a project decision only through owner approval.
- Creating a backlog ticket is not permission to execute it. STR-001 documentation is authorized for commit and push on its dedicated branch for independent review. STR-002's scope is acceptable to the owner, but Claude may implement it only after STR-001 passes review and is merged, and the owner explicitly authorizes STR-002 on a separate feature branch. No feature work, final holdout execution, or merge is authorized by this contract.

## Sources of truth

Read the assigned ticket, its dependencies, the relevant data contracts, and the research protocol before work. The owner's explicit instructions take precedence. AGENTS.md governs shared workflow; CLAUDE.md adds implementer instructions. Neither file may silently override the approved research protocol. Resolve contradictions before dependent implementation.

## Ticket discipline

- Use a focused `str-###-short-description` branch. Preserve unrelated user changes.
- Implement only an approved ticket's scope. Obtain approval for scope expansion; do not treat optional enhancements as required.
- Do not delegate to other agents without explicit owner authorization.
- Keep code small, typed at module boundaries, and testable. Prefer functions and explicit tables over frameworks and class hierarchies.
- Document changed contracts and behavior in the same reviewable change. Never hide business logic in notebooks.
- Do not merge. Commits and remote publication require the owner's authorization; branch creation alone is not blanket authorization for either.

## Research integrity

- The study concerns price-based cross-sectional signals, not fundamental factors or causal effects.
- Preserve the 2018-2025 final holdout. Ordinary development and CI must not calculate its model performance, rankings against realized labels, or selection metrics.
- Necessary data-integrity checks on holdout inputs are allowed; using holdout returns to redesign a strategy is not confirmatory development.
- Split by decision month, enforce label availability, and fit learned transformations only on eligible training data.
- Log all attempted model configurations, development results, failures, and exclusions. No unlogged searches or silent selection.
- A final run requires the STR-013 freeze and explicit owner authorization for STR-014. Later changes prompted by final results are exploratory and must be labeled as such.
- Changes to universe, factors, timing, label maturity, splits, portfolio construction, costs, primary metrics, model selection, or data semantics require owner approval and Codex review, with a decision record.

## Validation and handoff

Use synthetic offline fixtures for deterministic correctness checks. Never download data during tests. Test temporal eligibility and accounting with independently calculated expectations, not duplicated implementation formulas alone. Network acquisition is an explicit operation.

After STR-002 introduces the environment, the intended checks are locked dependency synchronization, Ruff lint and format checks, and pytest. Exact commands become binding only when implemented and documented. Do not claim checks that were not run.

Claude's handoff must identify ticket and branch, changed behavior/files, contracts affected, exact commands and results, experiment IDs where applicable, limitations, and deviations. Codex independently reviews temporal correctness, self-financing accounting, scope, and research integrity; green tests do not replace review. The owner decides whether to merge.
