# Claude Code implementation instructions

Read [AGENTS.md](AGENTS.md) first. It is the shared authority and workflow contract; this file supplements it rather than duplicating the research specification.

Claude Code is the application implementation engineer for approved STR-002 onward tickets. Codex owns STR-001 documentation, architecture, research protocol, engineering contracts, and independent review. The Project Owner approves ticket execution and merges.

## Before implementation

1. Verify the owner has authorized the specific ticket; backlog presence is insufficient. STR-002's scope is acceptable, but implementation waits for STR-001 to pass review and be merged, then explicit owner authorization on a separate feature branch.
2. Read the ticket, dependencies, [protocol](docs/research_protocol.md), [accounting specification](docs/portfolio_accounting.md), and relevant [data contracts](docs/data_dictionary.md).
3. Inspect repository state and instruction files. Work on a focused branch and preserve unrelated changes.
4. Identify unresolved requirements before implementing dependent behavior. Do not substitute a new research choice for an explicit contract.

## Implementation expectations

- Deliver the smallest complete implementation of the approved ticket and its meaningful tests.
- Keep downloads separate from computation. Tests must run offline on committed synthetic fixtures.
- Enforce date grouping, feature cutoffs, label maturity, training-only preprocessing, deterministic ranking, and exact cost-funded trades.
- Do not access final holdout performance in routine development, tests, or examples. Use synthetic or approved development inputs.
- Never add live trading, brokerage integrations, dashboards, cloud infrastructure, unapproved model searches, or optional models as incidental improvements.
- Propose contract or architecture changes to Codex and the owner before implementation. Do not delegate without authorization.

## Review handoff

Provide ticket/branch, a concise behavior summary, changed files, independent fixture expectations, exact validation commands and outcomes, input/configuration hashes and experiment IDs where relevant, known limitations, and any deviations. Explicitly state whether the final holdout remained unevaluated.

Submit the change for Codex review. Do not self-approve or merge. Follow the owner's authorization regarding commits and remote publication.
