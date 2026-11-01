# Strata

Strata is a university AI research project studying price-based cross-sectional factor investing. It asks whether combining momentum and risk signals improves out-of-sample sector-ETF rankings and net risk-adjusted portfolio performance relative to momentum alone.

The MVP is an offline Python research pipeline for nine established US sector ETFs with monthly decisions. It does not study fundamental value or quality factors, and positive backtest returns do not establish a robust investment strategy.

## Status

STR-000 received conditional design approval. STR-001 incorporates the requested revisions and has received preliminary review; this branch is being submitted for independent review before any merge. STR-002's proposed scope is acceptable to the owner, but implementation requires STR-001 to pass review and be merged, followed by explicit authorization for Claude on a separate feature branch. No application is implemented, no final holdout has been evaluated, and no merge is authorized by these documents.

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
- [STR-002: proposed Claude scaffold ticket](docs/tickets/STR-002.md)

[AGENTS.md](AGENTS.md) defines shared authority and engineering rules. [CLAUDE.md](CLAUDE.md) defines the application implementer's workflow. Codex owns architecture documentation and independent implementation review; Claude Code owns STR-002 onward application implementation. The owner approves scope, research decisions, and merges.

## Reproduction

Installation and execution commands will be supplied by STR-002 and STR-011 after review. No scaffold commands or results are claimed here. Data snapshots and generated artifacts will be local and ignored by Git; committed synthetic fixtures will support offline verification.
