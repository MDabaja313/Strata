# Strata

Strata is a university AI research project studying price-based cross-sectional factor investing. It asks whether combining momentum and risk signals improves out-of-sample sector-ETF rankings and net risk-adjusted portfolio performance relative to momentum alone.

The MVP is an offline Python research pipeline for nine established US sector ETFs with monthly decisions. It does not study fundamental value or quality factors, and positive backtest returns do not establish a robust investment strategy.

## Status

STR-000 received conditional design approval. STR-001 incorporates the requested revisions, passed review, and is merged into `main`. STR-002 is implemented on a dedicated feature branch under explicit owner authorization and awaits Codex's independent review and owner-approved merge. STR-002 only scaffolds the Python package and offline development checks; no data download, factor, model, or backtest logic is implemented, and no final holdout has been evaluated.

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
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
```

Data download, factor/label computation, model fitting, and backtesting commands are not implemented yet. Data snapshots and generated artifacts will be local and ignored by Git; committed synthetic fixtures support offline verification.
