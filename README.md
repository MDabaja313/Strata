# Strata

Strata is a university AI research project studying price-based cross-sectional factor investing. It asks whether combining momentum and risk signals improves out-of-sample sector-ETF rankings and net risk-adjusted portfolio performance relative to momentum alone.

The MVP is an offline Python research pipeline for nine established US sector ETFs with monthly decisions. It does not study fundamental value or quality factors, and positive backtest returns do not establish a robust investment strategy.

## Status

STR-000 received conditional design approval. STR-001 and STR-002 passed review and are merged into `main`. STR-003 is implemented on a dedicated feature branch under explicit owner authorization and awaits Codex's independent review and owner-approved merge.

STR-003 adds offline input validation only: schemas, the pinned XNYS calendar contract, risk-free-rate validation, and committed synthetic fixtures. No data download, factor, model, or backtest logic is implemented, and no final holdout has been evaluated.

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

Data download, factor/label computation, model fitting, and backtesting commands are not implemented yet. Data snapshots and generated artifacts will be local and ignored by Git; committed synthetic fixtures support offline verification.

## Input data contracts

[src/strata/data.py](src/strata/data.py) implements the STR-003 input validation half of the `data.py` module contract. Acquisition and snapshot I/O belong to STR-004.

- `build_session_calendar(start, end)` builds the pinned XNYS session table (session date, UTC open/close instants, calendar name and version) from the locally bundled `exchange_calendars` schedules. Expected sessions always come from this calendar, never from whichever vendor rows exist, so a missing vendor record can never be mistaken for a market holiday. `PINNED_CALENDAR_VERSION` is asserted against the installed library, so a calendar upgrade fails loudly instead of silently moving sessions or close times.
- `validate_daily_prices(frame, calendar=..., window=..., expected_tickers=...)` and `validate_daily_rf(frame, calendar=..., window=...)` validate schema, dtypes, key uniqueness, finiteness, positivity, corporate-action metadata, decimal risk-free units, source missing-value sentinels, session membership, and declared coverage. They return the caller's table unchanged, or raise `DataContractError` listing every violated `table.rule` with the offending keys. Nothing is filled, dropped, deduplicated, or reordered.
- `CoverageWindow(required_start, required_end, warmup_end=None)` declares expected coverage. Absences inside the declared warm-up window are reported as warm-up gaps; absences inside the required evaluation window are errors. Warm-up incompleteness is never resolved by imputation.
- Session dates are timezone-naive exchange-local calendar labels; event timestamps are timezone-aware UTC instants. `feature_cutoff_at(session)` returns the protocol's 18:00 America/New_York cutoff instant.

Committed synthetic fixtures and their construction rules, deviations, and expected violated rules are documented in [tests/fixtures/README.md](tests/fixtures/README.md). They contain no vendor data and require no network access.
