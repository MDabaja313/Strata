# Strata

Strata is a university AI research project studying price-based cross-sectional factor investing. It asks whether combining momentum and risk signals improves out-of-sample sector-ETF rankings and net risk-adjusted portfolio performance relative to momentum alone.

The MVP is an offline Python research pipeline for nine established US sector ETFs with monthly decisions. It does not study fundamental value or quality factors, and positive backtest returns do not establish a robust investment strategy.

## Status

STR-000 received conditional design approval. STR-001 through STR-004 passed review and are merged into `main`. STR-005 is implemented on a dedicated feature branch under explicit owner authorization and awaits Codex's independent review and owner-approved merge.

STR-005 adds the six backward-looking features and the separate execution-aligned labels. No model, portfolio, backtest, or metric logic is implemented, and no final holdout performance has been evaluated.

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

[src/strata/features.py](src/strata/features.py) implements the `features.py` module contract: the six fixed backward-looking features and, separately, forward label construction. It fits nothing, imputes nothing, selects nothing, and never joins future prices into predictors. Training eligibility and decision-month splits are STR-006.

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
