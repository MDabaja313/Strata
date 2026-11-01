# MVP architecture

## Scope and dependency direction

One offline Python package, explicit input/output tables, and a small command-line interface. The mandatory path is validated snapshots -> factors/labels -> eligible training -> Ridge or baseline scores -> target weights -> self-financing accounting -> reproducible report. No server, database, dashboard, cloud services, brokerage, or optimization framework.

```text
Explicit acquisition -> frozen snapshots + manifests
                               |
                         data validation
                               |
                        features / labels
                               |
                date groups + label-eligibility masks
                               |
                  monthly fit / predict or baseline
                               |
                     scores -> target weights
                               |
                daily marks / funded trades / costs
                               |
                   metrics -> tables / figures / report
```

## Module contracts

| Module | Owns | Must not do |
|---|---|---|
| data.py | Explicit acquisition adapters, schema/calendar validation, snapshot I/O | Silently refresh or repair inputs during computation |
| features.py | Six backward-looking features; separate forward label construction | Fit scalers, impute, select features, or join future prices into predictors |
| splits.py | Decision-month groups and label-availability masks | Randomly split ETF rows or infer eligibility from row positions |
| models.py | Training-only pipeline, monthly predictions, fixed candidate settings | Acquire data, set portfolio costs, or select using holdout outcomes |
| portfolio.py | Score ranking, targets, drift, self-financing trades, NAV ledger | Refit models or normalize targets using future returns |
| metrics.py | Frozen metric definitions and explicit undefined results | Choose a model or silently omit unsuccessful months |
| experiment.py | Orchestration, experiment register, manifests, evaluation-mode gate | Override contracts or trigger final evaluation by default |
| cli.py | Small explicit user commands and validation errors | Embed research logic or start network access on import |

The contracts are responsibilities, not requirements to create empty modules immediately. STR-002 scaffolds only the approved minimal package. Add modules in their tickets. Prefer functions and small immutable configuration records; do not introduce class hierarchies or a plugin system.

Model fitting receives only eligible X/y and prediction features. Realized prediction-period labels are attached downstream for scoring. Portfolio computation consumes scores, execution dates, and daily adjusted returns independently of the model. Keep observations keyed explicitly; do not rely on row order.

## Intended structure

```text
README.md, AGENTS.md, CLAUDE.md
pyproject.toml, uv.lock                 # introduced by STR-002
configs/mvp.toml                       # executable config introduced by STR-011
docs/{brief,research_protocol,portfolio_accounting,architecture,
      data_dictionary,validation,risks}.md
docs/decisions/, docs/tickets/
src/strata/{data,features,splits,models,portfolio,metrics,experiment,cli}.py
tests/{fixtures,unit,integration}/
data/                                  # ignored local frozen snapshots
artifacts/                             # ignored generated experiments
```

STR-001 creates documentation only. Proposed paths are not claims of implemented files. Commit synthetic fixtures and document data acquisition; do not commit vendor datasets, credentials, caches, or generated runs. Snapshot sharing depends on applicable source terms.

## Technology and tradeoffs

- Python 3.12 and uv with a reviewed lockfile: conservative, reproducible dependency resolution; record OS/platform too. STR-002 verifies interpreter availability rather than assuming the host is configured.
- NumPy and pandas: sufficient for a few thousand observations; explicit dates, keys, and finite-value validation prevent ambiguous alignment.
- scikit-learn: StandardScaler/Ridge Pipeline and an optional forest without a deep-learning framework. Rank IC can use pandas average ranks and NumPy correlation rather than importing an undeclared transitive dependency.
- yfinance, only in the acquisition adapter: accessible but unofficial, mutable, and not guaranteed available. Snapshot integrity and provenance cannot establish historical publication times.
- Kenneth French daily RF via an explicit downloader: one additional evaluation input; freeze bytes, convert percent units, and validate dates/sentinels.
- exchange_calendars, pinned, XNYS schedule: establishes expected sessions and close times rather than treating missing vendor days as holidays. Validate relevant historical dates independently in fixtures.
- PyArrow/Parquet: typed local tables with efficient persistence; a dependency cost accepted for reliable schema handling.
- TOML configuration using Python's standard library; JSON manifests; SHA-256 input hashes. No configuration framework.
- Matplotlib static equity/drawdown figures and Markdown/CSV report: academically usable artifacts without a UI.
- pytest and Ruff: targeted semantic tests, lint, and formatting. No arbitrary coverage target and no tests that merely restate implementation code.
- Standard-library argparse CLI introduced when behavior exists; STR-002 does not need a no-op command or placeholder pipeline.

Exact dependency versions are chosen and locked in STR-002, subject to Python 3.12 compatibility. Optional forest/bootstrap use the same core numerical dependencies. Do not fetch a latest release during experiment execution.

## Reproducibility and modes

Acquisition and computation are separate commands. A normal development command permits only development dates and never silently invokes the final holdout. A final command requires explicit mode, approved freeze manifest, matching clean code/input/configuration hashes, and owner authorization recorded in the experiment metadata.

Every run records input snapshot IDs/hashes, calendar and schema versions, exact configuration, selected alpha, protocol version, code revision, dirty state (and patch hash for development), lock hash, interpreter/platform, seeds, start/end timestamps, status, and output hashes. A final run requires a clean reviewed revision; earlier development may be dirty but must be fully identified.

Numerical equality is within declared tolerances for a fixed environment, not a claim of bitwise equality across all BLAS/platform combinations. Fail on changed inputs, incomplete predictions, invalid data, or undefined mandatory choices; retain failure records. Never quietly shorten the evaluation window.
