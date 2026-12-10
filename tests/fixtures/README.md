# STR-003 synthetic fixtures

Every file here is small, synthetic, committed, and offline. No fixture requires a
provider call, and none contains vendor data. Loaders live in
[tests/conftest.py](../conftest.py) and apply the contract dtypes from
`strata.data` without repairing values, so an invalid fixture reaches validation
exactly as committed.

## Shared price / risk-free window

Nine consecutive XNYS sessions spanning a month boundary, a market holiday, and an
early close:

| k | session | note |
|---|---|---|
| 0 | 2009-12-22 | declared warm-up |
| 1 | 2009-12-23 | declared warm-up; XLB distribution |
| 2 | 2009-12-24 | early close, 13:00 America/New_York |
| 3 | 2009-12-28 | 2009-12-25 (Christmas) is a holiday, not a missing record |
| 4 | 2009-12-29 | |
| 5 | 2009-12-30 | |
| 6 | 2009-12-31 | last December 2009 session; protocol feature cutoff date |
| 7 | 2010-01-04 | first January 2010 session; protocol entry date; XLE split |
| 8 | 2010-01-05 | |

Tests declare `CoverageWindow(required_start=2009-12-22, required_end=2010-01-05,
warmup_end=2009-12-23)`. Sessions `k = 0..1` are the declared warm-up window and
`k = 2..8` are the required evaluation window. That boundary is what separates
reported warm-up incompleteness from a rejected gap, and it is not a research
assumption: it is a per-call declaration supplied by the caller.

Tickers are the nine-ETF universe plus the SPY benchmark, so the full table is
10 x 9 = 90 rows.

## Price construction rules

Values are deterministic arithmetic ramps. STR-003 validates keys, types,
coverage, finiteness, positivity, and corporate-action metadata; it computes no
factor, so price *levels* carry no research meaning and were chosen only to be
plainly synthetic and auditable.

- `adjusted_close[ticker, k] = base[ticker] + 0.25 * k`
- `raw_close = round(adjusted_close * 1.05, 4)` — a constant stand-in for the
  cumulative distribution adjustment. The contract asserts no relationship between
  raw and adjusted close beyond finiteness and positivity.
- `base`: XLB 30, XLE 55, XLF 14, XLI 27, XLK 21, XLP 25, XLU 31, XLV 29, XLY 28,
  SPY 111.
- `dividend = 0.0` everywhere except XLB on 2009-12-23 (`0.42`).
- `split_ratio = 0.0` everywhere except XLE on 2010-01-04 (`2.0`).
  `0.0` is the yfinance convention for "no corporate action on this session" and is
  preserved rather than normalized; normalization is STR-004 work.
- `snapshot_id = "synthetic-str003-prices"` on every row.

| File | Deviation from `daily_prices_valid.csv` | Expected rule |
|---|---|---|
| `daily_prices_valid.csv` | none | passes unchanged |
| `daily_prices_duplicate_key.csv` | the `XLK, 2009-12-29` row is repeated verbatim | `daily_prices.unique_key` |
| `daily_prices_missing_required_session.csv` | `XLE, 2009-12-29` removed | `daily_prices.required_session_coverage` |
| `daily_prices_missing_ticker.csv` | all nine XLY rows removed | `daily_prices.expected_ticker_coverage` |
| `daily_prices_warmup_gap.csv` | `XLB` removed on 2009-12-22 and 2009-12-23 | passes; two reported warm-up gaps |
| `daily_prices_invalid_prices.csv` | `XLF` 2009-12-28 `raw_close = 0`; `XLI` 2009-12-30 `adjusted_close` blank; `XLP` 2009-12-31 `adjusted_close = -3` | `daily_prices.price_positive`, `daily_prices.price_finite` |
| `daily_prices_invalid_actions.csv` | `XLB` 2009-12-23 `dividend = -0.42`; `XLE` 2010-01-04 `split_ratio` blank | `daily_prices.corporate_action_nonnegative`, `daily_prices.corporate_action_finite` |
| `daily_prices_holiday_row.csv` | ten extra rows dated 2009-12-25 (Christmas) | `daily_prices.non_session_observation` |

Dtype and timezone violations cannot be expressed in CSV, so the tests build those
cases by retyping a column of the valid fixture. Each such mutation is explicit in
the test body.

## Risk-free rate construction rules

`rf_return` is a decimal daily return: `0.00001` (0.001% per session) on every
session except 2009-12-31, which is exactly `0.0`. A genuine zero rate is valid
input; a *missing* rate is not, and the two must never be conflated.
`snapshot_id = "synthetic-str003-rf"`.

| File | Deviation from `daily_rf_valid.csv` | Expected rule |
|---|---|---|
| `daily_rf_valid.csv` | none | passes unchanged |
| `daily_rf_duplicate_date.csv` | the 2009-12-30 row is repeated verbatim | `daily_rf.unique_key` |
| `daily_rf_sentinel.csv` | 2009-12-29 `-0.9999` (decimal form of the source sentinel), 2010-01-04 `-99.99` (published percent form) | `daily_rf.rf_missing_sentinel` |
| `daily_rf_percent_units.csv` | 2009-12-28 `0.02`, i.e. percent units left unconverted | `daily_rf.rf_decimal_units` |
| `daily_rf_invalid_values.csv` | 2009-12-30 blank, 2010-01-05 `-1.5` | `daily_rf.rf_finite`, `daily_rf.rf_return_range` |
| `daily_rf_missing_required_session.csv` | 2009-12-29 removed | `daily_rf.required_session_coverage` |
| `daily_rf_warmup_gap.csv` | 2009-12-22 and 2009-12-23 removed | passes; two reported warm-up gaps |

## Calendar expectations

`xnys_expected_sessions.csv` and `xnys_expected_holidays.csv` state the XNYS
schedule for 2009-11-20 .. 2010-02-05 independently of `exchange_calendars`: the
session dates and exchange-local close times were written from published NYSE
history, not generated from the library under test. They are the ground truth the
calendar tests compare the pinned calendar against, and they cover the dates the
research protocol and `docs/validation.md` call out by name:

- 2009-11-26 (Thanksgiving), 2009-12-25 (Christmas), 2010-01-01 (New Year),
  2010-01-18 (Martin Luther King Jr. Day) are holidays.
- 2009-11-27 and 2009-12-24 close early at 13:00 America/New_York.
- 2009-12-31 is the last December 2009 session (January 2010 feature cutoff),
  2010-01-04 is the first January 2010 session (January 2010 entry),
  2010-01-29 is the last January 2010 session (February 2010 feature cutoff), and
  2010-02-01 is the first February 2010 session (February 2010 entry).

## STR-004 provider mocks

Acquisition fixtures keep the same nine-session window so price, risk-free, and
calendar expectations line up with the STR-003 tables above.

| File | Role |
|---|---|
| `ff_daily_factors_sample.csv` | Kenneth French daily-factor format: preamble lines, a `,Mkt-RF,SMB,HML,RF` header, the daily block, a blank line, and a copyright notice. Published percentages, including `0.000` on 2009-12-31 and `0.019` on 1998-12-22. |
| `ff_daily_factors_sentinel.csv` | The same layout with the published `-99.99` missing-value sentinel on 2009-12-29. |

`tests/conftest.py` zips these into archive bytes (`build_french_archive`), so the
committed artifacts stay reviewable text rather than binary blobs. The layout
mirrors the real file, which was verified first-hand from an acquired snapshot:
its member is `F-F_Research_Data_Factors_daily.csv`, its header row is
`,Mkt-RF,SMB,HML,RF`, and it ends with `Copyright 2026 Eugene F. Fama and
Kenneth R. French`.

Expected decimal returns are hand-converted in the tests (published percent ÷ 100,
so `0.001` → `0.00001`, `0.000` → exactly `0.0`, `0.019` → `0.00019`, and the
sentinel `-99.99` → `-0.9999`) rather than recomputed by the converter under test.

`build_provider_frame` in `tests/conftest.py` builds a yfinance-shaped frame: a
two-level `(ticker, field)` column index over a session index, carrying the eight
fields yfinance returns with `auto_adjust=False` and `actions=True`. Prices reuse
the STR-003 arithmetic (`adjusted_close = base + 0.25 * k`,
`raw_close = round(adjusted_close * 1.05, 4)`), with the XLB distribution on
2009-12-23 and the XLE split on 2010-01-04. Its `absent` argument pads chosen
ticker/session pairs with NaN across every field, which is how the provider
represents a ticker that had not yet listed.

## STR-006 observation tables

`synthetic_observations` in `tests/conftest.py` builds whole nine-ETF feature and
label cohorts for chosen entry months, taking every timestamp from
`features.decision_timing` over the pinned calendar and applying the contract dtypes
explicitly rather than through the module under test. Its feature and label *values*
are arbitrary finite placeholders, because STR-006 decides eligibility from
timestamps alone and reproducing a feature formula there would only restate STR-005.

The two month ranges are separate arguments, which is how a point-in-time vintage is
expressed: `eligibility_tables` supplies features for the January 2000 through April
2010 entry cohorts and labels only through March 2010. Trimming the label range
further reproduces the vintage a given refit would really hold, so a month can be
tested both as present-but-immature and as unresolved. The counts the tests assert —
119 months and 1,071 observations at the January 2010 cutoff, 120 and 1,080 at the
February 2010 cutoff — are hand-derived from the month arithmetic in
`docs/research_protocol.md`, not recomputed from the splitter.

## STR-007 portfolio paths

`flat_close` and `path_close` in `tests/conftest.py` build the price paths the
accounting fixtures need. `flat_close` never moves, so every wealth change in a run
is a fee and nothing else — which is what makes the flat-price round trip and the
fee-driven drawdown exactly checkable. `path_close` reads an explicit per-ticker level
sequence by session position, so a test states the prices outright and the return
between two sessions is the ratio of two numbers written in the test; a ticker with no
stated path stays flat. Neither builder computes a return, so no expected wealth is
derived from the engine under test.

`monthly_boundaries` turns a `{"YYYY-MM": weights}` schedule into
`portfolio.Boundary` records executing at each month's first session, which is the
shape STR-008 will produce from its targets table.

The expected values in `tests/unit/test_portfolio.py` come from the closed forms in
`docs/portfolio_accounting.md`, restated at the top of that file: the entry NAV
`100000 / 1.001`, the drift fee `c * (50000 - 100000/3) / (1 - c/3)`, the replacement
NAV `V (1 - c) / (1 + c)`, the round-trip return `(1 - c) / (1 + c) - 1`, and the
boundary return `1.10 * (0.999 / 1.001) - 1`. Each assertion checks the unrounded
analytic value and also the six-decimal figure the contract prints.
