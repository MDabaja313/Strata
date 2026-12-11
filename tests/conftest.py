"""Shared offline fixture loading for the STR-003 data contract tests.

Loaders apply the declared contract dtypes and nothing else. They never fill,
drop, deduplicate, or reorder rows, so an invalid committed fixture reaches
validation exactly as committed.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd
import pytest

from strata import data, features, portfolio

FIXTURES = Path(__file__).parent / "fixtures"

# The pinned calendar range the fixtures are validated against.
CALENDAR_START = "2009-11-20"
CALENDAR_END = "2010-02-05"


def _read_table(name: str, dtypes: dict[str, str]) -> pd.DataFrame:
    raw = pd.read_csv(FIXTURES / name, dtype=str, keep_default_na=False)
    typed: dict[str, pd.Series] = {}
    for column, kind in dtypes.items():
        values = raw[column]
        if kind == data.SESSION_DATE:
            typed[column] = pd.to_datetime(values, format="%Y-%m-%d")
        elif kind == data.FLOAT64:
            typed[column] = pd.to_numeric(values.replace("", None), errors="raise").astype(
                "float64"
            )
        else:
            typed[column] = values.astype(object)
    return pd.DataFrame(typed)


@pytest.fixture(scope="session")
def calendar() -> pd.DataFrame:
    """The pinned XNYS calendar covering the fixture window."""
    return data.build_session_calendar(CALENDAR_START, CALENDAR_END)


@pytest.fixture
def price_fixture() -> Callable[[str], pd.DataFrame]:
    """Load a committed ``daily_prices`` fixture with contract dtypes applied."""

    def load(name: str) -> pd.DataFrame:
        return _read_table(name, dict(data.DAILY_PRICES_COLUMNS))

    return load


@pytest.fixture
def rf_fixture() -> Callable[[str], pd.DataFrame]:
    """Load a committed ``daily_rf`` fixture with contract dtypes applied."""

    def load(name: str) -> pd.DataFrame:
        return _read_table(name, dict(data.DAILY_RF_COLUMNS))

    return load


@pytest.fixture
def expected_session_rows() -> list[tuple[str, str]]:
    """Hand-stated (session date, exchange-local close time) expectations."""
    path = FIXTURES / "xnys_expected_sessions.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return [(row["session_date"], row["close_time_local"]) for row in csv.DictReader(handle)]


@pytest.fixture
def expected_holidays() -> list[str]:
    """Hand-stated XNYS holiday dates for the calendar fixture window."""
    path = FIXTURES / "xnys_expected_holidays.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return [row["holiday_date"] for row in csv.DictReader(handle)]


# ---------------------------------------------------------------------------
# STR-004 mocked provider helpers
# ---------------------------------------------------------------------------

# The provider mock reuses the STR-003 fixture arithmetic so expectations stay
# hand-checkable: adjusted_close = base + 0.25 * k, raw_close = round(adjusted *
# 1.05, 4), with one XLB distribution and one XLE split. See tests/fixtures/README.md.
PROVIDER_SESSIONS: tuple[str, ...] = (
    "2009-12-22",
    "2009-12-23",
    "2009-12-24",
    "2009-12-28",
    "2009-12-29",
    "2009-12-30",
    "2009-12-31",
    "2010-01-04",
    "2010-01-05",
)
PROVIDER_BASES: dict[str, float] = {
    "XLB": 30.0,
    "XLE": 55.0,
    "XLF": 14.0,
    "XLI": 27.0,
    "XLK": 21.0,
    "XLP": 25.0,
    "XLU": 31.0,
    "XLV": 29.0,
    "XLY": 28.0,
    "SPY": 111.0,
}
# Pinned so archive bytes are reproducible across builds.
ARCHIVE_TIMESTAMP = (2026, 1, 1, 0, 0, 0)

PROVIDER_DIVIDENDS: dict[tuple[str, str], float] = {("XLB", "2009-12-23"): 0.42}
PROVIDER_SPLITS: dict[tuple[str, str], float] = {("XLE", "2010-01-04"): 2.0}
# Fields yfinance returns with auto_adjust=False and actions=True.
PROVIDER_FIELDS: tuple[str, ...] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Dividends",
    "Stock Splits",
)


def build_provider_frame(
    tickers: Sequence[str] | None = None,
    sessions: Sequence[str] | None = None,
    *,
    absent: Sequence[tuple[str, str]] = (),
) -> pd.DataFrame:
    """Build a yfinance-shaped frame: (ticker, field) columns over a session index.

    ``absent`` marks ticker/session pairs the provider padded with NaN across every
    field, which is how yfinance represents a ticker that had not yet listed.
    """
    tickers = list(PROVIDER_BASES) if tickers is None else list(tickers)
    sessions = list(PROVIDER_SESSIONS) if sessions is None else list(sessions)
    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(sessions), format="%Y-%m-%d"))
    blocked = {(ticker, session) for ticker, session in absent}
    columns: dict[tuple[str, str], list[float]] = {}
    for ticker in tickers:
        values: dict[str, list[float]] = {field: [] for field in PROVIDER_FIELDS}
        for position, session in enumerate(sessions):
            if (ticker, session) in blocked:
                for field in PROVIDER_FIELDS:
                    values[field].append(float("nan"))
                continue
            adjusted = PROVIDER_BASES[ticker] + 0.25 * position
            raw = round(adjusted * 1.05, 4)
            values["Open"].append(round(raw - 0.1, 4))
            values["High"].append(round(raw + 0.2, 4))
            values["Low"].append(round(raw - 0.2, 4))
            values["Close"].append(raw)
            values["Adj Close"].append(adjusted)
            values["Volume"].append(1_000_000.0 + position)
            values["Dividends"].append(PROVIDER_DIVIDENDS.get((ticker, session), 0.0))
            values["Stock Splits"].append(PROVIDER_SPLITS.get((ticker, session), 0.0))
        for field in PROVIDER_FIELDS:
            columns[(ticker, field)] = values[field]
    frame = pd.DataFrame(columns, index=index)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def build_french_archive(
    fixture_name: str = "ff_daily_factors_sample.csv",
    *,
    member_name: str = "F-F_Research_Data_Factors_daily.CSV",
    extra_members: Mapping[str, str] | None = None,
) -> bytes:
    """Zip a committed French-format CSV fixture into provider archive bytes.

    Member timestamps are pinned, because ``writestr`` otherwise stamps each member
    with the current clock to one-second resolution: two builds either side of a
    second boundary would then differ, making the archive bytes, and every digest
    derived from them, non-deterministic.
    """
    text = (FIXTURES / fixture_name).read_text(encoding="utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in ((member_name, text), *(extra_members or {}).items()):
            info = zipfile.ZipInfo(filename=name, date_time=ARCHIVE_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
    return buffer.getvalue()


@pytest.fixture
def provider_frame() -> Callable[..., pd.DataFrame]:
    return build_provider_frame


@pytest.fixture
def french_archive() -> Callable[..., bytes]:
    return build_french_archive


@pytest.fixture
def acquisition_request() -> data.AcquisitionRequest:
    """The mocked-provider request matching the shared fixture window."""
    return data.AcquisitionRequest(
        tickers=data.EXPECTED_PRICE_TICKERS,
        start=pd.Timestamp(PROVIDER_SESSIONS[0]),
        end=pd.Timestamp(PROVIDER_SESSIONS[-1]),
        warmup_end=pd.Timestamp(PROVIDER_SESSIONS[1]),
    )


@pytest.fixture
def price_download(provider_frame, acquisition_request) -> data.RawPriceDownload:
    return data.RawPriceDownload(
        frame=provider_frame(),
        request=acquisition_request,
        options=dict(data.YFINANCE_DOWNLOAD_OPTIONS),
        library="yfinance",
        library_version="0.2.66-mock",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )


@pytest.fixture
def rf_download(french_archive) -> data.RawRiskFreeDownload:
    return data.RawRiskFreeDownload(
        content=french_archive(),
        url=data.RF_SOURCE_URL,
        retrieved_at=pd.Timestamp("2026-11-30 12:00:05", tz="UTC"),
    )


# ---------------------------------------------------------------------------
# STR-005 synthetic price builders
# ---------------------------------------------------------------------------

# A span long enough that a January 2010 decision has all twelve monthly anchors
# (back to December 2008) and 252 trailing daily closes.
FEATURE_CALENDAR_START = "2008-11-01"
FEATURE_CALENDAR_END = "2010-04-30"


def synthetic_prices(
    calendar: pd.DataFrame,
    *,
    tickers: Sequence[str],
    close_fn: Callable[[str, pd.Timestamp, int], float],
    snapshot_id: str = "synthetic-str005",
) -> pd.DataFrame:
    """Build a ``daily_prices`` table over every session of ``calendar``.

    ``close_fn(ticker, session, index)`` supplies the adjusted close; ``index`` is the
    0-based position of the session within the calendar. Raw close follows the
    STR-003 fixture convention of 5% above adjusted, and corporate-action fields are
    the provider's ``0.0``-means-no-action encoding, so the table satisfies the
    STR-003 contracts without any of those values mattering to STR-005.
    """
    sessions = data.session_index(calendar)
    rows: list[dict[str, object]] = []
    for ticker in tickers:
        for index, session in enumerate(sessions):
            adjusted = float(close_fn(ticker, session, index))
            rows.append(
                {
                    "ticker": ticker,
                    "session_date": session,
                    "raw_close": round(adjusted * 1.05, 6),
                    "adjusted_close": adjusted,
                    "dividend": 0.0,
                    "split_ratio": 0.0,
                    "snapshot_id": snapshot_id,
                }
            )
    frame = pd.DataFrame(rows, columns=list(data.DAILY_PRICES_COLUMNS))
    frame["ticker"] = frame["ticker"].astype(object)
    frame["snapshot_id"] = frame["snapshot_id"].astype(object)
    frame["session_date"] = frame["session_date"].astype(data.SESSION_DATE_DTYPE)
    for column in ("raw_close", "adjusted_close", "dividend", "split_ratio"):
        frame[column] = frame[column].astype("float64")
    return frame


def monthly_ladder_close(base: float = 100.0, base_month: str = "2008-11") -> Callable[..., float]:
    """A close that is constant within each month and doubles at each month boundary.

    Prices depending only on the calendar month make every monthly feature exactly
    hand-derivable: ``P[t-k]`` is ``base * 2 ** (i - k)``, so each ratio is a power of
    two and is exact in binary floating point. The magnitudes are deliberately
    unrealistic; what matters is that an off-by-one month is unmistakable.
    """
    anchor = pd.Period(base_month, freq="M")

    def close(ticker: str, session: pd.Timestamp, index: int) -> float:
        offset = (pd.Period(session, freq="M") - anchor).n
        return base * (2.0**offset)

    return close


def step_close(step_session: str, step_ratio: float, base: float = 100.0) -> Callable[..., float]:
    """A flat close that steps once, on ``step_session``, and stays at the new level.

    Exactly one of the 63 daily returns in a window ending after the step is
    non-zero, which makes the sample volatility exactly derivable by hand.
    """
    boundary = pd.Timestamp(step_session)

    def close(ticker: str, session: pd.Timestamp, index: int) -> float:
        return base * step_ratio if session >= boundary else base

    return close


def spike_close(
    spike_session: str, spike_level: float, base: float = 100.0
) -> Callable[..., float]:
    """A flat close with a single one-session spike, for the trailing-high window."""
    peak = pd.Timestamp(spike_session)

    def close(ticker: str, session: pd.Timestamp, index: int) -> float:
        return spike_level if session == peak else base

    return close


@pytest.fixture(scope="session")
def feature_calendar() -> pd.DataFrame:
    """A pinned calendar long enough for January 2010 feature warm-up."""
    return data.build_session_calendar(FEATURE_CALENDAR_START, FEATURE_CALENDAR_END)


@pytest.fixture
def price_builder() -> Callable[..., pd.DataFrame]:
    return synthetic_prices


# ---------------------------------------------------------------------------
# STR-006 observation builders
# ---------------------------------------------------------------------------

# Long enough for entry cohorts from January 2000 (its signal month is December 1999)
# through April 2010 (its exit is the first session of May 2010).
ELIGIBILITY_CALENDAR_START = "1999-11-01"
ELIGIBILITY_CALENDAR_END = "2010-05-31"

# The vintage the eligibility fixtures imitate: features through the April 2010 entry
# cohort, labels only through March 2010, whose exit has resolved.
ELIGIBILITY_FIRST_ENTRY_MONTH = "2000-01-01"
ELIGIBILITY_LAST_FEATURE_MONTH = "2010-04-01"
ELIGIBILITY_LAST_LABEL_MONTH = "2010-03-01"


def _observation_dtypes(frame: pd.DataFrame, session_columns, instant_columns, value_columns):
    """Apply the declared contract dtypes without reordering or filling anything."""
    typed = frame.copy()
    typed["ticker"] = typed["ticker"].astype(object)
    for column in session_columns:
        typed[column] = typed[column].astype(data.SESSION_DATE_DTYPE)
    for column in instant_columns:
        typed[column] = pd.to_datetime(typed[column], utc=True)
    for column in value_columns:
        typed[column] = typed[column].astype("float64")
    return typed


def synthetic_observations(
    calendar: pd.DataFrame,
    *,
    feature_months: Sequence[object],
    label_months: Sequence[object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build feature and label tables for whole nine-ETF cohorts from decision timing.

    The feature and label *values* are arbitrary finite placeholders: STR-006 decides
    eligibility from timestamps alone, so the fixture states the timestamps faithfully
    and does not reproduce any feature or label formula. Supplying different month
    ranges is how a data vintage with unresolved recent labels is expressed.
    """
    feature_labels = [features.month_label(value) for value in feature_months]
    label_labels = [features.month_label(value) for value in label_months]

    feature_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    for month_index, month in enumerate(sorted(set(feature_labels) | set(label_labels))):
        timing = features.decision_timing(calendar, month)
        for index, ticker in enumerate(data.UNIVERSE):
            if month in feature_labels:
                feature_rows.append(
                    {
                        "ticker": ticker,
                        "entry_month": month,
                        "signal_month": timing.signal_month,
                        "signal_session": timing.signal_session,
                        "feature_asof": timing.feature_asof,
                        "entry_session": timing.entry_session,
                        "execution_at": timing.execution_at,
                        **{
                            name: float(index + 1) + position / 10.0 + month_index / 1000.0
                            for position, name in enumerate(features.FEATURE_NAMES)
                        },
                    }
                )
            if month in label_labels:
                raw = 0.01 * index + 0.0001 * month_index
                label_rows.append(
                    {
                        "ticker": ticker,
                        "entry_month": month,
                        "entry_session": timing.entry_session,
                        "execution_at": timing.execution_at,
                        "exit_session": timing.exit_session,
                        "label_end": timing.label_end,
                        "label_available_at": timing.label_available_at,
                        "raw_return": raw,
                        "relative_label": 0.01 * index - 0.04,
                    }
                )

    feature_frame = _observation_dtypes(
        pd.DataFrame(feature_rows, columns=list(features.FEATURES_COLUMNS)),
        ("entry_month", "signal_month", "signal_session", "entry_session"),
        ("feature_asof", "execution_at"),
        features.FEATURE_NAMES,
    )
    label_frame = _observation_dtypes(
        pd.DataFrame(label_rows, columns=list(features.LABELS_COLUMNS)),
        ("entry_month", "entry_session", "exit_session"),
        ("execution_at", "label_end", "label_available_at"),
        features.LABEL_VALUE_COLUMNS,
    )
    return feature_frame, label_frame


@pytest.fixture(scope="session")
def eligibility_calendar() -> pd.DataFrame:
    """A pinned calendar covering the January 2000 to April 2010 entry cohorts."""
    return data.build_session_calendar(ELIGIBILITY_CALENDAR_START, ELIGIBILITY_CALENDAR_END)


@pytest.fixture(scope="session")
def eligibility_tables(eligibility_calendar) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features through April 2010 and labels through March 2010, as one vintage."""
    return synthetic_observations(
        eligibility_calendar,
        feature_months=features.entry_month_range(
            ELIGIBILITY_FIRST_ENTRY_MONTH, ELIGIBILITY_LAST_FEATURE_MONTH
        ),
        label_months=features.entry_month_range(
            ELIGIBILITY_FIRST_ENTRY_MONTH, ELIGIBILITY_LAST_LABEL_MONTH
        ),
    )


# ---------------------------------------------------------------------------
# STR-007 portfolio builders
# ---------------------------------------------------------------------------

# Long enough for monthly January-April 2010 boundaries with a terminal exit.
PORTFOLIO_CALENDAR_START = "2009-12-01"
PORTFOLIO_CALENDAR_END = "2010-05-31"


def flat_close(level: float = 100.0) -> Callable[..., float]:
    """A price that never moves, so every wealth change comes from fees alone."""

    def close(ticker: str, session: pd.Timestamp, index: int) -> float:
        return level

    return close


def path_close(
    paths: Mapping[str, Sequence[float]], *, default: float = 100.0
) -> Callable[..., float]:
    """A price read from an explicit per-ticker level sequence, by session position.

    Stating the levels outright keeps a test's expected wealth hand-derivable: the
    return between two sessions is the ratio of two numbers written in the test.
    A ticker without a stated path stays at ``default``.
    """

    def close(ticker: str, session: pd.Timestamp, index: int) -> float:
        levels = paths.get(ticker)
        if levels is None:
            return default
        return float(levels[min(index, len(levels) - 1)])

    return close


def monthly_boundaries(
    calendar: pd.DataFrame, schedule: Mapping[str, Mapping[str, float]]
) -> list[portfolio.Boundary]:
    """Build boundaries that execute each month's targets at its first session.

    ``schedule`` maps a ``YYYY-MM`` entry month to its target weights, which is the
    shape STR-008 will produce from its targets table.
    """
    built: list[portfolio.Boundary] = []
    for month, weights in schedule.items():
        year, number = (int(part) for part in month.split("-"))
        built.append(
            portfolio.Boundary(
                entry_month=pd.Timestamp(year=year, month=number, day=1),
                session_date=data.first_session_of_month(calendar, year, number),
                weights=dict(weights),
            )
        )
    return built


@pytest.fixture(scope="session")
def portfolio_calendar() -> pd.DataFrame:
    """A pinned calendar covering the portfolio fixtures' execution boundaries."""
    return data.build_session_calendar(PORTFOLIO_CALENDAR_START, PORTFOLIO_CALENDAR_END)


# ---------------------------------------------------------------------------
# STR-008 baseline strategy builders
# ---------------------------------------------------------------------------

# Long enough to hold every January 2010 development boundary through the January
# 2018 terminal exit, which is what the schedule-shape tests check. No prices are
# built over it: it exists so boundaries come from the pinned calendar.
DEVELOPMENT_CALENDAR_START = "2009-12-01"
DEVELOPMENT_CALENDAR_END = "2018-04-30"

# A short window spanning the development/holdout seam, for showing that an
# independently started portfolio begins in cash. Its prices are synthetic; no real
# holdout price, return, or outcome is read anywhere in the suite.
CONTINUITY_CALENDAR_START = "2017-09-01"
CONTINUITY_CALENDAR_END = "2018-03-31"


def stepped_close(step_session: str, ratios: Mapping[str, float], *, base: float = 100.0):
    """Flat at ``base``, then ``base * ratios[ticker]`` from ``step_session`` onward.

    One step on one known session makes each holding's drift a single stated ratio, so
    the pre-trade value vector at the next boundary is exactly derivable by hand. A
    ticker without a stated ratio does not move.
    """
    boundary = pd.Timestamp(step_session)

    def close(ticker: str, session: pd.Timestamp, index: int) -> float:
        if session < boundary:
            return base
        return base * float(ratios.get(ticker, 1.0))

    return close


def momentum_feature_table(
    calendar: pd.DataFrame, scores: Mapping[str, Mapping[str, float]]
) -> pd.DataFrame:
    """Build an STR-005-shaped feature table stating ``mom_12_skip1`` outright.

    ``scores`` maps a ``YYYY-MM`` entry month to that month's nine momentum scores.
    The other five features are finite placeholders: momentum ranks ``mom_12_skip1``
    alone, so stating a score vector is how a ranking expectation is stated. Every
    decision timestamp comes from :func:`strata.features.decision_timing`, so the
    table carries the pinned calendar's own cutoff and execution instants.
    """
    rows: list[dict[str, object]] = []
    for month, cohort in scores.items():
        timing = features.decision_timing(calendar, pd.Timestamp(f"{month}-01"))
        for ticker, score in cohort.items():
            rows.append(
                {
                    "ticker": ticker,
                    "entry_month": timing.entry_month,
                    "signal_month": timing.signal_month,
                    "signal_session": timing.signal_session,
                    "feature_asof": timing.feature_asof,
                    "entry_session": timing.entry_session,
                    "execution_at": timing.execution_at,
                    "mom_12_skip1": float(score),
                    "mom_6_skip1": 0.0,
                    "return_3m": 0.0,
                    "return_1m": 0.0,
                    "volatility_63": 0.1,
                    "distance_high_252": -0.01,
                }
            )
    frame = pd.DataFrame(rows, columns=list(features.FEATURES_COLUMNS))
    return _observation_dtypes(
        frame,
        ("entry_month", "signal_month", "signal_session", "entry_session"),
        ("feature_asof", "execution_at"),
        features.FEATURE_NAMES,
    )


def descending_scores(order: Sequence[str], *, top: float = 0.10, step: float = 0.01):
    """Scores that rank ``order`` first to last, strictly and without ties."""
    return {ticker: top - step * position for position, ticker in enumerate(order)}


@pytest.fixture(scope="session")
def development_calendar() -> pd.DataFrame:
    """A pinned calendar covering every development boundary and the January 2018 exit."""
    return data.build_session_calendar(DEVELOPMENT_CALENDAR_START, DEVELOPMENT_CALENDAR_END)


@pytest.fixture(scope="session")
def continuity_calendar() -> pd.DataFrame:
    """A pinned calendar spanning the development/holdout seam, for continuity fixtures."""
    return data.build_session_calendar(CONTINUITY_CALENDAR_START, CONTINUITY_CALENDAR_END)


# A window whose July entry session is both the first session of its month and an
# early close: July 1-2, 2017 fell on a weekend, so July 3 opened the month and the
# exchange closed at 13:00. It is how the approved cutoff rule is tested against a
# real early close rather than an assumed 16:00.
EARLY_CLOSE_CALENDAR_START = "2017-06-01"
EARLY_CLOSE_CALENDAR_END = "2017-08-31"


@pytest.fixture(scope="session")
def early_close_calendar() -> pd.DataFrame:
    """A pinned calendar whose July 2017 entry session is an early close."""
    return data.build_session_calendar(EARLY_CLOSE_CALENDAR_START, EARLY_CLOSE_CALENDAR_END)


# ---------------------------------------------------------------------------
# STR-009 Ridge candidate builders
# ---------------------------------------------------------------------------

# The months the model fixtures span. October 2009 through January 2010 is the
# protocol's own worked eligibility example: at the January 2010 cutoff, November 2009
# is eligible and December 2009 is not. `eligibility_calendar` already covers them.
# Labels cover every month by default: that is the vintage a later scoring pass sees,
# and the eligibility rule -- not the absence of a label -- is what keeps the
# prediction month's own outcome out of its fit.
MODEL_FEATURE_MONTHS: tuple[str, ...] = ("2009-10", "2009-11", "2009-12", "2010-01")
MODEL_LABEL_MONTHS: tuple[str, ...] = MODEL_FEATURE_MONTHS


def ladder_feature(ticker_index: int, month_index: int, feature_index: int) -> float:
    """A feature value that makes the fitted scaler statistics derivable by hand.

    Each feature column walks 1, 2, 3, ... across the panel in (month, ticker) order,
    offset by 100 per feature, so a window of k complete months holds exactly the
    integers 1..9k in every column. Its mean and population standard deviation are then
    the mean and standard deviation of 1..9k, which a test states as an exact fraction
    instead of recomputing with the implementation's own arithmetic.
    """
    return 1.0 + ticker_index + 9 * month_index + 100 * feature_index


def demeaned_label(ticker_index: int, month_index: int) -> float:
    """A relative label that already sums to zero across the nine ETFs of a month.

    The protocol's label is a realized return minus its month's cross-sectional mean,
    so a faithful fixture sums to zero within each month; ``raw_return`` is then this
    value plus a per-month constant, and that constant is exactly the mean.
    """
    return 0.01 * (ticker_index - 4)


def model_panel(
    calendar: pd.DataFrame,
    *,
    feature_months: Sequence[str] = MODEL_FEATURE_MONTHS,
    label_months: Sequence[str] = MODEL_LABEL_MONTHS,
    feature_fn: Callable[[int, int, int], float] = ladder_feature,
    label_fn: Callable[[int, int], float] = demeaned_label,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build STR-005-shaped feature and label tables from explicit value functions.

    Every timestamp comes from :func:`strata.features.decision_timing`, so the tables
    carry the pinned calendar's own cutoffs and the eligibility rule decides on real
    boundaries. The *values* are stated by the caller: the defaults make the scaler
    statistics and the label's cross-sectional mean exactly derivable by hand.

    ``month_index`` passed to both functions is the position within ``feature_months``,
    so a value depends on which month it belongs to and not on how many months the
    caller happened to request.
    """
    positions = {month: index for index, month in enumerate(feature_months)}
    feature_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    for month in sorted(set(feature_months) | set(label_months)):
        timing = features.decision_timing(calendar, pd.Timestamp(f"{month}-01"))
        index = positions.get(month, len(positions))
        for ticker_index, ticker in enumerate(data.UNIVERSE):
            if month in feature_months:
                feature_rows.append(
                    {
                        "ticker": ticker,
                        "entry_month": timing.entry_month,
                        "signal_month": timing.signal_month,
                        "signal_session": timing.signal_session,
                        "feature_asof": timing.feature_asof,
                        "entry_session": timing.entry_session,
                        "execution_at": timing.execution_at,
                        **{
                            name: float(feature_fn(ticker_index, index, position))
                            for position, name in enumerate(features.FEATURE_NAMES)
                        },
                    }
                )
            if month in label_months:
                relative = float(label_fn(ticker_index, index))
                label_rows.append(
                    {
                        "ticker": ticker,
                        "entry_month": timing.entry_month,
                        "entry_session": timing.entry_session,
                        "execution_at": timing.execution_at,
                        "exit_session": timing.exit_session,
                        "label_end": timing.label_end,
                        "label_available_at": timing.label_available_at,
                        # raw = relative + the month's cross-sectional mean, which the
                        # demeaned labels make exactly this constant.
                        "raw_return": relative + 0.01 * (index + 1),
                        "relative_label": relative,
                    }
                )

    feature_frame = _observation_dtypes(
        pd.DataFrame(feature_rows, columns=list(features.FEATURES_COLUMNS)),
        ("entry_month", "signal_month", "signal_session", "entry_session"),
        ("feature_asof", "execution_at"),
        features.FEATURE_NAMES,
    )
    label_frame = _observation_dtypes(
        pd.DataFrame(label_rows, columns=list(features.LABELS_COLUMNS)),
        ("entry_month", "entry_session", "exit_session"),
        ("execution_at", "label_end", "label_available_at"),
        features.LABEL_VALUE_COLUMNS,
    )
    return feature_frame, label_frame


@pytest.fixture
def model_tables(eligibility_calendar) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The default October 2009 - January 2010 Ridge fixture panel."""
    return model_panel(eligibility_calendar)
