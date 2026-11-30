"""Input data contracts for Strata (STR-003).

This module implements the input validation responsibilities assigned to
``data.py`` in ``docs/architecture.md``: schema validation, pinned XNYS calendar
contracts, and risk-free-rate validation. Provider acquisition and snapshot I/O
belong to STR-004; feature, label, model, and accounting logic belong to later
tickets and are deliberately absent here.

Validation is deterministic and offline. It never fills, interpolates, reorders,
deduplicates, or drops rows. A table either satisfies its contract and is
returned unchanged, or :class:`DataContractError` is raised listing every
violated rule together with the offending keys.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import exchange_calendars as xcals
import numpy as np
import pandas as pd

SCHEMA_VERSION = "0.1"

# Research universe, fixed alphabetically (docs/research_protocol.md). SPY is the
# benchmark and is required in price coverage, but it is not a ranking candidate.
UNIVERSE: tuple[str, ...] = (
    "XLB",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLU",
    "XLV",
    "XLY",
)
BENCHMARK = "SPY"
EXPECTED_PRICE_TICKERS: tuple[str, ...] = (*UNIVERSE, BENCHMARK)

# Pinned exchange calendar contract. The version is pinned in source as well as in
# uv.lock so a dependency upgrade cannot silently change expected sessions or close
# times; changing it requires owner approval and a decision record.
CALENDAR_NAME = "XNYS"
PINNED_CALENDAR_VERSION = "4.13.2"
EXCHANGE_TIMEZONE = "America/New_York"
REGULAR_CLOSE_LOCAL_TIME = dt.time(16, 0)
FEATURE_CUTOFF_LOCAL_TIME = dt.time(18, 0)

# Column kinds. Session dates are exchange-local calendar labels and are therefore
# timezone-naive; event timestamps are instants and are therefore timezone-aware UTC.
SESSION_DATE = "session_date"
UTC_TIMESTAMP = "utc_timestamp"
FLOAT64 = "float64"
IDENTIFIER = "identifier"

SESSION_DATE_DTYPE = np.dtype("datetime64[ns]")
UTC_TIMESTAMP_DTYPE = pd.DatetimeTZDtype(tz="UTC")

CALENDAR_COLUMNS: Mapping[str, str] = {
    "session_date": SESSION_DATE,
    "market_open": UTC_TIMESTAMP,
    "market_close": UTC_TIMESTAMP,
    "calendar_name": IDENTIFIER,
    "calendar_version": IDENTIFIER,
}
CALENDAR_KEY: tuple[str, ...] = ("session_date",)

DAILY_PRICES_COLUMNS: Mapping[str, str] = {
    "ticker": IDENTIFIER,
    "session_date": SESSION_DATE,
    "raw_close": FLOAT64,
    "adjusted_close": FLOAT64,
    "dividend": FLOAT64,
    "split_ratio": FLOAT64,
    "snapshot_id": IDENTIFIER,
}
DAILY_PRICES_KEY: tuple[str, ...] = ("ticker", "session_date")
_PRICE_COLUMNS: tuple[str, ...] = ("raw_close", "adjusted_close")
_ACTION_COLUMNS: tuple[str, ...] = ("dividend", "split_ratio")

DAILY_RF_COLUMNS: Mapping[str, str] = {
    "session_date": SESSION_DATE,
    "rf_return": FLOAT64,
    "snapshot_id": IDENTIFIER,
}
DAILY_RF_KEY: tuple[str, ...] = ("session_date",)

# Kenneth French missing-value sentinels, in published percent form and in the
# decimal form they take after a percent-to-decimal conversion. These must fail
# loudly; a missing risk-free rate is never replaced with zero.
RF_MISSING_SENTINELS: tuple[float, ...] = (
    -99.99,
    -999.0,
    -999.99,
    -9.99,
    -9.9999,
    -0.9999,
)
RF_SENTINEL_TOLERANCE = 1e-9

# Declared decimal-unit range for a daily risk-free return. The lower bound is the
# data-dictionary invariant (> -1). The upper bound rejects percent-unit input:
# 0.01 decimal per session is already roughly 1137% annualized, so any larger daily
# value means the published percentages were never converted.
RF_MIN_DAILY_DECIMAL = -1.0
RF_MAX_DAILY_DECIMAL = 0.01

_MAX_REPORTED_KEYS = 8


@dataclass(frozen=True)
class Violation:
    """A single violated data contract rule."""

    rule: str
    table: str
    detail: str
    keys: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"[{self.table}.{self.rule}] {self.detail}"
        if not self.keys:
            return text
        shown = list(self.keys[:_MAX_REPORTED_KEYS])
        hidden = len(self.keys) - len(shown)
        if hidden > 0:
            shown.append(f"... (+{hidden} more)")
        return f"{text} keys: {', '.join(shown)}"


class DataContractError(ValueError):
    """Raised when input data violates its contract. Carries every violation."""

    def __init__(self, violations: Iterable[Violation]) -> None:
        self.violations: tuple[Violation, ...] = tuple(violations)
        if not self.violations:  # pragma: no cover - defensive
            raise ValueError("DataContractError requires at least one violation")
        body = "\n".join(f"  - {violation}" for violation in self.violations)
        super().__init__(f"{len(self.violations)} data contract violation(s):\n{body}")

    @property
    def rules(self) -> frozenset[str]:
        """Qualified ``table.rule`` names of every violation."""
        return frozenset(f"{v.table}.{v.rule}" for v in self.violations)


def _raise_if(violations: Sequence[Violation]) -> None:
    if violations:
        raise DataContractError(violations)


def _format_date(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _as_session_label(value: object) -> pd.Timestamp:
    """Coerce ``value`` to a timezone-naive, midnight-normalized session label."""
    stamp = pd.Timestamp(value)
    if stamp.tz is not None:
        _raise_if(
            [
                Violation(
                    rule="session_date_naive",
                    table="session_label",
                    detail=(
                        f"session label {stamp!s} is timezone-aware; session dates are "
                        "exchange-local calendar labels, not instants"
                    ),
                )
            ]
        )
    if stamp != stamp.normalize():
        _raise_if(
            [
                Violation(
                    rule="session_date_normalized",
                    table="session_label",
                    detail=f"session label {stamp!s} carries an intraday component",
                )
            ]
        )
    return stamp


# ---------------------------------------------------------------------------
# Schema checks
# ---------------------------------------------------------------------------


def _check_columns(frame: object, spec: Mapping[str, str], table: str) -> list[Violation]:
    if not isinstance(frame, pd.DataFrame):
        return [
            Violation(
                rule="required_columns",
                table=table,
                detail=f"expected a pandas DataFrame, received {type(frame).__name__}",
            )
        ]
    columns = list(frame.columns)
    missing = [name for name in spec if name not in columns]
    if missing:
        return [
            Violation(
                rule="required_columns",
                table=table,
                detail="required columns are absent",
                keys=tuple(missing),
            )
        ]
    duplicated = [name for name in spec if columns.count(name) > 1]
    if duplicated:
        return [
            Violation(
                rule="required_columns",
                table=table,
                detail="required columns appear more than once",
                keys=tuple(duplicated),
            )
        ]
    return []


def _check_dtype(series: pd.Series, kind: str, column: str, table: str) -> list[Violation]:
    dtype = series.dtype
    if kind == SESSION_DATE:
        if isinstance(dtype, pd.DatetimeTZDtype):
            return [
                Violation(
                    rule="session_date_naive",
                    table=table,
                    detail=(
                        f"column '{column}' is timezone-aware ({dtype}); session dates are "
                        "exchange-local calendar labels and must be timezone-naive "
                        f"{SESSION_DATE_DTYPE}"
                    ),
                )
            ]
        if dtype != SESSION_DATE_DTYPE:
            return [
                Violation(
                    rule="column_dtype",
                    table=table,
                    detail=f"column '{column}' has dtype {dtype}; expected {SESSION_DATE_DTYPE}",
                )
            ]
        return []
    if kind == UTC_TIMESTAMP:
        if not isinstance(dtype, pd.DatetimeTZDtype):
            return [
                Violation(
                    rule="timestamp_timezone_aware",
                    table=table,
                    detail=(
                        f"column '{column}' has dtype {dtype}; event timestamps are instants "
                        f"and must be timezone-aware {UTC_TIMESTAMP_DTYPE}"
                    ),
                )
            ]
        if str(dtype.tz) != "UTC":
            return [
                Violation(
                    rule="timestamp_timezone_utc",
                    table=table,
                    detail=(
                        f"column '{column}' is localized to {dtype.tz}; timestamps are "
                        "serialized in UTC with America/New_York session semantics"
                    ),
                )
            ]
        return []
    if kind == FLOAT64:
        if dtype != np.dtype("float64"):
            return [
                Violation(
                    rule="column_dtype",
                    table=table,
                    detail=f"column '{column}' has dtype {dtype}; expected float64",
                )
            ]
        return []
    if kind == IDENTIFIER:
        if dtype == np.dtype(object) or isinstance(dtype, pd.StringDtype):
            return []
        return [
            Violation(
                rule="column_dtype",
                table=table,
                detail=(
                    f"column '{column}' has dtype {dtype}; identifier columns must hold "
                    "strings (object or pandas string dtype)"
                ),
            )
        ]
    raise AssertionError(f"unknown column kind {kind!r}")  # pragma: no cover


def _check_identifier_values(series: pd.Series, column: str, table: str) -> list[Violation]:
    bad = [
        str(index)
        for index, value in series.items()
        if not isinstance(value, str) or not value.strip()
    ]
    if bad:
        return [
            Violation(
                rule="identifier_value",
                table=table,
                detail=(
                    f"column '{column}' has missing, blank, or non-string values at row labels"
                ),
                keys=tuple(bad),
            )
        ]
    return []


def _check_session_date_values(series: pd.Series, column: str, table: str) -> list[Violation]:
    violations: list[Violation] = []
    missing = series.isna()
    if bool(missing.any()):
        violations.append(
            Violation(
                rule="session_date_present",
                table=table,
                detail=f"column '{column}' has missing dates at row labels",
                keys=tuple(str(index) for index in series.index[missing]),
            )
        )
    present = series[~missing]
    unnormalized = present[present != present.dt.normalize()]
    if not unnormalized.empty:
        violations.append(
            Violation(
                rule="session_date_normalized",
                table=table,
                detail=(
                    f"column '{column}' carries intraday components; session dates are "
                    "midnight-normalized exchange-local calendar labels"
                ),
                keys=tuple(str(value) for value in unnormalized.unique()),
            )
        )
    return violations


def _check_schema(frame: object, spec: Mapping[str, str], table: str) -> pd.DataFrame:
    """Validate columns, dtypes, and typed values; raise before any value checks."""
    _raise_if(_check_columns(frame, spec, table))
    assert isinstance(frame, pd.DataFrame)  # narrowed by _check_columns
    dtype_violations: list[Violation] = []
    for column, kind in spec.items():
        dtype_violations.extend(_check_dtype(frame[column], kind, column, table))
    _raise_if(dtype_violations)
    value_violations: list[Violation] = []
    for column, kind in spec.items():
        if kind == IDENTIFIER:
            value_violations.extend(_check_identifier_values(frame[column], column, table))
        elif kind == SESSION_DATE:
            value_violations.extend(_check_session_date_values(frame[column], column, table))
    _raise_if(value_violations)
    return frame


def _check_unique_key(frame: pd.DataFrame, key: Sequence[str], table: str) -> list[Violation]:
    duplicated = frame.duplicated(subset=list(key), keep=False)
    if not bool(duplicated.any()):
        return []
    offenders = frame.loc[duplicated, list(key)].drop_duplicates()
    keys = tuple(
        "|".join(
            _format_date(value) if isinstance(value, pd.Timestamp) else str(value) for value in row
        )
        for row in offenders.itertuples(index=False, name=None)
    )
    return [
        Violation(
            rule="unique_key",
            table=table,
            detail=f"key {tuple(key)} is duplicated",
            keys=keys,
        )
    ]


def _check_single_identifier(frame: pd.DataFrame, column: str, table: str) -> list[Violation]:
    values = sorted(set(frame[column])) if len(frame) else []
    if len(values) > 1:
        return [
            Violation(
                rule=f"{column}_single_valued",
                table=table,
                detail=(
                    f"a validated table describes one snapshot, but column '{column}' mixes "
                    "several values"
                ),
                keys=tuple(values),
            )
        ]
    return []


# ---------------------------------------------------------------------------
# Coverage windows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoverageWindow:
    """Declared expected coverage for a validated input table.

    Sessions in ``(warmup_end, required_end]`` must be complete for every expected
    key. Sessions in ``[required_start, warmup_end]`` form a *declared warm-up
    window*: absences there are reported as warm-up gaps rather than errors, because
    feature warm-up precedes the first evaluated decision and observed listing
    history is never synthesized. An absence is reported, never imputed.
    """

    required_start: pd.Timestamp
    required_end: pd.Timestamp
    warmup_end: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_start", _as_session_label(self.required_start))
        object.__setattr__(self, "required_end", _as_session_label(self.required_end))
        if self.warmup_end is not None:
            object.__setattr__(self, "warmup_end", _as_session_label(self.warmup_end))
        violations: list[Violation] = []
        if self.required_start > self.required_end:
            violations.append(
                Violation(
                    rule="window_order",
                    table="coverage_window",
                    detail=(
                        f"required_start {_format_date(self.required_start)} is after "
                        f"required_end {_format_date(self.required_end)}"
                    ),
                )
            )
        if self.warmup_end is not None and not (
            self.required_start <= self.warmup_end <= self.required_end
        ):
            violations.append(
                Violation(
                    rule="warmup_bounds",
                    table="coverage_window",
                    detail=(
                        f"warmup_end {_format_date(self.warmup_end)} lies outside "
                        f"[{_format_date(self.required_start)}, "
                        f"{_format_date(self.required_end)}]"
                    ),
                )
            )
        _raise_if(violations)

    def split(self, sessions: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
        """Split in-window sessions into (declared warm-up, required) sessions."""
        if self.warmup_end is None:
            return sessions[:0], sessions
        warmup_mask = sessions <= self.warmup_end
        return sessions[warmup_mask], sessions[~warmup_mask]


# ---------------------------------------------------------------------------
# Calendar contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalendarContract:
    """Identity of the pinned exchange calendar used to derive expected sessions."""

    name: str
    library_version: str
    timezone: str


def calendar_contract() -> CalendarContract:
    """Return the pinned calendar contract, failing if the installed version drifted."""
    installed = str(xcals.__version__)
    if installed != PINNED_CALENDAR_VERSION:
        _raise_if(
            [
                Violation(
                    rule="pinned_version",
                    table="calendar",
                    detail=(
                        f"exchange_calendars {installed} is installed but the reviewed pinned "
                        f"calendar version is {PINNED_CALENDAR_VERSION}; expected sessions and "
                        "close times may differ. Review the calendar change, update "
                        "PINNED_CALENDAR_VERSION with a decision record, and re-run the "
                        "calendar fixtures."
                    ),
                )
            ]
        )
    return CalendarContract(
        name=CALENDAR_NAME,
        library_version=installed,
        timezone=EXCHANGE_TIMEZONE,
    )


def build_session_calendar(start: object, end: object) -> pd.DataFrame:
    """Build the pinned XNYS session calendar table covering ``[start, end]``.

    Expected sessions come from the pinned exchange calendar, never from whichever
    vendor rows happen to exist, so a missing vendor record can never be mistaken
    for a market holiday. ``exchange_calendars`` ships its schedules locally, so this
    performs no network I/O.
    """
    contract = calendar_contract()
    first = _as_session_label(start)
    last = _as_session_label(end)
    if first > last:
        _raise_if(
            [
                Violation(
                    rule="window_order",
                    table="calendar",
                    detail=f"start {_format_date(first)} is after end {_format_date(last)}",
                )
            ]
        )
    schedule = xcals.get_calendar(contract.name).schedule
    index = pd.DatetimeIndex(schedule.index)
    selected = schedule.loc[(index >= first) & (index <= last)]
    frame = pd.DataFrame(
        {
            "session_date": pd.DatetimeIndex(selected.index).tz_localize(None),
            "market_open": pd.to_datetime(selected["open"].to_numpy(), utc=True),
            "market_close": pd.to_datetime(selected["close"].to_numpy(), utc=True),
            "calendar_name": contract.name,
            "calendar_version": contract.library_version,
        }
    ).reset_index(drop=True)
    return validate_session_calendar(frame)


def validate_session_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a session calendar table and return it unchanged."""
    table = "calendar"
    validated = _check_schema(frame, CALENDAR_COLUMNS, table)
    violations: list[Violation] = []
    violations.extend(_check_unique_key(validated, CALENDAR_KEY, table))
    violations.extend(_check_single_identifier(validated, "calendar_name", table))
    violations.extend(_check_single_identifier(validated, "calendar_version", table))

    sessions = pd.DatetimeIndex(validated["session_date"])
    if not sessions.is_monotonic_increasing:
        violations.append(
            Violation(
                rule="ordered_sessions",
                table=table,
                detail="sessions must be stored in ascending order",
            )
        )
    missing_times = validated["market_open"].isna() | validated["market_close"].isna()
    if bool(missing_times.any()):
        violations.append(
            Violation(
                rule="session_times_present",
                table=table,
                detail="market_open/market_close are missing for sessions",
                keys=tuple(_format_date(d) for d in sessions[missing_times]),
            )
        )
    not_ordered = (~missing_times) & (validated["market_close"] <= validated["market_open"])
    if bool(not_ordered.any()):
        violations.append(
            Violation(
                rule="session_times_ordered",
                table=table,
                detail="market_close must be after market_open for sessions",
                keys=tuple(_format_date(d) for d in sessions[not_ordered]),
            )
        )
    _raise_if(violations)
    return validated


def session_index(calendar: pd.DataFrame) -> pd.DatetimeIndex:
    """Return a validated calendar's sessions as a timezone-naive index."""
    return pd.DatetimeIndex(validate_session_calendar(calendar)["session_date"])


def session_close(calendar: pd.DataFrame, session_date: object) -> pd.Timestamp:
    """Return the timezone-aware UTC regular-session close instant for ``session_date``."""
    label = _as_session_label(session_date)
    validated = validate_session_calendar(calendar)
    matches = validated.loc[validated["session_date"] == label, "market_close"]
    if matches.empty:
        _raise_if(
            [
                Violation(
                    rule="unknown_session",
                    table="calendar",
                    detail=(
                        f"{_format_date(label)} is not a session of the pinned calendar range "
                        "provided"
                    ),
                )
            ]
        )
    return pd.Timestamp(matches.iloc[0])


def early_close_sessions(calendar: pd.DataFrame) -> pd.DatetimeIndex:
    """Return sessions whose exchange-local close precedes the regular 16:00 close."""
    validated = validate_session_calendar(calendar)
    local_close = validated["market_close"].dt.tz_convert(EXCHANGE_TIMEZONE)
    mask = local_close.dt.time < REGULAR_CLOSE_LOCAL_TIME
    return pd.DatetimeIndex(validated.loc[mask, "session_date"])


def last_session_of_month(calendar: pd.DataFrame, year: int, month: int) -> pd.Timestamp:
    """Return the last exchange session of ``year``-``month``."""
    return _month_boundary(calendar, year, month, last=True)


def first_session_of_month(calendar: pd.DataFrame, year: int, month: int) -> pd.Timestamp:
    """Return the first exchange session of ``year``-``month``."""
    return _month_boundary(calendar, year, month, last=False)


def _month_boundary(calendar: pd.DataFrame, year: int, month: int, *, last: bool) -> pd.Timestamp:
    sessions = session_index(calendar)
    selected = sessions[(sessions.year == year) & (sessions.month == month)]
    if selected.empty:
        _raise_if(
            [
                Violation(
                    rule="month_coverage",
                    table="calendar",
                    detail=(
                        "the pinned calendar range provided contains no session in "
                        f"{year:04d}-{month:02d}"
                    ),
                )
            ]
        )
    return pd.Timestamp(selected[-1] if last else selected[0])


def feature_cutoff_at(session_date: object) -> pd.Timestamp:
    """Return the timezone-aware feature cutoff instant for a signal month's last session.

    The research protocol fixes the cutoff at 18:00 America/New_York on the last
    exchange session of the signal month. This establishes the timestamp type only;
    feature formulas and eligibility masks belong to STR-005 and STR-006.
    """
    label = _as_session_label(session_date)
    naive = pd.Timestamp(dt.datetime.combine(label.date(), FEATURE_CUTOFF_LOCAL_TIME))
    return naive.tz_localize(EXCHANGE_TIMEZONE)


def expected_sessions(calendar: pd.DataFrame, window: CoverageWindow) -> pd.DatetimeIndex:
    """Return the pinned-calendar sessions inside ``window``.

    Fails when the window is not fully contained in the calendar table, so a short
    calendar can never understate the expected sessions.
    """
    sessions = session_index(calendar)
    if sessions.empty or window.required_start < sessions[0] or window.required_end > sessions[-1]:
        bounds = (
            f"[{_format_date(sessions[0])}, {_format_date(sessions[-1])}]"
            if not sessions.empty
            else "[] (empty calendar)"
        )
        _raise_if(
            [
                Violation(
                    rule="calendar_range",
                    table="calendar",
                    detail=(
                        f"coverage window [{_format_date(window.required_start)}, "
                        f"{_format_date(window.required_end)}] is not contained in the "
                        f"calendar range {bounds}; extend the pinned calendar"
                    ),
                )
            ]
        )
    mask = (sessions >= window.required_start) & (sessions <= window.required_end)
    return sessions[mask]


def _check_calendar_membership(
    observed: pd.DatetimeIndex,
    calendar_sessions: pd.DatetimeIndex,
    table: str,
    noun: str,
) -> list[Violation]:
    if calendar_sessions.empty or observed.empty:
        return []
    in_range = (observed >= calendar_sessions[0]) & (observed <= calendar_sessions[-1])
    violations: list[Violation] = []
    out_of_range = observed[~in_range]
    if len(out_of_range):
        violations.append(
            Violation(
                rule="calendar_range",
                table=table,
                detail=(
                    f"{noun} fall outside the pinned calendar range and cannot be checked "
                    "for session membership; extend the pinned calendar"
                ),
                keys=tuple(sorted({_format_date(d) for d in out_of_range})),
            )
        )
    checkable = observed[in_range]
    non_session = checkable[~checkable.isin(calendar_sessions)]
    if len(non_session):
        violations.append(
            Violation(
                rule="non_session_observation",
                table=table,
                detail=f"{noun} are dated on non-session days of the pinned calendar",
                keys=tuple(sorted({_format_date(d) for d in non_session})),
            )
        )
    return violations


# ---------------------------------------------------------------------------
# Daily prices
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PriceValidation:
    """Result of validating a ``daily_prices`` table.

    ``table`` is the caller's object: validation copies nothing and modifies
    nothing. ``warmup_gaps`` records ticker/session combinations absent inside the
    declared warm-up window; those are reported, never imputed.
    """

    table: pd.DataFrame
    snapshot_id: str
    required_sessions: pd.DatetimeIndex
    warmup_sessions: pd.DatetimeIndex
    warmup_gaps: pd.DataFrame


def validate_daily_prices(
    frame: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    window: CoverageWindow,
    expected_tickers: Sequence[str] = EXPECTED_PRICE_TICKERS,
) -> PriceValidation:
    """Validate a ``daily_prices`` table against the pinned calendar and declared coverage.

    Returns the unchanged table together with the declared warm-up gaps, or raises
    :class:`DataContractError` naming every violated rule and offending key.
    """
    table = "daily_prices"
    validated = _check_schema(frame, DAILY_PRICES_COLUMNS, table)
    sessions = expected_sessions(calendar, window)
    warmup_sessions, required_sessions = window.split(sessions)
    calendar_sessions = session_index(calendar)

    violations: list[Violation] = []
    violations.extend(_check_unique_key(validated, DAILY_PRICES_KEY, table))
    violations.extend(_check_single_identifier(validated, "snapshot_id", table))
    violations.extend(_check_price_values(validated, table))
    violations.extend(_check_corporate_actions(validated, table))
    violations.extend(
        _check_calendar_membership(
            pd.DatetimeIndex(validated["session_date"]),
            calendar_sessions,
            table,
            "price observations",
        )
    )

    expected = tuple(dict.fromkeys(expected_tickers))
    observed_tickers = set(validated["ticker"])
    missing_tickers = tuple(ticker for ticker in expected if ticker not in observed_tickers)
    unexpected_tickers = tuple(sorted(observed_tickers - set(expected)))
    if missing_tickers:
        violations.append(
            Violation(
                rule="expected_ticker_coverage",
                table=table,
                detail="expected tickers have no observations",
                keys=missing_tickers,
            )
        )
    if unexpected_tickers:
        violations.append(
            Violation(
                rule="unexpected_ticker",
                table=table,
                detail=(
                    "observations exist for tickers outside the declared universe; the "
                    "universe is never inferred from the data"
                ),
                keys=unexpected_tickers,
            )
        )

    warmup_rows: list[tuple[str, pd.Timestamp]] = []
    missing_required: list[str] = []
    for ticker in expected:
        if ticker in missing_tickers:
            continue
        present = set(validated.loc[validated["ticker"] == ticker, "session_date"])
        missing_required.extend(
            f"{ticker}|{_format_date(session)}"
            for session in required_sessions
            if session not in present
        )
        warmup_rows.extend(
            (ticker, session) for session in warmup_sessions if session not in present
        )
    if missing_required:
        violations.append(
            Violation(
                rule="required_session_coverage",
                table=table,
                detail=(
                    "required ticker/session observations are absent inside the evaluated "
                    "window; a missing vendor record is not a market holiday and is never "
                    "filled"
                ),
                keys=tuple(missing_required),
            )
        )
    _raise_if(violations)

    warmup_gaps = pd.DataFrame(warmup_rows, columns=["ticker", "session_date"])
    warmup_gaps["session_date"] = warmup_gaps["session_date"].astype(SESSION_DATE_DTYPE)
    return PriceValidation(
        table=validated,
        snapshot_id=str(validated["snapshot_id"].iloc[0]) if len(validated) else "",
        required_sessions=required_sessions,
        warmup_sessions=warmup_sessions,
        warmup_gaps=warmup_gaps.sort_values(["ticker", "session_date"]).reset_index(drop=True),
    )


def _price_keys(frame: pd.DataFrame, mask: pd.Series) -> tuple[str, ...]:
    selected = frame.loc[mask, ["ticker", "session_date"]]
    return tuple(
        f"{ticker}|{_format_date(session)}"
        for ticker, session in selected.itertuples(index=False, name=None)
    )


def _nonfinite_mask(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column].to_numpy(dtype="float64", na_value=np.nan)
    return pd.Series(~np.isfinite(values), index=frame.index)


def _check_price_values(frame: pd.DataFrame, table: str) -> list[Violation]:
    violations: list[Violation] = []
    for column in _PRICE_COLUMNS:
        nonfinite = _nonfinite_mask(frame, column)
        if bool(nonfinite.any()):
            violations.append(
                Violation(
                    rule="price_finite",
                    table=table,
                    detail=f"column '{column}' has missing or non-finite values",
                    keys=_price_keys(frame, nonfinite),
                )
            )
        nonpositive = (~nonfinite) & frame[column].le(0.0)
        if bool(nonpositive.any()):
            violations.append(
                Violation(
                    rule="price_positive",
                    table=table,
                    detail=f"column '{column}' must be finite and strictly positive",
                    keys=_price_keys(frame, nonpositive),
                )
            )
    return violations


def _check_corporate_actions(frame: pd.DataFrame, table: str) -> list[Violation]:
    """Validate provider corporate-action metadata.

    Provider conventions are preserved: yfinance reports ``0.0`` on sessions with no
    distribution and no split, so the contract requires finite, non-negative values
    rather than a normalized split ratio. Normalizing provider conventions is STR-004
    acquisition work, not a silent change made during validation.
    """
    violations: list[Violation] = []
    for column in _ACTION_COLUMNS:
        nonfinite = _nonfinite_mask(frame, column)
        if bool(nonfinite.any()):
            violations.append(
                Violation(
                    rule="corporate_action_finite",
                    table=table,
                    detail=(
                        f"column '{column}' has missing or non-finite values; absent corporate "
                        "actions are recorded as 0.0, never as a missing value"
                    ),
                    keys=_price_keys(frame, nonfinite),
                )
            )
        negative = (~nonfinite) & frame[column].lt(0.0)
        if bool(negative.any()):
            violations.append(
                Violation(
                    rule="corporate_action_nonnegative",
                    table=table,
                    detail=(
                        f"column '{column}' must be non-negative; 0.0 is the provider "
                        "convention for no corporate action on that session"
                    ),
                    keys=_price_keys(frame, negative),
                )
            )
    return violations


# ---------------------------------------------------------------------------
# Daily risk-free rate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskFreeValidation:
    """Result of validating a ``daily_rf`` table. ``table`` is the caller's object."""

    table: pd.DataFrame
    snapshot_id: str
    required_sessions: pd.DatetimeIndex
    warmup_sessions: pd.DatetimeIndex
    warmup_gaps: pd.DataFrame


def validate_daily_rf(
    frame: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    window: CoverageWindow,
) -> RiskFreeValidation:
    """Validate a ``daily_rf`` table of decimal daily risk-free returns.

    A missing required session is an error; it is never replaced with a zero rate.
    """
    table = "daily_rf"
    validated = _check_schema(frame, DAILY_RF_COLUMNS, table)
    sessions = expected_sessions(calendar, window)
    warmup_sessions, required_sessions = window.split(sessions)
    calendar_sessions = session_index(calendar)

    violations: list[Violation] = []
    violations.extend(_check_unique_key(validated, DAILY_RF_KEY, table))
    violations.extend(_check_single_identifier(validated, "snapshot_id", table))
    violations.extend(_check_rf_values(validated, table))
    violations.extend(
        _check_calendar_membership(
            pd.DatetimeIndex(validated["session_date"]),
            calendar_sessions,
            table,
            "risk-free observations",
        )
    )

    present = set(validated["session_date"])
    missing_required = tuple(
        _format_date(session) for session in required_sessions if session not in present
    )
    if missing_required:
        violations.append(
            Violation(
                rule="required_session_coverage",
                table=table,
                detail=(
                    "required risk-free sessions are absent; a missing rate is reported, "
                    "never substituted with zero"
                ),
                keys=missing_required,
            )
        )
    _raise_if(violations)

    gaps = [session for session in warmup_sessions if session not in present]
    warmup_gaps = pd.DataFrame({"session_date": pd.DatetimeIndex(gaps)})
    warmup_gaps["session_date"] = warmup_gaps["session_date"].astype(SESSION_DATE_DTYPE)
    return RiskFreeValidation(
        table=validated,
        snapshot_id=str(validated["snapshot_id"].iloc[0]) if len(validated) else "",
        required_sessions=required_sessions,
        warmup_sessions=warmup_sessions,
        warmup_gaps=warmup_gaps,
    )


def _rf_keys(frame: pd.DataFrame, mask: pd.Series) -> tuple[str, ...]:
    return tuple(_format_date(d) for d in frame.loc[mask, "session_date"])


def _check_rf_values(frame: pd.DataFrame, table: str) -> list[Violation]:
    values = frame["rf_return"]
    violations: list[Violation] = []

    nonfinite = _nonfinite_mask(frame, "rf_return")
    if bool(nonfinite.any()):
        violations.append(
            Violation(
                rule="rf_finite",
                table=table,
                detail="column 'rf_return' has missing or non-finite values",
                keys=_rf_keys(frame, nonfinite),
            )
        )
    finite = ~nonfinite

    sentinel = pd.Series(False, index=frame.index)
    for marker in RF_MISSING_SENTINELS:
        sentinel |= finite & values.sub(marker).abs().le(RF_SENTINEL_TOLERANCE)
    if bool(sentinel.any()):
        violations.append(
            Violation(
                rule="rf_missing_sentinel",
                table=table,
                detail=(
                    "column 'rf_return' contains source missing-value sentinels "
                    f"{RF_MISSING_SENTINELS}; a missing rate is never treated as a rate"
                ),
                keys=_rf_keys(frame, sentinel),
            )
        )

    checkable = finite & ~sentinel
    too_low = checkable & values.le(RF_MIN_DAILY_DECIMAL)
    if bool(too_low.any()):
        violations.append(
            Violation(
                rule="rf_return_range",
                table=table,
                detail=f"column 'rf_return' must be greater than {RF_MIN_DAILY_DECIMAL}",
                keys=_rf_keys(frame, too_low),
            )
        )
    too_high = checkable & values.gt(RF_MAX_DAILY_DECIMAL)
    if bool(too_high.any()):
        violations.append(
            Violation(
                rule="rf_decimal_units",
                table=table,
                detail=(
                    f"column 'rf_return' exceeds {RF_MAX_DAILY_DECIMAL} on a single session, "
                    "which indicates published percentages were not converted to decimal "
                    "returns"
                ),
                keys=_rf_keys(frame, too_high),
            )
        )
    return violations
