"""Input data contracts and explicit acquisition for Strata (STR-003, STR-004).

This module implements the responsibilities assigned to ``data.py`` in
``docs/architecture.md``: explicit acquisition adapters, schema and calendar
validation, and snapshot I/O. Feature, label, model, and accounting logic belong
to later tickets and are deliberately absent here.

Validation (STR-003) is deterministic and offline. It never fills, interpolates,
reorders, deduplicates, or drops rows. A table either satisfies its contract and
is returned unchanged, or :class:`DataContractError` is raised listing every
violated rule together with the offending keys.

Acquisition (STR-004) is an explicit operation, separate from computation. It
performs network I/O only through :func:`download_prices` and
:func:`download_risk_free`, both of which accept an injected transport so the
offline test suite never reaches a provider. Snapshots are immutable: a repeat
acquisition records a new vintage and an existing snapshot is never overwritten.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import platform
import re
import shutil
import urllib.request
import uuid
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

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
    # The calendar bounds must be requested explicitly: exchange_calendars defaults
    # to roughly the last twenty years, which would silently clip early history and
    # understate the expected sessions of a long research window.
    calendar = xcals.get_calendar(contract.name, start=first, end=last)
    schedule = calendar.schedule
    index = pd.DatetimeIndex(schedule.index)
    selected = schedule.loc[(index >= first) & (index <= last)]
    if len(selected) == 0:
        _raise_if(
            [
                Violation(
                    rule="empty_calendar",
                    table="calendar",
                    detail=(
                        f"the pinned calendar has no session in [{_format_date(first)}, "
                        f"{_format_date(last)}]"
                    ),
                )
            ]
        )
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


def validate_price_schema(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a ``daily_prices`` table's columns, dtypes, and typed values only.

    The schema half of :func:`validate_daily_prices`, for consumers that receive an
    already coverage-validated table and only need to confirm its shape before
    reading it. Returns the caller's table unchanged.
    """
    return _check_schema(frame, DAILY_PRICES_COLUMNS, "daily_prices")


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


# ===========================================================================
# STR-004: explicit acquisition, normalization, and immutable snapshots
# ===========================================================================

SNAPSHOT_SCHEMA_VERSION = "0.1"

# Explicit yfinance options. Every option is stated rather than defaulted, and the
# exact mapping is recorded in each snapshot manifest. Adjustment is off so raw and
# adjusted closes are both preserved, actions are requested so distributions and
# splits are retained for audit, and repair is disabled: the protocol forbids
# unapproved vendor repairs.
YFINANCE_DOWNLOAD_OPTIONS: Mapping[str, object] = {
    "interval": "1d",
    "auto_adjust": False,
    "back_adjust": False,
    "actions": True,
    "repair": False,
    "keepna": False,
    "prepost": False,
    "rounding": False,
    "progress": False,
    "threads": False,
    "group_by": "ticker",
    "multi_level_index": True,
    "ignore_tz": True,
    "timeout": 60,
}

# Provider column names expected under the options above.
YFINANCE_PRICE_FIELDS: Mapping[str, str] = {
    "Close": "raw_close",
    "Adj Close": "adjusted_close",
    "Dividends": "dividend",
    "Stock Splits": "split_ratio",
}

# Kenneth French daily research factors. Only the RF column is used, and only for
# evaluation; the protocol forbids using it as a predictor.
RF_SOURCE_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)
RF_SOURCE_COLUMN = "RF"
# Published values are percentages; the protocol requires decimal returns.
RF_PERCENT_TO_DECIMAL = 0.01
# Sentinels as published, before the percent-to-decimal conversion.
RF_SOURCE_SENTINELS: tuple[float, ...] = (-99.99, -999.0, -999.99)

_RF_DATE_PATTERN = re.compile(r"^\s*(\d{8})\s*,")
_SNAPSHOT_ID_DIGEST_CHARS = 12


def sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 hex digest of ``payload``."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


# ---------------------------------------------------------------------------
# Requests and raw downloads
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcquisitionRequest:
    """Explicit acquisition configuration. Nothing is inferred from the provider."""

    tickers: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    warmup_end: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tickers", tuple(dict.fromkeys(self.tickers)))
        object.__setattr__(self, "start", _as_session_label(self.start))
        object.__setattr__(self, "end", _as_session_label(self.end))
        if self.warmup_end is not None:
            object.__setattr__(self, "warmup_end", _as_session_label(self.warmup_end))
        violations: list[Violation] = []
        if not self.tickers:
            violations.append(
                Violation(
                    rule="tickers_declared",
                    table="acquisition_request",
                    detail="at least one ticker must be requested",
                )
            )
        if self.start > self.end:
            violations.append(
                Violation(
                    rule="window_order",
                    table="acquisition_request",
                    detail=(
                        f"start {_format_date(self.start)} is after end "
                        f"{_format_date(self.end)}"
                    ),
                )
            )
        _raise_if(violations)

    @property
    def coverage(self) -> CoverageWindow:
        """The coverage window the acquired tables are validated against."""
        return CoverageWindow(
            required_start=self.start,
            required_end=self.end,
            warmup_end=self.warmup_end,
        )


@dataclass(frozen=True)
class RawPriceDownload:
    """An exact provider-returned price table plus its provenance."""

    frame: pd.DataFrame
    request: AcquisitionRequest
    options: Mapping[str, object]
    library: str
    library_version: str
    retrieved_at: pd.Timestamp


@dataclass(frozen=True)
class RawRiskFreeDownload:
    """The original risk-free source payload bytes plus their provenance."""

    content: bytes
    url: str
    retrieved_at: pd.Timestamp
    # Resolved when the archive is probed; ``None`` until then, so the raw bytes of a
    # malformed payload survive as acquisition evidence.
    member_name: str | None = None


def download_prices(
    request: AcquisitionRequest,
    *,
    downloader: Callable[..., pd.DataFrame] | None = None,
) -> RawPriceDownload:
    """Download prices and corporate actions through the explicit yfinance adapter.

    This performs network I/O and is never called from a unit test; tests inject a
    ``downloader``. The provider table is returned exactly as received.
    """
    if downloader is None:
        import yfinance  # imported lazily so importing strata.data stays offline

        downloader = yfinance.download
        library_version = str(yfinance.__version__)
    else:
        library_version = "injected"

    # yfinance treats ``end`` as exclusive; request one day past the last session.
    options = dict(YFINANCE_DOWNLOAD_OPTIONS)
    retrieved_at = _utc_now()
    frame = downloader(
        list(request.tickers),
        start=_format_date(request.start),
        end=_format_date(request.end + pd.Timedelta("1D")),
        **options,
    )
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        _raise_if(
            [
                Violation(
                    rule="empty_response",
                    table="provider_prices",
                    detail=(
                        "the provider returned no rows for the requested tickers and "
                        f"range [{_format_date(request.start)}, "
                        f"{_format_date(request.end)}]"
                    ),
                )
            ]
        )
    return RawPriceDownload(
        frame=frame,
        request=request,
        options=options,
        library="yfinance",
        library_version=library_version,
        retrieved_at=retrieved_at,
    )


def download_risk_free(
    *,
    url: str = RF_SOURCE_URL,
    opener: Callable[[str], bytes] | None = None,
) -> RawRiskFreeDownload:
    """Download the Kenneth French daily factor archive, preserving the original bytes.

    Uses the standard library rather than an extra dependency. Tests inject
    ``opener``; no unit test reaches the network.

    This fetches bytes only and never inspects them, so a malformed payload is still
    available as acquisition evidence. Probing the archive is
    :func:`risk_free_member_name`, and parsing it is :func:`normalize_risk_free`.
    """
    if opener is None:

        def opener(target: str) -> bytes:
            request = urllib.request.Request(  # noqa: S310 - fixed https source
                target,
                headers={"User-Agent": "strata-research/0.1"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
                return response.read()

    retrieved_at = _utc_now()
    content = opener(url)
    return RawRiskFreeDownload(
        content=content,
        url=url,
        member_name=None,
        retrieved_at=retrieved_at,
    )


def risk_free_member_name(content: bytes) -> str:
    """Return the single CSV member of a risk-free archive, failing visibly otherwise."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    except zipfile.BadZipFile:
        _raise_if(
            [
                Violation(
                    rule="unreadable_archive",
                    table="provider_rf",
                    detail="the risk-free payload is not a readable zip archive",
                )
            ]
        )
    if len(names) != 1:
        _raise_if(
            [
                Violation(
                    rule="unexpected_archive",
                    table="provider_rf",
                    detail=(
                        "expected exactly one CSV member in the risk-free archive, "
                        f"found {len(names)}"
                    ),
                    keys=tuple(names),
                )
            ]
        )
    return names[0]


# ---------------------------------------------------------------------------
# Normalization to the STR-003 contracts
# ---------------------------------------------------------------------------


def normalize_prices(download: RawPriceDownload, *, snapshot_id: str) -> pd.DataFrame:
    """Normalize a provider price table into the ``daily_prices`` contract.

    Provider conventions are preserved as the data dictionary requires, so
    ``split_ratio`` keeps the provider's ``0.0``-means-no-split encoding and no
    value is rescaled, filled, or dropped. An unexpected provider schema fails
    visibly rather than being coerced.
    """
    frame = download.frame
    tickers = download.request.tickers
    violations: list[Violation] = []

    columns = frame.columns
    if not isinstance(columns, pd.MultiIndex) or columns.nlevels != 2:
        _raise_if(
            [
                Violation(
                    rule="unexpected_schema",
                    table="provider_prices",
                    detail=(
                        "expected a two-level (ticker, field) column index from the "
                        f"configured provider options, found {type(columns).__name__} "
                        f"with {getattr(columns, 'nlevels', 1)} level(s)"
                    ),
                )
            ]
        )

    available = set(columns)
    missing: list[str] = []
    for ticker in tickers:
        for field in YFINANCE_PRICE_FIELDS:
            if (ticker, field) not in available:
                missing.append(f"{ticker}|{field}")
    if missing:
        violations.append(
            Violation(
                rule="unexpected_schema",
                table="provider_prices",
                detail=(
                    "the provider response is missing required (ticker, field) columns; "
                    "the adapter does not substitute or infer provider fields"
                ),
                keys=tuple(missing),
            )
        )
    _raise_if(violations)

    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_convert(EXCHANGE_TIMEZONE).tz_localize(None)
    sessions = pd.DatetimeIndex(index).normalize()

    parts: list[pd.DataFrame] = []
    for ticker in tickers:
        block = {
            contract: pd.to_numeric(frame[(ticker, field)], errors="coerce").astype("float64")
            for field, contract in YFINANCE_PRICE_FIELDS.items()
        }
        part = pd.DataFrame(block)
        part.insert(0, "session_date", sessions)
        part.insert(0, "ticker", ticker)
        parts.append(part.reset_index(drop=True))

    table = pd.concat(parts, ignore_index=True)
    table["snapshot_id"] = snapshot_id
    table["ticker"] = table["ticker"].astype(object)
    table["snapshot_id"] = table["snapshot_id"].astype(object)
    ordered = [*DAILY_PRICES_COLUMNS]
    table = table[ordered]
    return table.sort_values(["ticker", "session_date"]).reset_index(drop=True)


def drop_provider_absent_sessions(table: pd.DataFrame) -> pd.DataFrame:
    """Remove rows the provider returned with no price at all.

    ``yfinance`` pads a multi-ticker frame to the union of all sessions, so a ticker
    that had not yet listed appears with every price field NaN. Those padded rows are
    not observations and are not vendor data: removing them is the opposite of
    imputation, and the resulting absences are then reported by coverage validation
    rather than hidden. Rows with a partial price record are kept so validation can
    reject them.
    """
    absent = (
        table["raw_close"].isna()
        & table["adjusted_close"].isna()
        & table["dividend"].isna()
        & table["split_ratio"].isna()
    )
    return table.loc[~absent].reset_index(drop=True)


@dataclass(frozen=True)
class RiskFreeParse:
    """A parsed risk-free table plus the sentinel evidence found in the source."""

    table: pd.DataFrame
    source_sentinels: tuple[str, ...]
    source_rows: int


def normalize_risk_free(download: RawRiskFreeDownload, *, snapshot_id: str) -> RiskFreeParse:
    """Parse the daily factor archive and convert published percentages to decimals.

    Every published value is divided by 100, including the source missing-value
    sentinels, which therefore survive into the normalized table in their decimal
    form and are rejected by :func:`validate_daily_rf`. Nothing is dropped or
    substituted, so a missing rate can never become a zero rate.
    """
    member = download.member_name or risk_free_member_name(download.content)
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        payload = archive.read(member)
    try:
        raw_text = payload.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as error:
        _raise_if(
            [
                Violation(
                    rule="unreadable_encoding",
                    table="provider_rf",
                    detail=(
                        f"archive member '{member}' is not valid UTF-8 at byte "
                        f"{error.start}: {error.reason}. The payload is preserved as "
                        "acquisition evidence and is never decoded with replacement "
                        "characters, which would silently corrupt observations"
                    ),
                )
            ]
        )

    lines = raw_text.splitlines()
    header_index = next(
        (
            position
            for position, line in enumerate(lines)
            if RF_SOURCE_COLUMN in [cell.strip() for cell in line.split(",")]
        ),
        None,
    )
    if header_index is None:
        _raise_if(
            [
                Violation(
                    rule="unexpected_schema",
                    table="provider_rf",
                    detail=(
                        f"no header row declaring a '{RF_SOURCE_COLUMN}' column was found "
                        f"in archive member '{member}'"
                    ),
                )
            ]
        )

    header = [cell.strip() for cell in lines[header_index].split(",")]
    rf_position = header.index(RF_SOURCE_COLUMN)

    dates: list[str] = []
    values: list[float] = []
    for line in lines[header_index + 1 :]:
        match = _RF_DATE_PATTERN.match(line)
        if match is None:
            if dates:
                break  # the daily block has ended (annual block or copyright notice)
            continue
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) <= rf_position:
            _raise_if(
                [
                    Violation(
                        rule="unexpected_schema",
                        table="provider_rf",
                        detail=(
                            f"row dated {match.group(1)} has {len(cells)} fields, too few "
                            f"to hold the '{RF_SOURCE_COLUMN}' column at position "
                            f"{rf_position}"
                        ),
                    )
                ]
            )
        cell = cells[rf_position]
        try:
            value = float(cell)
        except ValueError:
            _raise_if(
                [
                    Violation(
                        rule="nonnumeric_value",
                        table="provider_rf",
                        detail=(
                            f"row dated {match.group(1)} holds the non-numeric "
                            f"'{RF_SOURCE_COLUMN}' value {cell!r}; an unparseable rate is "
                            "reported, never coerced to a number or dropped"
                        ),
                        keys=(match.group(1),),
                    )
                ]
            )
        dates.append(match.group(1))
        values.append(value)

    if not dates:
        _raise_if(
            [
                Violation(
                    rule="empty_response",
                    table="provider_rf",
                    detail="the risk-free archive contained no daily observations",
                )
            ]
        )

    published = pd.Series(values, dtype="float64")
    sentinel_mask = pd.Series(False, index=published.index)
    for marker in RF_SOURCE_SENTINELS:
        sentinel_mask |= published.sub(marker).abs().le(RF_SENTINEL_TOLERANCE)

    try:
        session_dates = pd.to_datetime(pd.Series(dates), format="%Y%m%d")
    except ValueError as error:
        _raise_if(
            [
                Violation(
                    rule="invalid_session_date",
                    table="provider_rf",
                    detail=(f"the source carries an unparseable eight-digit date: {error}"),
                )
            ]
        )
    table = pd.DataFrame(
        {
            "session_date": session_dates,
            "rf_return": published * RF_PERCENT_TO_DECIMAL,
            "snapshot_id": pd.Series([snapshot_id] * len(dates), dtype=object),
        }
    )
    sentinels = tuple(_format_date(value) for value in session_dates[sentinel_mask].tolist())
    return RiskFreeParse(
        table=table.reset_index(drop=True),
        source_sentinels=sentinels,
        source_rows=len(dates),
    )


def restrict_sessions(table: pd.DataFrame, window: CoverageWindow) -> pd.DataFrame:
    """Return the rows of ``table`` whose session date lies inside ``window``.

    Used to narrow the full published risk-free history to the requested range. This
    is a declared selection of the requested window, not a repair: it removes no row
    inside the window and alters no value.
    """
    sessions = pd.DatetimeIndex(table["session_date"])
    mask = (sessions >= window.required_start) & (sessions <= window.required_end)
    return table.loc[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Corporate-action inspection
# ---------------------------------------------------------------------------

# A distribution worth at least this fraction of the session close, or an adjusted
# return diverging from the raw return by at least this much, is reported for human
# inspection. These are reporting thresholds only: nothing is repaired or excluded.
UNUSUAL_DISTRIBUTION_FRACTION = 0.01
UNUSUAL_ADJUSTMENT_DIVERGENCE = 0.01


def inspect_corporate_actions(
    table: pd.DataFrame,
    *,
    distribution_fraction: float = UNUSUAL_DISTRIBUTION_FRACTION,
    adjustment_divergence: float = UNUSUAL_ADJUSTMENT_DIVERGENCE,
) -> pd.DataFrame:
    """Report unusual distributions, splits, and raw/adjusted divergences.

    The protocol requires a human to inspect unusual adjustments, including the 2016
    XLF real-estate carve-out, before a snapshot is accepted for research. This
    function only surfaces candidates: it never repairs, excludes, or re-dates an
    observation.
    """
    rows: list[dict[str, object]] = []
    for ticker, block in table.groupby("ticker", sort=True):
        ordered = block.sort_values("session_date").reset_index(drop=True)
        raw_return = ordered["raw_close"].pct_change()
        adjusted_return = ordered["adjusted_close"].pct_change()
        divergence = (adjusted_return - raw_return).abs()
        fraction = ordered["dividend"] / ordered["raw_close"]
        flagged = (
            fraction.ge(distribution_fraction)
            | ordered["split_ratio"].gt(0.0)
            | divergence.ge(adjustment_divergence)
        )
        for position in ordered.index[flagged.fillna(False)]:
            reasons = []
            if fraction.iloc[position] >= distribution_fraction:
                reasons.append("large_distribution")
            if ordered.loc[position, "split_ratio"] > 0.0:
                reasons.append("split")
            if divergence.iloc[position] >= adjustment_divergence:
                reasons.append("raw_adjusted_divergence")
            rows.append(
                {
                    "ticker": ticker,
                    "session_date": ordered.loc[position, "session_date"],
                    "raw_close": ordered.loc[position, "raw_close"],
                    "adjusted_close": ordered.loc[position, "adjusted_close"],
                    "dividend": ordered.loc[position, "dividend"],
                    "split_ratio": ordered.loc[position, "split_ratio"],
                    "distribution_fraction": fraction.iloc[position],
                    "raw_adjusted_divergence": divergence.iloc[position],
                    "reasons": "+".join(reasons),
                }
            )
    report = pd.DataFrame(
        rows,
        columns=[
            "ticker",
            "session_date",
            "raw_close",
            "adjusted_close",
            "dividend",
            "split_ratio",
            "distribution_fraction",
            "raw_adjusted_divergence",
            "reasons",
        ],
    )
    if report.empty:
        report["session_date"] = report["session_date"].astype(SESSION_DATE_DTYPE)
    return report.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Snapshot manifests and storage
# ---------------------------------------------------------------------------

RAW_PRICES_PATH = "raw/prices_provider.parquet"
RAW_RISK_FREE_PATH = "raw/risk_free_source.zip"
NORMALIZED_PRICES_PATH = "normalized/daily_prices.parquet"
NORMALIZED_RISK_FREE_PATH = "normalized/daily_rf.parquet"
NORMALIZED_CALENDAR_PATH = "normalized/calendar.parquet"
MANIFEST_PATH = "manifest.json"

# Files an accepted snapshot stores. Verification is driven by the manifest's own
# file records rather than by this tuple, because a rejected attempt legitimately
# stores only the raw evidence it managed to preserve.
_SNAPSHOT_FILES: tuple[str, ...] = (
    RAW_PRICES_PATH,
    RAW_RISK_FREE_PATH,
    NORMALIZED_PRICES_PATH,
    NORMALIZED_RISK_FREE_PATH,
    NORMALIZED_CALENDAR_PATH,
)

# Snapshot identity format. Format 2 binds the stored payload contents to the
# identity; format 1 (absent marker) did not. The scheme is documented in README.md.
SNAPSHOT_FORMAT_VERSION = 2
SNAPSHOT_ID_DIGEST_CHARS = 16
LEGACY_SNAPSHOT_ID_DIGEST_CHARS = 12
_STAGING_PREFIX = ".staging-"

OUTCOME_ACCEPTED = "accepted"
OUTCOME_REJECTED = "rejected"

# Failure stages, so an acquisition failure, a source-schema failure, and a
# normalized-data validation failure are never conflated.
STAGE_ACQUISITION = "acquisition"
STAGE_SOURCE_SCHEMA = "source_schema"
STAGE_NORMALIZED_VALIDATION = "normalized_validation"

VALIDATION_NOT_EVALUATED = "not_evaluated"


@dataclass(frozen=True)
class Snapshot:
    """An immutable local snapshot or rejected attempt, reopened with verified hashes."""

    path: Path
    manifest: Mapping[str, object]
    prices: pd.DataFrame | None
    risk_free: pd.DataFrame | None
    calendar: pd.DataFrame | None

    @property
    def snapshot_id(self) -> str:
        return str(self.manifest["snapshot_id"])

    @property
    def status(self) -> str:
        """``accepted`` or ``rejected`` for this attempt.

        Format 2 manifests always declare ``outcome`` explicitly. The legacy
        ``validation.status`` fallback applies only to format 1, which predates the
        field; using it for format 2 would let a manifest with its outcome removed
        present itself as accepted.
        """
        if snapshot_format(self.manifest) == 1:
            summary = self.manifest["validation"]
            assert isinstance(summary, Mapping)
            return str(summary["status"])
        return str(self.manifest["outcome"])

    @property
    def failure(self) -> Mapping[str, object] | None:
        """Structured failure record when this attempt was rejected."""
        record = self.manifest.get("failure")
        return record if isinstance(record, Mapping) else None


def _canonical_json(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _canonical_digest(payload: object) -> str:
    return sha256_bytes(_canonical_json(payload))


def frame_digest(frame: pd.DataFrame, *, exclude: Sequence[str] = ()) -> str:
    """Digest a table's data deterministically, ignoring ``exclude``d columns.

    Hashes a canonical CSV rendering rather than the Parquet bytes, so the digest
    depends on the data rather than on writer internals. It is reproducible for a
    fixed environment, which is the reproducibility standard ``docs/architecture.md``
    declares; it is not a claim of stability across arbitrary pandas versions.
    """
    kept = [column for column in frame.columns if column not in set(exclude)]
    ordered = frame[kept]
    return sha256_bytes(ordered.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def _content_digests(
    *,
    provider_frame: pd.DataFrame | None,
    risk_free_bytes: bytes | None,
    normalized_prices: pd.DataFrame | None,
    normalized_risk_free: pd.DataFrame | None,
    calendar: pd.DataFrame | None,
) -> dict[str, str | None]:
    """Digest each stored payload.

    The normalized digests exclude ``snapshot_id``, which is the only column whose
    value derives from these digests. Excluding it is what keeps identity derivation
    strictly linear instead of circular; every other column, and therefore every
    observation, is bound.
    """
    return {
        "raw_prices": (
            None
            if provider_frame is None
            else frame_digest(_flatten_provider_frame(provider_frame))
        ),
        "raw_risk_free": None if risk_free_bytes is None else sha256_bytes(risk_free_bytes),
        "normalized_prices": (
            None
            if normalized_prices is None
            else frame_digest(normalized_prices, exclude=["snapshot_id"])
        ),
        "normalized_risk_free": (
            None
            if normalized_risk_free is None
            else frame_digest(normalized_risk_free, exclude=["snapshot_id"])
        ),
        "calendar": None if calendar is None else frame_digest(calendar),
    }


def build_snapshot_identity(
    *,
    retrieved_at: pd.Timestamp,
    provenance: Mapping[str, object],
    content_digests: Mapping[str, str | None],
) -> tuple[str, str, str]:
    """Derive ``(snapshot_id, identity_digest, content_digest)``.

    Identity binds the retrieval instant, the source provenance, and a digest of the
    actual stored payloads, so two acquisitions whose retrieval metadata matches but
    whose contents differ can never share an identity.
    """
    content_digest = _canonical_digest(dict(content_digests))
    identity_digest = _canonical_digest(
        {
            "format": SNAPSHOT_FORMAT_VERSION,
            "retrieved_at": pd.Timestamp(retrieved_at).tz_convert("UTC").isoformat(),
            "provenance": provenance,
            "content_digest": content_digest,
        }
    )
    stamp = pd.Timestamp(retrieved_at).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")
    snapshot_id = f"{stamp}-v{SNAPSHOT_FORMAT_VERSION}-{identity_digest[:SNAPSHOT_ID_DIGEST_CHARS]}"
    return snapshot_id, identity_digest, content_digest


def manifest_digest(manifest: Mapping[str, object]) -> str:
    """Digest a manifest, covering every field except the digest itself.

    Because ``files`` is inside the digested payload, the recorded SHA-256 and byte
    size of every stored file is protected: editing a payload and updating its
    checksum record invalidates this digest.
    """
    body = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    return _canonical_digest(body)


def snapshot_format(manifest: Mapping[str, object]) -> int:
    """Return the snapshot identity format a manifest was written in."""
    value = manifest.get("snapshot_format")
    return int(value) if isinstance(value, int) else 1


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", index=False, compression="snappy")


def _file_records(root: Path, names: Sequence[str]) -> dict[str, dict[str, object]]:
    return {
        name: {
            "sha256": sha256_file(root / name),
            "bytes": (root / name).stat().st_size,
        }
        for name in names
    }


def _provenance(
    prices_download: RawPriceDownload | None,
    rf_download: RawRiskFreeDownload | None,
    request: AcquisitionRequest,
    contract: CalendarContract,
) -> dict[str, object]:
    prices: dict[str, object] | None = None
    if prices_download is not None:
        prices = {
            "library": prices_download.library,
            "library_version": prices_download.library_version,
            "options": {key: str(value) for key, value in prices_download.options.items()},
            "retrieved_at": prices_download.retrieved_at.isoformat(),
            "tickers": list(prices_download.request.tickers),
        }
    risk_free: dict[str, object] | None = None
    if rf_download is not None:
        risk_free = {
            "url": rf_download.url,
            "archive_member": rf_download.member_name,
            "column": RF_SOURCE_COLUMN,
            "percent_to_decimal": RF_PERCENT_TO_DECIMAL,
            "source_sentinels": list(RF_SOURCE_SENTINELS),
            "retrieved_at": rf_download.retrieved_at.isoformat(),
        }
    return {
        "prices": prices,
        "risk_free": risk_free,
        "request": {
            "tickers": list(request.tickers),
            "start": _format_date(request.start),
            "end": _format_date(request.end),
            "warmup_end": (
                _format_date(request.warmup_end) if request.warmup_end is not None else None
            ),
        },
        "calendar": {
            "name": contract.name,
            "library_version": contract.library_version,
            "timezone": contract.timezone,
        },
    }


def _coverage_report(
    prices: pd.DataFrame | None,
    risk_free: pd.DataFrame | None,
    request: AcquisitionRequest,
) -> dict[str, object]:
    observed: dict[str, object] | None = None
    if prices is not None:
        observed = {}
        for ticker in request.tickers:
            block = prices.loc[prices["ticker"] == ticker, "session_date"]
            observed[ticker] = {
                "sessions": int(block.shape[0]),
                "first_session": _format_date(block.min()) if not block.empty else None,
                "last_session": _format_date(block.max()) if not block.empty else None,
            }
    rates: dict[str, object] | None = None
    if risk_free is not None:
        sessions = risk_free["session_date"]
        rates = {
            "sessions": int(sessions.shape[0]),
            "first_session": _format_date(sessions.min()) if not sessions.empty else None,
            "last_session": _format_date(sessions.max()) if not sessions.empty else None,
        }
    return {
        "requested": {
            "tickers": list(request.tickers),
            "start": _format_date(request.start),
            "end": _format_date(request.end),
            "warmup_end": (
                _format_date(request.warmup_end) if request.warmup_end is not None else None
            ),
        },
        "prices": observed,
        "risk_free": rates,
    }


def _validation_summary(
    prices: pd.DataFrame,
    risk_free: pd.DataFrame,
    calendar: pd.DataFrame,
    request: AcquisitionRequest,
) -> dict[str, object]:
    window = request.coverage
    violations: list[str] = []
    warmup: dict[str, object] = {}

    try:
        price_result = validate_daily_prices(
            prices, calendar=calendar, window=window, expected_tickers=request.tickers
        )
    except DataContractError as error:
        violations.extend(str(violation) for violation in error.violations)
    else:
        warmup["prices"] = [
            f"{ticker}|{_format_date(session)}"
            for ticker, session in price_result.warmup_gaps.itertuples(index=False, name=None)
        ]

    try:
        rf_result = validate_daily_rf(risk_free, calendar=calendar, window=window)
    except DataContractError as error:
        violations.extend(str(violation) for violation in error.violations)
    else:
        warmup["risk_free"] = [
            _format_date(session) for session in rf_result.warmup_gaps["session_date"]
        ]

    return {
        "status": OUTCOME_ACCEPTED if not violations else OUTCOME_REJECTED,
        "violations": violations,
        "declared_warmup_gaps": warmup,
    }


def failure_record(
    stage: str,
    error: BaseException,
    *,
    detail: str | None = None,
) -> dict[str, object]:
    """Build a structured failure record for a rejected acquisition attempt."""
    record: dict[str, object] = {
        "stage": stage,
        "category": type(error).__name__,
        "message": str(error),
        "rules": [],
        "keys": [],
    }
    if isinstance(error, DataContractError):
        record["rules"] = sorted(error.rules)
        record["keys"] = sorted({key for v in error.violations for key in v.keys})
        record["violations"] = [str(violation) for violation in error.violations]
    if detail is not None:
        record["detail"] = detail
    return record


def _publish(staging: Path, target: Path) -> None:
    """Atomically move a staged attempt into place, never overwriting an existing one."""
    if target.exists():
        shutil.rmtree(staging, ignore_errors=True)
        _raise_if(
            [
                Violation(
                    rule="never_overwrite",
                    table="snapshot",
                    detail=(
                        f"snapshot directory '{target}' already exists; a repeat "
                        "acquisition is recorded as a new vintage and an existing "
                        "snapshot is never overwritten or rewritten in place"
                    ),
                )
            ]
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(target)


def write_snapshot(
    root: Path,
    *,
    request: AcquisitionRequest,
    prices_download: RawPriceDownload | None = None,
    rf_download: RawRiskFreeDownload | None = None,
    calendar: pd.DataFrame | None = None,
    normalized_prices: pd.DataFrame | None = None,
    normalized_risk_free: pd.DataFrame | None = None,
    failure: Mapping[str, object] | None = None,
) -> Snapshot:
    """Freeze one acquisition attempt as an immutable, content-bound snapshot.

    Payloads are staged, hashed, bound into the identity, and only then published
    atomically under the derived ``snapshot_id``. An attempt whose normalization or
    parsing failed stores the raw evidence it did preserve together with a structured
    failure record, and no normalized table is fabricated for it.
    """
    root = Path(root)
    contract = calendar_contract()
    provenance = _provenance(prices_download, rf_download, request, contract)

    prices = None if normalized_prices is None else normalized_prices.copy()
    rates = None if normalized_risk_free is None else normalized_risk_free.copy()

    validation: dict[str, object]
    if prices is not None and rates is not None and calendar is not None:
        validation = _validation_summary(prices, rates, calendar, request)
    else:
        validation = {
            "status": VALIDATION_NOT_EVALUATED,
            "violations": [],
            "declared_warmup_gaps": {},
        }

    failure_entry = dict(failure) if failure is not None else None
    if failure_entry is None and validation["status"] == OUTCOME_REJECTED:
        failure_entry = {
            "stage": STAGE_NORMALIZED_VALIDATION,
            "category": "DataContractError",
            "message": "normalized tables violate their data contracts",
            "rules": [],
            "keys": [],
            "violations": list(validation["violations"]),
        }

    # An accepted snapshot must carry every required normalized dataset and must
    # have passed the complete required validation. A caller that supplies partial
    # inputs without declaring a failure has a defect, so this is an actionable
    # error rather than a snapshot quietly recorded as accepted.
    if failure_entry is None:
        missing = [
            name
            for name, table in (
                ("normalized_prices", prices),
                ("normalized_risk_free", rates),
                ("calendar", calendar),
            )
            if table is None
        ]
        if missing:
            _raise_if(
                [
                    Violation(
                        rule="incomplete_accepted",
                        table="snapshot",
                        detail=(
                            "an accepted snapshot requires every normalized dataset; "
                            "supply the missing tables, or declare a failure so the "
                            "attempt is recorded as rejected"
                        ),
                        keys=tuple(missing),
                    )
                ]
            )
    outcome = OUTCOME_REJECTED if failure_entry is not None else OUTCOME_ACCEPTED

    digests = _content_digests(
        provider_frame=None if prices_download is None else prices_download.frame,
        risk_free_bytes=None if rf_download is None else rf_download.content,
        normalized_prices=prices,
        normalized_risk_free=rates,
        calendar=calendar,
    )
    retrieved_at = (
        prices_download.retrieved_at
        if prices_download is not None
        else (rf_download.retrieved_at if rf_download is not None else _utc_now())
    )
    snapshot_id, identity_digest, content_digest = build_snapshot_identity(
        retrieved_at=retrieved_at,
        provenance=provenance,
        content_digests=digests,
    )

    if prices is not None:
        prices["snapshot_id"] = pd.Series([snapshot_id] * len(prices), dtype=object)
    if rates is not None:
        rates["snapshot_id"] = pd.Series([snapshot_id] * len(rates), dtype=object)

    staging = root / f"{_STAGING_PREFIX}{uuid.uuid4().hex}"
    try:
        staging.mkdir(parents=True)
        written: list[str] = []
        if prices_download is not None:
            _write_parquet(
                _flatten_provider_frame(prices_download.frame), staging / RAW_PRICES_PATH
            )
            written.append(RAW_PRICES_PATH)
        if rf_download is not None:
            target = staging / RAW_RISK_FREE_PATH
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(rf_download.content)
            written.append(RAW_RISK_FREE_PATH)
        if prices is not None:
            _write_parquet(prices, staging / NORMALIZED_PRICES_PATH)
            written.append(NORMALIZED_PRICES_PATH)
        if rates is not None:
            _write_parquet(rates, staging / NORMALIZED_RISK_FREE_PATH)
            written.append(NORMALIZED_RISK_FREE_PATH)
        if calendar is not None:
            _write_parquet(calendar, staging / NORMALIZED_CALENDAR_PATH)
            written.append(NORMALIZED_CALENDAR_PATH)

        manifest: dict[str, object] = {
            "snapshot_format": SNAPSHOT_FORMAT_VERSION,
            "snapshot_id": snapshot_id,
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "data_contract_version": SCHEMA_VERSION,
            "outcome": outcome,
            "failure": failure_entry,
            "identity": {
                "identity_digest": identity_digest,
                "content_digest": content_digest,
                "content_digests": dict(digests),
                "retrieved_at": pd.Timestamp(retrieved_at).tz_convert("UTC").isoformat(),
            },
            "sources": {
                "prices": provenance["prices"],
                "risk_free": (
                    None
                    if provenance["risk_free"] is None
                    else {
                        **provenance["risk_free"],
                        "source_rows": (None if rates is None else int(len(rates))),
                    }
                ),
            },
            "calendar": {
                **provenance["calendar"],
                "first_session": (
                    None if calendar is None else _format_date(calendar["session_date"].min())
                ),
                "last_session": (
                    None if calendar is None else _format_date(calendar["session_date"].max())
                ),
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
            "coverage": _coverage_report(prices, rates, request),
            "validation": validation,
            "files": _file_records(staging, written),
        }
        manifest["manifest_digest"] = manifest_digest(manifest)
        (staging / MANIFEST_PATH).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _publish(staging, root / snapshot_id)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return Snapshot(
        path=root / snapshot_id,
        manifest=manifest,
        prices=prices,
        risk_free=rates,
        calendar=calendar,
    )


def _flatten_provider_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten the provider's column index for Parquet without altering any value."""
    flat = frame.copy()
    if isinstance(flat.columns, pd.MultiIndex):
        flat.columns = ["|".join(str(level) for level in name) for name in flat.columns]
    else:
        flat.columns = [str(name) for name in flat.columns]
    flat.insert(0, "provider_index", [str(value) for value in frame.index])
    return flat.reset_index(drop=True)


def verify_snapshot(path: Path, *, require_content_binding: bool = False) -> Mapping[str, object]:
    """Verify a stored attempt's manifest integrity, file hashes, and identity.

    For format 2 the checks are, in order: the manifest digest (which covers the
    recorded checksums and sizes), every stored file's SHA-256 and byte size, the
    content digest recomputed from those files, and the identity derived from
    provenance plus that content digest. Editing a payload is caught by the file
    hash; editing a payload and its checksum record is caught by the manifest
    digest; doing both and re-digesting the manifest is caught by the identity,
    because the content digest no longer yields the stored ``snapshot_id``.

    Format 1 snapshots predate content binding. They are still verifiable against
    their recorded file hashes and legacy body digest, and are never rewritten, but
    their identity does not bind payload contents. Pass
    ``require_content_binding=True`` to reject them instead.

    This is reliable content binding and tamper detection, not authentication: an
    actor able to rewrite the whole directory, manifest and name together, can still
    produce a self-consistent snapshot.
    """
    path = Path(path)
    manifest_file = path / MANIFEST_PATH
    if not manifest_file.is_file():
        _raise_if(
            [
                Violation(
                    rule="missing_manifest",
                    table="snapshot",
                    detail=f"no manifest at '{manifest_file}'",
                )
            ]
        )
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    version = snapshot_format(manifest)

    if version == 1:
        if require_content_binding:
            _raise_if(
                [
                    Violation(
                        rule="legacy_format",
                        table="snapshot",
                        detail=(
                            f"snapshot '{path.name}' uses identity format 1, whose identity "
                            "does not bind payload contents; re-acquire it to obtain a "
                            "format 2 snapshot"
                        ),
                    )
                ]
            )
        return _verify_legacy_snapshot(path, manifest)

    violations: list[Violation] = []
    if manifest.get("manifest_digest") != manifest_digest(manifest):
        violations.append(
            Violation(
                rule="manifest_digest_mismatch",
                table="snapshot",
                detail=(
                    "the manifest does not match its recorded digest; the manifest has "
                    "been edited since the attempt was written, including any change to a "
                    "recorded file checksum or size"
                ),
            )
        )

    # The outcome declaration is settled before any file-level check, so a manifest
    # with no declared outcome fails on the outcome contract rather than
    # incidentally on a missing file record.
    violations.extend(_check_outcome_declared(manifest))
    _raise_if(violations)

    outcome = manifest["outcome"]
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        violations.append(
            Violation(
                rule="missing_file_record",
                table="snapshot",
                detail="the manifest has no file-record block",
            )
        )
        _raise_if(violations)
    if not files and outcome != OUTCOME_REJECTED:
        # An empty file block is legitimate only for a rejected attempt that never
        # acquired a payload; an accepted snapshot must store its datasets.
        violations.append(
            Violation(
                rule="missing_file_record",
                table="snapshot",
                detail=(
                    f"a snapshot with outcome '{outcome}' records no stored files; only a "
                    "rejected attempt that acquired no payload may be manifest-only"
                ),
            )
        )
        _raise_if(violations)

    violations.extend(_check_outcome_completeness(manifest, files))

    for name, record in sorted(files.items()):
        target = path / name
        if not target.is_file():
            violations.append(
                Violation(
                    rule="missing_file",
                    table="snapshot",
                    detail=f"recorded file '{name}' is absent from the snapshot",
                )
            )
            continue
        if sha256_file(target) != record.get("sha256"):
            violations.append(
                Violation(
                    rule="hash_mismatch",
                    table="snapshot",
                    detail=f"file '{name}' does not match its recorded SHA-256 digest",
                )
            )
        if target.stat().st_size != record.get("bytes"):
            violations.append(
                Violation(
                    rule="size_mismatch",
                    table="snapshot",
                    detail=f"file '{name}' does not match its recorded byte size",
                )
            )
    _raise_if(violations)

    violations.extend(_check_embedded_snapshot_ids(path, manifest, files))

    identity = manifest.get("identity") or {}
    recorded_digests = identity.get("content_digests") or {}
    if _canonical_digest(dict(recorded_digests)) != identity.get("content_digest"):
        violations.append(
            Violation(
                rule="content_digest_mismatch",
                table="snapshot",
                detail=(
                    "the recorded per-payload digests do not combine to the recorded "
                    "content digest"
                ),
            )
        )
    observed = _observed_content_digests(path, manifest)
    for key, expected in sorted(recorded_digests.items()):
        if key in observed and observed[key] != expected:
            violations.append(
                Violation(
                    rule="content_digest_mismatch",
                    table="snapshot",
                    detail=(
                        f"stored payload '{key}' does not match its recorded content " "digest"
                    ),
                )
            )

    provenance = _provenance_from_manifest(manifest)
    expected_id, expected_identity, expected_content = build_snapshot_identity(
        retrieved_at=pd.Timestamp(identity["retrieved_at"]),
        provenance=provenance,
        content_digests=recorded_digests,
    )
    if expected_content != identity.get("content_digest"):
        violations.append(
            Violation(
                rule="content_digest_mismatch",
                table="snapshot",
                detail="the recorded content digest is not derivable from its payload digests",
            )
        )
    if expected_identity != identity.get("identity_digest"):
        violations.append(
            Violation(
                rule="identity_digest_mismatch",
                table="snapshot",
                detail=(
                    "the recorded identity digest is not derivable from the retrieval "
                    "instant, provenance, and content digest"
                ),
            )
        )
    if expected_id != manifest.get("snapshot_id"):
        violations.append(
            Violation(
                rule="snapshot_id_mismatch",
                table="snapshot",
                detail=(
                    f"snapshot_id '{manifest.get('snapshot_id')}' does not match the "
                    f"identifier '{expected_id}' derived from the stored contents and "
                    "provenance"
                ),
            )
        )
    if path.name != manifest.get("snapshot_id"):
        violations.append(
            Violation(
                rule="snapshot_id_mismatch",
                table="snapshot",
                detail=(
                    f"directory name '{path.name}' does not match manifest snapshot_id "
                    f"'{manifest.get('snapshot_id')}'"
                ),
            )
        )
    _raise_if(violations)
    return manifest


def _check_outcome_declared(manifest: Mapping[str, object]) -> list[Violation]:
    """Require a format 2 manifest to declare an explicit, recognized outcome.

    Every format 2 snapshot states whether the attempt was accepted or rejected.
    Without that, an absent outcome would leave completeness unenforceable and the
    legacy ``validation.status`` fallback could present incomplete inputs as
    accepted.
    """
    if "outcome" not in manifest or manifest["outcome"] is None:
        return [
            Violation(
                rule="missing_outcome",
                table="snapshot",
                detail=(
                    "a format 2 manifest must declare an explicit 'outcome' of "
                    f"'{OUTCOME_ACCEPTED}' or '{OUTCOME_REJECTED}'"
                ),
            )
        ]
    outcome = manifest["outcome"]
    if not isinstance(outcome, str) or outcome not in (OUTCOME_ACCEPTED, OUTCOME_REJECTED):
        return [
            Violation(
                rule="invalid_outcome",
                table="snapshot",
                detail=(
                    f"outcome {outcome!r} is neither '{OUTCOME_ACCEPTED}' nor "
                    f"'{OUTCOME_REJECTED}'"
                ),
            )
        ]
    return []


def _check_outcome_completeness(
    manifest: Mapping[str, object], files: Mapping[str, object]
) -> list[Violation]:
    """Reject an accepted manifest that is not in fact fully validated.

    Enforced independently of the writer, so an edited or hand-assembled manifest
    cannot present incomplete inputs as accepted. Callers validate the outcome
    declaration first with :func:`_check_outcome_declared`, so by here the outcome
    is known to be exactly ``accepted`` or ``rejected``.
    """
    outcome = manifest.get("outcome")
    if outcome != OUTCOME_ACCEPTED:
        return []
    violations: list[Violation] = []

    status = (manifest.get("validation") or {}).get("status")
    if status != OUTCOME_ACCEPTED:
        violations.append(
            Violation(
                rule="incomplete_accepted",
                table="snapshot",
                detail=(
                    f"an accepted snapshot cannot record validation status '{status}'; "
                    "accepted means the complete required validation passed"
                ),
            )
        )
    if manifest.get("failure") is not None:
        violations.append(
            Violation(
                rule="incomplete_accepted",
                table="snapshot",
                detail="an accepted snapshot cannot carry a failure record",
            )
        )
    required = (
        NORMALIZED_PRICES_PATH,
        NORMALIZED_RISK_FREE_PATH,
        NORMALIZED_CALENDAR_PATH,
    )
    absent = tuple(name for name in required if name not in files)
    if absent:
        violations.append(
            Violation(
                rule="incomplete_accepted",
                table="snapshot",
                detail="an accepted snapshot must record every normalized dataset",
                keys=absent,
            )
        )
    coverage = manifest.get("coverage") or {}
    missing_coverage = tuple(name for name in ("prices", "risk_free") if coverage.get(name) is None)
    if missing_coverage:
        violations.append(
            Violation(
                rule="incomplete_accepted",
                table="snapshot",
                detail="an accepted snapshot must report observed coverage",
                keys=missing_coverage,
            )
        )
    return violations


def _check_embedded_snapshot_ids(
    path: Path, manifest: Mapping[str, object], files: Mapping[str, object]
) -> list[Violation]:
    """Verify each normalized table's embedded ``snapshot_id`` matches the manifest.

    The ``snapshot_id`` column is excluded from the content digests to keep identity
    derivation non-circular, so it is the one stored value the digests cannot bind.
    Checking it directly against the manifest closes that gap without reintroducing
    the circularity.
    """
    snapshot_id = manifest.get("snapshot_id")
    violations: list[Violation] = []
    for name in (NORMALIZED_PRICES_PATH, NORMALIZED_RISK_FREE_PATH):
        if name not in files or not (path / name).is_file():
            continue
        column = pd.read_parquet(path / name, engine="pyarrow", columns=["snapshot_id"])[
            "snapshot_id"
        ]
        embedded = sorted({str(value) for value in column.unique()})
        if embedded != [str(snapshot_id)]:
            violations.append(
                Violation(
                    rule="embedded_snapshot_id_mismatch",
                    table="snapshot",
                    detail=(
                        f"'{name}' embeds snapshot_id values that are not exactly "
                        f"['{snapshot_id}']"
                    ),
                    keys=tuple(embedded[:8]),
                )
            )
    return violations


def _observed_content_digests(path: Path, manifest: Mapping[str, object]) -> dict[str, str]:
    """Recompute payload digests from the stored files."""
    files = manifest.get("files") or {}
    observed: dict[str, str] = {}
    if RAW_RISK_FREE_PATH in files:
        observed["raw_risk_free"] = sha256_bytes((path / RAW_RISK_FREE_PATH).read_bytes())
    if RAW_PRICES_PATH in files:
        observed["raw_prices"] = frame_digest(
            pd.read_parquet(path / RAW_PRICES_PATH, engine="pyarrow")
        )
    if NORMALIZED_PRICES_PATH in files:
        observed["normalized_prices"] = frame_digest(
            pd.read_parquet(path / NORMALIZED_PRICES_PATH, engine="pyarrow"),
            exclude=["snapshot_id"],
        )
    if NORMALIZED_RISK_FREE_PATH in files:
        observed["normalized_risk_free"] = frame_digest(
            pd.read_parquet(path / NORMALIZED_RISK_FREE_PATH, engine="pyarrow"),
            exclude=["snapshot_id"],
        )
    if NORMALIZED_CALENDAR_PATH in files:
        observed["calendar"] = frame_digest(
            _restore_calendar_dtypes(
                pd.read_parquet(path / NORMALIZED_CALENDAR_PATH, engine="pyarrow")
            )
        )
    return observed


def _provenance_from_manifest(manifest: Mapping[str, object]) -> dict[str, object]:
    """Rebuild the identity provenance payload exactly as the writer formed it."""
    sources = manifest.get("sources") or {}
    risk_free = sources.get("risk_free")
    if isinstance(risk_free, Mapping):
        risk_free = {key: value for key, value in risk_free.items() if key != "source_rows"}
    calendar = dict(manifest.get("calendar") or {})
    return {
        "prices": sources.get("prices"),
        "risk_free": risk_free,
        "request": (manifest.get("coverage") or {}).get("requested"),
        "calendar": {
            "name": calendar.get("name"),
            "library_version": calendar.get("library_version"),
            "timezone": calendar.get("timezone"),
        },
    }


def _verify_legacy_snapshot(path: Path, manifest: Mapping[str, object]) -> Mapping[str, object]:
    """Verify a format 1 snapshot against its recorded hashes and legacy body digest."""
    violations: list[Violation] = []
    body = {
        key: value
        for key, value in manifest.items()
        if key not in {"snapshot_id", "manifest_digest", "files"}
    }
    if _canonical_digest(body) != manifest.get("manifest_digest"):
        violations.append(
            Violation(
                rule="manifest_digest_mismatch",
                table="snapshot",
                detail=(
                    "the format 1 manifest body does not match its recorded digest; note "
                    "that this legacy digest never covered the recorded file checksums"
                ),
            )
        )
    if path.name != manifest.get("snapshot_id"):
        violations.append(
            Violation(
                rule="snapshot_id_mismatch",
                table="snapshot",
                detail=(
                    f"directory name '{path.name}' does not match manifest snapshot_id "
                    f"'{manifest.get('snapshot_id')}'"
                ),
            )
        )
    for name, record in sorted((manifest.get("files") or {}).items()):
        target = path / name
        if not target.is_file():
            violations.append(
                Violation(
                    rule="missing_file",
                    table="snapshot",
                    detail=f"recorded file '{name}' is absent from the snapshot",
                )
            )
            continue
        if sha256_file(target) != record.get("sha256"):
            violations.append(
                Violation(
                    rule="hash_mismatch",
                    table="snapshot",
                    detail=f"file '{name}' does not match its recorded SHA-256 digest",
                )
            )
    _raise_if(violations)
    return manifest


def _restore_calendar_dtypes(calendar: pd.DataFrame) -> pd.DataFrame:
    calendar = calendar.copy()
    calendar["calendar_name"] = calendar["calendar_name"].astype(object)
    calendar["calendar_version"] = calendar["calendar_version"].astype(object)
    return calendar


def open_snapshot(
    path: Path, *, revalidate: bool = True, require_content_binding: bool = False
) -> Snapshot:
    """Reopen a stored attempt offline, verifying integrity before reading its tables.

    Reads only local files and performs no network I/O. A rejected attempt reopens
    with whatever tables it preserved; its missing normalized tables are ``None``
    rather than fabricated.
    """
    path = Path(path)
    manifest = verify_snapshot(path, require_content_binding=require_content_binding)
    files = manifest.get("files") or {}

    prices = None
    if NORMALIZED_PRICES_PATH in files:
        prices = pd.read_parquet(path / NORMALIZED_PRICES_PATH, engine="pyarrow")
        prices["ticker"] = prices["ticker"].astype(object)
        prices["snapshot_id"] = prices["snapshot_id"].astype(object)
    rates = None
    if NORMALIZED_RISK_FREE_PATH in files:
        rates = pd.read_parquet(path / NORMALIZED_RISK_FREE_PATH, engine="pyarrow")
        rates["snapshot_id"] = rates["snapshot_id"].astype(object)
    calendar = None
    if NORMALIZED_CALENDAR_PATH in files:
        calendar = _restore_calendar_dtypes(
            pd.read_parquet(path / NORMALIZED_CALENDAR_PATH, engine="pyarrow")
        )

    # Independent of the manifest's own claims: an accepted snapshot must actually
    # yield every normalized dataset once reopened.
    if manifest.get("outcome") == OUTCOME_ACCEPTED:
        absent = tuple(
            name
            for name, table in (
                (NORMALIZED_PRICES_PATH, prices),
                (NORMALIZED_RISK_FREE_PATH, rates),
                (NORMALIZED_CALENDAR_PATH, calendar),
            )
            if table is None
        )
        if absent:
            _raise_if(
                [
                    Violation(
                        rule="incomplete_accepted",
                        table="snapshot",
                        detail=(
                            "an accepted snapshot did not yield every normalized dataset "
                            "on reopening"
                        ),
                        keys=absent,
                    )
                ]
            )

    if revalidate and prices is not None and rates is not None and calendar is not None:
        requested = (manifest.get("coverage") or {}).get("requested") or {}
        request = AcquisitionRequest(
            tickers=tuple(requested["tickers"]),
            start=pd.Timestamp(requested["start"]),
            end=pd.Timestamp(requested["end"]),
            warmup_end=(
                pd.Timestamp(requested["warmup_end"])
                if requested.get("warmup_end") is not None
                else None
            ),
        )
        summary = _validation_summary(prices, rates, calendar, request)
        recorded = (manifest.get("validation") or {}).get("status")
        if summary["status"] != recorded:
            _raise_if(
                [
                    Violation(
                        rule="validation_status_mismatch",
                        table="snapshot",
                        detail=(
                            f"reopened snapshot validates as '{summary['status']}' but the "
                            f"manifest records '{recorded}'"
                        ),
                    )
                ]
            )
    return Snapshot(
        path=path,
        manifest=manifest,
        prices=prices,
        risk_free=rates,
        calendar=calendar,
    )


def acquire_snapshot(
    root: Path,
    request: AcquisitionRequest,
    *,
    downloader: Callable[..., pd.DataFrame] | None = None,
    opener: Callable[[str], bytes] | None = None,
    calendar_padding_days: int = 10,
) -> Snapshot:
    """Download, preserve, normalize, validate, and freeze one acquisition vintage.

    This is the explicit network operation; computation never calls it. Evidence is
    preserved before anything can discard it: the provider table and the original
    source bytes are captured first, and if parsing, normalization, or validation
    then fails, the attempt is still frozen with that raw evidence and a structured
    failure record. A rejected attempt never fabricates a normalized table, and a
    repeat acquisition records a new vintage rather than replacing one.
    """
    root = Path(root)
    prices_download: RawPriceDownload | None = None
    rf_download: RawRiskFreeDownload | None = None

    # Stage 1: acquisition. Nothing is parsed, so a transport or empty-response
    # failure is recorded with whatever provenance exists.
    try:
        prices_download = download_prices(request, downloader=downloader)
        rf_download = download_risk_free(opener=opener)
    except Exception as error:
        # `Exception` deliberately excludes KeyboardInterrupt and SystemExit, which
        # must propagate rather than be recorded as a provider failure.
        return write_snapshot(
            root,
            request=request,
            prices_download=prices_download,
            rf_download=rf_download,
            failure=failure_record(STAGE_ACQUISITION, error),
        )

    calendar = build_session_calendar(
        request.start - pd.Timedelta(f"{calendar_padding_days}D"),
        request.end + pd.Timedelta(f"{calendar_padding_days}D"),
    )

    # Stage 2: parsing and normalization. The raw payloads are already in hand, so a
    # schema failure is frozen together with the evidence that produced it.
    try:
        normalized_prices = drop_provider_absent_sessions(
            normalize_prices(prices_download, snapshot_id="pending")
        )
        parse = normalize_risk_free(rf_download, snapshot_id="pending")
        normalized_rf = restrict_sessions(parse.table, request.coverage)
    except Exception as error:
        # Every expected schema, decoding, conversion, and parsing failure raises
        # DataContractError with a named rule. `Exception` is the safety net: an
        # unforeseen parse error must still preserve the payloads already in hand
        # rather than discard them. KeyboardInterrupt and SystemExit are not
        # subclasses of Exception and so still propagate.
        return write_snapshot(
            root,
            request=request,
            prices_download=prices_download,
            rf_download=rf_download,
            calendar=calendar,
            failure=failure_record(STAGE_SOURCE_SCHEMA, error),
        )

    # Stage 3: contract validation of the normalized tables, recorded by write_snapshot.
    return write_snapshot(
        root,
        request=request,
        prices_download=prices_download,
        rf_download=rf_download,
        calendar=calendar,
        normalized_prices=normalized_prices,
        normalized_risk_free=normalized_rf,
    )
