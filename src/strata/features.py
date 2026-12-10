"""Six backward-looking features and separate forward labels for Strata (STR-005).

This module implements the responsibilities assigned to ``features.py`` in
``docs/architecture.md``: the six fixed feature formulas and, separately, forward
label construction. It fits nothing, imputes nothing, selects nothing, and never
joins future prices into predictors. Training eligibility and decision-month
splits belong to STR-006; models, portfolios, and metrics to later tickets.

Every boundary comes from the pinned XNYS calendar, never from whichever vendor
rows happen to exist. For signal month ``t`` (``docs/research_protocol.md``):

1. the feature cutoff is 18:00 America/New_York on the last session of ``t``;
2. entry is the regular-session close of the first session of ``t+1``;
3. exit is the regular-session close of the first session of ``t+2``;
4. the label becomes available at 18:00 America/New_York on the exit session.

Features and labels are produced by separate functions into separate tables.
:func:`join_observations` builds the joined audit view the data dictionary
describes, which is for inspection only: :func:`predictor_matrix` is the only
supported way to obtain model inputs, and :func:`assert_no_future_columns`
rejects a frame carrying future-dependent columns.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strata import data
from strata.data import DataContractError, Violation

# --- fixed feature definitions -------------------------------------------

FEATURE_NAMES: tuple[str, ...] = (
    "mom_12_skip1",
    "mom_6_skip1",
    "return_3m",
    "return_1m",
    "volatility_63",
    "distance_high_252",
)

# Momentum skips the most recent month: the numerator is P[t-1], not P[t].
MOMENTUM_SKIP_MONTHS = 1
MOM_12_LOOKBACK_MONTHS = 12
MOM_6_LOOKBACK_MONTHS = 6
RETURN_3M_LOOKBACK_MONTHS = 3
RETURN_1M_LOOKBACK_MONTHS = 1

# 63 daily returns need 64 consecutive closes; the extra close is the base of the
# first return.
VOLATILITY_RETURNS = 63
VOLATILITY_CLOSES = VOLATILITY_RETURNS + 1
VOLATILITY_DDOF = 1
TRADING_DAYS_PER_YEAR = 252
HIGH_LOOKBACK_CLOSES = 252

# The deepest monthly anchor any feature needs, which sets the monthly warm-up.
MAX_MONTHLY_LOOKBACK = MOM_12_LOOKBACK_MONTHS
# The deepest daily window any feature needs, which sets the daily warm-up.
MAX_DAILY_LOOKBACK = max(VOLATILITY_CLOSES, HIGH_LOOKBACK_CLOSES)

# The protocol fixes both the feature cutoff and label availability at the same
# exchange-local clock time on their respective sessions.
AVAILABILITY_LOCAL_TIME: dt.time = data.FEATURE_CUTOFF_LOCAL_TIME

MONTH_LABEL_DTYPE = data.SESSION_DATE_DTYPE
UTC_TIMESTAMP_DTYPE = data.UTC_TIMESTAMP_DTYPE

FEATURES_KEY: tuple[str, ...] = ("ticker", "entry_month")
LABELS_KEY: tuple[str, ...] = ("ticker", "entry_month")

FEATURES_COLUMNS: tuple[str, ...] = (
    "ticker",
    "entry_month",
    "signal_month",
    "signal_session",
    "feature_asof",
    "entry_session",
    "execution_at",
    *FEATURE_NAMES,
)

LABEL_VALUE_COLUMNS: tuple[str, ...] = ("raw_return", "relative_label")

LABELS_COLUMNS: tuple[str, ...] = (
    "ticker",
    "entry_month",
    "entry_session",
    "execution_at",
    "exit_session",
    "label_end",
    "label_available_at",
    *LABEL_VALUE_COLUMNS,
)

# Decision timestamps both tables carry for the same key. They come from one
# :func:`decision_timing` call per entry month, so the two tables must agree on them;
# :func:`join_observations` checks that before dropping the labels' copies.
SHARED_TIMESTAMP_COLUMNS: tuple[str, ...] = ("entry_session", "execution_at")

# Columns whose value depends on prices after the feature cutoff. None of these may
# reach a model as an input.
FUTURE_DEPENDENT_COLUMNS: tuple[str, ...] = (
    "exit_session",
    "label_end",
    "label_available_at",
    *LABEL_VALUE_COLUMNS,
)

# The complete ranking cohort. SPY is the benchmark and is never a candidate, so it
# receives neither features nor labels.
COHORT_SIZE = len(data.UNIVERSE)


# --- month labels ---------------------------------------------------------


def load_research_inputs(path: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load prices and calendar from a snapshot fit for research computation.

    Requires an accepted, content-bound format 2 snapshot: content binding is
    demanded, so a legacy format 1 vintage is refused rather than silently loaded,
    and a rejected attempt is refused because its inputs never passed validation.
    Reads only local files, never downloads, and never modifies the snapshot.
    """
    snapshot = data.open_snapshot(path, require_content_binding=True)
    if snapshot.status != data.OUTCOME_ACCEPTED:
        _raise(
            "snapshot",
            "not_accepted",
            (
                f"snapshot '{snapshot.snapshot_id}' has outcome '{snapshot.status}'; "
                "research computation requires an accepted snapshot whose inputs passed "
                "the complete required validation"
            ),
        )
    if snapshot.prices is None or snapshot.calendar is None:
        _raise(
            "snapshot",
            "incomplete_accepted",
            f"snapshot '{snapshot.snapshot_id}' did not yield prices and a calendar",
        )
    return snapshot.prices, snapshot.calendar


def month_label(value: object) -> pd.Timestamp:
    """Normalize a date to its calendar month label: the first day of that month.

    Month labels are timezone-naive, like session dates: a month is a calendar
    label, not an instant.
    """
    stamp = pd.Timestamp(value)
    if stamp.tz is not None:
        _raise(
            "month_label",
            "month_label_naive",
            f"month label {stamp!s} is timezone-aware; months are calendar labels",
        )
    return pd.Timestamp(year=stamp.year, month=stamp.month, day=1)


def shift_months(label: object, months: int) -> pd.Timestamp:
    """Shift a month label by whole calendar months."""
    start = month_label(label)
    total = start.year * 12 + (start.month - 1) + months
    return pd.Timestamp(year=total // 12, month=(total % 12) + 1, day=1)


def entry_month_range(first: object, last: object) -> tuple[pd.Timestamp, ...]:
    """Enumerate inclusive entry-month labels from ``first`` to ``last``."""
    start = month_label(first)
    end = month_label(last)
    if start > end:
        _raise(
            "entry_month_range",
            "month_order",
            f"first entry month {start.date()} is after last {end.date()}",
        )
    months: list[pd.Timestamp] = []
    cursor = start
    while cursor <= end:
        months.append(cursor)
        cursor = shift_months(cursor, 1)
    return tuple(months)


def _raise(table: str, rule: str, detail: str, keys: Sequence[str] = ()) -> None:
    raise DataContractError([Violation(rule=rule, table=table, detail=detail, keys=tuple(keys))])


def _at_local_time(session_date: object, local_time: dt.time) -> pd.Timestamp:
    """Return a session's exchange-local clock time as a UTC instant."""
    label = pd.Timestamp(session_date)
    naive = pd.Timestamp(dt.datetime.combine(label.date(), local_time))
    return naive.tz_localize(data.EXCHANGE_TIMEZONE).tz_convert("UTC")


# --- decision timing ------------------------------------------------------


@dataclass(frozen=True)
class DecisionTiming:
    """Every boundary of one decision month, derived from the pinned calendar.

    Session fields are timezone-naive exchange-local calendar labels; instants are
    timezone-aware UTC.
    """

    entry_month: pd.Timestamp
    signal_month: pd.Timestamp
    signal_session: pd.Timestamp
    feature_asof: pd.Timestamp
    entry_session: pd.Timestamp
    execution_at: pd.Timestamp
    exit_session: pd.Timestamp
    label_end: pd.Timestamp
    label_available_at: pd.Timestamp


def decision_timing(calendar: pd.DataFrame, entry_month: object) -> DecisionTiming:
    """Derive the cutoff, entry, exit, and availability boundaries for one entry month.

    The signal month is the calendar month before ``entry_month``; the exit falls in
    the month after it. Calendar-month membership alone never establishes a boundary:
    each one is the first or last *exchange session* of its month.
    """
    entry = month_label(entry_month)
    signal = shift_months(entry, -1)
    exit_month = shift_months(entry, 1)

    signal_session = data.last_session_of_month(calendar, signal.year, signal.month)
    entry_session = data.first_session_of_month(calendar, entry.year, entry.month)
    exit_session = data.first_session_of_month(calendar, exit_month.year, exit_month.month)

    return DecisionTiming(
        entry_month=entry,
        signal_month=signal,
        signal_session=signal_session,
        feature_asof=_at_local_time(signal_session, AVAILABILITY_LOCAL_TIME),
        entry_session=entry_session,
        execution_at=data.session_close(calendar, entry_session),
        exit_session=exit_session,
        label_end=data.session_close(calendar, exit_session),
        label_available_at=_at_local_time(exit_session, AVAILABILITY_LOCAL_TIME),
    )


# --- price access ---------------------------------------------------------


@dataclass(frozen=True)
class _Series:
    """One ticker's ascending adjusted-close series."""

    ticker: str
    sessions: pd.DatetimeIndex
    closes: np.ndarray
    position: dict[pd.Timestamp, int]


def _build_series(prices: pd.DataFrame, tickers: Sequence[str]) -> dict[str, _Series]:
    data.validate_price_schema(prices)
    missing = tuple(ticker for ticker in tickers if ticker not in set(prices["ticker"]))
    if missing:
        _raise(
            "features",
            "missing_ticker",
            "the price table holds no observations for requested tickers",
            missing,
        )
    series: dict[str, _Series] = {}
    for ticker in tickers:
        block = (
            prices.loc[prices["ticker"] == ticker, ["session_date", "adjusted_close"]]
            .sort_values("session_date")
            .reset_index(drop=True)
        )
        sessions = pd.DatetimeIndex(block["session_date"])
        if sessions.has_duplicates:
            duplicated = sessions[sessions.duplicated()].unique()
            _raise(
                "features",
                "duplicate_key",
                f"ticker {ticker} has more than one observation on a session",
                tuple(d.strftime("%Y-%m-%d") for d in duplicated),
            )
        series[ticker] = _Series(
            ticker=ticker,
            sessions=sessions,
            closes=block["adjusted_close"].to_numpy(dtype="float64"),
            position={session: index for index, session in enumerate(sessions)},
        )
    return series


def _close_on(series: _Series, session: pd.Timestamp, context: str) -> float:
    index = series.position.get(session)
    if index is None:
        _raise(
            "features",
            "missing_session_observation",
            (
                f"ticker {series.ticker} has no observation on "
                f"{session.strftime('%Y-%m-%d')}, required as {context}"
            ),
            (f"{series.ticker}|{session.strftime('%Y-%m-%d')}",),
        )
    return float(series.closes[index])


def _trailing_window(
    series: _Series,
    calendar_sessions: pd.DatetimeIndex,
    calendar_position: dict[pd.Timestamp, int],
    end_session: pd.Timestamp,
    length: int,
    context: str,
) -> np.ndarray:
    """Return the ``length`` closes ending at ``end_session``, or fail explicitly.

    The observed sessions must be exactly the pinned calendar's last ``length``
    sessions at or before ``end_session``. A short history or an interior gap is an
    error, never a window silently stretched further back.
    """
    cal_index = calendar_position.get(end_session)
    if cal_index is None:
        _raise(
            "features",
            "unknown_session",
            f"{end_session.strftime('%Y-%m-%d')} is not a session of the pinned calendar",
        )
    if cal_index + 1 < length:
        _raise(
            "features",
            "insufficient_calendar_history",
            (
                f"the pinned calendar holds {cal_index + 1} sessions up to "
                f"{end_session.strftime('%Y-%m-%d')}, fewer than the {length} required "
                f"for {context}; extend the calendar"
            ),
        )
    expected = calendar_sessions[cal_index - length + 1 : cal_index + 1]

    end_index = series.position.get(end_session)
    if end_index is None:
        _raise(
            "features",
            "missing_session_observation",
            (
                f"ticker {series.ticker} has no observation on "
                f"{end_session.strftime('%Y-%m-%d')}, required as {context}"
            ),
            (f"{series.ticker}|{end_session.strftime('%Y-%m-%d')}",),
        )
    if end_index + 1 < length:
        _raise(
            "features",
            "insufficient_daily_history",
            (
                f"ticker {series.ticker} has {end_index + 1} observations up to "
                f"{end_session.strftime('%Y-%m-%d')}, fewer than the {length} closes "
                f"required for {context}; the declared warm-up is incomplete"
            ),
            (f"{series.ticker}|{end_session.strftime('%Y-%m-%d')}",),
        )
    observed = series.sessions[end_index - length + 1 : end_index + 1]
    if not observed.equals(expected):
        absent = expected.difference(observed)
        _raise(
            "features",
            "incomplete_daily_window",
            (
                f"ticker {series.ticker} is missing sessions inside the {length}-close "
                f"window ending {end_session.strftime('%Y-%m-%d')} required for "
                f"{context}; the window is never stretched further back to compensate"
            ),
            tuple(d.strftime("%Y-%m-%d") for d in absent[:8]),
        )
    return series.closes[end_index - length + 1 : end_index + 1]


# --- features -------------------------------------------------------------


def _monthly_anchor(
    calendar: pd.DataFrame, signal_month: pd.Timestamp, months_back: int
) -> pd.Timestamp:
    target = shift_months(signal_month, -months_back)
    return data.last_session_of_month(calendar, target.year, target.month)


def build_features(
    prices: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    entry_months: Iterable[object],
    tickers: Sequence[str] = data.UNIVERSE,
) -> pd.DataFrame:
    """Compute the six features for each requested ticker and entry month.

    Every input price refers to a session at or before the feature cutoff, so a
    change to any later price cannot alter these values. The returned table carries
    no label and no future-dependent column.

    Raises :class:`DataContractError` when a required monthly anchor or daily window
    is absent; insufficient history is reported, never filled or approximated.
    """
    months = tuple(month_label(value) for value in entry_months)
    if not months:
        _raise("features", "no_entry_months", "no entry months were requested")
    if len(set(months)) != len(months):
        _raise("features", "duplicate_key", "entry months contain duplicates")
    requested = tuple(dict.fromkeys(tickers))
    if not requested:
        _raise("features", "no_tickers", "no tickers were requested")

    series = _build_series(prices, requested)
    calendar_sessions = data.session_index(calendar)
    calendar_position = {session: index for index, session in enumerate(calendar_sessions)}

    rows: list[dict[str, object]] = []
    for entry_month in months:
        timing = decision_timing(calendar, entry_month)
        signal_month = timing.signal_month
        anchors = {
            lookback: _monthly_anchor(calendar, signal_month, lookback)
            for lookback in (
                0,
                RETURN_1M_LOOKBACK_MONTHS,
                RETURN_3M_LOOKBACK_MONTHS,
                MOM_6_LOOKBACK_MONTHS,
                MOM_12_LOOKBACK_MONTHS,
            )
        }
        for ticker in requested:
            block = series[ticker]
            closes = {
                lookback: _close_on(
                    block,
                    session,
                    f"the P[t-{lookback}] monthly anchor for signal month "
                    f"{signal_month.strftime('%Y-%m')}",
                )
                for lookback, session in anchors.items()
            }
            skip = closes[MOMENTUM_SKIP_MONTHS]
            volatility_window = _trailing_window(
                block,
                calendar_sessions,
                calendar_position,
                timing.signal_session,
                VOLATILITY_CLOSES,
                f"volatility_63 ({VOLATILITY_RETURNS} returns from {VOLATILITY_CLOSES} closes)",
            )
            high_window = _trailing_window(
                block,
                calendar_sessions,
                calendar_position,
                timing.signal_session,
                HIGH_LOOKBACK_CLOSES,
                f"distance_high_252 ({HIGH_LOOKBACK_CLOSES} closes)",
            )
            daily_returns = volatility_window[1:] / volatility_window[:-1] - 1.0
            rows.append(
                {
                    "ticker": ticker,
                    "entry_month": entry_month,
                    "signal_month": signal_month,
                    "signal_session": timing.signal_session,
                    "feature_asof": timing.feature_asof,
                    "entry_session": timing.entry_session,
                    "execution_at": timing.execution_at,
                    "mom_12_skip1": skip / closes[MOM_12_LOOKBACK_MONTHS] - 1.0,
                    "mom_6_skip1": skip / closes[MOM_6_LOOKBACK_MONTHS] - 1.0,
                    "return_3m": closes[0] / closes[RETURN_3M_LOOKBACK_MONTHS] - 1.0,
                    "return_1m": closes[0] / closes[RETURN_1M_LOOKBACK_MONTHS] - 1.0,
                    "volatility_63": float(
                        np.std(daily_returns, ddof=VOLATILITY_DDOF) * np.sqrt(TRADING_DAYS_PER_YEAR)
                    ),
                    "distance_high_252": closes[0] / float(high_window.max()) - 1.0,
                }
            )

    frame = pd.DataFrame(rows, columns=list(FEATURES_COLUMNS))
    return _typed_features(frame)


def _typed_features(frame: pd.DataFrame) -> pd.DataFrame:
    typed = frame.copy()
    typed["ticker"] = typed["ticker"].astype(object)
    for column in ("entry_month", "signal_month", "signal_session", "entry_session"):
        typed[column] = typed[column].astype(MONTH_LABEL_DTYPE)
    for column in ("feature_asof", "execution_at"):
        typed[column] = pd.to_datetime(typed[column], utc=True)
    for column in FEATURE_NAMES:
        typed[column] = typed[column].astype("float64")
    return typed.sort_values(["entry_month", "ticker"]).reset_index(drop=True)


# --- labels ---------------------------------------------------------------


def _require_approved_cohort(tickers: Sequence[str]) -> tuple[str, ...]:
    """Require exactly the approved ranking universe and return it in canonical order.

    The ranking cohort is fixed by ``docs/research_protocol.md``; label construction
    is not a place to choose one. Membership is compared as a set, so any ordering of
    the approved nine is accepted, while a missing, unexpected, or duplicated request
    is rejected with the offending tickers named. SPY is the benchmark and is
    therefore rejected here like any other non-member: a cross-sectional mean that
    included it would not be the cohort's.

    Returning canonical order makes the cohort mean and the emitted rows independent
    of the request's ordering, not merely equivalent to it.
    """
    requested = tuple(str(ticker) for ticker in tickers)
    approved = frozenset(data.UNIVERSE)
    seen = set(requested)
    missing = tuple(ticker for ticker in data.UNIVERSE if ticker not in seen)
    unexpected = tuple(sorted({ticker for ticker in requested if ticker not in approved}))
    duplicated = tuple(sorted({ticker for ticker in seen if requested.count(ticker) > 1}))
    if missing or unexpected or duplicated:
        problems: list[str] = []
        keys: list[str] = []
        for label, group in (
            ("missing", missing),
            ("unexpected", unexpected),
            ("duplicate", duplicated),
        ):
            if group:
                problems.append(f"{label}: {', '.join(group)}")
                keys.extend(f"{label}|{ticker}" for ticker in group)
        detail = (
            f"label construction requires the complete {COHORT_SIZE}-asset cohort, exactly "
            f"the approved universe ({', '.join(data.UNIVERSE)}) in any order; "
            f"{'; '.join(problems)}"
        )
        if data.BENCHMARK in unexpected:
            detail += f"; {data.BENCHMARK} is the benchmark and is never a ranking-cohort member"
        _raise("labels", "incomplete_cohort", detail, keys)
    return tuple(data.UNIVERSE)


def build_labels(
    prices: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    entry_months: Iterable[object],
    tickers: Sequence[str] = data.UNIVERSE,
) -> pd.DataFrame:
    """Build execution-aligned forward labels for complete cohorts.

    ``raw_return`` is the entry-close to exit-close adjusted ratio minus one, and
    ``relative_label`` subtracts the cross-sectional mean over the complete cohort.
    A cohort missing any member is rejected: the cross-sectional mean is never
    computed over a silently reduced set.

    ``tickers`` must be exactly the approved universe (:data:`strata.data.UNIVERSE`),
    in any order; a substituted, missing, or duplicated ticker is rejected rather
    than demeaned as if it were the cohort. See :func:`_require_approved_cohort`.

    Returned exclusively by this function, never by :func:`build_features`, so label
    values cannot reach a model through the feature path.
    """
    months = tuple(month_label(value) for value in entry_months)
    if not months:
        _raise("labels", "no_entry_months", "no entry months were requested")
    if len(set(months)) != len(months):
        _raise("labels", "duplicate_key", "entry months contain duplicates")
    requested = _require_approved_cohort(tickers)

    series = _build_series(prices, requested)
    rows: list[dict[str, object]] = []
    for entry_month in months:
        timing = decision_timing(calendar, entry_month)
        raw: dict[str, float] = {}
        absent: list[str] = []
        for ticker in requested:
            block = series[ticker]
            entry_index = block.position.get(timing.entry_session)
            exit_index = block.position.get(timing.exit_session)
            if entry_index is None:
                absent.append(f"{ticker}|{timing.entry_session.strftime('%Y-%m-%d')}|entry")
            if exit_index is None:
                absent.append(f"{ticker}|{timing.exit_session.strftime('%Y-%m-%d')}|exit")
            if entry_index is not None and exit_index is not None:
                raw[ticker] = (
                    float(block.closes[exit_index]) / float(block.closes[entry_index]) - 1.0
                )
        if absent:
            _raise(
                "labels",
                "incomplete_cohort",
                (
                    f"entry month {entry_month.strftime('%Y-%m')} is missing execution "
                    "prices, so its cross-sectional mean cannot be formed; no member is "
                    "silently excluded"
                ),
                tuple(absent),
            )
        cohort_mean = float(np.mean([raw[ticker] for ticker in requested]))
        for ticker in requested:
            rows.append(
                {
                    "ticker": ticker,
                    "entry_month": entry_month,
                    "entry_session": timing.entry_session,
                    "execution_at": timing.execution_at,
                    "exit_session": timing.exit_session,
                    "label_end": timing.label_end,
                    "label_available_at": timing.label_available_at,
                    "raw_return": raw[ticker],
                    "relative_label": raw[ticker] - cohort_mean,
                }
            )

    frame = pd.DataFrame(rows, columns=list(LABELS_COLUMNS))
    return _typed_labels(frame)


def _typed_labels(frame: pd.DataFrame) -> pd.DataFrame:
    typed = frame.copy()
    typed["ticker"] = typed["ticker"].astype(object)
    for column in ("entry_month", "entry_session", "exit_session"):
        typed[column] = typed[column].astype(MONTH_LABEL_DTYPE)
    for column in ("execution_at", "label_end", "label_available_at"):
        typed[column] = pd.to_datetime(typed[column], utc=True)
    for column in LABEL_VALUE_COLUMNS:
        typed[column] = typed[column].astype("float64")
    return typed.sort_values(["entry_month", "ticker"]).reset_index(drop=True)


# --- predictor / label separation ----------------------------------------


def assert_no_future_columns(frame: pd.DataFrame, *, context: str = "predictors") -> None:
    """Reject a frame carrying any column whose value depends on post-cutoff prices."""
    present = tuple(name for name in FUTURE_DEPENDENT_COLUMNS if name in frame.columns)
    if present:
        _raise(
            "features",
            "future_column_leak",
            (
                f"{context} must not carry future-dependent columns; labels and exit "
                "timestamps are evaluation inputs, never prediction inputs"
            ),
            present,
        )


def predictor_matrix(features: pd.DataFrame) -> pd.DataFrame:
    """Return the only supported model input: the keys plus the six feature values.

    Rejects a frame carrying future-dependent columns rather than quietly dropping
    them, so a caller that joined labels in finds out.
    """
    assert_no_future_columns(features)
    missing = tuple(
        name for name in (*FEATURES_KEY, *FEATURE_NAMES) if name not in features.columns
    )
    if missing:
        _raise(
            "features",
            "required_columns",
            "the feature table is missing required columns",
            missing,
        )
    return features[[*FEATURES_KEY, *FEATURE_NAMES]].copy()


def _instants(values: pd.Series) -> np.ndarray:
    """Return a timestamp column as comparable values, tz-aware ones as UTC instants.

    A tz-aware column is converted to UTC first, so two spellings of the same instant
    in different offsets compare equal; a tz-naive session label is compared as the
    exchange-local calendar label it is.
    """
    converted = pd.to_datetime(values)
    if isinstance(converted.dtype, pd.DatetimeTZDtype):
        converted = converted.dt.tz_convert("UTC").dt.tz_localize(None)
    return converted.to_numpy(dtype="datetime64[ns]")


def _require_agreeing_timestamps(features: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Require features and labels to carry the same decision timestamps per key.

    Called with the keys already proven unique and identical in both tables, so the
    labels can be aligned to the features by key alone.
    """
    left = features.set_index(list(FEATURES_KEY))
    right = labels.set_index(list(LABELS_KEY)).reindex(left.index)

    conflicts: list[str] = []
    for column in SHARED_TIMESTAMP_COLUMNS:
        differing = _instants(left[column]) != _instants(right[column])
        conflicts.extend(
            f"{ticker}|{pd.Timestamp(month).strftime('%Y-%m')}|{column}"
            for ticker, month in left.index[differing]
        )
    if conflicts:
        _raise(
            "observations",
            "timestamp_conflict",
            (
                "features and labels disagree on a shared decision timestamp, so they "
                "do not describe the same execution; the labels' copy is never dropped "
                "over a disagreement"
            ),
            tuple(sorted(conflicts)),
        )


def join_observations(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Build the joined ``observations`` audit view the data dictionary describes.

    For auditing only. It deliberately carries label columns, so it is never a model
    input: use :func:`predictor_matrix` for that. Joining is an inner join on
    ``(ticker, entry_month)``, and a mismatch in either direction is reported rather
    than silently dropped.

    The labels' copies of the shared decision timestamps are dropped in favour of the
    features' copies, so they are first checked to agree for every key: a conflicting
    ``entry_session`` or ``execution_at`` means the two tables describe different
    executions, and silently keeping one of them would hide that.
    """
    for frame, table, key in ((features, "features", FEATURES_KEY), (labels, "labels", LABELS_KEY)):
        missing = tuple(
            name for name in (*key, *SHARED_TIMESTAMP_COLUMNS) if name not in frame.columns
        )
        if missing:
            _raise(
                table,
                "required_columns",
                f"the {table} table lacks key or decision-timestamp columns",
                missing,
            )
        if frame.duplicated(subset=list(key)).any():
            _raise(table, "duplicate_key", f"key {key} is duplicated in the {table} table")

    feature_keys = set(map(tuple, features[list(FEATURES_KEY)].to_numpy()))
    label_keys = set(map(tuple, labels[list(LABELS_KEY)].to_numpy()))
    unmatched = (feature_keys ^ label_keys) if feature_keys != label_keys else set()
    if unmatched:
        _raise(
            "observations",
            "unmatched_keys",
            (
                "features and labels do not cover the same keys; an audit view never "
                "silently drops an observation"
            ),
            tuple(
                f"{ticker}|{pd.Timestamp(month).strftime('%Y-%m')}"
                for ticker, month in sorted(unmatched)[:8]
            ),
        )

    _require_agreeing_timestamps(features, labels)

    joined = features.merge(
        labels.drop(columns=list(SHARED_TIMESTAMP_COLUMNS)),
        on=list(FEATURES_KEY),
        how="inner",
        validate="one_to_one",
    )
    return joined.sort_values(["entry_month", "ticker"]).reset_index(drop=True)
