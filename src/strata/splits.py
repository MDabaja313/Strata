"""Chronological monthly groups and label eligibility for Strata (STR-006).

This module implements the responsibilities ``docs/architecture.md`` assigns to
``splits.py``: decision-month groups and label-availability masks. It never divides a
month's ETF rows, never infers eligibility from row positions or a guessed month gap,
and never fits, imputes, scales, or selects anything.

The protocol rule (``docs/research_protocol.md``) is strict and applies to instants,
not calendar labels. An observation may enter the training set for prediction month
``m`` only when

1. ``label_available_at < feature_asof(m)`` -- equality is *not* eligible, because at
   that instant the exit close has only just been observed;
2. its own entry month precedes ``m``;
3. its six predictor values are finite;
4. its complete nine-ETF cohort is present, so the cross-sectional mean its label was
   demeaned by is the cohort's.

All nine rows of a month are admitted or excluded together, and the training set grows
only as earlier labels mature: nothing here assumes a one- or two-month gap.

Two outcomes are deliberately kept apart. A month that is merely *not yet mature*, or
whose label is unresolved, is excluded and recorded in the eligibility trace with its
reason. Invalid data -- a duplicate key, a substituted or missing member, a nonfinite
value, inconsistent monthly metadata, or a timestamp without a timezone -- raises
:class:`DataContractError` under the rules documented on each function. Nothing is
silently dropped, no required history is quietly shortened, and no missing value is
manufactured.

Labels never reach a predictor path: :class:`TrainingSplit` keeps features and labels
in separate tables and exposes model inputs only through STR-005's
:func:`strata.features.predictor_matrix`.

This module computes eligibility and returns inputs. It evaluates no model, no
portfolio, and no performance, so it cannot expose a final-holdout outcome.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strata import data, features
from strata.data import DataContractError, Violation

# --- table contracts ------------------------------------------------------

# Columns a feature table must carry to be grouped. The six values are required so
# their finiteness can be checked; everything else may be present and is preserved.
REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "ticker",
    "entry_month",
    "feature_asof",
    "entry_session",
    "execution_at",
    *features.FEATURE_NAMES,
)

REQUIRED_LABEL_COLUMNS: tuple[str, ...] = (
    "ticker",
    "entry_month",
    "entry_session",
    "execution_at",
    "exit_session",
    "label_end",
    "label_available_at",
    *features.LABEL_VALUE_COLUMNS,
)

# One row per entry month: the group's shared metadata and its row count.
FEATURE_GROUP_COLUMNS: tuple[str, ...] = (
    "entry_month",
    "feature_asof",
    "entry_session",
    "execution_at",
    "observations",
)

LABEL_GROUP_COLUMNS: tuple[str, ...] = (
    "entry_month",
    "label_available_at",
    "entry_session",
    "execution_at",
    "exit_session",
    "label_end",
    "observations",
)

# The auditable eligibility trace: one row per month seen, eligible or not.
TRACE_COLUMNS: tuple[str, ...] = (
    "entry_month",
    "month_id",
    "feature_asof",
    "label_available_at",
    "feature_observations",
    "label_observations",
    "eligible",
    "reason",
)

# Timestamps both tables carry for the same month, which must therefore agree.
SHARED_MONTH_COLUMNS: tuple[str, ...] = ("entry_session", "execution_at")

# Why a month was admitted or excluded. Maturity and invalidity are different things:
# every reason below is a legitimate state of the data, recorded rather than raised.
REASON_ELIGIBLE = "eligible"
REASON_LABEL_IMMATURE = "label_not_available_at_cutoff"
REASON_LABEL_UNRESOLVED = "label_unresolved"
REASON_FEATURES_UNAVAILABLE = "features_unavailable"
REASON_PREDICTION_MONTH = "prediction_month"
REASON_NOT_EARLIER = "not_before_prediction_month"

ELIGIBILITY_REASONS: tuple[str, ...] = (
    REASON_ELIGIBLE,
    REASON_LABEL_IMMATURE,
    REASON_LABEL_UNRESOLVED,
    REASON_FEATURES_UNAVAILABLE,
    REASON_PREDICTION_MONTH,
    REASON_NOT_EARLIER,
)

# --- chronological development periods ------------------------------------

# Protocol periods, by entry cohort. They are chronological reporting blocks, never
# shuffled cross-validation folds, and no fold boundary is chosen from an outcome.
INITIAL_TRAINING_FIRST_ENTRY_MONTH = pd.Timestamp("2000-01-01")
INITIAL_TRAINING_LAST_ENTRY_MONTH = pd.Timestamp("2009-12-01")
DEVELOPMENT_FIRST_ENTRY_MONTH = pd.Timestamp("2010-01-01")
DEVELOPMENT_LAST_ENTRY_MONTH = pd.Timestamp("2017-12-01")

# Declared so a development command can refuse a reserved month by name. STR-006
# computes eligibility only; it never evaluates any month's realized outcome.
FINAL_HOLDOUT_FIRST_ENTRY_MONTH = pd.Timestamp("2018-01-01")
FINAL_HOLDOUT_LAST_ENTRY_MONTH = pd.Timestamp("2025-12-01")


@dataclass(frozen=True)
class ReportingBlock:
    """One consecutive development reporting block, by entry cohort."""

    label: str
    first_entry_month: pd.Timestamp
    last_entry_month: pd.Timestamp

    def entry_months(self) -> tuple[pd.Timestamp, ...]:
        """Enumerate the block's entry months in chronological order."""
        return features.entry_month_range(self.first_entry_month, self.last_entry_month)

    def contains(self, entry_month: object) -> bool:
        """Report whether an entry month falls inside this block."""
        month = features.month_label(entry_month)
        return self.first_entry_month <= month <= self.last_entry_month


REPORTING_BLOCKS: tuple[ReportingBlock, ...] = (
    ReportingBlock("2010-2011", pd.Timestamp("2010-01-01"), pd.Timestamp("2011-12-01")),
    ReportingBlock("2012-2013", pd.Timestamp("2012-01-01"), pd.Timestamp("2013-12-01")),
    ReportingBlock("2014-2015", pd.Timestamp("2014-01-01"), pd.Timestamp("2015-12-01")),
    ReportingBlock("2016-2017", pd.Timestamp("2016-01-01"), pd.Timestamp("2017-12-01")),
)


def development_entry_months() -> tuple[pd.Timestamp, ...]:
    """Enumerate the protocol's development entry cohorts, January 2010-December 2017."""
    return features.entry_month_range(DEVELOPMENT_FIRST_ENTRY_MONTH, DEVELOPMENT_LAST_ENTRY_MONTH)


def is_development_entry_month(entry_month: object) -> bool:
    """Report whether an entry month lies in the development period."""
    month = features.month_label(entry_month)
    return DEVELOPMENT_FIRST_ENTRY_MONTH <= month <= DEVELOPMENT_LAST_ENTRY_MONTH


def require_development_entry_month(entry_month: object) -> pd.Timestamp:
    """Return the month label, or reject a month outside the development period.

    A reserved final-holdout month is named as such. This guards a development
    command's inputs; it does not and cannot report any holdout outcome.
    """
    month = features.month_label(entry_month)
    if is_development_entry_month(month):
        return month
    reserved = FINAL_HOLDOUT_FIRST_ENTRY_MONTH <= month <= FINAL_HOLDOUT_LAST_ENTRY_MONTH
    where = "is in the reserved final holdout" if reserved else "is outside the study period"
    _raise(
        "splits",
        "outside_development_period",
        (
            f"entry month {_month_id(month)} {where}; development covers "
            f"{_month_id(DEVELOPMENT_FIRST_ENTRY_MONTH)} to "
            f"{_month_id(DEVELOPMENT_LAST_ENTRY_MONTH)}"
        ),
        (_month_id(month),),
    )
    return month  # pragma: no cover - _raise always raises


def reporting_block(entry_month: object) -> ReportingBlock:
    """Return the development reporting block an entry month belongs to."""
    month = require_development_entry_month(entry_month)
    for block in REPORTING_BLOCKS:
        if block.contains(month):
            return block
    _raise(  # pragma: no cover - the blocks tile the development period
        "splits",
        "unblocked_month",
        f"entry month {_month_id(month)} falls in no declared reporting block",
        (_month_id(month),),
    )
    raise AssertionError  # pragma: no cover - _raise always raises


# --- small shared helpers -------------------------------------------------


def _raise(table: str, rule: str, detail: str, keys: Sequence[str] = ()) -> None:
    raise DataContractError([Violation(rule=rule, table=table, detail=detail, keys=tuple(keys))])


def _month_id(month: object) -> str:
    """Render a month label as its ``YYYY-MM`` identifier."""
    return pd.Timestamp(month).strftime("%Y-%m")


def _require_columns(frame: pd.DataFrame, table: str, required: Sequence[str]) -> None:
    missing = tuple(name for name in required if name not in frame.columns)
    if missing:
        _raise(
            table,
            "required_columns",
            f"the {table} table is missing columns required to group observations",
            missing,
        )


def _month_labels(frame: pd.DataFrame, table: str) -> pd.Series:
    """Return the validated ``entry_month`` column as timezone-naive month labels."""
    values = frame["entry_month"]
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        _raise(
            table,
            "month_label_naive",
            (
                "'entry_month' is timezone-aware; a month is an exchange-local calendar "
                "label, not an instant"
            ),
            ("entry_month",),
        )
    if values.dtype != data.SESSION_DATE_DTYPE:
        _raise(
            table,
            "month_label_dtype",
            (
                f"'entry_month' must be a timezone-naive datetime64 month label column; "
                f"its dtype is '{values.dtype}'"
            ),
            ("entry_month",),
        )
    if len(values) and bool((values.dt.day != 1).any()):
        offending = values[values.dt.day != 1].drop_duplicates()
        _raise(
            table,
            "unnormalized_month",
            (
                "'entry_month' must hold month labels, the first day of the month; "
                "a mid-month date would make grouping ambiguous"
            ),
            tuple(pd.Timestamp(value).strftime("%Y-%m-%d") for value in offending),
        )
    return values


def _utc_instants(frame: pd.DataFrame, table: str, column: str) -> pd.Series:
    """Return a timestamp column as UTC instants, rejecting one without a timezone.

    Eligibility compares instants. A naive or textual column cannot express one, so it
    is rejected rather than assumed to be exchange-local or UTC.
    """
    values = frame[column]
    if not isinstance(values.dtype, pd.DatetimeTZDtype):
        _raise(
            table,
            "naive_timestamp",
            (
                f"'{column}' must be a timezone-aware instant column; its dtype is "
                f"'{values.dtype}'. Eligibility compares instants, never naive "
                "datetimes or strings"
            ),
            (column,),
        )
    return values.dt.tz_convert("UTC")


def _session_labels(frame: pd.DataFrame, table: str, column: str) -> pd.Series:
    """Return a session-date column, rejecting a timezone-aware one."""
    values = frame[column]
    if values.dtype != data.SESSION_DATE_DTYPE:
        _raise(
            table,
            "session_label_dtype",
            (
                f"'{column}' must be a timezone-naive datetime64 session label column; "
                f"its dtype is '{values.dtype}'"
            ),
            (column,),
        )
    return values


# --- monthly groups -------------------------------------------------------


def entry_months(frame: pd.DataFrame) -> tuple[pd.Timestamp, ...]:
    """Return the distinct entry months of an observation table, chronologically.

    Deterministic regardless of input row order, because months are sorted rather than
    taken in order of appearance.
    """
    _require_columns(frame, "observations", ("entry_month",))
    labels = _month_labels(frame, "observations")
    return tuple(pd.Timestamp(value) for value in sorted(set(labels)))


def month_group(frame: pd.DataFrame, entry_month: object) -> pd.DataFrame:
    """Return one entry month's rows, ordered by ticker.

    The whole group or nothing: a month is never divided, so this selects by month and
    sorts by ticker rather than by position. Raises when the month is absent.
    """
    month = features.month_label(entry_month)
    _require_columns(frame, "observations", ("ticker", "entry_month"))
    labels = _month_labels(frame, "observations")
    selected = frame.loc[labels == month].copy()
    if selected.empty:
        _raise(
            "observations",
            "month_absent",
            f"the table holds no observation for entry month {_month_id(month)}",
            (_month_id(month),),
        )
    selected["entry_month"] = month
    return selected.sort_values("ticker", kind="stable").reset_index(drop=True)


def _normalized(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    """Return the table with normalized month labels, in deterministic key order."""
    labels = _month_labels(frame, table)
    ordered = frame.copy()
    ordered["entry_month"] = labels
    return ordered.sort_values(["entry_month", "ticker"], kind="stable").reset_index(drop=True)


def _check_cohort_membership(frame: pd.DataFrame, table: str) -> None:
    """Require every month group to be exactly the approved nine-ETF universe."""
    approved = frozenset(data.UNIVERSE)
    keys: list[str] = []
    for month, block in frame.groupby("entry_month", sort=True):
        present = set(block["ticker"])
        month_id = _month_id(month)
        keys.extend(
            f"{month_id}|missing|{ticker}" for ticker in data.UNIVERSE if ticker not in present
        )
        keys.extend(
            f"{month_id}|unexpected|{ticker}"
            for ticker in sorted(ticker for ticker in present if ticker not in approved)
        )
    if keys:
        _raise(
            table,
            "cohort_membership",
            (
                f"every month group must hold exactly the approved {features.COHORT_SIZE}-asset "
                f"universe ({', '.join(data.UNIVERSE)}); a month is admitted or excluded "
                f"whole, so an incomplete or substituted group cannot train. "
                f"{data.BENCHMARK} is the benchmark and is never a cohort member"
            ),
            keys,
        )


def _check_duplicate_keys(frame: pd.DataFrame, table: str) -> None:
    duplicated = frame.duplicated(subset=["ticker", "entry_month"], keep=False)
    if bool(duplicated.any()):
        offending = frame.loc[duplicated, ["ticker", "entry_month"]].drop_duplicates()
        _raise(
            table,
            "duplicate_key",
            (
                f"key (ticker, entry_month) is duplicated in the {table} table; a repeated "
                "observation would be counted twice in training and in the cohort mean"
            ),
            tuple(
                f"{row.ticker}|{_month_id(row.entry_month)}"
                for row in offending.itertuples(index=False)
            ),
        )


def _check_finite(frame: pd.DataFrame, table: str, columns: Sequence[str]) -> None:
    keys: list[str] = []
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype="float64")
        nonfinite = ~np.isfinite(values)
        if nonfinite.any():
            offending = frame.loc[nonfinite, ["ticker", "entry_month"]]
            keys.extend(
                f"{row.ticker}|{_month_id(row.entry_month)}|{column}"
                for row in offending.itertuples(index=False)
            )
    if keys:
        _raise(
            table,
            "nonfinite_value",
            (
                f"the {table} table carries nonfinite values; a missing or infinite value is "
                "reported, never imputed or dropped"
            ),
            keys,
        )


def _month_groups(
    frame: pd.DataFrame,
    *,
    table: str,
    instant_columns: Sequence[str],
    session_columns: Sequence[str],
    value_columns: Sequence[str],
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Validate an observation table and summarize it as one row per entry month.

    Every supplied month must be a complete, consistent nine-ETF group. That is the
    explicit rule: an invalid month is an error here, not a silent exclusion, because
    silently dropping it would shorten the required history without saying so.
    """
    required = ("ticker", "entry_month", *instant_columns, *session_columns, *value_columns)
    _require_columns(frame, table, required)

    ordered = _normalized(frame, table)
    if ordered.empty:
        _raise(table, "no_observations", f"the {table} table holds no observation")
    _check_duplicate_keys(ordered, table)
    _check_cohort_membership(ordered, table)
    _check_finite(ordered, table, value_columns)

    for column in instant_columns:
        ordered[column] = _utc_instants(ordered, table, column)
    for column in session_columns:
        ordered[column] = _session_labels(ordered, table, column)

    metadata = (*instant_columns, *session_columns)
    grouped = ordered.groupby("entry_month", sort=True)
    inconsistent = [
        f"{_month_id(month)}|{column}"
        for column in metadata
        for month, count in grouped[column].nunique(dropna=False).items()
        if count != 1
    ]
    if inconsistent:
        _raise(
            table,
            "inconsistent_month_metadata",
            (
                f"every row of a month shares that month's decision timestamps, so the {table} "
                "table must carry one value per month; a month with two cutoffs or two "
                "availability instants has no single eligibility answer"
            ),
            sorted(inconsistent),
        )

    summary = grouped.agg(
        **{column: (column, "first") for column in metadata},
        observations=("ticker", "size"),
    ).reset_index()
    return summary[list(group_columns)]


def monthly_feature_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Group a feature table by entry month, validating each group.

    Rejects a frame carrying label or exit columns through STR-005's
    :func:`strata.features.assert_no_future_columns`, so the joined audit view cannot
    be grouped as a predictor table.
    """
    features.assert_no_future_columns(frame, context="the features table")
    return _month_groups(
        frame,
        table="features",
        instant_columns=("feature_asof", "execution_at"),
        session_columns=("entry_session",),
        value_columns=features.FEATURE_NAMES,
        group_columns=FEATURE_GROUP_COLUMNS,
    )


def monthly_label_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Group a label table by entry month, validating each group."""
    return _month_groups(
        frame,
        table="labels",
        instant_columns=("execution_at", "label_end", "label_available_at"),
        session_columns=("entry_session", "exit_session"),
        value_columns=features.LABEL_VALUE_COLUMNS,
        group_columns=LABEL_GROUP_COLUMNS,
    )


def _check_shared_months(feature_groups: pd.DataFrame, label_groups: pd.DataFrame) -> None:
    """Require the two tables to agree on the decision timestamps they both carry."""
    left = feature_groups.set_index("entry_month")
    right = label_groups.set_index("entry_month")
    shared = left.index.intersection(right.index)
    conflicts = [
        f"{_month_id(month)}|{column}"
        for column in SHARED_MONTH_COLUMNS
        for month in shared
        if left.loc[month, column] != right.loc[month, column]
    ]
    if conflicts:
        _raise(
            "observations",
            "shared_timestamp_conflict",
            (
                "features and labels disagree on a month's execution timestamps, so they do "
                "not describe the same decision; eligibility is not decided over a "
                "disagreement"
            ),
            sorted(conflicts),
        )


# --- training eligibility -------------------------------------------------


@dataclass(frozen=True)
class TrainingSplit:
    """Everything one monthly refit may legitimately see, and why.

    ``training_features`` and ``training_labels`` hold exactly the eligible months'
    complete nine-ETF groups, in the same ``(entry_month, ticker)`` order, so row *i*
    of one corresponds to row *i* of the other. ``prediction_features`` holds the
    prediction month's nine feature rows and no label: an unresolved prediction-month
    label never blocks constructing the prediction batch.

    ``trace`` records every month seen with its disposition, including the months
    excluded because their labels had not matured.
    """

    prediction_month: pd.Timestamp
    prediction_feature_asof: pd.Timestamp
    training_months: tuple[pd.Timestamp, ...]
    training_features: pd.DataFrame
    training_labels: pd.DataFrame
    prediction_features: pd.DataFrame
    latest_label_available_at: pd.Timestamp | None
    trace: pd.DataFrame

    @property
    def training_month_ids(self) -> tuple[str, ...]:
        """The eligible training months as ``YYYY-MM`` identifiers."""
        return tuple(_month_id(month) for month in self.training_months)

    def training_predictors(self) -> pd.DataFrame:
        """The eligible training inputs: keys plus the six feature values, no label."""
        return features.predictor_matrix(self.training_features)

    def prediction_predictors(self) -> pd.DataFrame:
        """The prediction month's inputs: keys plus the six feature values, no label."""
        return features.predictor_matrix(self.prediction_features)

    def training_targets(self) -> pd.DataFrame:
        """The eligible training targets, row-aligned with :meth:`training_predictors`."""
        return self.training_labels[["ticker", "entry_month", *features.LABEL_VALUE_COLUMNS]].copy()


def training_split(
    features_table: pd.DataFrame,
    labels_table: pd.DataFrame,
    *,
    prediction_month: object,
    allow_empty_training: bool = False,
) -> TrainingSplit:
    """Build the eligible training groups and prediction batch for one entry month.

    A month enters training only when its label was available strictly before the
    prediction month's feature cutoff, its entry month precedes the prediction month,
    its features are finite, and its complete nine-ETF cohort is present. Comparisons
    are made between timezone-aware instants converted to UTC, so an equivalent
    timestamp written in another offset decides identically, and an equal instant is
    *not* eligible.

    Every month supplied in either table must be a valid complete group; see
    :func:`monthly_feature_groups`. Legitimate immaturity is recorded in the trace
    instead, so the expanding window is auditable rather than assumed.

    Raises :class:`DataContractError` when the prediction month has no complete feature
    cohort, or when no month is eligible and ``allow_empty_training`` is False.
    """
    month = features.month_label(prediction_month)
    feature_groups = monthly_feature_groups(features_table)
    label_groups = monthly_label_groups(labels_table)
    _check_shared_months(feature_groups, label_groups)

    cutoffs = dict(zip(feature_groups["entry_month"], feature_groups["feature_asof"], strict=True))
    availability = dict(
        zip(label_groups["entry_month"], label_groups["label_available_at"], strict=True)
    )
    feature_counts = dict(
        zip(feature_groups["entry_month"], feature_groups["observations"], strict=True)
    )
    label_counts = dict(zip(label_groups["entry_month"], label_groups["observations"], strict=True))

    if month not in cutoffs:
        _raise(
            "splits",
            "prediction_cohort_missing",
            (
                f"prediction month {_month_id(month)} has no complete "
                f"{features.COHORT_SIZE}-ETF feature cohort; a prediction batch is never "
                "built from a partial month"
            ),
            (_month_id(month),),
        )
    cutoff = pd.Timestamp(cutoffs[month])

    eligible: list[pd.Timestamp] = []
    rows: list[dict[str, object]] = []
    for candidate in sorted(set(cutoffs) | set(availability)):
        available = availability.get(candidate)
        if candidate == month:
            reason = REASON_PREDICTION_MONTH
        elif candidate > month:
            reason = REASON_NOT_EARLIER
        elif candidate not in cutoffs:
            reason = REASON_FEATURES_UNAVAILABLE
        elif available is None:
            reason = REASON_LABEL_UNRESOLVED
        elif pd.Timestamp(available) < cutoff:
            reason = REASON_ELIGIBLE
        else:
            reason = REASON_LABEL_IMMATURE
        if reason == REASON_ELIGIBLE:
            eligible.append(candidate)
        rows.append(
            {
                "entry_month": candidate,
                "month_id": _month_id(candidate),
                "feature_asof": cutoffs.get(candidate, pd.NaT),
                "label_available_at": available if available is not None else pd.NaT,
                "feature_observations": int(feature_counts.get(candidate, 0)),
                "label_observations": int(label_counts.get(candidate, 0)),
                "eligible": reason == REASON_ELIGIBLE,
                "reason": reason,
            }
        )

    training_months = tuple(eligible)
    if not training_months and not allow_empty_training:
        _raise(
            "splits",
            "no_eligible_training_month",
            (
                f"no month is eligible at the {_month_id(month)} cutoff "
                f"{cutoff.isoformat()}; required history is never silently shortened. "
                "Pass allow_empty_training=True if an empty training set is expected"
            ),
            (_month_id(month),),
        )

    training_features = _select_months(features_table, "features", training_months)
    training_labels = _select_months(labels_table, "labels", training_months)
    prediction_features = _select_months(features_table, "features", (month,))

    latest = _check_admitted(training_labels, training_features, cutoff, month)
    features.assert_no_future_columns(training_features, context="training features")
    features.assert_no_future_columns(prediction_features, context="prediction features")

    return TrainingSplit(
        prediction_month=month,
        prediction_feature_asof=cutoff,
        training_months=training_months,
        training_features=training_features,
        training_labels=training_labels,
        prediction_features=prediction_features,
        latest_label_available_at=latest,
        trace=_typed_trace(rows),
    )


def _select_months(frame: pd.DataFrame, table: str, months: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """Return the complete groups of ``months``, in deterministic key order."""
    labels = _month_labels(frame, table)
    selected = frame.loc[labels.isin(set(months))].copy()
    selected["entry_month"] = labels.loc[selected.index]
    return selected.sort_values(["entry_month", "ticker"], kind="stable").reset_index(drop=True)


def _check_admitted(
    training_labels: pd.DataFrame,
    training_features: pd.DataFrame,
    cutoff: pd.Timestamp,
    month: pd.Timestamp,
) -> pd.Timestamp | None:
    """Re-check the admitted set against the rule and return its latest availability.

    The selection above already applies the rule; this verifies the tables that are
    actually returned, so a future label cannot reach a fit through a selection bug.
    """
    feature_keys = list(map(tuple, training_features[["ticker", "entry_month"]].to_numpy()))
    label_keys = list(map(tuple, training_labels[["ticker", "entry_month"]].to_numpy()))
    if feature_keys != label_keys:
        _raise(  # pragma: no cover - group validation makes this unreachable
            "splits",
            "misaligned_training_tables",
            "the eligible training features and labels do not share one row order",
        )
    if training_labels.empty:
        return None

    admitted = _utc_instants(training_labels, "labels", "label_available_at")
    late = admitted >= cutoff
    if bool(late.any()):
        offending = training_labels.loc[late, ["ticker", "entry_month"]]
        _raise(  # pragma: no cover - the eligibility rule makes this unreachable
            "splits",
            "future_label_admitted",
            (
                f"a label not available strictly before the {_month_id(month)} cutoff "
                f"{cutoff.isoformat()} reached the training set"
            ),
            tuple(
                f"{row.ticker}|{_month_id(row.entry_month)}"
                for row in offending.itertuples(index=False)
            ),
        )
    months = _month_labels(training_features, "features")
    if len(months) and pd.Timestamp(months.max()) >= month:
        _raise(  # pragma: no cover - the eligibility rule makes this unreachable
            "splits",
            "training_month_not_earlier",
            f"a training month is not earlier than prediction month {_month_id(month)}",
        )
    return pd.Timestamp(admitted.max())


def _typed_trace(rows: Sequence[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows), columns=list(TRACE_COLUMNS))
    frame["entry_month"] = frame["entry_month"].astype(data.SESSION_DATE_DTYPE)
    frame["month_id"] = frame["month_id"].astype(object)
    for column in ("feature_asof", "label_available_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in ("feature_observations", "label_observations"):
        frame[column] = frame[column].astype("int64")
    frame["eligible"] = frame["eligible"].astype(bool)
    frame["reason"] = frame["reason"].astype(object)
    return frame.sort_values("entry_month", kind="stable").reset_index(drop=True)


def eligibility_trace(
    features_table: pd.DataFrame,
    labels_table: pd.DataFrame,
    *,
    prediction_month: object,
) -> pd.DataFrame:
    """Return only the eligibility trace for a prediction month.

    The same rule as :func:`training_split`, for auditing a cutoff without building the
    training tables. An empty eligible set is reported in the trace, not raised.
    """
    split = training_split(
        features_table,
        labels_table,
        prediction_month=prediction_month,
        allow_empty_training=True,
    )
    return split.trace
