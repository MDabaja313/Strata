"""Primary Ridge candidates and fixed development alpha selection (STR-009).

This module implements the responsibilities ``docs/architecture.md`` assigns to
``models.py``: a training-only pipeline, monthly predictions, and the protocol's fixed
candidate settings. It acquires no data, sets no portfolio cost, computes no portfolio
metric, and selects nothing using a holdout outcome.

**One pipeline, three candidates.** Every prediction month fits a *new*
``Pipeline([StandardScaler(), Ridge(alpha, fit_intercept=True)])`` per candidate alpha,
on the six approved features in :data:`PREDICTOR_COLUMNS` order, against the
cross-sectionally demeaned ``relative_label``. The only permitted alphas are
:data:`ALPHA_GRID`; nothing here searches, tunes, or expands that grid.

**Training-only preprocessing.** The scaler is fitted on the eligible training
observations for that month alone, and the prediction cohort is *transformed* by it,
never fitted on. Eligibility is STR-006's: a month enters training only when its label
was available strictly before the prediction month's feature cutoff. This module does
not restate that rule -- it calls :func:`strata.splits.training_split` and records the
trace it returns.

**Keyed alignment.** Training X and y are aligned by their validated
``(entry_month, ticker)`` keys, not by incidental row order, so shuffling either table
cannot pair a feature row with another observation's label.

**Labels enter only at scoring.** Realized labels reach :func:`score_candidate` after
the predictions exist. The prediction month's own label can never enter a fit: STR-006
excludes the prediction month from training and re-checks the admitted set, and this
module adds nothing that could reintroduce it.

**Selection is separable.** :func:`run_candidate` produces predictions and failures;
:func:`score_candidate` turns predictions plus realized labels into a monthly rank-IC
table; :func:`select_alpha` reads IC tables alone. Selection therefore never sees a
fitted model, a portfolio return, a fee, or a Sharpe ratio -- it cannot, because it is
not given them. When coverage is incomplete or any candidate-month failed, selection is
**withheld** and the evidence is returned instead of a winner.

Nothing here runs the real development experiment: that needs STR-011's complete
experiment register and accepted STR-004 inputs. The reserved January 2018-December 2025
holdout is unreachable through this module, and so is every month after it: the boundary
is the *development period's* end, December 2017, because a later prediction month's
expanding training window would still admit protected labels.
:func:`refuse_post_development_months` is the single guard behind every public entry
point that fits, predicts, scores, selects or builds a table here, and there is no
override. An authorized final run is implemented under STR-013's freeze and STR-014's
explicit mode, through that ticket's own guarded entry point.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from strata import data, features, splits
from strata.data import DataContractError, Violation

# --- fixed candidate settings ---------------------------------------------

# The protocol's primary model family and its only permitted regularization strengths.
# This grid is closed: no candidate is added, removed, or chosen by a search.
MODEL_FAMILY = "ridge"
ALPHA_GRID: tuple[float, ...] = (1.0, 10.0, 100.0)

# The six approved predictors, in the approved order. Taken from STR-005 rather than
# restated, so the order cannot drift from the feature definitions.
PREDICTOR_COLUMNS: tuple[str, ...] = features.FEATURE_NAMES

# The response: each ETF's realized forward return minus its entry month's
# cross-sectional mean. ``raw_return`` is never a fitting target.
LABEL_COLUMN = "relative_label"

COHORT_SIZE = features.COHORT_SIZE

# Ridge is fitted with an intercept, as the protocol specifies.
FIT_INTERCEPT = True

# STR-009's development boundary: the latest entry month it may predict, score, or
# compare. It is the *development period's* end, not the named holdout's start, because
# a prediction month after the holdout still trains on an expanding history that
# reaches into the protected period. See :func:`is_post_development_month`.
DEVELOPMENT_LAST_PREDICTION_MONTH = splits.DEVELOPMENT_LAST_ENTRY_MONTH

# Two candidates whose mean monthly ICs differ by no more than this are a tie, and the
# larger alpha wins. The protocol's value; applied to unrounded means.
IC_TIE_TOLERANCE = 1e-12

# What repeated execution on identical inputs is required to reproduce. The solve is a
# deterministic dense factorization, so agreement is exact in practice on one build;
# the tolerance is the contract, not a measured error. It is not a claim of bitwise
# equality across BLAS or platform combinations.
REPRODUCIBILITY_TOLERANCE = 1e-12

# --- output schemas -------------------------------------------------------

PREDICTIONS_KEY: tuple[str, ...] = ("model_id", "ticker", "entry_month")
PREDICTIONS_COLUMNS: tuple[str, ...] = (
    *PREDICTIONS_KEY,
    "score",
    "alpha",
    "feature_asof",
    "training_cutoff",
    "latest_training_label_available_at",
    "training_months",
    "training_observations",
    "experiment_id",
)

# Metadata every row of one candidate-month must agree on, because it describes that
# one refit rather than that one observation.
PREDICTION_MONTH_METADATA: tuple[str, ...] = (
    "alpha",
    "feature_asof",
    "training_cutoff",
    "latest_training_label_available_at",
    "training_months",
    "training_observations",
    "experiment_id",
)

IC_KEY: tuple[str, ...] = ("model_id", "entry_month")
IC_COLUMNS: tuple[str, ...] = (
    *IC_KEY,
    "alpha",
    "experiment_id",
    "ic",
    "no_information",
    "observations",
)

FAILURES_KEY: tuple[str, ...] = ("model_id", "entry_month", "stage")
FAILURES_COLUMNS: tuple[str, ...] = (
    *FAILURES_KEY,
    "alpha",
    "experiment_id",
    "rule",
    "detail",
)

CANDIDATE_COLUMNS: tuple[str, ...] = (
    "model_id",
    "alpha",
    "experiment_id",
    "requested_months",
    "scored_months",
    "no_information_months",
    "failed_months",
    "mean_ic",
    "complete",
    "within_tie_tolerance",
    "selected",
)

# Where a candidate-month gave out, when one did. The coarse stage says which step
# refused; the ``rule`` column carries the precise contract rule behind it.
# ``score`` is for a caller that records a scoring failure rather than raising:
# :func:`score_candidate` itself raises, because an unscorable month is a defect in the
# inputs it was handed, not an outcome of the procedure.
STAGE_SPLIT = "training_split"
STAGE_FIT = "fit"
STAGE_SCORE = "score"
FAILURE_STAGES: tuple[str, ...] = (STAGE_SPLIT, STAGE_FIT, STAGE_SCORE)

# Why selection was withheld. A withheld decision is a recorded outcome, never an
# absent one, and never a winner chosen from whatever happened to be complete.
WITHHELD_MISSING_CANDIDATE = "missing_candidate"
WITHHELD_DUPLICATE_CANDIDATE = "duplicate_candidate"
WITHHELD_INCOMPLETE_COVERAGE = "incomplete_month_coverage"
WITHHELD_INCOMPLETE_COHORT = "incomplete_cohort_coverage"
WITHHELD_FAILED_CANDIDATE = "failed_candidate_month"
WITHHELD_REASONS: tuple[str, ...] = (
    WITHHELD_MISSING_CANDIDATE,
    WITHHELD_DUPLICATE_CANDIDATE,
    WITHHELD_INCOMPLETE_COVERAGE,
    WITHHELD_INCOMPLETE_COHORT,
    WITHHELD_FAILED_CANDIDATE,
)


def _raise(table: str, rule: str, detail: str, keys: Sequence[str] = ()) -> None:
    raise DataContractError([Violation(rule=rule, table=table, detail=detail, keys=tuple(keys))])


def _month_id(month: object) -> str:
    return pd.Timestamp(month).strftime("%Y-%m")


def is_reserved_month(entry_month: object) -> bool:
    """Whether an entry month lies in the *named* reserved final holdout."""
    month = features.month_label(entry_month)
    return splits.FINAL_HOLDOUT_FIRST_ENTRY_MONTH <= month <= splits.FINAL_HOLDOUT_LAST_ENTRY_MONTH


def is_post_development_month(entry_month: object) -> bool:
    """Whether an entry month lies after STR-009's development boundary.

    The boundary is :data:`DEVELOPMENT_LAST_PREDICTION_MONTH`, December 2017. Refusing
    only the *named* holdout is not enough: a prediction month after it -- January 2026,
    say -- lies outside that window, yet its expanding training history reaches back
    into the protected period and would fit on those labels. The boundary is therefore
    the end of the development period, not the end of the holdout.

    There is no lower bound. A pre-2010 prediction month is legitimate for exercising
    chronological training behaviour on synthetic fixtures, and it reads no protected
    outcome.
    """
    return features.month_label(entry_month) > DEVELOPMENT_LAST_PREDICTION_MONTH


def refuse_post_development_months(months: Sequence[object], *, table: str, context: str) -> None:
    """Refuse any month after the development boundary, naming what it is.

    This is the single guard behind every public entry point that fits, predicts,
    scores, selects, or builds one of this module's tables. There is deliberately **no**
    override: no flag, no environment variable, no keyword. STR-009's public API has no
    route past December 2017 at all, so neither a development call nor a mistaken one
    can fit on, score, or compare a protected-period outcome.

    The diagnostic distinguishes the two cases, because they are different facts: a
    month inside the named January 2018-December 2025 holdout, and a month beyond it
    whose *training window* would still admit protected labels.

    This is not the final-evaluation gate and does not stand in for it. An authorized
    final run is implemented under STR-013's freeze manifest and STR-014's explicit
    mode and owner authorization; it will reach the protected period through that
    ticket's own guarded entry point, not by relaxing this one.
    """
    offenders = sorted({_month_id(month) for month in months if is_post_development_month(month)})
    if not offenders:
        return
    reserved = [offender for offender in offenders if is_reserved_month(f"{offender}-01")]
    beyond = [offender for offender in offenders if offender not in set(reserved)]
    parts: list[str] = []
    if reserved:
        parts.append(
            "inside the reserved "
            f"{_month_id(splits.FINAL_HOLDOUT_FIRST_ENTRY_MONTH)} to "
            f"{_month_id(splits.FINAL_HOLDOUT_LAST_ENTRY_MONTH)} holdout"
        )
    if beyond:
        parts.append(
            "beyond that holdout, where an expanding training window would still admit "
            "protected-period labels"
        )
    _raise(
        table,
        "post_development_month",
        (
            f"{context} names a month after STR-009's development boundary of "
            f"{_month_id(DEVELOPMENT_LAST_PREDICTION_MONTH)}: "
            + "; and ".join(parts)
            + ". STR-009 has no route past that boundary: an authorized final evaluation "
            "is implemented under STR-013's freeze and STR-014's explicit mode, never by "
            "an override here"
        ),
        tuple(offenders[:8]),
    )


def model_id(alpha: object) -> str:
    """The unambiguous identity of one candidate: ``ridge_alpha_10``, and so on.

    Every alpha has exactly one identifier and every identifier exactly one alpha, so a
    prediction row, an IC row, and a failure record all name the same candidate.
    """
    return f"{MODEL_FAMILY}_alpha_{_check_alpha(alpha):g}"


def _check_alpha(alpha: object) -> float:
    value = float(alpha)  # type: ignore[arg-type]
    if not any(value == candidate for candidate in ALPHA_GRID):
        _raise(
            "predictions",
            "alpha_not_in_grid",
            (
                f"alpha must be one of {ALPHA_GRID}; it is {alpha!r}. The candidate grid is "
                "fixed by the protocol and is never expanded or tuned"
            ),
        )
    return value


def _check_experiment_id(experiment_id: object) -> str:
    text = str(experiment_id)
    if not text.strip():
        _raise(
            "predictions",
            "missing_experiment_id",
            (
                "a non-empty experiment_id is required so every record can be traced to the "
                "run that produced it. STR-009 carries the identifier; STR-011 registers it"
            ),
        )
    return text


def development_schedule() -> tuple[pd.Timestamp, ...]:
    """The protocol's 96 consecutive development prediction months, 2010-01 to 2017-12.

    The four reporting blocks in :data:`strata.splits.REPORTING_BLOCKS` partition these
    months for *reporting only*. They are not training resets and not cross-validation
    folds: each month refits on the whole eligible history before it, so a block
    boundary changes nothing about the expanding window.
    """
    return splits.development_entry_months()


def build_pipeline(alpha: object) -> Pipeline:
    """The protocol's fixed pipeline for one candidate alpha.

    A new, unfitted pipeline every time, so no state can survive from one month's refit
    into the next. Scaling lives inside the pipeline, which is what keeps it fitted on
    the training observations alone.
    """
    value = _check_alpha(alpha)
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=value, fit_intercept=FIT_INTERCEPT)),
        ]
    )


# --- keyed alignment and input checks -------------------------------------


def _keyed(frame: pd.DataFrame, table: str, label: str) -> pd.DataFrame:
    """Index a frame by its validated ``(entry_month, ticker)`` key.

    Alignment is by key, never by position: a caller may hand over either table in any
    row order, and the pairing of a feature row with its label is decided here by the
    keys alone.
    """
    missing = tuple(name for name in ("ticker", "entry_month") if name not in frame.columns)
    if missing:
        _raise("predictions", "required_columns", f"the {label} table lacks key columns", missing)
    keys = pd.MultiIndex.from_arrays(
        [
            pd.DatetimeIndex([features.month_label(value) for value in frame["entry_month"]]),
            pd.Index([str(value) for value in frame["ticker"]], dtype=object),
        ],
        names=("entry_month", "ticker"),
    )
    if keys.has_duplicates:
        repeated = sorted(
            {f"{_month_id(month)}|{ticker}" for month, ticker in keys[keys.duplicated()]}
        )
        _raise(
            table,
            "duplicate_key",
            (
                f"key (entry_month, ticker) is duplicated in the {label} table; one "
                "observation would otherwise be fitted or predicted twice"
            ),
            tuple(repeated[:8]),
        )
    return frame.set_axis(keys)


def _check_cohorts(keys: pd.MultiIndex, table: str, label: str) -> None:
    """Require every month present to carry exactly the nine approved ETFs, once."""
    approved = set(data.UNIVERSE)
    offenders: list[str] = []
    frame = keys.to_frame(index=False)
    for month, group in frame.groupby("entry_month", sort=True):
        tickers = set(group["ticker"])
        if len(group) != COHORT_SIZE or tickers != approved:
            unknown = sorted(tickers - approved)
            absent = sorted(approved - tickers)
            detail = (
                "unknown=" + ",".join(unknown)
                if unknown
                else ("missing=" + ",".join(absent) if absent else f"rows={len(group)}")
            )
            offenders.append(f"{_month_id(month)}|{detail}")
    if offenders:
        _raise(
            table,
            "incomplete_cohort",
            (
                f"every month of the {label} table must carry exactly the "
                f"{COHORT_SIZE} approved ETFs once; a month is fitted or predicted whole "
                "or not at all, and no row is imputed"
            ),
            tuple(offenders[:8]),
        )


def _finite_matrix(frame: pd.DataFrame, columns: Sequence[str], table: str, label: str):
    """Return a float matrix, refusing any nonfinite value rather than imputing it."""
    values = frame[list(columns)].to_numpy(dtype="float64")
    invalid = ~np.isfinite(values)
    if invalid.any():
        rows, cols = np.nonzero(invalid)
        offenders = [
            f"{_month_id(frame.index[row][0])}|{frame.index[row][1]}|{columns[col]}"
            for row, col in zip(rows[:8], cols[:8])
        ]
        _raise(
            table,
            "nonfinite_value",
            (
                f"the {label} must be finite everywhere; a NaN or infinity is an error, "
                "never imputed and never fitted"
            ),
            tuple(offenders),
        )
    return values


def aligned_training_matrix(
    predictors: pd.DataFrame, targets: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, pd.MultiIndex]:
    """Align one month's eligible X and y by key and return them as finite matrices.

    ``predictors`` is STR-005's predictor matrix -- the keys plus the six approved
    features, and no label. ``targets`` carries the keys plus the label columns. The two
    must describe exactly the same observations: a key in one and not the other is an
    error, not a row to drop. Returns ``(X, y, keys)`` with ``X`` in
    :data:`PREDICTOR_COLUMNS` order and ``y`` the ``relative_label``, both ordered by
    the shared key.
    """
    missing = tuple(name for name in PREDICTOR_COLUMNS if name not in predictors.columns)
    if missing:
        _raise(
            "predictions",
            "required_columns",
            "the predictor matrix lacks approved feature columns",
            missing,
        )
    if LABEL_COLUMN not in targets.columns:
        _raise(
            "predictions",
            "required_columns",
            f"the training targets lack the approved response column '{LABEL_COLUMN}'",
            (LABEL_COLUMN,),
        )
    features.assert_no_future_columns(predictors, context="training predictors")

    left = _keyed(predictors, "observations", "training predictor")
    right = _keyed(targets, "observations", "training label")
    _check_cohorts(left.index, "observations", "training predictor")

    only_x = sorted(set(left.index) - set(right.index))
    only_y = sorted(set(right.index) - set(left.index))
    if only_x or only_y:
        offenders = [f"{_month_id(month)}|{ticker}|x_only" for month, ticker in only_x[:4]]
        offenders += [f"{_month_id(month)}|{ticker}|y_only" for month, ticker in only_y[:4]]
        _raise(
            "observations",
            "misaligned_training_tables",
            (
                "the eligible training predictors and labels must describe exactly the same "
                "observations; an unmatched key is an error, never a dropped row"
            ),
            tuple(offenders),
        )

    ordered = left.sort_index()
    matched = right.sort_index().reindex(ordered.index)
    x = _finite_matrix(ordered, PREDICTOR_COLUMNS, "observations", "training features")
    y = _finite_matrix(matched, (LABEL_COLUMN,), "observations", "training labels")[:, 0]
    return x, y, ordered.index


# --- one candidate, one month ---------------------------------------------


@dataclass(frozen=True)
class MonthlyFit:
    """One candidate's refit for one prediction month, with its own audit evidence.

    ``pipeline`` is the fitted pipeline, kept so a reviewer can read the scaler
    statistics and Ridge coefficients that produced ``predictions`` rather than take
    them on trust. ``training_months`` is the eligible expanding history that was
    actually used, and ``trace`` is STR-006's record of every month considered and why.
    """

    model_id: str
    alpha: float
    experiment_id: str
    prediction_month: pd.Timestamp
    feature_asof: pd.Timestamp
    training_cutoff: pd.Timestamp
    latest_training_label_available_at: pd.Timestamp
    training_months: tuple[pd.Timestamp, ...]
    training_observations: int
    pipeline: Pipeline
    predictions: pd.DataFrame
    trace: pd.DataFrame

    @property
    def scaler(self) -> StandardScaler:
        """The scaler fitted on the eligible training observations alone."""
        return self.pipeline.named_steps["scaler"]

    @property
    def scaler_mean(self) -> np.ndarray:
        """Per-feature training means, in :data:`PREDICTOR_COLUMNS` order."""
        return np.asarray(self.scaler.mean_, dtype="float64")

    @property
    def scaler_scale(self) -> np.ndarray:
        """Per-feature training scales: the population standard deviations."""
        return np.asarray(self.scaler.scale_, dtype="float64")

    @property
    def ridge_coefficients(self) -> np.ndarray:
        """Ridge coefficients on the scaled features, in the same column order."""
        return np.asarray(self.pipeline.named_steps["ridge"].coef_, dtype="float64")

    @property
    def ridge_intercept(self) -> float:
        return float(self.pipeline.named_steps["ridge"].intercept_)


def fit_month(
    features_table: pd.DataFrame,
    labels_table: pd.DataFrame,
    *,
    prediction_month: object,
    alpha: object,
    experiment_id: object,
) -> MonthlyFit:
    """Refit one candidate at one prediction month and predict that month's nine ETFs.

    The eligible training history comes from :func:`strata.splits.training_split`: every
    month whose label was available strictly before this month's feature cutoff, whose
    own cutoff was earlier, whose entry month is earlier, and whose nine-ETF cohort is
    complete. Nothing is imputed and no fold is shuffled.

    A fresh pipeline is fitted on those observations alone. The prediction cohort is
    then transformed by that fitted scaler and scored -- it is never fitted on, and its
    own label is excluded from training by STR-006 whether or not it has resolved.

    This is the shared boundary every public fitting path goes through, so it is also
    where a month past the development boundary is refused, before any training history
    is read: see :func:`refuse_post_development_months`.

    Returns a :class:`MonthlyFit` whose ``predictions`` hold exactly nine finite scores.
    Raises :class:`DataContractError` for a reserved prediction month, an alpha outside
    the grid, a missing experiment id, an ineligible or incomplete training set, a
    misaligned or duplicated key, a nonfinite feature or label, or a prediction cohort
    that is not whole.
    """
    value = _check_alpha(alpha)
    identifier = model_id(value)
    experiment = _check_experiment_id(experiment_id)
    month = features.month_label(prediction_month)
    refuse_post_development_months((month,), table="predictions", context="the prediction month")

    split = splits.training_split(features_table, labels_table, prediction_month=month)
    x, y, keys = aligned_training_matrix(split.training_predictors(), split.training_targets())

    batch = split.prediction_predictors()
    predict_keys = _keyed(batch, "predictions", "prediction")
    _check_cohorts(predict_keys.index, "predictions", "prediction")
    ordered_batch = predict_keys.sort_index()
    x_predict = _finite_matrix(
        ordered_batch, PREDICTOR_COLUMNS, "predictions", "prediction features"
    )

    pipeline = build_pipeline(value)
    pipeline.fit(x, y)
    scores = np.asarray(pipeline.predict(x_predict), dtype="float64")

    invalid = ~np.isfinite(scores)
    if invalid.any():
        _raise(
            "predictions",
            "nonfinite_score",
            (
                "every prediction must be finite; a nonfinite score is a failed "
                "candidate-month, never a published one"
            ),
            tuple(
                f"{_month_id(ordered_batch.index[position][0])}|"
                f"{ordered_batch.index[position][1]}"
                for position in np.flatnonzero(invalid)[:8]
            ),
        )

    latest = split.latest_label_available_at
    if latest is None:  # pragma: no cover - training_split refuses an empty history
        _raise(
            "predictions",
            "no_eligible_training_month",
            "a fit requires at least one eligible training month",
        )
    rows = [
        {
            "model_id": identifier,
            "ticker": ticker,
            "entry_month": month,
            "score": float(score),
            "alpha": value,
            "feature_asof": split.prediction_feature_asof,
            "training_cutoff": split.prediction_feature_asof,
            "latest_training_label_available_at": latest,
            "training_months": len(split.training_months),
            "training_observations": int(x.shape[0]),
            "experiment_id": experiment,
        }
        for (month, ticker), score in zip(ordered_batch.index, scores)
    ]
    predictions = typed_predictions(rows)
    validate_predictions(predictions)

    return MonthlyFit(
        model_id=identifier,
        alpha=value,
        experiment_id=experiment,
        prediction_month=split.prediction_month,
        feature_asof=split.prediction_feature_asof,
        training_cutoff=split.prediction_feature_asof,
        latest_training_label_available_at=latest,
        training_months=split.training_months,
        training_observations=int(x.shape[0]),
        pipeline=pipeline,
        predictions=predictions,
        trace=split.trace,
    )


def validate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Verify a predictions table against the data dictionary's requirements.

    Checks key uniqueness, that every candidate-month carries exactly the nine approved
    ETFs with finite scores, that each candidate's identifier matches its alpha, and
    that the per-refit metadata is consistent within a candidate-month -- it describes
    one refit, so nine rows disagreeing about their own training cutoff is an error.
    """
    missing = tuple(name for name in PREDICTIONS_COLUMNS if name not in predictions.columns)
    if missing:
        _raise("predictions", "required_columns", "the predictions table lacks columns", missing)
    if predictions.empty:
        return predictions
    refuse_post_development_months(
        predictions["entry_month"], table="predictions", context="the predictions table"
    )

    keyed = predictions.set_index(list(PREDICTIONS_KEY))
    if keyed.index.has_duplicates:
        repeated = sorted({str(key) for key in keyed.index[keyed.index.duplicated()]})
        _raise(
            "predictions",
            "duplicate_key",
            "key (model_id, ticker, entry_month) is duplicated",
            tuple(repeated[:8]),
        )

    mismatched = sorted(
        {
            f"{row.model_id}|alpha={row.alpha!r}"
            for row in predictions.itertuples(index=False)
            if row.model_id != model_id(row.alpha)
        }
    )
    if mismatched:
        _raise(
            "predictions",
            "ambiguous_candidate_identity",
            (
                "each model_id must name exactly its own alpha, so a candidate's records "
                "cannot be confused with another's"
            ),
            tuple(mismatched[:8]),
        )

    scores = predictions["score"].to_numpy(dtype="float64")
    nonfinite = ~np.isfinite(scores)
    if nonfinite.any():
        offenders = predictions.loc[nonfinite]
        _raise(
            "predictions",
            "nonfinite_score",
            "every published score must be finite",
            tuple(
                f"{row.model_id}|{_month_id(row.entry_month)}|{row.ticker}"
                for row in offenders.head(8).itertuples(index=False)
            ),
        )

    approved = set(data.UNIVERSE)
    cohort_offenders: list[str] = []
    metadata_offenders: list[str] = []
    for (identifier, month), group in predictions.groupby(["model_id", "entry_month"], sort=True):
        tickers = set(group["ticker"])
        if len(group) != COHORT_SIZE or tickers != approved:
            cohort_offenders.append(f"{identifier}|{_month_id(month)}|rows={len(group)}")
        for column in PREDICTION_MONTH_METADATA:
            if len(pd.unique(group[column])) != 1:
                metadata_offenders.append(f"{identifier}|{_month_id(month)}|{column}")
    if cohort_offenders:
        _raise(
            "predictions",
            "incomplete_cohort",
            (
                f"every evaluated candidate-month must publish exactly {COHORT_SIZE} finite "
                "scores, one per approved ETF; a partial month is a failure, not a result"
            ),
            tuple(cohort_offenders[:8]),
        )
    if metadata_offenders:
        _raise(
            "predictions",
            "inconsistent_month_metadata",
            (
                "the nine rows of one candidate-month describe one refit and must agree on "
                "its alpha, cutoffs, training extent, and experiment id"
            ),
            tuple(metadata_offenders[:8]),
        )
    return predictions


# --- one candidate, many months -------------------------------------------


@dataclass(frozen=True)
class CandidateRun:
    """One alpha's chronological pass over the requested prediction months.

    ``predictions`` holds every successful candidate-month and nothing else: a month
    that failed produces no prediction rows, because a manufactured score is worse than
    a recorded failure. ``failures`` names each failed month, the stage it gave out at,
    and the contract rule and detail. ``trace`` stacks STR-006's eligibility record for
    every month attempted, so the expanding window is auditable month by month.

    ``complete`` is the question selection asks: did every requested month publish a
    whole cohort, with nothing failed?
    """

    model_id: str
    alpha: float
    experiment_id: str
    requested_months: tuple[pd.Timestamp, ...]
    predictions: pd.DataFrame
    failures: pd.DataFrame
    trace: pd.DataFrame
    fits: tuple[MonthlyFit, ...]

    @property
    def predicted_months(self) -> tuple[pd.Timestamp, ...]:
        """The months that published a full cohort, in chronological order."""
        if self.predictions.empty:
            return ()
        months = self.predictions["entry_month"].unique()
        return tuple(sorted(pd.Timestamp(month) for month in months))

    @property
    def failed_months(self) -> tuple[pd.Timestamp, ...]:
        """The months that produced a recorded failure instead of a prediction."""
        if self.failures.empty:
            return ()
        months = self.failures["entry_month"].unique()
        return tuple(sorted(pd.Timestamp(month) for month in months))

    @property
    def complete(self) -> bool:
        """Whether every requested month succeeded, with nothing failed."""
        return bool(self.failures.empty) and self.predicted_months == self.requested_months

    def fit_for(self, prediction_month: object) -> MonthlyFit:
        """The fitted model for one prediction month, for auditing its preprocessing."""
        month = features.month_label(prediction_month)
        for fit in self.fits:
            if fit.prediction_month == month:
                return fit
        _raise(
            "predictions",
            "missing_fit",
            f"this candidate has no successful fit for {_month_id(month)}",
            (_month_id(month),),
        )
        raise AssertionError  # pragma: no cover - _raise always raises


def run_candidate(
    features_table: pd.DataFrame,
    labels_table: pd.DataFrame,
    *,
    prediction_months: Sequence[object],
    alpha: object,
    experiment_id: object,
) -> CandidateRun:
    """Refit one candidate at each requested month, preserving every failure.

    Each month is independent: a fresh pipeline on that month's eligible history. A
    month whose contracts fail is recorded in ``failures`` with its rule and detail and
    produces no prediction, and the pass continues, so one bad month cannot hide the
    rest and cannot quietly disappear either.

    A month past the development boundary is refused **before** any fitting begins, so
    it raises rather than being absorbed into the per-month failure record. There is no
    override: see :func:`refuse_post_development_months`.

    Only invalid-input errors are captured -- :class:`DataContractError` is itself a
    ``ValueError``, and so is what scikit-learn raises for an unusable design matrix.
    Anything else propagates, because an unexpected exception is a defect to fix rather
    than a research result to record.
    """
    value = _check_alpha(alpha)
    identifier = model_id(value)
    experiment = _check_experiment_id(experiment_id)
    months = _requested_months(prediction_months)
    refuse_post_development_months(months, table="predictions", context="the prediction schedule")

    prediction_rows: list[pd.DataFrame] = []
    failure_rows: list[dict[str, object]] = []
    traces: list[pd.DataFrame] = []
    fits: list[MonthlyFit] = []

    for month in months:
        try:
            fit = fit_month(
                features_table,
                labels_table,
                prediction_month=month,
                alpha=value,
                experiment_id=experiment,
            )
        except ValueError as error:
            failure_rows.append(_failure_row(identifier, value, experiment, month, error))
            # A failed month still earns its eligibility record where one can be built,
            # so the expanding window stays auditable across the gap.
            recovered = _trace_or_none(features_table, labels_table, month)
            if recovered is not None:
                traces.append(recovered.assign(prediction_month=month, model_id=identifier))
            continue
        fits.append(fit)
        prediction_rows.append(fit.predictions)
        traces.append(fit.trace.assign(prediction_month=month, model_id=identifier))

    predictions = (
        pd.concat(prediction_rows, ignore_index=True) if prediction_rows else typed_predictions(())
    )
    predictions = predictions.sort_values(
        ["model_id", "entry_month", "ticker"], kind="stable"
    ).reset_index(drop=True)
    validate_predictions(predictions)

    stacked = (
        pd.concat(traces, ignore_index=True)
        if traces
        else pd.DataFrame(columns=["prediction_month", "model_id", *splits.TRACE_COLUMNS])
    )
    return CandidateRun(
        model_id=identifier,
        alpha=value,
        experiment_id=experiment,
        requested_months=months,
        predictions=predictions,
        failures=typed_failures(failure_rows),
        trace=stacked,
        fits=tuple(fits),
    )


def _requested_months(prediction_months: Sequence[object]) -> tuple[pd.Timestamp, ...]:
    """Validate an explicit, ascending, unique list of prediction months."""
    months = tuple(features.month_label(value) for value in prediction_months)
    if not months:
        _raise("predictions", "no_prediction_months", "at least one prediction month is required")
    repeated = sorted({_month_id(month) for month in months if months.count(month) > 1})
    if repeated:
        _raise(
            "predictions",
            "duplicate_entry_month",
            "a prediction month appears twice; one month is predicted once per candidate",
            tuple(repeated),
        )
    if list(months) != sorted(months):
        _raise(
            "predictions",
            "entry_month_order",
            "prediction months must be supplied in ascending order; fitting is chronological",
            tuple(_month_id(month) for month in months),
        )
    return months


def _trace_or_none(
    features_table: pd.DataFrame, labels_table: pd.DataFrame, month: pd.Timestamp
) -> pd.DataFrame | None:
    """The eligibility trace for a month whose fit failed, when one can still be built."""
    try:
        return splits.eligibility_trace(features_table, labels_table, prediction_month=month)
    except ValueError:
        return None


def _failure_row(
    identifier: str,
    alpha: float,
    experiment: str,
    month: pd.Timestamp,
    error: ValueError,
) -> dict[str, object]:
    """Record one failed candidate-month: which step refused, and by which rule.

    The stage is read from the violation's own table, so a month that never produced an
    eligible training set is distinguished from one whose fit or prediction was refused.
    """
    rule = type(error).__name__
    stage = STAGE_FIT
    if isinstance(error, DataContractError) and error.violations:
        violation = error.violations[0]
        rule = f"{violation.table}.{violation.rule}"
        stage = STAGE_SPLIT if violation.table == "splits" else STAGE_FIT
    return {
        "model_id": identifier,
        "entry_month": month,
        "stage": stage,
        "alpha": alpha,
        "experiment_id": experiment,
        "rule": rule,
        "detail": str(error),
    }


# --- monthly rank information coefficient ---------------------------------


def rank_ic(scores: Sequence[float], labels: Sequence[float]) -> tuple[float, bool]:
    """The protocol's monthly Spearman rank IC, and whether the month is uninformative.

    Both vectors are converted to **average ranks**, so tied values share the mean of
    the ranks they span, and the Pearson correlation of those ranks is returned. The
    deviations are formed about each vector's own mean and summed with
    :func:`math.fsum`, so perfectly increasing and perfectly reversed ranks give exactly
    ``+1`` and ``-1``.

    If either rank vector is constant its variation is zero and the correlation is
    undefined. The protocol's answer is ``IC = 0`` with the month **flagged** as
    carrying no information, and the second return value is that flag: such a month
    stays in the candidate's monthly table and in its arithmetic mean rather than being
    quietly dropped.

    Raises :class:`DataContractError` for a length mismatch, an empty vector, or any
    nonfinite value.
    """
    predicted = np.asarray(list(scores), dtype="float64")
    realized = np.asarray(list(labels), dtype="float64")
    if predicted.size != realized.size:
        _raise(
            "metrics",
            "misaligned_vectors",
            (
                f"scores and labels must describe the same observations; {predicted.size} "
                f"scores were given against {realized.size} labels"
            ),
        )
    if predicted.size == 0:
        _raise("metrics", "empty_vectors", "a rank IC needs at least one observation")
    for name, values in (("score", predicted), ("label", realized)):
        if not np.all(np.isfinite(values)):
            _raise(
                "metrics",
                f"nonfinite_{name}",
                (
                    f"every {name} must be finite; a nonfinite input is rejected rather "
                    "than ranked or imputed"
                ),
                tuple(str(position) for position in np.flatnonzero(~np.isfinite(values))[:8]),
            )

    score_ranks = pd.Series(predicted).rank(method="average").to_numpy(dtype="float64")
    label_ranks = pd.Series(realized).rank(method="average").to_numpy(dtype="float64")

    score_centered = score_ranks - math.fsum(score_ranks) / score_ranks.size
    label_centered = label_ranks - math.fsum(label_ranks) / label_ranks.size
    score_variation = math.fsum(value * value for value in score_centered)
    label_variation = math.fsum(value * value for value in label_centered)
    if score_variation == 0.0 or label_variation == 0.0:
        return 0.0, True

    covariance = math.fsum(a * b for a, b in zip(score_centered, label_centered))
    return covariance / math.sqrt(score_variation * label_variation), False


def score_candidate(run: CandidateRun, labels_table: pd.DataFrame) -> pd.DataFrame:
    """Score one candidate's predictions against the realized labels, month by month.

    This is the only place a realized label meets a prediction, and it happens after
    the predictions exist: no label reaches a fit or a scaler through this path. Scores
    and labels are aligned by ``(ticker, entry_month)``; a month whose nine labels are
    not all present is **not** scored, and nothing is imputed to make it scorable.

    A reserved-holdout month is refused here too. :class:`CandidateRun` is a plain
    public record, so a caller could assemble one by hand; scoring checks the months it
    is actually handed rather than trusting where they came from.

    Returns one row per scored month with its IC, its no-information flag, and the
    number of observations behind it.
    """
    missing = tuple(
        name for name in ("ticker", "entry_month", LABEL_COLUMN) if name not in labels_table.columns
    )
    if missing:
        _raise("observations", "required_columns", "the labels table lacks columns", missing)
    if run.predictions.empty:
        return typed_ic_table(())
    refuse_post_development_months(
        run.predictions["entry_month"], table="predictions", context="the scored predictions"
    )

    realized = _keyed(
        labels_table[["ticker", "entry_month", LABEL_COLUMN]], "observations", "label"
    )
    rows: list[dict[str, object]] = []
    for month, group in run.predictions.groupby("entry_month", sort=True):
        ordered = group.sort_values("ticker", kind="stable")
        keys = pd.MultiIndex.from_arrays(
            [
                pd.DatetimeIndex([features.month_label(month)] * len(ordered)),
                pd.Index([str(value) for value in ordered["ticker"]], dtype=object),
            ],
            names=("entry_month", "ticker"),
        )
        absent = [f"{_month_id(key[0])}|{key[1]}" for key in keys if key not in realized.index]
        if absent:
            _raise(
                "observations",
                "missing_label",
                (
                    "a scored month needs every candidate's realized label; a month with an "
                    "unresolved or absent label is not scored, and no label is imputed"
                ),
                tuple(absent[:8]),
            )
        labels = realized.loc[keys, LABEL_COLUMN].to_numpy(dtype="float64")
        ic, no_information = rank_ic(ordered["score"].to_numpy(dtype="float64"), labels)
        rows.append(
            {
                "model_id": run.model_id,
                "entry_month": features.month_label(month),
                "alpha": run.alpha,
                "experiment_id": run.experiment_id,
                "ic": ic,
                "no_information": no_information,
                "observations": int(len(ordered)),
            }
        )
    return typed_ic_table(rows)


def mean_ic(ic_table: pd.DataFrame) -> float:
    """The unrounded arithmetic mean of a candidate's monthly ICs.

    Every scored month counts, a flagged no-information month included: its ``IC = 0``
    is a result, not a gap. The sum is formed with :func:`math.fsum`, so the mean is
    the correctly rounded quotient of an exact sum and is independent of month order.

    The table is validated first, so a contradictory or out-of-range record cannot be
    averaged into a candidate's mean, and a reserved-holdout month cannot be averaged
    at all.
    """
    validated = _check_ic_table(ic_table)
    values = [float(value) for value in validated["ic"]]
    if not values:
        _raise("metrics", "empty_ic_table", "a mean monthly IC needs at least one scored month")
    return math.fsum(values) / len(values)


# --- fixed alpha selection ------------------------------------------------


@dataclass(frozen=True)
class AlphaSelection:
    """The development selection, or the withheld decision and the evidence for it.

    When ``selected`` is True, ``alpha`` is the chosen candidate and ``best_mean_ic``
    the greatest unrounded mean monthly IC. When it is False, ``alpha`` and
    ``best_mean_ic`` are ``None`` and ``withheld_reasons`` says why: a candidate was
    missing, duplicated, short of the required months, short of a whole cohort in some
    month, or had a recorded failure. ``candidates`` is returned either way, with each
    candidate's mean where one could be computed, so an incomplete run leaves evidence
    rather than nothing.
    """

    alpha: float | None
    model_id: str | None
    best_mean_ic: float | None
    candidates: pd.DataFrame
    required_months: tuple[pd.Timestamp, ...]
    withheld_reasons: tuple[str, ...]
    failures: pd.DataFrame

    @property
    def selected(self) -> bool:
        return self.alpha is not None

    @property
    def tied_alphas(self) -> tuple[float, ...]:
        """Every candidate within :data:`IC_TIE_TOLERANCE` of the greatest mean."""
        if self.candidates.empty or "within_tie_tolerance" not in self.candidates:
            return ()
        tied = self.candidates.loc[self.candidates["within_tie_tolerance"]]
        return tuple(sorted(float(value) for value in tied["alpha"]))


@dataclass(frozen=True)
class _CandidateEvidence:
    """One candidate's validated evidence: the single source of its summary and reasons.

    Every field is read once from the supplied IC tables and failure records, and both
    :meth:`blocking_reasons` and :meth:`complete` are derived from these fields alone.
    That is what keeps the candidate summary and the withholding decision from
    contradicting each other: there is no second, independent judgement of coverage.
    """

    alpha: float
    experiment_id: str
    present: bool
    scored_months: tuple[pd.Timestamp, ...]
    missing_months: tuple[pd.Timestamp, ...]
    unexpected_months: tuple[pd.Timestamp, ...]
    duplicate_months: tuple[pd.Timestamp, ...]
    short_months: tuple[pd.Timestamp, ...]
    failed_months: tuple[pd.Timestamp, ...]
    no_information_months: int
    mean: float | None

    @property
    def model_id(self) -> str:
        return model_id(self.alpha)

    @property
    def blocking_reasons(self) -> tuple[str, ...]:
        """Every condition that bars this candidate from a fair comparison."""
        reasons: list[str] = []
        if not self.present:
            reasons.append(WITHHELD_MISSING_CANDIDATE)
        if self.duplicate_months:
            reasons.append(WITHHELD_DUPLICATE_CANDIDATE)
        if self.missing_months or self.unexpected_months:
            reasons.append(WITHHELD_INCOMPLETE_COVERAGE)
        if self.short_months:
            reasons.append(WITHHELD_INCOMPLETE_COHORT)
        if self.failed_months:
            reasons.append(WITHHELD_FAILED_CANDIDATE)
        return tuple(reasons)

    @property
    def complete(self) -> bool:
        """True only when nothing blocks this candidate and it has a mean to compare."""
        return not self.blocking_reasons and self.mean is not None

    def summary_row(self, requested: int) -> dict[str, object]:
        return {
            "model_id": self.model_id,
            "alpha": self.alpha,
            "experiment_id": self.experiment_id,
            "requested_months": requested,
            "scored_months": len(self.scored_months),
            "no_information_months": self.no_information_months,
            "failed_months": len(self.failed_months),
            "mean_ic": float("nan") if self.mean is None else self.mean,
            "complete": self.complete,
            "within_tie_tolerance": False,
            "selected": False,
        }


def _candidate_evidence(
    alpha: float,
    tables: Sequence[pd.DataFrame],
    failures: pd.DataFrame,
    months: tuple[pd.Timestamp, ...],
) -> _CandidateEvidence:
    """Read one candidate's evidence from the validated tables and failure records.

    Failures are counted for every required alpha, including one whose IC table is
    entirely absent: a candidate that failed to produce a result is not the same as one
    that was never run, and the summary must show both facts rather than losing the
    failure because there is no table to attach it to.
    """
    present = [table.loc[table["alpha"] == alpha] for table in tables]
    present = [table for table in present if not table.empty]
    failed = failures.loc[failures["alpha"] == alpha] if not failures.empty else failures
    failed_months = tuple(
        sorted(features.month_label(month) for month in failed["entry_month"].unique())
    )

    if not present:
        return _CandidateEvidence(
            alpha=alpha,
            experiment_id=",".join(sorted({str(item) for item in failed["experiment_id"]})),
            present=False,
            scored_months=(),
            missing_months=months,
            unexpected_months=(),
            duplicate_months=(),
            short_months=(),
            failed_months=failed_months,
            no_information_months=0,
            mean=None,
        )

    combined = pd.concat(present, ignore_index=True)
    scored = tuple(
        sorted(features.month_label(month) for month in combined["entry_month"].unique())
    )
    duplicated = combined.loc[combined.duplicated(subset=list(IC_KEY), keep=False)]
    usable = combined.loc[
        [features.month_label(month) in set(months) for month in combined["entry_month"]]
    ]
    return _CandidateEvidence(
        alpha=alpha,
        experiment_id=",".join(sorted({str(item) for item in combined["experiment_id"]})),
        present=True,
        scored_months=scored,
        missing_months=tuple(month for month in months if month not in set(scored)),
        unexpected_months=tuple(month for month in scored if month not in set(months)),
        duplicate_months=tuple(
            sorted(features.month_label(month) for month in duplicated["entry_month"].unique())
        ),
        short_months=tuple(
            sorted(
                features.month_label(row.entry_month)
                for row in combined.itertuples(index=False)
                if int(row.observations) != COHORT_SIZE
            )
        ),
        failed_months=failed_months,
        no_information_months=int(combined["no_information"].sum()),
        mean=mean_ic(usable) if not usable.empty else None,
    )


def select_alpha(
    ic_tables: Sequence[pd.DataFrame],
    *,
    required_months: Sequence[object],
    failures: pd.DataFrame | None = None,
) -> AlphaSelection:
    """Choose the development alpha from monthly IC tables alone, or withhold.

    Selection sees nothing but monthly ICs and coverage. It is not given a fitted model,
    a portfolio return, a fee, a Sharpe ratio, or any holdout quantity, so none of those
    can influence it.

    The candidate grid is :data:`ALPHA_GRID` and is not configurable: a selection is a
    comparison of all three approved candidates, so a subset or a substitution cannot
    produce one. ``required_months`` stays configurable, because a synthetic fixture
    legitimately covers a few months rather than the protocol's 96; a reserved-holdout
    month is refused there and in the IC tables alike.

    The rule, applied to unrounded means:

    1. compute each candidate's arithmetic mean monthly IC over the required months;
    2. take the greatest of those means;
    3. keep every candidate whose mean is within :data:`IC_TIE_TOLERANCE` of that
       maximum -- each compared with the maximum itself, not pairwise with the others;
    4. choose the largest alpha among those kept.

    Selection is **withheld** unless all three candidates cover exactly the required
    months, without duplication, each month with a whole nine-ETF cohort, and no
    candidate-month failed. An incomplete candidate is never dropped to leave a winner:
    a run that cannot be compared fairly produces evidence and no decision. The
    evidence behind that decision is the same ``_CandidateEvidence`` the per-candidate
    summary is built from, so ``candidates`` and ``withheld_reasons`` cannot disagree.
    """
    months = _required_months(required_months)
    tables = [_check_ic_table(table) for table in ic_tables]
    recorded = typed_failures(()) if failures is None else _check_failures(failures)

    supplied = {float(value) for table in tables for value in table["alpha"]}
    supplied |= {float(value) for value in recorded["alpha"]} if not recorded.empty else set()
    unexpected = sorted({f"alpha={value:g}" for value in supplied if value not in set(ALPHA_GRID)})
    if unexpected:
        _raise(
            "metrics",
            "unexpected_candidate",
            (
                f"the approved candidate grid is {ALPHA_GRID}; a result outside it cannot "
                "be compared and cannot contribute to a selection"
            ),
            tuple(unexpected),
        )

    evidence = [_candidate_evidence(alpha, tables, recorded, months) for alpha in ALPHA_GRID]
    rows = [item.summary_row(len(months)) for item in evidence]
    candidates = pd.DataFrame(rows, columns=list(CANDIDATE_COLUMNS))

    reasons = tuple(
        sorted(
            f"{reason}|alpha={item.alpha:g}"
            for item in evidence
            for reason in item.blocking_reasons
        )
    )
    if reasons:
        return AlphaSelection(
            alpha=None,
            model_id=None,
            best_mean_ic=None,
            candidates=_typed_candidates(candidates),
            required_months=months,
            withheld_reasons=reasons,
            failures=recorded,
        )

    best = max(float(item.mean) for item in evidence)  # type: ignore[arg-type]
    candidates["within_tie_tolerance"] = [
        best - float(value) <= IC_TIE_TOLERANCE for value in candidates["mean_ic"]
    ]
    tied = candidates.loc[candidates["within_tie_tolerance"]]
    chosen = max(float(value) for value in tied["alpha"])
    candidates["selected"] = [float(value) == chosen for value in candidates["alpha"]]
    return AlphaSelection(
        alpha=chosen,
        model_id=model_id(chosen),
        best_mean_ic=best,
        candidates=_typed_candidates(candidates),
        required_months=months,
        withheld_reasons=(),
        failures=recorded,
    )


def _required_months(required_months: Sequence[object]) -> tuple[pd.Timestamp, ...]:
    months = tuple(features.month_label(value) for value in required_months)
    if not months:
        _raise("metrics", "no_required_months", "selection requires an explicit month schedule")
    repeated = sorted({_month_id(month) for month in months if months.count(month) > 1})
    if repeated:
        _raise(
            "metrics",
            "duplicate_entry_month",
            "a required month appears twice",
            tuple(repeated),
        )
    refuse_post_development_months(months, table="metrics", context="the selection schedule")
    return tuple(sorted(months))


# The largest count an int64 column can hold. A value above it, or a float that only
# looks integral at this magnitude, cannot survive the conversion.
_MAX_COUNT = 2**63 - 1


def _as_count(value: object) -> int | None:
    """Return a value as an exact nonnegative integer count, or ``None`` if it is not.

    A count is read, never rounded. ``astype("int64")`` truncates: it turns ``9.75``
    into ``9``, which would let a fractional observation count pass as a whole nine-ETF
    cohort, and it turns ``True`` into ``1``. Both are refused here instead, while the
    original value is still visible.

    Accepted: a Python or NumPy integer, and a float that is finite, nonnegative and
    exactly integral -- ``9`` and ``9.0`` alike. Refused: a boolean, which is a flag
    rather than a count; a fractional, nonfinite or negative number; a string or a
    missing value; and any magnitude an ``int64`` column could not hold.
    """
    if isinstance(value, bool | np.bool_):
        return None
    if isinstance(value, int | np.integer):
        number = int(value)
    elif isinstance(value, float | np.floating):
        number = float(value)
        if not math.isfinite(number) or number != math.floor(number):
            return None
        number = int(number)
    else:
        return None
    if number < 0 or number > _MAX_COUNT:
        return None
    return number


def _check_counts(frame: pd.DataFrame, table: str, columns: Sequence[str]) -> None:
    """Refuse any count that integer conversion would silently change."""
    if frame.empty:
        return
    offenders: list[str] = []
    for column in columns:
        for row in frame.itertuples(index=False):
            value = getattr(row, column)
            if _as_count(value) is None:
                offenders.append(
                    f"{row.model_id}|{_month_id(row.entry_month)}|{column}"
                    f"|{type(value).__name__}={value!r}"
                )
    if offenders:
        _raise(
            table,
            "invalid_count",
            (
                "every count must be a finite, nonnegative, exactly integral number that "
                "survives conversion to an integer; a fractional, negative, nonfinite, "
                "boolean, missing or non-numeric value is refused rather than rounded or "
                "truncated, because a count that changed on the way in is not evidence"
            ),
            tuple(offenders[:8]),
        )


def _check_ic_records(frame: pd.DataFrame) -> None:
    """Validate IC records *before* any dtype coercion can hide their original values.

    This runs inside :func:`typed_ic_table`, so the public construction path and the
    validation path cannot disagree about what a legitimate record is -- there is only
    one rule, and building a table applies it.

    Coercing first would destroy the evidence: ``astype(bool)`` turns a missing value
    into ``True`` and a ``0.9`` into nothing at all, so a contradictory record would
    arrive looking well formed. Each check below therefore reads the value as given.

    A monthly IC is a Spearman correlation, so it must be finite and lie in
    ``[-1, 1]``; a value outside that is fabricated or corrupted, not a result. The
    ``no_information`` flag must be a genuine boolean, and when it is set the IC must
    be exactly zero -- that pairing *is* the protocol's record of an undefined month,
    and a flagged non-zero IC is contradictory evidence. It is refused rather than
    quietly zeroed, because silently rewriting a candidate's score is how a selection
    stops meaning anything.
    """
    if frame.empty:
        return

    # The observation count first: it decides whether a month counts as a whole
    # nine-ETF cohort, so a value that integer conversion would alter must never reach
    # that comparison. A count of eight is perfectly valid evidence here -- it is an
    # exact integer -- and is rejected later, by the cohort-coverage rule, not by this.
    _check_counts(frame, "metrics", ("observations",))

    flags = list(frame["no_information"])
    invalid = [index for index, value in enumerate(flags) if not isinstance(value, bool | np.bool_)]
    if invalid:
        offenders = frame.iloc[invalid]
        _raise(
            "metrics",
            "invalid_no_information_flag",
            (
                "every 'no_information' value must be a genuine boolean; a missing value, "
                "a number, or a string is refused rather than coerced, because having a "
                "truth value is not the same as stating one"
            ),
            tuple(
                f"{row.model_id}|{_month_id(row.entry_month)}"
                f"|{type(row.no_information).__name__}={row.no_information!r}"
                for row in offenders.head(8).itertuples(index=False)
            ),
        )

    values = np.asarray([float(value) for value in frame["ic"]], dtype="float64")
    nonfinite = ~np.isfinite(values)
    if nonfinite.any():
        _raise(
            "metrics",
            "nonfinite_ic",
            "every monthly IC must be finite; an undefined month is recorded as flagged zero",
            tuple(
                f"{row.model_id}|{_month_id(row.entry_month)}"
                for row in frame.loc[nonfinite].head(8).itertuples(index=False)
            ),
        )
    out_of_range = (values < -1.0) | (values > 1.0)
    if out_of_range.any():
        _raise(
            "metrics",
            "ic_out_of_range",
            (
                "a monthly IC is a rank correlation and must lie in [-1, 1]; a value "
                "outside it is fabricated or corrupted evidence, not a result"
            ),
            tuple(
                f"{row.model_id}|{_month_id(row.entry_month)}|ic={row.ic!r}"
                for row in frame.loc[out_of_range].head(8).itertuples(index=False)
            ),
        )

    contradictory = [
        f"{row.model_id}|{_month_id(row.entry_month)}|ic={row.ic!r}"
        for row in frame.itertuples(index=False)
        if bool(row.no_information) and float(row.ic) != 0.0
    ]
    if contradictory:
        _raise(
            "metrics",
            "contradictory_ic_record",
            (
                "a month flagged as carrying no information must record an IC of exactly "
                "zero; a flagged non-zero IC contradicts itself and is refused, never "
                "silently rewritten to zero"
            ),
            tuple(contradictory[:8]),
        )

    mismatched = sorted(
        {
            f"{row.model_id}|alpha={row.alpha!r}"
            for row in frame.itertuples(index=False)
            if row.model_id != model_id(row.alpha)
        }
    )
    if mismatched:
        _raise(
            "metrics",
            "ambiguous_candidate_identity",
            "each model_id in an IC table must name exactly its own alpha",
            tuple(mismatched[:8]),
        )


def _check_ic_table(table: pd.DataFrame) -> pd.DataFrame:
    """Validate a supplied IC table and return it typed.

    The record-level rules live in :func:`_check_ic_records` and are applied by
    :func:`typed_ic_table`, so this path and the construction path share one
    definition of a legitimate record.
    """
    missing = tuple(name for name in IC_COLUMNS if name not in table.columns)
    if missing:
        _raise("metrics", "required_columns", "an IC table lacks columns", missing)
    if table.empty:
        return typed_ic_table(())
    return typed_ic_table(table.to_dict("records"))


def _check_failures(failures: pd.DataFrame) -> pd.DataFrame:
    """Validate supplied failure records so a candidate's failures cannot be mislabelled.

    A failure record is evidence that blocks a selection, so its identity matters as
    much as a prediction's: a record whose ``model_id`` does not name its own alpha
    could attach one candidate's failure to another, and a record inside the reserved
    window has no legitimate source under STR-009.
    """
    missing = tuple(name for name in FAILURES_COLUMNS if name not in failures.columns)
    if missing:
        _raise("predictions", "required_columns", "a failures table lacks columns", missing)
    if failures.empty:
        return typed_failures(())
    unknown = sorted({str(stage) for stage in failures["stage"]} - set(FAILURE_STAGES))
    if unknown:
        _raise(
            "predictions",
            "unknown_failure_stage",
            f"a failure stage must be one of {FAILURE_STAGES}",
            tuple(unknown),
        )
    mismatched = sorted(
        {
            f"{row.model_id}|alpha={row.alpha!r}"
            for row in failures.itertuples(index=False)
            if row.model_id != model_id(row.alpha)
        }
    )
    if mismatched:
        _raise(
            "predictions",
            "ambiguous_candidate_identity",
            (
                "each model_id in a failures table must name exactly its own alpha, so one "
                "candidate's failure cannot be recorded against another"
            ),
            tuple(mismatched[:8]),
        )
    return typed_failures(failures.to_dict("records"))


# --- typed tables ---------------------------------------------------------


def _typed(
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str],
    *,
    identifiers: Sequence[str] = (),
    months: Sequence[str] = (),
    instants: Sequence[str] = (),
    floats: Sequence[str] = (),
    integers: Sequence[str] = (),
    booleans: Sequence[str] = (),
    sort: Sequence[str] = (),
) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in identifiers:
        frame[column] = frame[column].astype(object)
    for column in months:
        frame[column] = pd.to_datetime(frame[column]).astype(data.SESSION_DATE_DTYPE)
    for column in instants:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in floats:
        frame[column] = frame[column].astype("float64")
    for column in integers:
        frame[column] = frame[column].astype("int64")
    for column in booleans:
        frame[column] = frame[column].astype(bool)
    if sort:
        frame = frame.sort_values(list(sort), kind="stable")
    return frame.reset_index(drop=True)


def typed_predictions(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Build a typed ``predictions`` table from explicit rows, validating them first.

    The month boundary and the integer counts are checked before any dtype is applied,
    so this construction path and the validators that read it cannot disagree.
    """
    records = list(rows)
    raw = pd.DataFrame(records, columns=list(PREDICTIONS_COLUMNS))
    refuse_post_development_months(
        raw["entry_month"], table="predictions", context="a predictions table"
    )
    _check_counts(raw, "predictions", ("training_months", "training_observations"))
    return _typed(
        records,
        PREDICTIONS_COLUMNS,
        identifiers=("model_id", "ticker", "experiment_id"),
        months=("entry_month",),
        instants=("feature_asof", "training_cutoff", "latest_training_label_available_at"),
        floats=("score", "alpha"),
        integers=("training_months", "training_observations"),
        sort=("model_id", "entry_month", "ticker"),
    )


def typed_ic_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Build a typed monthly IC table from explicit rows, validating each one first.

    :func:`score_candidate` produces these from predictions and realized labels. The
    constructor is public because selection reads IC tables and nothing else, so stating
    a table outright is how selection is tested, and reviewed, on its own.

    Every record is checked by :func:`_check_ic_records` **before** any dtype is
    applied, so a contradictory or out-of-range record is refused while its original
    value is still visible rather than coerced into a plausible-looking one.
    """
    records = list(rows)
    raw = pd.DataFrame(records, columns=list(IC_COLUMNS))
    refuse_post_development_months(raw["entry_month"], table="metrics", context="an IC table")
    _check_ic_records(raw)
    return _typed(
        records,
        IC_COLUMNS,
        identifiers=("model_id", "experiment_id"),
        months=("entry_month",),
        floats=("ic", "alpha"),
        integers=("observations",),
        booleans=("no_information",),
        sort=("model_id", "entry_month"),
    )


def typed_failures(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Build a typed candidate-month failure table from explicit rows.

    A failure record is evidence that blocks a selection, so it is held to the same
    month boundary as a prediction or an IC record.
    """
    records = list(rows)
    raw = pd.DataFrame(records, columns=list(FAILURES_COLUMNS))
    refuse_post_development_months(
        raw["entry_month"], table="predictions", context="a failures table"
    )
    return _typed(
        records,
        FAILURES_COLUMNS,
        identifiers=("model_id", "stage", "experiment_id", "rule", "detail"),
        months=("entry_month",),
        floats=("alpha",),
        sort=("model_id", "entry_month", "stage"),
    )


def _typed_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    return _typed(
        frame.to_dict("records"),
        CANDIDATE_COLUMNS,
        identifiers=("model_id", "experiment_id"),
        floats=("alpha", "mean_ic"),
        integers=(
            "requested_months",
            "scored_months",
            "no_information_months",
            "failed_months",
        ),
        booleans=("complete", "within_tie_tolerance", "selected"),
        sort=("alpha",),
    )
