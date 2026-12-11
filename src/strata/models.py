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
holdout is refused by default; see :func:`run_candidate`.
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

    Returns a :class:`MonthlyFit` whose ``predictions`` hold exactly nine finite scores.
    Raises :class:`DataContractError` for an alpha outside the grid, a missing
    experiment id, an ineligible or incomplete training set, a misaligned or duplicated
    key, a nonfinite feature or label, or a prediction cohort that is not whole.
    """
    value = _check_alpha(alpha)
    identifier = model_id(value)
    experiment = _check_experiment_id(experiment_id)

    split = splits.training_split(features_table, labels_table, prediction_month=prediction_month)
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
    allow_reserved: bool = False,
) -> CandidateRun:
    """Refit one candidate at each requested month, preserving every failure.

    Each month is independent: a fresh pipeline on that month's eligible history. A
    month whose contracts fail is recorded in ``failures`` with its rule and detail and
    produces no prediction, and the pass continues, so one bad month cannot hide the
    rest and cannot quietly disappear either.

    ``allow_reserved`` is a default-safe guard, not the final-evaluation gate: with it
    False -- the default -- a prediction month inside the reserved January 2018-December
    2025 holdout is refused by name, so an ordinary development call cannot open the
    holdout by accident. The real gate, with its freeze manifest and owner
    authorization, is STR-011's and STR-013's; this flag does not stand in for it.

    Only invalid-input errors are captured -- :class:`DataContractError` is itself a
    ``ValueError``, and so is what scikit-learn raises for an unusable design matrix.
    Anything else propagates, because an unexpected exception is a defect to fix rather
    than a research result to record.
    """
    value = _check_alpha(alpha)
    identifier = model_id(value)
    experiment = _check_experiment_id(experiment_id)
    months = _requested_months(prediction_months)
    if not allow_reserved:
        _refuse_reserved(months)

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


def _refuse_reserved(months: Sequence[pd.Timestamp]) -> None:
    reserved = sorted(
        {
            _month_id(month)
            for month in months
            if splits.FINAL_HOLDOUT_FIRST_ENTRY_MONTH
            <= month
            <= splits.FINAL_HOLDOUT_LAST_ENTRY_MONTH
        }
    )
    if reserved:
        _raise(
            "predictions",
            "reserved_holdout_month",
            (
                "a prediction month lies in the reserved January 2018-December 2025 holdout; "
                "ordinary development never opens it. A final run is authorized separately, "
                "under STR-013's freeze and STR-014's explicit mode"
            ),
            tuple(reserved[:8]),
        )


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
    """
    values = [float(value) for value in ic_table["ic"]]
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


def select_alpha(
    ic_tables: Sequence[pd.DataFrame],
    *,
    required_months: Sequence[object],
    failures: pd.DataFrame | None = None,
    required_alphas: Sequence[float] = ALPHA_GRID,
) -> AlphaSelection:
    """Choose the development alpha from monthly IC tables alone, or withhold.

    Selection sees nothing but monthly ICs and coverage. It is not given a fitted model,
    a portfolio return, a fee, a Sharpe ratio, or any holdout quantity, so none of those
    can influence it.

    The rule, applied to unrounded means:

    1. compute each candidate's arithmetic mean monthly IC over the required months;
    2. take the greatest of those means;
    3. keep every candidate whose mean is within :data:`IC_TIE_TOLERANCE` of that
       maximum -- each compared with the maximum itself, not pairwise with the others;
    4. choose the largest alpha among those kept.

    Selection is **withheld** unless every required candidate covers exactly the
    required months, each with a whole nine-ETF cohort, and no candidate-month failed.
    An incomplete candidate is never dropped to leave a winner: a run that cannot be
    compared fairly produces evidence and no decision.
    """
    months = _required_months(required_months)
    wanted = tuple(_check_alpha(value) for value in required_alphas)
    if len(set(wanted)) != len(wanted):
        _raise(
            "metrics",
            "duplicate_required_alpha",
            "each required alpha is named once",
            tuple(f"{value:g}" for value in wanted),
        )

    tables = [_check_ic_table(table) for table in ic_tables]
    recorded = typed_failures(()) if failures is None else _check_failures(failures)

    by_alpha: dict[float, list[pd.DataFrame]] = {}
    for table in tables:
        for value in sorted({float(item) for item in table["alpha"]}):
            by_alpha.setdefault(value, []).append(table.loc[table["alpha"] == value])

    unexpected = sorted({f"alpha={value:g}" for value in by_alpha if value not in set(wanted)})
    if unexpected:
        _raise(
            "metrics",
            "unexpected_candidate",
            (
                "an IC table names an alpha the selection did not require; the candidate "
                "grid is fixed and a result outside it cannot be compared"
            ),
            tuple(unexpected),
        )

    reasons: list[str] = []
    rows: list[dict[str, object]] = []
    for value in wanted:
        present = by_alpha.get(value, [])
        identifier = model_id(value)
        if not present:
            reasons.append(f"{WITHHELD_MISSING_CANDIDATE}|alpha={value:g}")
            rows.append(_candidate_row(identifier, value, "", months, None, None, failed=0))
            continue
        combined = pd.concat(present, ignore_index=True)
        if combined.duplicated(subset=list(IC_KEY)).any():
            reasons.append(f"{WITHHELD_DUPLICATE_CANDIDATE}|alpha={value:g}")
        experiment = ",".join(sorted({str(item) for item in combined["experiment_id"]}))

        scored = tuple(
            sorted(features.month_label(month) for month in combined["entry_month"].unique())
        )
        absent = tuple(month for month in months if month not in set(scored))
        extra = tuple(month for month in scored if month not in set(months))
        if absent or extra:
            reasons.append(f"{WITHHELD_INCOMPLETE_COVERAGE}|alpha={value:g}")
        short = tuple(
            _month_id(row.entry_month)
            for row in combined.itertuples(index=False)
            if int(row.observations) != COHORT_SIZE
        )
        if short:
            reasons.append(f"{WITHHELD_INCOMPLETE_COHORT}|alpha={value:g}")

        failed = recorded.loc[recorded["alpha"] == value] if not recorded.empty else recorded
        if not failed.empty:
            reasons.append(f"{WITHHELD_FAILED_CANDIDATE}|alpha={value:g}")

        usable = combined.loc[
            [features.month_label(month) in set(months) for month in combined["entry_month"]]
        ]
        average = mean_ic(usable) if not usable.empty else None
        rows.append(
            _candidate_row(
                identifier,
                value,
                experiment,
                months,
                scored,
                average,
                failed=len(failed),
                no_information=int(combined["no_information"].sum()),
            )
        )

    candidates = pd.DataFrame(rows, columns=list(CANDIDATE_COLUMNS))
    if reasons:
        candidates["within_tie_tolerance"] = False
        candidates["selected"] = False
        return AlphaSelection(
            alpha=None,
            model_id=None,
            best_mean_ic=None,
            candidates=_typed_candidates(candidates),
            required_months=months,
            withheld_reasons=tuple(sorted(set(reasons))),
            failures=recorded,
        )

    best = max(float(value) for value in candidates["mean_ic"])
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


def _candidate_row(
    identifier: str,
    alpha: float,
    experiment: str,
    months: Sequence[pd.Timestamp],
    scored: Sequence[pd.Timestamp] | None,
    average: float | None,
    *,
    failed: int,
    no_information: int = 0,
) -> dict[str, object]:
    return {
        "model_id": identifier,
        "alpha": alpha,
        "experiment_id": experiment,
        "requested_months": len(months),
        "scored_months": 0 if scored is None else len(scored),
        "no_information_months": no_information,
        "failed_months": failed,
        "mean_ic": float("nan") if average is None else average,
        "complete": scored is not None and sorted(scored) == sorted(months) and failed == 0,
        "within_tie_tolerance": False,
        "selected": False,
    }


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
    return tuple(sorted(months))


def _check_ic_table(table: pd.DataFrame) -> pd.DataFrame:
    missing = tuple(name for name in IC_COLUMNS if name not in table.columns)
    if missing:
        _raise("metrics", "required_columns", "an IC table lacks columns", missing)
    if table.empty:
        return typed_ic_table(())
    values = table["ic"].to_numpy(dtype="float64")
    invalid = ~np.isfinite(values)
    if invalid.any():
        _raise(
            "metrics",
            "nonfinite_ic",
            "every monthly IC must be finite; an undefined month is recorded as flagged zero",
            tuple(
                f"{row.model_id}|{_month_id(row.entry_month)}"
                for row in table.loc[invalid].head(8).itertuples(index=False)
            ),
        )
    mismatched = sorted(
        {
            f"{row.model_id}|alpha={row.alpha!r}"
            for row in table.itertuples(index=False)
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
    return typed_ic_table(table.to_dict("records"))


def _check_failures(failures: pd.DataFrame) -> pd.DataFrame:
    missing = tuple(name for name in FAILURES_COLUMNS if name not in failures.columns)
    if missing:
        _raise("predictions", "required_columns", "a failures table lacks columns", missing)
    unknown = sorted({str(stage) for stage in failures["stage"]} - set(FAILURE_STAGES))
    if unknown:
        _raise(
            "predictions",
            "unknown_failure_stage",
            f"a failure stage must be one of {FAILURE_STAGES}",
            tuple(unknown),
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
    """Build a typed ``predictions`` table from explicit rows."""
    return _typed(
        rows,
        PREDICTIONS_COLUMNS,
        identifiers=("model_id", "ticker", "experiment_id"),
        months=("entry_month",),
        instants=("feature_asof", "training_cutoff", "latest_training_label_available_at"),
        floats=("score", "alpha"),
        integers=("training_months", "training_observations"),
        sort=("model_id", "entry_month", "ticker"),
    )


def typed_ic_table(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Build a typed monthly IC table from explicit rows.

    :func:`score_candidate` produces these from predictions and realized labels. The
    constructor is public because selection reads IC tables and nothing else, so stating
    a table outright is how selection is tested, and reviewed, on its own.
    """
    return _typed(
        rows,
        IC_COLUMNS,
        identifiers=("model_id", "experiment_id"),
        months=("entry_month",),
        floats=("ic", "alpha"),
        integers=("observations",),
        booleans=("no_information",),
        sort=("model_id", "entry_month"),
    )


def typed_failures(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Build a typed candidate-month failure table from explicit rows."""
    return _typed(
        rows,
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
