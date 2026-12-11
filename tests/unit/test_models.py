"""STR-009 primary Ridge and fixed development selection tests.

Every expectation is derived independently of the implementation. Scaler statistics
come from exact :class:`fractions.Fraction` arithmetic over the fixture's own integer
ladder; the rank IC comes from rank vectors written out by hand and correlated with a
formula spelled out in the test; the selection cases come from monthly IC tables stated
outright, so the rule is exercised without a model in sight.

Nothing here runs the real development experiment. Every feature, label and timestamp
is synthetic, no price is read, and the reserved January 2018-December 2025 holdout is
never predicted or scored -- one test asserts that it is refused by default.

All offline and deterministic.
"""

from __future__ import annotations

import inspect
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from conftest import demeaned_label, ladder_feature, model_panel

from strata import data, features, models, splits
from strata.data import DataContractError

UNIVERSE = data.UNIVERSE
EXPERIMENT = "synthetic-str009"

# The fixture panel's prediction months. January 2010 is the protocol's own worked
# example; December 2009 is the month before it, so a two-month run is chronological.
PREDICTION_MONTHS: tuple[str, ...] = ("2009-12", "2010-01")
JANUARY = pd.Timestamp("2010-01-01")

# --- independently derived scaler statistics ------------------------------
#
# At the January 2010 cutoff the eligible history is October and November 2009: two
# complete nine-ETF cohorts, 18 observations. `ladder_feature` makes every feature
# column hold the integers 1..18, offset by 100 per feature position. StandardScaler
# reports the mean and the *population* standard deviation (ddof=0), so both follow
# from 1..18 alone and are stated here as exact fractions.
TRAINING_ROWS = 18
LADDER = tuple(range(1, TRAINING_ROWS + 1))
LADDER_MEAN = Fraction(sum(LADDER), len(LADDER))  # 19/2
LADDER_VARIANCE = Fraction(
    sum((Fraction(value) - LADDER_MEAN) ** 2 for value in LADDER), len(LADDER)
)  # 323/12
LADDER_SCALE = math.sqrt(float(LADDER_VARIANCE))


def expected_scaler_mean() -> list[float]:
    """The six training means: 9.5, 109.5, 209.5, 309.5, 409.5, 509.5."""
    return [
        float(LADDER_MEAN) + 100.0 * position for position in range(len(models.PREDICTOR_COLUMNS))
    ]


def pearson(first: list[float], second: list[float]) -> float:
    """Pearson correlation, written out, for correlating rank vectors by hand."""
    n = len(first)
    mean_first = math.fsum(first) / n
    mean_second = math.fsum(second) / n
    left = [value - mean_first for value in first]
    right = [value - mean_second for value in second]
    covariance = math.fsum(a * b for a, b in zip(left, right))
    spread = math.sqrt(
        math.fsum(value * value for value in left) * math.fsum(value * value for value in right)
    )
    return covariance / spread


@pytest.fixture
def panel(eligibility_calendar) -> tuple[pd.DataFrame, pd.DataFrame]:
    return model_panel(eligibility_calendar)


def ic_rows(alpha: float, values: dict[str, float], *, observations: int = 9) -> list[dict]:
    """Monthly IC rows for one candidate, stated outright."""
    return [
        {
            "model_id": models.model_id(alpha),
            "entry_month": pd.Timestamp(f"{month}-01"),
            "alpha": alpha,
            "experiment_id": EXPERIMENT,
            "ic": value,
            "no_information": False,
            "observations": observations,
        }
        for month, value in values.items()
    ]


def ic_table(alpha: float, values: dict[str, float], **kwargs) -> pd.DataFrame:
    return models.typed_ic_table(ic_rows(alpha, values, **kwargs))


# =========================================================================
# A. Training-only preprocessing
# =========================================================================


def test_the_fitted_scaler_matches_the_eligible_training_panel_exactly(panel):
    """Mean and population standard deviation of 1..18, derived as exact fractions."""
    feature_table, label_table = panel
    fit = models.fit_month(
        feature_table,
        label_table,
        prediction_month=JANUARY,
        alpha=10,
        experiment_id=EXPERIMENT,
    )
    assert fit.training_months == (pd.Timestamp("2009-10-01"), pd.Timestamp("2009-11-01"))
    assert fit.training_observations == TRAINING_ROWS

    assert LADDER_MEAN == Fraction(19, 2)
    assert LADDER_VARIANCE == Fraction(323, 12)
    assert fit.scaler_mean.tolist() == expected_scaler_mean()
    for scale in fit.scaler_scale:
        assert scale == pytest.approx(LADDER_SCALE, abs=0.0)
    # StandardScaler reports the biased variance; ddof=1 would be a different number.
    assert float(LADDER_VARIANCE) != pytest.approx(
        float(Fraction(sum((Fraction(v) - LADDER_MEAN) ** 2 for v in LADDER), len(LADDER) - 1))
    )


def test_the_pipeline_is_the_protocols_fixed_pipeline(panel):
    """StandardScaler then Ridge with an intercept, on six features in order."""
    feature_table, label_table = panel
    fit = models.fit_month(
        feature_table,
        label_table,
        prediction_month=JANUARY,
        alpha=100,
        experiment_id=EXPERIMENT,
    )
    assert [name for name, _ in fit.pipeline.steps] == ["scaler", "ridge"]
    ridge = fit.pipeline.named_steps["ridge"]
    assert ridge.alpha == 100.0
    assert ridge.fit_intercept is True
    assert fit.pipeline.named_steps["scaler"].n_features_in_ == 6
    assert ridge.n_features_in_ == 6
    assert models.PREDICTOR_COLUMNS == (
        "mom_12_skip1",
        "mom_6_skip1",
        "return_3m",
        "return_1m",
        "volatility_63",
        "distance_high_252",
    )
    assert models.LABEL_COLUMN == "relative_label"
    assert models.ALPHA_GRID == (1.0, 10.0, 100.0)


def test_the_prediction_cohort_is_transformed_by_the_training_scaler(panel):
    """Scores follow from (x - training mean)/training scale, not a refitted scaler."""
    feature_table, label_table = panel
    fit = models.fit_month(
        feature_table,
        label_table,
        prediction_month=JANUARY,
        alpha=10,
        experiment_id=EXPERIMENT,
    )
    january = feature_table.loc[feature_table["entry_month"] == JANUARY].sort_values("ticker")
    raw = january[list(models.PREDICTOR_COLUMNS)].to_numpy(dtype="float64")
    scaled = (raw - fit.scaler_mean) / fit.scaler_scale
    expected = scaled @ fit.ridge_coefficients + fit.ridge_intercept
    actual = fit.predictions.sort_values("ticker")["score"].to_numpy(dtype="float64")
    assert actual == pytest.approx(expected, abs=1e-15)

    # January's own values are not in the scaler: its third month of the ladder sits
    # far outside the training window, so a refitted scaler would differ here.
    assert raw[:, 0].min() > float(LADDER_MEAN) + LADDER_SCALE


def test_an_immature_label_cannot_change_an_earlier_prediction(panel, eligibility_calendar):
    """December 2009's label is not available at the January cutoff, so it cannot act."""
    feature_table, label_table = panel
    baseline = models.fit_month(
        feature_table, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )

    tampered = label_table.copy()
    december = tampered["entry_month"] == pd.Timestamp("2009-12-01")
    assert int(december.sum()) == len(UNIVERSE)
    tampered.loc[december, "relative_label"] = -99.0
    tampered.loc[december, "raw_return"] = -99.0

    after = models.fit_month(
        feature_table, tampered, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    assert after.training_months == baseline.training_months
    assert after.scaler_mean.tolist() == baseline.scaler_mean.tolist()
    assert after.ridge_coefficients.tolist() == baseline.ridge_coefficients.tolist()
    pd.testing.assert_frame_equal(after.predictions, baseline.predictions)


def test_an_extreme_later_feature_cannot_change_an_earlier_fit(eligibility_calendar):
    """A February 2010 value of 1e12 leaves the January scaler and scores untouched."""
    months = ("2009-10", "2009-11", "2009-12", "2010-01", "2010-02")
    feature_table, label_table = model_panel(
        eligibility_calendar, feature_months=months, label_months=months
    )
    baseline = models.fit_month(
        feature_table, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )

    extreme = feature_table.copy()
    february = extreme["entry_month"] == pd.Timestamp("2010-02-01")
    assert int(february.sum()) == len(UNIVERSE)
    for name in models.PREDICTOR_COLUMNS:
        extreme.loc[february, name] = 1e12

    after = models.fit_month(
        extreme, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    assert after.scaler_mean.tolist() == baseline.scaler_mean.tolist()
    assert after.scaler_scale.tolist() == baseline.scaler_scale.tolist()
    pd.testing.assert_frame_equal(after.predictions, baseline.predictions)


def test_an_extreme_prediction_month_feature_moves_scores_but_not_the_scaler(panel):
    """The prediction cohort is an input, never part of the fitted preprocessing."""
    feature_table, label_table = panel
    baseline = models.fit_month(
        feature_table, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )

    extreme = feature_table.copy()
    january = extreme["entry_month"] == JANUARY
    extreme.loc[january, "mom_12_skip1"] = 1e9

    after = models.fit_month(
        extreme, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    assert after.scaler_mean.tolist() == baseline.scaler_mean.tolist()
    assert after.scaler_scale.tolist() == baseline.scaler_scale.tolist()
    assert after.ridge_coefficients.tolist() == baseline.ridge_coefficients.tolist()
    assert not np.allclose(
        after.predictions["score"].to_numpy(), baseline.predictions["score"].to_numpy()
    )


def test_the_prediction_months_own_label_cannot_enter_the_fit(eligibility_calendar):
    """The fit is identical whether or not January's label has resolved."""
    feature_table, with_january = model_panel(eligibility_calendar)
    _, without_january = model_panel(
        eligibility_calendar, label_months=("2009-10", "2009-11", "2009-12")
    )
    assert JANUARY in set(with_january["entry_month"])
    assert JANUARY not in set(without_january["entry_month"])

    present = models.fit_month(
        feature_table, with_january, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    absent = models.fit_month(
        feature_table, without_january, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    assert present.training_months == absent.training_months
    assert present.ridge_coefficients.tolist() == absent.ridge_coefficients.tolist()
    pd.testing.assert_frame_equal(present.predictions, absent.predictions)

    # And a wildly wrong January label still cannot act.
    poisoned = with_january.copy()
    poisoned.loc[poisoned["entry_month"] == JANUARY, "relative_label"] = 500.0
    after = models.fit_month(
        feature_table, poisoned, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    pd.testing.assert_frame_equal(after.predictions, present.predictions)


def test_a_label_column_cannot_reach_the_predictor_matrix(panel):
    """A features table carrying a label is refused, not quietly trimmed."""
    feature_table, label_table = panel
    leaked = feature_table.merge(
        label_table[["ticker", "entry_month", "relative_label"]],
        on=["ticker", "entry_month"],
        how="left",
    )
    with pytest.raises(DataContractError, match="future_column_leak"):
        models.fit_month(
            leaked, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
        )
    with pytest.raises(DataContractError, match="future_column_leak"):
        models.aligned_training_matrix(leaked, label_table)


def test_the_response_is_the_relative_label_not_the_raw_return(panel):
    """Changing raw_return alone cannot move a fit; changing relative_label does."""
    feature_table, label_table = panel
    baseline = models.fit_month(
        feature_table, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )

    raw_only = label_table.copy()
    raw_only["raw_return"] = raw_only["raw_return"] + 7.0
    after = models.fit_month(
        feature_table, raw_only, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    pd.testing.assert_frame_equal(after.predictions, baseline.predictions)

    relative = label_table.copy()
    october = relative["entry_month"] == pd.Timestamp("2009-10-01")
    relative.loc[october, "relative_label"] = -relative.loc[october, "relative_label"]
    moved = models.fit_month(
        feature_table, relative, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )
    assert moved.ridge_coefficients.tolist() != baseline.ridge_coefficients.tolist()


# =========================================================================
# B. Temporal eligibility
# =========================================================================


def test_the_january_2010_eligibility_example_holds(panel):
    """November 2009 is eligible at the January 2010 cutoff; December 2009 is not."""
    feature_table, label_table = panel
    trace = splits.eligibility_trace(feature_table, label_table, prediction_month=JANUARY)
    reasons = dict(zip(trace["month_id"], trace["reason"]))
    assert reasons["2009-10"] == splits.REASON_ELIGIBLE
    assert reasons["2009-11"] == splits.REASON_ELIGIBLE
    assert reasons["2009-12"] == splits.REASON_LABEL_IMMATURE
    assert reasons["2010-01"] == splits.REASON_PREDICTION_MONTH

    cutoff = pd.Timestamp("2009-12-31 18:00", tz="America/New_York")
    assert trace.loc[trace["month_id"] == "2010-01", "feature_asof"].item() == cutoff
    november = trace.loc[trace["month_id"] == "2009-11", "label_available_at"].item()
    december = trace.loc[trace["month_id"] == "2009-12", "label_available_at"].item()
    assert november < cutoff  # strictly earlier, so eligible
    assert december > cutoff  # the exit had not happened yet

    fit = models.fit_month(
        feature_table, label_table, prediction_month=JANUARY, alpha=1, experiment_id=EXPERIMENT
    )
    assert [month.strftime("%Y-%m") for month in fit.training_months] == ["2009-10", "2009-11"]
    assert fit.latest_training_label_available_at == november
    assert fit.training_cutoff == cutoff
    assert fit.feature_asof == cutoff


def test_a_label_available_exactly_at_the_cutoff_is_not_eligible(panel):
    """The rule is strict inequality: equality is not eligible."""
    feature_table, label_table = panel
    cutoff = pd.Timestamp("2009-12-31 18:00", tz="America/New_York")

    tampered = label_table.copy()
    november = tampered["entry_month"] == pd.Timestamp("2009-11-01")
    tampered.loc[november, "label_available_at"] = cutoff
    assert (tampered.loc[november, "label_available_at"] == cutoff).all()

    trace = splits.eligibility_trace(feature_table, tampered, prediction_month=JANUARY)
    reasons = dict(zip(trace["month_id"], trace["reason"]))
    assert reasons["2009-11"] == splits.REASON_LABEL_IMMATURE

    fit = models.fit_month(
        feature_table, tampered, prediction_month=JANUARY, alpha=1, experiment_id=EXPERIMENT
    )
    assert [month.strftime("%Y-%m") for month in fit.training_months] == ["2009-10"]
    assert fit.training_observations == len(UNIVERSE)

    # One microsecond earlier is eligible again, which pins the boundary itself.
    earlier = label_table.copy()
    earlier.loc[november, "label_available_at"] = cutoff - pd.Timedelta("1us")
    recovered = models.fit_month(
        feature_table, earlier, prediction_month=JANUARY, alpha=1, experiment_id=EXPERIMENT
    )
    assert [month.strftime("%Y-%m") for month in recovered.training_months] == [
        "2009-10",
        "2009-11",
    ]


def test_an_incomplete_training_cohort_is_refused(panel):
    """Eight ETFs are not a cohort: the month is refused, never fitted short."""
    feature_table, label_table = panel
    short = feature_table.loc[
        ~(
            (feature_table["entry_month"] == pd.Timestamp("2009-10-01"))
            & (feature_table["ticker"] == "XLK")
        )
    ]
    with pytest.raises(DataContractError):
        models.fit_month(
            short, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
        )


def test_a_duplicated_observation_is_refused(panel):
    """A repeated key would fit or predict one observation twice."""
    feature_table, label_table = panel
    doubled = pd.concat([feature_table, feature_table.head(1)], ignore_index=True)
    with pytest.raises(DataContractError):
        models.fit_month(
            doubled, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
        )

    predictors = features.predictor_matrix(feature_table)
    with pytest.raises(DataContractError, match="duplicate_key"):
        models.aligned_training_matrix(
            pd.concat([predictors, predictors.head(1)], ignore_index=True),
            label_table,
        )


def test_an_incomplete_prediction_cohort_is_refused(panel):
    """A prediction batch is never built from a partial month."""
    feature_table, label_table = panel
    short = feature_table.loc[
        ~((feature_table["entry_month"] == JANUARY) & (feature_table["ticker"] == "XLY"))
    ]
    with pytest.raises(DataContractError):
        models.fit_month(
            short, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
        )


def test_shuffled_rows_leave_keyed_predictions_identical(panel):
    """Alignment is by (entry_month, ticker); row order carries no information."""
    feature_table, label_table = panel
    baseline = models.fit_month(
        feature_table, label_table, prediction_month=JANUARY, alpha=10, experiment_id=EXPERIMENT
    )

    shuffled_features = feature_table.sample(frac=1.0, random_state=3).reset_index(drop=True)
    shuffled_labels = label_table.sample(frac=1.0, random_state=11).reset_index(drop=True)
    assert not shuffled_features.equals(feature_table)
    assert not shuffled_labels.equals(label_table)

    after = models.fit_month(
        shuffled_features,
        shuffled_labels,
        prediction_month=JANUARY,
        alpha=10,
        experiment_id=EXPERIMENT,
    )
    assert after.scaler_mean.tolist() == baseline.scaler_mean.tolist()
    assert after.ridge_coefficients.tolist() == baseline.ridge_coefficients.tolist()
    pd.testing.assert_frame_equal(after.predictions, baseline.predictions)


def test_training_x_and_y_are_paired_by_key_not_by_position(panel):
    """Reordering y's rows changes nothing; reassigning y's values to other tickers does."""
    feature_table, label_table = panel
    predictors = features.predictor_matrix(
        feature_table.loc[feature_table["entry_month"] < pd.Timestamp("2009-12-01")]
    )
    targets = label_table.loc[label_table["entry_month"] < pd.Timestamp("2009-12-01")][
        ["ticker", "entry_month", "raw_return", "relative_label"]
    ]

    x, y, keys = models.aligned_training_matrix(predictors, targets)
    assert x.shape == (TRAINING_ROWS, 6)
    assert y.shape == (TRAINING_ROWS,)
    assert list(keys.names) == ["entry_month", "ticker"]

    reordered = targets.sample(frac=1.0, random_state=5).reset_index(drop=True)
    x_again, y_again, keys_again = models.aligned_training_matrix(predictors, reordered)
    assert np.array_equal(x, x_again)
    assert np.array_equal(y, y_again)
    assert list(keys) == list(keys_again)

    # Every row is the label of its own key, checked against the fixture's own formula.
    for position, (month, ticker) in enumerate(keys):
        month_index = {"2009-10": 0, "2009-11": 1}[month.strftime("%Y-%m")]
        assert y[position] == demeaned_label(UNIVERSE.index(ticker), month_index)
        for feature_index in range(6):
            assert x[position, feature_index] == ladder_feature(
                UNIVERSE.index(ticker), month_index, feature_index
            )

    # Rotating the values among tickers is a different dataset, and must be seen as one.
    rotated = targets.copy().sort_values(["entry_month", "ticker"]).reset_index(drop=True)
    rotated["relative_label"] = np.roll(rotated["relative_label"].to_numpy(), 1)
    _, y_rotated, _ = models.aligned_training_matrix(predictors, rotated)
    assert not np.array_equal(y, y_rotated)


def test_a_key_in_one_table_and_not_the_other_is_refused(panel):
    """An unmatched observation is an error, never a dropped row."""
    feature_table, label_table = panel
    window = feature_table["entry_month"] < pd.Timestamp("2009-12-01")
    predictors = features.predictor_matrix(feature_table.loc[window])
    targets = label_table.loc[label_table["entry_month"] < pd.Timestamp("2009-12-01")]
    short = targets.loc[targets["ticker"] != "XLF"]
    with pytest.raises(DataContractError, match="incomplete_cohort|misaligned_training_tables"):
        models.aligned_training_matrix(predictors, short)


def test_a_nonfinite_feature_or_label_is_refused(panel):
    """Nothing is imputed: a NaN in X or y is a failed month."""
    feature_table, label_table = panel
    broken_features = feature_table.copy()
    broken_features.loc[
        broken_features["entry_month"] == pd.Timestamp("2009-10-01"), "return_1m"
    ] = float("nan")
    with pytest.raises(DataContractError):
        models.fit_month(
            broken_features,
            label_table,
            prediction_month=JANUARY,
            alpha=10,
            experiment_id=EXPERIMENT,
        )

    broken_labels = label_table.copy()
    broken_labels.loc[
        broken_labels["entry_month"] == pd.Timestamp("2009-10-01"), "relative_label"
    ] = float("inf")
    with pytest.raises(DataContractError):
        models.fit_month(
            feature_table,
            broken_labels,
            prediction_month=JANUARY,
            alpha=10,
            experiment_id=EXPERIMENT,
        )


def test_a_reporting_block_boundary_is_not_a_training_reset():
    """The blocks partition the report, not the history: the window keeps expanding."""
    assert [block.label for block in splits.REPORTING_BLOCKS] == [
        "2010-2011",
        "2012-2013",
        "2014-2015",
        "2016-2017",
    ]
    schedule = models.development_schedule()
    assert len(schedule) == 96
    assert schedule[0] == pd.Timestamp("2010-01-01")
    assert schedule[-1] == pd.Timestamp("2017-12-01")
    # Consecutive months with no gap at any block boundary.
    assert schedule == features.entry_month_range("2010-01-01", "2017-12-01")
    for block in splits.REPORTING_BLOCKS[1:]:
        assert block.first_entry_month in set(schedule)


# =========================================================================
# C. Monthly rank IC arithmetic
# =========================================================================


def test_perfectly_increasing_ranks_give_an_ic_of_exactly_one():
    scores = [float(value) for value in range(1, 10)]
    ic, flagged = models.rank_ic(scores, scores)
    assert ic == 1.0
    assert flagged is False
    # And on a monotone but unequal relabelling, which has the same ranks.
    ic_again, _ = models.rank_ic(scores, [value**3 for value in scores])
    assert ic_again == 1.0


def test_perfectly_reversed_ranks_give_an_ic_of_exactly_minus_one():
    scores = [float(value) for value in range(1, 10)]
    ic, flagged = models.rank_ic(scores, list(reversed(scores)))
    assert ic == -1.0
    assert flagged is False


def test_tied_values_use_average_ranks():
    """Hand-stated rank vectors, correlated with a formula written out in the test."""
    scores = [1.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    labels = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    # The first two scores tie for ranks one and two, so both take 1.5.
    score_ranks = [1.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    label_ranks = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    expected = pearson(score_ranks, label_ranks)
    assert expected == pytest.approx(-59.5 / math.sqrt(59.5 * 60.0), abs=1e-15)

    ic, flagged = models.rank_ic(scores, labels)
    assert flagged is False
    assert ic == pytest.approx(expected, abs=1e-15)
    assert -1.0 < ic < -0.99


def test_a_three_way_tie_shares_the_mean_of_the_ranks_it_spans():
    scores = [5.0, 5.0, 5.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0]
    labels = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    # Sorted: 1,2,3,4,5,5,5,6,7 -> the three fives span ranks 5, 6 and 7, mean 6.
    score_ranks = [6.0, 6.0, 6.0, 1.0, 2.0, 3.0, 4.0, 8.0, 9.0]
    assert math.fsum(score_ranks) == 45.0  # the ranks of nine observations still sum to 45
    ic, flagged = models.rank_ic(scores, labels)
    assert flagged is False
    assert ic == pytest.approx(pearson(score_ranks, labels), abs=1e-15)


def test_a_constant_prediction_vector_is_a_flagged_zero():
    ic, flagged = models.rank_ic([0.25] * 9, [float(value) for value in range(9)])
    assert ic == 0.0
    assert flagged is True


def test_a_constant_label_vector_is_a_flagged_zero():
    ic, flagged = models.rank_ic([float(value) for value in range(9)], [-3.0] * 9)
    assert ic == 0.0
    assert flagged is True


def test_both_constant_is_a_flagged_zero():
    ic, flagged = models.rank_ic([1.0] * 9, [2.0] * 9)
    assert ic == 0.0
    assert flagged is True


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_nonfinite_score_or_label_is_rejected(value):
    good = [float(index) for index in range(9)]
    bad = list(good)
    bad[4] = value
    with pytest.raises(DataContractError, match="nonfinite_score"):
        models.rank_ic(bad, good)
    with pytest.raises(DataContractError, match="nonfinite_label"):
        models.rank_ic(good, bad)


def test_misaligned_or_empty_vectors_are_rejected():
    with pytest.raises(DataContractError, match="misaligned_vectors"):
        models.rank_ic([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(DataContractError, match="empty_vectors"):
        models.rank_ic([], [])


def test_a_flagged_no_information_month_stays_in_the_mean():
    """IC = 0 is a result, and keeping it changes the answer: 0.5 against 0.75."""
    table = ic_table(10.0, {"2010-01": 1.0, "2010-02": 0.5, "2010-03": 0.0})
    table.loc[table["entry_month"] == pd.Timestamp("2010-03-01"), "no_information"] = True
    assert int(table["no_information"].sum()) == 1
    assert len(table) == 3

    assert models.mean_ic(table) == pytest.approx(0.5, abs=1e-15)
    dropped = table.loc[~table["no_information"]]
    assert models.mean_ic(dropped) == pytest.approx(0.75, abs=1e-15)
    # A candidate that silently dropped its uninformative months would look better.
    assert models.mean_ic(dropped) > models.mean_ic(table)


def test_the_mean_is_the_unrounded_arithmetic_mean():
    table = ic_table(1.0, {"2010-01": 0.1, "2010-02": 0.2, "2010-03": 0.30000000000000004})
    expected = math.fsum([0.1, 0.2, 0.30000000000000004]) / 3
    assert models.mean_ic(table) == expected
    # Month order cannot change it: the sum is exact before the single division.
    reversed_table = table.iloc[::-1].reset_index(drop=True)
    assert models.mean_ic(reversed_table) == expected
    with pytest.raises(DataContractError, match="empty_ic_table"):
        models.mean_ic(models.typed_ic_table(()))


def test_scoring_aligns_labels_by_key_and_refuses_a_missing_one(panel):
    """Labels meet predictions only here, and only when every one of the nine exists."""
    feature_table, label_table = panel
    run = models.run_candidate(
        feature_table,
        label_table,
        prediction_months=PREDICTION_MONTHS,
        alpha=10,
        experiment_id=EXPERIMENT,
    )
    table = models.score_candidate(run, label_table)
    assert list(table["entry_month"]) == [pd.Timestamp("2009-12-01"), JANUARY]
    assert list(table["observations"]) == [9, 9]
    assert not table["no_information"].any()

    shuffled = label_table.sample(frac=1.0, random_state=17).reset_index(drop=True)
    pd.testing.assert_frame_equal(models.score_candidate(run, shuffled), table)

    short = label_table.loc[
        ~((label_table["entry_month"] == JANUARY) & (label_table["ticker"] == "XLB"))
    ]
    with pytest.raises(DataContractError, match="missing_label"):
        models.score_candidate(run, short)


# =========================================================================
# D. Fixed alpha selection
# =========================================================================

ONE_MONTH = ("2010-01",)
THREE_MONTHS = ("2010-01", "2010-02", "2010-03")


def test_one_clear_winner_is_selected():
    tables = [
        ic_table(1.0, {"2010-01": 0.10}),
        ic_table(10.0, {"2010-01": 0.20}),
        ic_table(100.0, {"2010-01": 0.05}),
    ]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.selected is True
    assert selection.alpha == 10.0
    assert selection.model_id == "ridge_alpha_10"
    assert selection.best_mean_ic == 0.20
    assert selection.tied_alphas == (10.0,)
    assert selection.withheld_reasons == ()
    chosen = selection.candidates.loc[selection.candidates["selected"]]
    assert chosen["alpha"].tolist() == [10.0]
    assert selection.candidates["complete"].all()


def test_an_exact_tie_goes_to_the_largest_alpha():
    tables = [ic_table(alpha, {"2010-01": 0.125}) for alpha in models.ALPHA_GRID]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.alpha == 100.0
    assert selection.best_mean_ic == 0.125
    assert selection.tied_alphas == (1.0, 10.0, 100.0)


def test_a_difference_just_inside_the_tolerance_is_a_tie():
    """alpha 10 has the greatest mean, but 100 is within 1e-12, so 100 is chosen."""
    best = 0.2
    near = best - 5e-13
    assert best - near <= models.IC_TIE_TOLERANCE  # the premise, stated independently
    assert best - near > 0.0
    tables = [
        ic_table(1.0, {"2010-01": 0.0}),
        ic_table(10.0, {"2010-01": best}),
        ic_table(100.0, {"2010-01": near}),
    ]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.best_mean_ic == best
    assert selection.tied_alphas == (10.0, 100.0)
    assert selection.alpha == 100.0


def test_a_difference_just_outside_the_tolerance_is_not_a_tie():
    best = 0.2
    far = best - 2e-12
    assert best - far > models.IC_TIE_TOLERANCE  # the premise, stated independently
    tables = [
        ic_table(1.0, {"2010-01": 0.0}),
        ic_table(10.0, {"2010-01": best}),
        ic_table(100.0, {"2010-01": far}),
    ]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.tied_alphas == (10.0,)
    assert selection.alpha == 10.0


def test_the_means_are_not_rounded_before_comparison():
    """A difference four orders below any sensible rounding still decides."""
    tables = [
        ic_table(1.0, {"2010-01": 0.1, "2010-02": 0.1, "2010-03": 0.1}),
        ic_table(10.0, {"2010-01": 0.1, "2010-02": 0.1, "2010-03": 0.1 + 1e-9}),
        ic_table(100.0, {"2010-01": 0.1, "2010-02": 0.1, "2010-03": 0.1}),
    ]
    selection = models.select_alpha(tables, required_months=THREE_MONTHS)
    assert selection.alpha == 10.0
    assert selection.tied_alphas == (10.0,)


def test_a_missing_prediction_month_withholds_selection():
    tables = [
        ic_table(1.0, {"2010-01": 0.1, "2010-02": 0.1, "2010-03": 0.1}),
        ic_table(10.0, {"2010-01": 0.9, "2010-02": 0.9, "2010-03": 0.9}),
        ic_table(100.0, {"2010-01": 0.1, "2010-02": 0.1}),  # 2010-03 absent
    ]
    selection = models.select_alpha(tables, required_months=THREE_MONTHS)
    assert selection.selected is False
    assert selection.alpha is None
    assert selection.best_mean_ic is None
    assert any(
        reason.startswith(models.WITHHELD_INCOMPLETE_COVERAGE)
        for reason in selection.withheld_reasons
    )
    # The evidence survives the withheld decision.
    assert len(selection.candidates) == 3
    incomplete = selection.candidates.loc[selection.candidates["alpha"] == 100.0].iloc[0]
    assert bool(incomplete["complete"]) is False
    assert int(incomplete["scored_months"]) == 2
    assert not selection.candidates["selected"].any()


def test_a_missing_candidate_withholds_selection():
    tables = [ic_table(1.0, {"2010-01": 0.1}), ic_table(10.0, {"2010-01": 0.2})]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.selected is False
    assert any(
        reason.startswith(models.WITHHELD_MISSING_CANDIDATE)
        for reason in selection.withheld_reasons
    )
    missing = selection.candidates.loc[selection.candidates["alpha"] == 100.0].iloc[0]
    assert missing["scored_months"] == 0
    assert bool(missing["complete"]) is False
    assert math.isnan(float(missing["mean_ic"]))


def test_a_failed_candidate_month_withholds_selection():
    tables = [ic_table(alpha, {"2010-01": 0.2}) for alpha in models.ALPHA_GRID]
    failures = models.typed_failures(
        [
            {
                "model_id": "ridge_alpha_100",
                "entry_month": pd.Timestamp("2010-01-01"),
                "stage": models.STAGE_FIT,
                "alpha": 100.0,
                "experiment_id": EXPERIMENT,
                "rule": "observations.nonfinite_value",
                "detail": "a training feature was not finite",
            }
        ]
    )
    selection = models.select_alpha(tables, required_months=ONE_MONTH, failures=failures)
    assert selection.selected is False
    assert any(
        reason.startswith(models.WITHHELD_FAILED_CANDIDATE) for reason in selection.withheld_reasons
    )
    assert len(selection.failures) == 1
    assert selection.failures["rule"].item() == "observations.nonfinite_value"
    # A smaller alpha is not promoted to produce a winner.
    assert selection.alpha is None


def test_an_incomplete_cohort_month_withholds_selection():
    tables = [
        ic_table(1.0, {"2010-01": 0.1}),
        ic_table(10.0, {"2010-01": 0.2}),
        ic_table(100.0, {"2010-01": 0.3}, observations=8),
    ]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.selected is False
    assert any(
        reason.startswith(models.WITHHELD_INCOMPLETE_COHORT)
        for reason in selection.withheld_reasons
    )


def test_a_duplicated_candidate_month_withholds_selection():
    duplicated = models.typed_ic_table(
        [*ic_rows(100.0, {"2010-01": 0.3}), *ic_rows(100.0, {"2010-01": 0.9})]
    )
    tables = [ic_table(1.0, {"2010-01": 0.1}), ic_table(10.0, {"2010-01": 0.2}), duplicated]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.selected is False
    assert any(
        reason.startswith(models.WITHHELD_DUPLICATE_CANDIDATE)
        for reason in selection.withheld_reasons
    )


def test_an_extra_unrequested_month_withholds_selection():
    """Coverage must match exactly, or the means are not comparable."""
    tables = [
        ic_table(1.0, {"2010-01": 0.1}),
        ic_table(10.0, {"2010-01": 0.2}),
        ic_table(100.0, {"2010-01": 0.2, "2010-02": 0.9}),
    ]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert selection.selected is False
    assert any(
        reason.startswith(models.WITHHELD_INCOMPLETE_COVERAGE)
        for reason in selection.withheld_reasons
    )


def test_an_alpha_outside_the_grid_is_refused():
    with pytest.raises(DataContractError, match="alpha_not_in_grid"):
        models.model_id(5.0)
    with pytest.raises(DataContractError, match="alpha_not_in_grid"):
        models.build_pipeline(0.1)
    with pytest.raises(DataContractError, match="alpha_not_in_grid"):
        models.select_alpha(
            [ic_table(alpha, {"2010-01": 0.1}) for alpha in models.ALPHA_GRID],
            required_months=ONE_MONTH,
            required_alphas=(1.0, 10.0, 1000.0),
        )


def test_selection_is_given_no_portfolio_or_holdout_quantity():
    """Its only inputs are monthly ICs, coverage, and recorded failures."""
    parameters = set(inspect.signature(models.select_alpha).parameters)
    assert parameters == {"ic_tables", "required_months", "failures", "required_alphas"}
    tables = [ic_table(alpha, {"2010-01": 0.2}) for alpha in models.ALPHA_GRID]
    selection = models.select_alpha(tables, required_months=ONE_MONTH)
    assert set(selection.candidates.columns) == set(models.CANDIDATE_COLUMNS)
    for forbidden in ("sharpe", "return", "fee", "cost", "nav", "wealth", "drawdown"):
        assert not any(forbidden in column for column in selection.candidates.columns)


# =========================================================================
# E. Candidate runs, reproducibility and auditability
# =========================================================================


def test_a_candidate_run_predicts_every_requested_month(panel):
    feature_table, label_table = panel
    run = models.run_candidate(
        feature_table,
        label_table,
        prediction_months=PREDICTION_MONTHS,
        alpha=10,
        experiment_id=EXPERIMENT,
    )
    assert run.complete is True
    assert run.model_id == "ridge_alpha_10"
    assert run.requested_months == (pd.Timestamp("2009-12-01"), JANUARY)
    assert run.predicted_months == run.requested_months
    assert run.failed_months == ()
    assert len(run.predictions) == 2 * len(UNIVERSE)
    assert run.failures.empty
    # December trains on October alone; January also has November.
    assert [fit.training_months for fit in run.fits] == [
        (pd.Timestamp("2009-10-01"),),
        (pd.Timestamp("2009-10-01"), pd.Timestamp("2009-11-01")),
    ]
    assert run.fit_for("2010-01").training_observations == TRAINING_ROWS
    # The expanding window is traced month by month.
    assert set(run.trace["prediction_month"]) == set(run.requested_months)
    assert set(run.trace["model_id"]) == {"ridge_alpha_10"}


def test_a_failed_month_is_recorded_and_the_rest_of_the_pass_continues(eligibility_calendar):
    """A month with no eligible history fails, is named, and does not stop the run."""
    months = ("2009-10", "2009-11", "2009-12", "2010-01")
    feature_table, label_table = model_panel(
        eligibility_calendar, feature_months=months, label_months=months
    )
    # October 2009 is the first month in the panel, so nothing is eligible for it.
    run = models.run_candidate(
        feature_table,
        label_table,
        prediction_months=("2009-10", "2010-01"),
        alpha=10,
        experiment_id=EXPERIMENT,
    )
    assert run.complete is False
    assert run.failed_months == (pd.Timestamp("2009-10-01"),)
    assert run.predicted_months == (JANUARY,)
    failure = run.failures.iloc[0]
    assert failure["stage"] == models.STAGE_SPLIT
    assert failure["rule"] == "splits.no_eligible_training_month"
    assert failure["alpha"] == 10.0
    assert failure["experiment_id"] == EXPERIMENT
    assert "no month is eligible" in failure["detail"]
    # No score was manufactured for the failed month.
    assert pd.Timestamp("2009-10-01") not in set(run.predictions["entry_month"])
    # And its eligibility record survives.
    assert pd.Timestamp("2009-10-01") in set(run.trace["prediction_month"])


def test_a_failed_candidate_month_withholds_the_real_selection(eligibility_calendar):
    """End to end: one candidate's failure stops a winner being declared."""
    months = ("2009-10", "2009-11", "2009-12", "2010-01")
    feature_table, label_table = model_panel(
        eligibility_calendar, feature_months=months, label_months=months
    )
    requested = ("2009-10", "2010-01")
    runs = [
        models.run_candidate(
            feature_table,
            label_table,
            prediction_months=requested,
            alpha=alpha,
            experiment_id=EXPERIMENT,
        )
        for alpha in models.ALPHA_GRID
    ]
    assert not any(run.complete for run in runs)
    tables = [models.score_candidate(run, label_table) for run in runs]
    failures = pd.concat([run.failures for run in runs], ignore_index=True)
    selection = models.select_alpha(tables, required_months=requested, failures=failures)
    assert selection.selected is False
    assert selection.alpha is None
    assert len(selection.failures) == 3
    assert len(selection.candidates) == 3


def test_all_three_candidates_and_months_are_evaluated_and_reproducible(panel):
    """Two identical passes agree, and the selection evidence names every candidate."""
    feature_table, label_table = panel

    def pass_once():
        runs = [
            models.run_candidate(
                feature_table,
                label_table,
                prediction_months=PREDICTION_MONTHS,
                alpha=alpha,
                experiment_id=EXPERIMENT,
            )
            for alpha in models.ALPHA_GRID
        ]
        tables = [models.score_candidate(run, label_table) for run in runs]
        return runs, tables, models.select_alpha(tables, required_months=PREDICTION_MONTHS)

    first_runs, first_tables, first = pass_once()
    second_runs, second_tables, second = pass_once()

    assert [run.alpha for run in first_runs] == list(models.ALPHA_GRID)
    for run in first_runs:
        assert run.complete is True
        assert run.predicted_months == (pd.Timestamp("2009-12-01"), JANUARY)
        assert len(run.predictions) == 2 * len(UNIVERSE)

    for before, after in zip(first_runs, second_runs):
        pd.testing.assert_frame_equal(
            before.predictions, after.predictions, atol=models.REPRODUCIBILITY_TOLERANCE
        )
        assert before.predictions["score"].to_list() == after.predictions["score"].to_list()
    for before, after in zip(first_tables, second_tables):
        pd.testing.assert_frame_equal(before, after, atol=models.REPRODUCIBILITY_TOLERANCE)

    assert first.alpha == second.alpha
    assert first.best_mean_ic == second.best_mean_ic
    pd.testing.assert_frame_equal(
        first.candidates, second.candidates, atol=models.REPRODUCIBILITY_TOLERANCE
    )
    assert sorted(first.candidates["alpha"]) == [1.0, 10.0, 100.0]
    assert first.candidates["scored_months"].tolist() == [2, 2, 2]
    assert first.selected is True


def test_predictions_satisfy_the_data_dictionary(panel):
    feature_table, label_table = panel
    run = models.run_candidate(
        feature_table,
        label_table,
        prediction_months=PREDICTION_MONTHS,
        alpha=100,
        experiment_id=EXPERIMENT,
    )
    predictions = models.validate_predictions(run.predictions)
    assert list(predictions.columns) == list(models.PREDICTIONS_COLUMNS)
    assert not predictions.duplicated(subset=list(models.PREDICTIONS_KEY)).any()
    for month, group in predictions.groupby("entry_month"):
        assert sorted(group["ticker"]) == sorted(UNIVERSE), month
        assert np.isfinite(group["score"].to_numpy()).all()
        for column in models.PREDICTION_MONTH_METADATA:
            assert len(pd.unique(group[column])) == 1, (month, column)
    assert set(predictions["model_id"]) == {"ridge_alpha_100"}
    assert set(predictions["experiment_id"]) == {EXPERIMENT}
    assert predictions["feature_asof"].dt.tz is not None


def test_an_ambiguous_candidate_identity_is_refused(panel):
    feature_table, label_table = panel
    run = models.run_candidate(
        feature_table,
        label_table,
        prediction_months=("2010-01",),
        alpha=10,
        experiment_id=EXPERIMENT,
    )
    relabelled = run.predictions.copy()
    relabelled["model_id"] = "ridge_alpha_100"
    with pytest.raises(DataContractError, match="ambiguous_candidate_identity"):
        models.validate_predictions(relabelled)

    inconsistent = run.predictions.copy()
    inconsistent.loc[inconsistent.index[0], "training_observations"] = 999
    with pytest.raises(DataContractError, match="inconsistent_month_metadata"):
        models.validate_predictions(inconsistent)

    partial = run.predictions.iloc[:-1]
    with pytest.raises(DataContractError, match="incomplete_cohort"):
        models.validate_predictions(partial)


def test_a_missing_experiment_id_is_refused(panel):
    feature_table, label_table = panel
    for value in ("", "   "):
        with pytest.raises(DataContractError, match="missing_experiment_id"):
            models.fit_month(
                feature_table,
                label_table,
                prediction_month=JANUARY,
                alpha=10,
                experiment_id=value,
            )


def test_prediction_months_must_be_explicit_ascending_and_unique(panel):
    feature_table, label_table = panel

    def run(months):
        return models.run_candidate(
            feature_table,
            label_table,
            prediction_months=months,
            alpha=10,
            experiment_id=EXPERIMENT,
        )

    with pytest.raises(DataContractError, match="no_prediction_months"):
        run(())
    with pytest.raises(DataContractError, match="entry_month_order"):
        run(("2010-01", "2009-12"))
    with pytest.raises(DataContractError, match="duplicate_entry_month"):
        run(("2010-01", "2010-01"))


def test_the_reserved_holdout_is_refused_by_default(panel):
    """An ordinary development call cannot open January 2018 to December 2025."""
    feature_table, label_table = panel
    for month in ("2018-01", "2020-06", "2025-12"):
        with pytest.raises(DataContractError, match="reserved_holdout_month"):
            models.run_candidate(
                feature_table,
                label_table,
                prediction_months=(month,),
                alpha=10,
                experiment_id=EXPERIMENT,
            )
    assert splits.FINAL_HOLDOUT_FIRST_ENTRY_MONTH == pd.Timestamp("2018-01-01")
    assert splits.FINAL_HOLDOUT_LAST_ENTRY_MONTH == pd.Timestamp("2025-12-01")
    # The guard is a default, not the freeze gate: a caller must say so explicitly, and
    # even then this synthetic panel holds no such cohort, so the month records a
    # failure and publishes nothing rather than producing a holdout prediction.
    opened = models.run_candidate(
        feature_table,
        label_table,
        prediction_months=("2018-01",),
        alpha=10,
        experiment_id=EXPERIMENT,
        allow_reserved=True,
    )
    assert opened.predictions.empty
    assert opened.complete is False
    assert opened.failed_months == (pd.Timestamp("2018-01-01"),)
    assert opened.failures["rule"].item() == "splits.prediction_cohort_missing"
