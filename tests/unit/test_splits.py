"""STR-006 chronological group and label-eligibility tests.

The eligibility fixture states one data vintage: complete nine-ETF feature cohorts for
entry months January 2000 through April 2010, and labels only through March 2010,
whose exits have resolved. Its timestamps come from the pinned XNYS calendar; its
feature and label values are arbitrary finite placeholders, because eligibility is
decided from timestamps alone.

Expectations are hand-stated from ``docs/research_protocol.md``. January 2000 through
November 2009 inclusive is 119 months, so a complete January 2010 training set is
119 * 9 = 1,071 observations; admitting December 2009 for the February refit makes
120 months and 1,080 observations.

Every month here is synthetic and lies inside the study's development era or earlier.
No real market data, and no final-holdout outcome, is read or evaluated.

All offline and deterministic.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest
from conftest import monthly_ladder_close, synthetic_observations, synthetic_prices

from strata import data, features, splits

# --- hand-stated protocol expectations ------------------------------------

JANUARY_2010 = pd.Timestamp("2010-01-01")
FEBRUARY_2010 = pd.Timestamp("2010-02-01")
APRIL_2010 = pd.Timestamp("2010-04-01")

DECEMBER_2009 = pd.Timestamp("2009-12-01")
NOVEMBER_2009 = pd.Timestamp("2009-11-01")
JANUARY_2000 = pd.Timestamp("2000-01-01")

# The whole fixture vintage: 124 feature months and 123 label months.
FIXTURE_FEATURE_MONTHS = 124
FIXTURE_LABEL_MONTHS = 123

# January 2000 through November 2009 inclusive.
JANUARY_TRAINING_MONTHS = 119
JANUARY_TRAINING_OBSERVATIONS = 1071
# December 2009 is admitted for the February refit.
FEBRUARY_TRAINING_MONTHS = 120
FEBRUARY_TRAINING_OBSERVATIONS = 1080
# February 2010 is admitted for the April refit; March 2010's label matures April 1.
APRIL_TRAINING_MONTHS = 122
APRIL_TRAINING_OBSERVATIONS = 1098

NY = "America/New_York"
JANUARY_CUTOFF = pd.Timestamp("2009-12-31 18:00", tz=NY)
FEBRUARY_CUTOFF = pd.Timestamp("2010-01-29 18:00", tz=NY)
APRIL_CUTOFF = pd.Timestamp("2010-03-31 18:00", tz=NY)
# The November 2009 cohort exits December 1, 2009; December's exits January 4, 2010.
NOVEMBER_LABEL_AVAILABLE = pd.Timestamp("2009-12-01 18:00", tz=NY)
DECEMBER_LABEL_AVAILABLE = pd.Timestamp("2010-01-04 18:00", tz=NY)
MARCH_2010_LABEL_AVAILABLE = pd.Timestamp("2010-03-01 18:00", tz=NY)


@pytest.fixture
def tables(eligibility_tables):
    """Fresh copies of the session-scoped vintage, so a test may tamper with them."""
    feature_table, label_table = eligibility_tables
    return feature_table.copy(), label_table.copy()


def trace_reason(split: splits.TrainingSplit, month: object) -> str:
    row = split.trace.loc[split.trace["entry_month"] == pd.Timestamp(month)]
    assert len(row) == 1, f"{month} appears {len(row)} times in the trace"
    return str(row["reason"].iloc[0])


# --- the fixture vintage --------------------------------------------------


def test_the_fixture_vintage_is_what_the_expectations_assume(tables):
    """Guards every count below: complete cohorts, and labels short of the features."""
    feature_table, label_table = tables
    assert len(feature_table) == FIXTURE_FEATURE_MONTHS * features.COHORT_SIZE
    assert len(label_table) == FIXTURE_LABEL_MONTHS * features.COHORT_SIZE
    assert splits.entry_months(feature_table)[0] == JANUARY_2000
    assert splits.entry_months(feature_table)[-1] == APRIL_2010
    assert splits.entry_months(label_table)[-1] == pd.Timestamp("2010-03-01")
    # January 2000 through November 2009 inclusive really is 119 months.
    assert len(features.entry_month_range(JANUARY_2000, NOVEMBER_2009)) == (JANUARY_TRAINING_MONTHS)
    assert JANUARY_TRAINING_MONTHS * features.COHORT_SIZE == JANUARY_TRAINING_OBSERVATIONS


# --- 1. the January 2010 reference cutoff ---------------------------------


def test_january_2010_trains_on_119_months_and_1071_observations(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)

    assert split.prediction_month == JANUARY_2010
    assert split.prediction_feature_asof == JANUARY_CUTOFF
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS
    assert len(split.training_features) == JANUARY_TRAINING_OBSERVATIONS
    assert len(split.training_labels) == JANUARY_TRAINING_OBSERVATIONS
    assert split.training_months[0] == JANUARY_2000
    assert split.training_months[-1] == NOVEMBER_2009
    assert split.training_month_ids[:2] == ("2000-01", "2000-02")
    assert split.training_month_ids[-1] == "2009-11"


def test_january_2010_excludes_december_2009_and_the_prediction_cohort(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)

    assert DECEMBER_2009 not in set(split.training_months)
    assert JANUARY_2010 not in set(split.training_months)
    assert trace_reason(split, DECEMBER_2009) == splits.REASON_LABEL_IMMATURE
    assert trace_reason(split, JANUARY_2010) == splits.REASON_PREDICTION_MONTH
    assert trace_reason(split, NOVEMBER_2009) == splits.REASON_ELIGIBLE
    # December's label arrives on the January 4 exit, after the December 31 cutoff.
    assert DECEMBER_LABEL_AVAILABLE > split.prediction_feature_asof


def test_january_2010_returns_nine_prediction_rows(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)

    assert len(split.prediction_features) == features.COHORT_SIZE
    assert sorted(split.prediction_features["ticker"]) == sorted(data.UNIVERSE)
    assert set(split.prediction_features["entry_month"]) == {JANUARY_2010}


# --- 2. the February 2010 refit -------------------------------------------


def test_february_2010_admits_december_and_still_excludes_january(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=FEBRUARY_2010)

    assert split.prediction_feature_asof == FEBRUARY_CUTOFF
    assert len(split.training_months) == FEBRUARY_TRAINING_MONTHS
    assert len(split.training_features) == FEBRUARY_TRAINING_OBSERVATIONS
    assert split.training_months[-1] == DECEMBER_2009
    assert trace_reason(split, DECEMBER_2009) == splits.REASON_ELIGIBLE
    assert JANUARY_2010 not in set(split.training_months)
    # January 2010's exit is February 1, after the January 29 cutoff, so its label is
    # present in this vintage but not yet available.
    assert trace_reason(split, JANUARY_2010) == splits.REASON_LABEL_IMMATURE
    assert trace_reason(split, FEBRUARY_2010) == splits.REASON_PREDICTION_MONTH


def test_the_training_set_expands_by_exactly_one_month_per_refit(tables):
    """Maturity, not a guessed gap: each later cutoff admits one further cohort."""
    feature_table, label_table = tables
    january = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    february = splits.training_split(feature_table, label_table, prediction_month=FEBRUARY_2010)

    assert set(january.training_months) < set(february.training_months)
    added = set(february.training_months) - set(january.training_months)
    assert added == {DECEMBER_2009}
    assert len(february.training_features) - len(january.training_features) == (
        features.COHORT_SIZE
    )


def test_april_2010_admits_every_matured_cohort(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=APRIL_2010)

    assert split.prediction_feature_asof == APRIL_CUTOFF
    assert len(split.training_months) == APRIL_TRAINING_MONTHS
    assert len(split.training_features) == APRIL_TRAINING_OBSERVATIONS
    assert split.training_months[-1] == pd.Timestamp("2010-02-01")
    assert trace_reason(split, pd.Timestamp("2010-03-01")) == splits.REASON_LABEL_IMMATURE
    assert trace_reason(split, APRIL_2010) == splits.REASON_PREDICTION_MONTH


# --- 3. strict equality at the availability cutoff ------------------------


def test_a_label_available_exactly_at_the_cutoff_is_not_eligible(tables):
    """At the cutoff instant the exit close has only just been observed."""
    feature_table, label_table = tables
    selected = label_table["entry_month"] == NOVEMBER_2009
    label_table.loc[selected, "label_available_at"] = JANUARY_CUTOFF.tz_convert("UTC")

    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert NOVEMBER_2009 not in set(split.training_months)
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS - 1
    assert trace_reason(split, NOVEMBER_2009) == splits.REASON_LABEL_IMMATURE


def test_a_label_one_nanosecond_before_the_cutoff_is_eligible(tables):
    """The boundary is strict, not approximate: the comparison is exact."""
    feature_table, label_table = tables
    selected = label_table["entry_month"] == NOVEMBER_2009
    label_table.loc[selected, "label_available_at"] = JANUARY_CUTOFF.tz_convert("UTC") - (
        pd.Timedelta(1, unit="ns")
    )

    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert NOVEMBER_2009 in set(split.training_months)
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS


# --- 4. whole months only -------------------------------------------------


def test_every_training_month_carries_all_nine_etfs(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)

    for table in (split.training_features, split.training_labels):
        sizes = table.groupby("entry_month").size()
        assert len(sizes) == JANUARY_TRAINING_MONTHS
        assert set(sizes) == {features.COHORT_SIZE}
        cohorts = table.groupby("entry_month")["ticker"].apply(lambda block: tuple(sorted(block)))
        assert set(cohorts) == {tuple(sorted(data.UNIVERSE))}
    # Features and labels are returned in one row order, so X and y stay aligned.
    keys = ["ticker", "entry_month"]
    pd.testing.assert_frame_equal(split.training_features[keys], split.training_labels[keys])


def test_a_month_is_never_divided_between_training_and_prediction(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    training_months = set(split.training_features["entry_month"])
    assert training_months == set(split.training_months)
    assert training_months.isdisjoint(set(split.prediction_features["entry_month"]))
    assert max(training_months) < split.prediction_month


def test_month_group_returns_one_whole_cohort(tables):
    feature_table, _ = tables
    group = splits.month_group(feature_table, NOVEMBER_2009)
    assert len(group) == features.COHORT_SIZE
    assert list(group["ticker"]) == list(data.UNIVERSE)
    assert set(group["entry_month"]) == {NOVEMBER_2009}

    with pytest.raises(data.DataContractError) as excinfo:
        splits.month_group(feature_table, "1999-06-01")
    assert excinfo.value.rules == {"observations.month_absent"}


# --- 5. invalid groups are rejected, not silently excluded ----------------


def test_a_month_missing_an_etf_is_rejected(tables):
    feature_table, label_table = tables
    pruned = feature_table.loc[
        ~((feature_table["ticker"] == "XLY") & (feature_table["entry_month"] == NOVEMBER_2009))
    ]
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(pruned, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.cohort_membership"}
    assert "2009-11|missing|XLY" in str(excinfo.value)


def test_a_substituted_member_is_rejected(tables):
    """SPY is the benchmark: it is never a tenth, or a substitute ninth, member."""
    feature_table, label_table = tables
    substituted = feature_table.copy()
    selected = (substituted["ticker"] == "XLY") & (substituted["entry_month"] == NOVEMBER_2009)
    substituted.loc[selected, "ticker"] = data.BENCHMARK

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(substituted, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.cohort_membership"}
    message = str(excinfo.value)
    assert "2009-11|missing|XLY" in message
    assert "2009-11|unexpected|SPY" in message


def test_a_duplicate_month_key_is_rejected(tables):
    feature_table, label_table = tables
    repeated = feature_table.loc[
        (feature_table["ticker"] == "XLB") & (feature_table["entry_month"] == NOVEMBER_2009)
    ]
    doubled = pd.concat([feature_table, repeated], ignore_index=True)

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(doubled, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.duplicate_key"}
    assert "XLB|2009-11" in str(excinfo.value)


def test_a_label_month_missing_an_etf_is_rejected(tables):
    feature_table, label_table = tables
    pruned = label_table.loc[
        ~((label_table["ticker"] == "XLU") & (label_table["entry_month"] == DECEMBER_2009))
    ]
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, pruned, prediction_month=FEBRUARY_2010)
    assert excinfo.value.rules == {"labels.cohort_membership"}
    assert "2009-12|missing|XLU" in str(excinfo.value)


@pytest.mark.parametrize("column", features.FEATURE_NAMES)
def test_a_nonfinite_feature_value_is_rejected(tables, column):
    feature_table, label_table = tables
    feature_table.loc[0, column] = float("nan")
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.nonfinite_value"}
    assert column in str(excinfo.value)


def test_a_nonfinite_label_value_is_rejected(tables):
    feature_table, label_table = tables
    label_table.loc[0, "relative_label"] = float("inf")
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"labels.nonfinite_value"}


def test_two_feature_cutoffs_in_one_month_are_rejected(tables):
    """A month with two cutoffs has no single eligibility answer."""
    feature_table, label_table = tables
    selected = (feature_table["ticker"] == "XLE") & (feature_table["entry_month"] == NOVEMBER_2009)
    feature_table.loc[selected, "feature_asof"] = pd.Timestamp("2009-10-29 18:00", tz=NY)

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.inconsistent_month_metadata"}
    assert "2009-11|feature_asof" in str(excinfo.value)


def test_two_availability_instants_in_one_month_are_rejected(tables):
    feature_table, label_table = tables
    selected = (label_table["ticker"] == "XLK") & (label_table["entry_month"] == NOVEMBER_2009)
    label_table.loc[selected, "label_available_at"] = pd.Timestamp("2009-12-02 18:00", tz=NY)

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"labels.inconsistent_month_metadata"}
    assert "2009-11|label_available_at" in str(excinfo.value)


@pytest.mark.parametrize(
    ("table", "column", "rule"),
    [
        ("features", "feature_asof", "features.naive_timestamp"),
        ("labels", "label_available_at", "labels.naive_timestamp"),
    ],
)
def test_a_timestamp_without_a_timezone_is_rejected(tables, table, column, rule):
    """Eligibility compares instants, which a naive column cannot express."""
    feature_table, label_table = tables
    target = feature_table if table == "features" else label_table
    target[column] = target[column].dt.tz_localize(None)

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {rule}
    assert column in str(excinfo.value)


def test_a_mid_month_entry_label_is_rejected(tables):
    feature_table, label_table = tables
    feature_table.loc[0, "entry_month"] = pd.Timestamp("2009-11-15")
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.unnormalized_month"}
    assert "2009-11-15" in str(excinfo.value)


def test_a_textual_entry_month_column_is_rejected(tables):
    feature_table, label_table = tables
    feature_table["entry_month"] = feature_table["entry_month"].dt.strftime("%Y-%m-%d")
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.month_label_dtype"}


def test_a_prediction_month_without_a_complete_cohort_is_rejected(tables):
    feature_table, label_table = tables
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month="2010-05-01")
    assert excinfo.value.rules == {"splits.prediction_cohort_missing"}
    assert "2010-05" in str(excinfo.value)

    pruned = feature_table.loc[
        ~((feature_table["ticker"] == "XLB") & (feature_table["entry_month"] == JANUARY_2010))
    ]
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(pruned, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.cohort_membership"}


def test_conflicting_execution_timestamps_between_tables_are_rejected(tables):
    feature_table, label_table = tables
    selected = label_table["entry_month"] == NOVEMBER_2009
    label_table.loc[selected, "execution_at"] = label_table.loc[
        selected, "execution_at"
    ] + pd.Timedelta(1, unit="h")

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"observations.shared_timestamp_conflict"}
    assert "2009-11|execution_at" in str(excinfo.value)


def test_no_eligible_month_is_an_explicit_error_unless_allowed(tables):
    """Required history is never silently shortened to nothing."""
    feature_table, label_table = tables
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2000)
    assert excinfo.value.rules == {"splits.no_eligible_training_month"}

    split = splits.training_split(
        feature_table, label_table, prediction_month=JANUARY_2000, allow_empty_training=True
    )
    assert split.training_months == ()
    assert split.training_features.empty
    assert split.latest_label_available_at is None
    assert len(split.prediction_features) == features.COHORT_SIZE
    assert trace_reason(split, JANUARY_2000) == splits.REASON_PREDICTION_MONTH
    assert trace_reason(split, pd.Timestamp("2000-02-01")) == splits.REASON_NOT_EARLIER


# --- 6. input order cannot change the result ------------------------------


def test_shuffled_input_rows_produce_identical_output(tables):
    feature_table, label_table = tables
    ordered = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    shuffled = splits.training_split(
        feature_table.sample(frac=1.0, random_state=20091231).reset_index(drop=True),
        label_table.sample(frac=1.0, random_state=20100129).reset_index(drop=True),
        prediction_month=JANUARY_2010,
    )

    assert shuffled.training_months == ordered.training_months
    assert shuffled.latest_label_available_at == ordered.latest_label_available_at
    pd.testing.assert_frame_equal(shuffled.training_features, ordered.training_features)
    pd.testing.assert_frame_equal(shuffled.training_labels, ordered.training_labels)
    pd.testing.assert_frame_equal(shuffled.prediction_features, ordered.prediction_features)
    pd.testing.assert_frame_equal(shuffled.trace, ordered.trace)


def test_entry_months_are_chronological_whatever_the_row_order(tables):
    feature_table, _ = tables
    shuffled = feature_table.sample(frac=1.0, random_state=7).reset_index(drop=True)
    months = splits.entry_months(shuffled)
    assert months == splits.entry_months(feature_table)
    assert list(months) == sorted(months)
    assert len(months) == FIXTURE_FEATURE_MONTHS


def test_monthly_groups_are_one_row_per_month_in_order(tables):
    feature_table, label_table = tables
    feature_groups = splits.monthly_feature_groups(feature_table)
    label_groups = splits.monthly_label_groups(label_table)

    assert list(feature_groups.columns) == list(splits.FEATURE_GROUP_COLUMNS)
    assert list(label_groups.columns) == list(splits.LABEL_GROUP_COLUMNS)
    assert len(feature_groups) == FIXTURE_FEATURE_MONTHS
    assert len(label_groups) == FIXTURE_LABEL_MONTHS
    assert set(feature_groups["observations"]) == {features.COHORT_SIZE}
    assert list(feature_groups["entry_month"]) == sorted(feature_groups["entry_month"])
    assert feature_groups["feature_asof"].is_monotonic_increasing
    assert label_groups["label_available_at"].is_monotonic_increasing


# --- 7. equivalent instants in another timezone ---------------------------


def test_timestamps_written_in_new_york_decide_identically(tables):
    feature_table, label_table = tables
    ordered = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)

    feature_table["feature_asof"] = feature_table["feature_asof"].dt.tz_convert(NY)
    feature_table["execution_at"] = feature_table["execution_at"].dt.tz_convert(NY)
    label_table["label_available_at"] = label_table["label_available_at"].dt.tz_convert(NY)
    label_table["execution_at"] = label_table["execution_at"].dt.tz_convert(NY)
    converted = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)

    assert str(feature_table["feature_asof"].dtype.tz) != "UTC"
    assert converted.training_months == ordered.training_months
    assert converted.prediction_feature_asof == ordered.prediction_feature_asof
    assert converted.latest_label_available_at == ordered.latest_label_available_at
    assert len(converted.training_features) == JANUARY_TRAINING_OBSERVATIONS
    # The trace normalizes instants to UTC, so it is identical either way.
    pd.testing.assert_frame_equal(converted.trace, ordered.trace)


# --- 8. daylight saving boundaries ----------------------------------------


def test_cutoffs_stay_at_18_00_local_across_the_dst_change(tables):
    """18:00 New York is 22:00 UTC in EDT and 23:00 UTC in EST."""
    feature_table, _ = tables
    groups = splits.monthly_feature_groups(feature_table).set_index("entry_month")
    november = groups.loc[NOVEMBER_2009, "feature_asof"]
    december = groups.loc[DECEMBER_2009, "feature_asof"]

    assert november == pd.Timestamp("2009-10-30 18:00", tz=NY)
    assert december == pd.Timestamp("2009-11-30 18:00", tz=NY)
    assert november.tz_convert(NY).utcoffset() == timedelta(hours=-4)
    assert december.tz_convert(NY).utcoffset() == timedelta(hours=-5)
    assert november.tz_convert("UTC").hour == 22
    assert december.tz_convert("UTC").hour == 23


def test_eligibility_spans_the_spring_transition_as_instants(tables):
    """The April 2010 cutoff is EDT while its latest eligible label matured in EST."""
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=APRIL_2010)

    assert split.prediction_feature_asof == APRIL_CUTOFF
    assert split.prediction_feature_asof.tz_convert(NY).utcoffset() == timedelta(hours=-4)
    assert split.latest_label_available_at == MARCH_2010_LABEL_AVAILABLE
    assert split.latest_label_available_at.tz_convert(NY).utcoffset() == timedelta(hours=-5)
    assert split.latest_label_available_at < split.prediction_feature_asof
    assert len(split.training_months) == APRIL_TRAINING_MONTHS


# --- 9. future and unresolved labels stay out -----------------------------


def test_labels_from_after_the_prediction_month_never_enter_training(tables):
    """The vintage carries February and March 2010 labels; January's fit ignores them."""
    feature_table, label_table = tables
    assert pd.Timestamp("2010-03-01") in set(splits.entry_months(label_table))

    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert max(split.training_months) == NOVEMBER_2009
    for month in ("2010-02-01", "2010-03-01", "2010-04-01"):
        assert pd.Timestamp(month) not in set(split.training_months)
        assert trace_reason(split, month) == splits.REASON_NOT_EARLIER
    latest = split.training_labels["label_available_at"].max()
    assert latest == NOVEMBER_LABEL_AVAILABLE
    assert (split.training_labels["label_available_at"] < split.prediction_feature_asof).all()


def test_an_unresolved_label_month_is_excluded_not_rejected(tables):
    """A month with features but no label yet is traced, not an error.

    This is the vintage a real February 2010 refit would hold: December 2009's label
    has arrived, January 2010's does not exist yet. The training set is the same
    whether January's label is absent or merely immature.
    """
    feature_table, label_table = tables
    vintage = label_table.loc[label_table["entry_month"] <= DECEMBER_2009]
    split = splits.training_split(feature_table, vintage, prediction_month=FEBRUARY_2010)

    assert trace_reason(split, JANUARY_2010) == splits.REASON_LABEL_UNRESOLVED
    assert JANUARY_2010 not in set(split.training_months)
    assert len(split.training_months) == FEBRUARY_TRAINING_MONTHS
    assert len(split.training_features) == FEBRUARY_TRAINING_OBSERVATIONS
    assert split.training_months[-1] == DECEMBER_2009
    assert len(split.prediction_features) == features.COHORT_SIZE


def test_a_label_month_without_features_is_excluded_with_a_reason(tables):
    feature_table, label_table = tables
    pruned = feature_table.loc[feature_table["entry_month"] != NOVEMBER_2009]
    split = splits.training_split(pruned, label_table, prediction_month=JANUARY_2010)

    assert trace_reason(split, NOVEMBER_2009) == splits.REASON_FEATURES_UNAVAILABLE
    assert NOVEMBER_2009 not in set(split.training_months)
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS - 1


# --- 10. prediction features need no prediction-period label --------------


def test_prediction_features_are_built_without_any_prediction_month_label(tables):
    feature_table, label_table = tables
    stripped = label_table.loc[label_table["entry_month"] < JANUARY_2010]
    assert JANUARY_2010 not in set(splits.entry_months(stripped))
    split = splits.training_split(feature_table, stripped, prediction_month=JANUARY_2010)

    assert len(split.prediction_features) == features.COHORT_SIZE
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS
    for column in features.FUTURE_DEPENDENT_COLUMNS:
        assert column not in split.prediction_features.columns


# --- 11. the latest eligible availability instant -------------------------


@pytest.mark.parametrize(
    ("prediction_month", "expected"),
    [
        (JANUARY_2010, NOVEMBER_LABEL_AVAILABLE),
        (FEBRUARY_2010, DECEMBER_LABEL_AVAILABLE),
        (APRIL_2010, MARCH_2010_LABEL_AVAILABLE),
    ],
)
def test_the_latest_eligible_label_timestamp_is_the_newest_admitted(
    tables, prediction_month, expected
):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=prediction_month)
    assert split.latest_label_available_at == expected
    assert split.latest_label_available_at < split.prediction_feature_asof
    assert split.latest_label_available_at == split.training_labels["label_available_at"].max()


# --- 12. the eligibility trace --------------------------------------------


def test_the_trace_explains_every_month_exactly_once(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    trace = split.trace

    assert list(trace.columns) == list(splits.TRACE_COLUMNS)
    assert len(trace) == FIXTURE_FEATURE_MONTHS
    assert not trace["entry_month"].duplicated().any()
    assert list(trace["entry_month"]) == sorted(trace["entry_month"])
    assert set(trace["reason"]) <= set(splits.ELIGIBILITY_REASONS)
    assert int(trace["eligible"].sum()) == JANUARY_TRAINING_MONTHS
    assert set(trace.loc[trace["eligible"], "entry_month"]) == set(split.training_months)
    assert (trace.loc[trace["eligible"], "reason"] == splits.REASON_ELIGIBLE).all()
    assert (trace.loc[~trace["eligible"], "reason"] != splits.REASON_ELIGIBLE).all()


def test_the_trace_names_the_rejected_by_time_months(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    excluded = split.trace.loc[~split.trace["eligible"]].set_index("month_id")

    assert excluded.loc["2009-12", "reason"] == splits.REASON_LABEL_IMMATURE
    assert excluded.loc["2009-12", "label_available_at"] == DECEMBER_LABEL_AVAILABLE
    assert excluded.loc["2009-12", "label_available_at"] > split.prediction_feature_asof
    assert excluded.loc["2010-01", "reason"] == splits.REASON_PREDICTION_MONTH
    assert excluded.loc["2010-02", "reason"] == splits.REASON_NOT_EARLIER
    assert int(excluded.loc["2009-12", "feature_observations"]) == features.COHORT_SIZE
    assert int(excluded.loc["2009-12", "label_observations"]) == features.COHORT_SIZE
    # A month whose features exist but whose label does not records zero label rows.
    assert int(excluded.loc["2010-04", "label_observations"]) == 0


def test_the_standalone_trace_matches_the_split(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=FEBRUARY_2010)
    standalone = splits.eligibility_trace(
        feature_table, label_table, prediction_month=FEBRUARY_2010
    )
    pd.testing.assert_frame_equal(standalone, split.trace)


# --- 13. predictors never carry a label -----------------------------------


def test_model_inputs_are_the_keys_plus_the_six_features(tables):
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    expected = [*features.FEATURES_KEY, *features.FEATURE_NAMES]

    training = split.training_predictors()
    prediction = split.prediction_predictors()
    assert list(training.columns) == expected
    assert list(prediction.columns) == expected
    assert len(training) == JANUARY_TRAINING_OBSERVATIONS
    assert len(prediction) == features.COHORT_SIZE
    for column in (*features.LABEL_VALUE_COLUMNS, *features.FUTURE_DEPENDENT_COLUMNS):
        assert column not in training.columns
        assert column not in prediction.columns

    targets = split.training_targets()
    assert list(targets.columns) == ["ticker", "entry_month", *features.LABEL_VALUE_COLUMNS]
    keys = ["ticker", "entry_month"]
    pd.testing.assert_frame_equal(targets[keys], training[keys])


def test_a_joined_audit_view_cannot_be_grouped_as_a_feature_table(tables):
    """STR-005's safeguard is reused, not weakened."""
    feature_table, label_table = tables
    months = [NOVEMBER_2009, DECEMBER_2009]
    joined = features.join_observations(
        feature_table.loc[feature_table["entry_month"].isin(months)].reset_index(drop=True),
        label_table.loc[label_table["entry_month"].isin(months)].reset_index(drop=True),
    )
    with pytest.raises(data.DataContractError) as excinfo:
        splits.monthly_feature_groups(joined)
    assert excinfo.value.rules == {"features.future_column_leak"}

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(joined, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.future_column_leak"}


# --- 14. development chronology -------------------------------------------


def test_the_development_period_is_96_consecutive_entry_months():
    months = splits.development_entry_months()
    assert len(months) == 96
    assert months[0] == splits.DEVELOPMENT_FIRST_ENTRY_MONTH == JANUARY_2010
    assert months[-1] == splits.DEVELOPMENT_LAST_ENTRY_MONTH == pd.Timestamp("2017-12-01")
    assert list(months) == sorted(months)


def test_the_four_reporting_blocks_tile_the_development_period():
    blocks = splits.REPORTING_BLOCKS
    assert [block.label for block in blocks] == ["2010-2011", "2012-2013", "2014-2015", "2016-2017"]
    covered: list[pd.Timestamp] = []
    for block in blocks:
        block_months = block.entry_months()
        assert len(block_months) == 24
        covered.extend(block_months)
    assert tuple(covered) == splits.development_entry_months()
    assert len(set(covered)) == len(covered)


@pytest.mark.parametrize(
    ("entry_month", "label"),
    [
        ("2010-01-01", "2010-2011"),
        ("2011-12-01", "2010-2011"),
        ("2012-01-01", "2012-2013"),
        ("2013-07-01", "2012-2013"),
        ("2015-06-01", "2014-2015"),
        ("2017-12-01", "2016-2017"),
    ],
)
def test_each_development_month_maps_to_its_chronological_block(entry_month, label):
    assert splits.reporting_block(entry_month).label == label


@pytest.mark.parametrize("entry_month", ["2009-12-01", "2018-01-01", "2025-12-01"])
def test_a_month_outside_the_development_period_is_refused(entry_month):
    assert not splits.is_development_entry_month(entry_month)
    with pytest.raises(data.DataContractError) as excinfo:
        splits.require_development_entry_month(entry_month)
    assert excinfo.value.rules == {"splits.outside_development_period"}


def test_a_reserved_holdout_month_is_named_as_reserved():
    """The guard refuses the month by date. It reads no holdout data and no outcome."""
    with pytest.raises(data.DataContractError) as excinfo:
        splits.require_development_entry_month(splits.FINAL_HOLDOUT_FIRST_ENTRY_MONTH)
    assert "reserved final holdout" in str(excinfo.value)
    assert splits.FINAL_HOLDOUT_FIRST_ENTRY_MONTH == pd.Timestamp("2018-01-01")
    assert splits.FINAL_HOLDOUT_LAST_ENTRY_MONTH == pd.Timestamp("2025-12-01")


def test_a_split_exposes_inputs_only_never_a_realized_outcome(tables):
    """Whatever the month, a split returns predictors and matured labels, no results."""
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=FEBRUARY_2010)

    assert set(split.prediction_features["entry_month"]) == {FEBRUARY_2010}
    for column in features.FUTURE_DEPENDENT_COLUMNS:
        assert column not in split.prediction_features.columns
    assert FEBRUARY_2010 not in set(split.training_labels["entry_month"])
    assert (split.training_labels["entry_month"] < FEBRUARY_2010).all()


# --- integration with STR-005's own tables --------------------------------


def test_features_and_labels_built_by_str_005_split_directly(feature_calendar):
    """The tables STR-005 produces are grouped and split without any adaptation."""
    prices = synthetic_prices(
        feature_calendar, tickers=data.UNIVERSE, close_fn=monthly_ladder_close()
    )
    feature_months = [DECEMBER_2009, JANUARY_2010, FEBRUARY_2010]
    built_features = features.build_features(
        prices, calendar=feature_calendar, entry_months=feature_months
    )
    built_labels = features.build_labels(
        prices, calendar=feature_calendar, entry_months=[DECEMBER_2009, JANUARY_2010]
    )

    split = splits.training_split(built_features, built_labels, prediction_month=FEBRUARY_2010)
    # December 2009's label matured January 4, before the January 29 cutoff; January
    # 2010's matures February 1, after it.
    assert split.training_months == (DECEMBER_2009,)
    assert len(split.training_features) == features.COHORT_SIZE
    assert len(split.training_labels) == features.COHORT_SIZE
    assert split.latest_label_available_at == DECEMBER_LABEL_AVAILABLE
    assert split.prediction_feature_asof == FEBRUARY_CUTOFF
    assert trace_reason(split, JANUARY_2010) == splits.REASON_LABEL_IMMATURE
    assert len(split.prediction_predictors()) == features.COHORT_SIZE


def test_the_synthetic_observation_builder_matches_str_005_timing(
    eligibility_calendar, feature_calendar
):
    """The fixture's timestamps are the same boundaries STR-005 derives."""
    built, _ = synthetic_observations(
        eligibility_calendar, feature_months=[JANUARY_2010], label_months=[DECEMBER_2009]
    )
    timing = features.decision_timing(feature_calendar, JANUARY_2010)
    assert set(built["feature_asof"]) == {timing.feature_asof}
    assert set(built["execution_at"]) == {timing.execution_at}
    assert built["feature_asof"].iloc[0] == JANUARY_CUTOFF


# ===========================================================================
# Codex review corrections
# ===========================================================================


def repeated_indexes(frame: pd.DataFrame) -> pd.DataFrame:
    """Concatenate each month's cohort with its own 0-8 index, as a caller would.

    A caller that builds one table per month and concatenates them holds a valid
    table whose index repeats 0-8 for every month. The index is incidental; the
    ``(ticker, entry_month)`` keys are the identity.
    """
    pieces = [block.reset_index(drop=True) for _, block in frame.groupby("entry_month", sort=True)]
    return pd.concat(pieces, axis=0)


def assert_same_split(left: splits.TrainingSplit, right: splits.TrainingSplit) -> None:
    assert left.training_months == right.training_months
    assert left.training_month_ids == right.training_month_ids
    assert left.prediction_month == right.prediction_month
    assert left.prediction_feature_asof == right.prediction_feature_asof
    assert left.latest_label_available_at == right.latest_label_available_at
    pd.testing.assert_frame_equal(left.training_features, right.training_features)
    pd.testing.assert_frame_equal(left.training_labels, right.training_labels)
    pd.testing.assert_frame_equal(left.prediction_features, right.prediction_features)
    pd.testing.assert_frame_equal(left.trace, right.trace)


# --- P2-1: incidental pandas indexes cannot change the answer -------------


def test_repeated_pandas_indexes_are_accepted(tables):
    """Concatenated monthly cohorts repeat indexes 0-8 and are still valid input."""
    feature_table, label_table = tables
    duplicated_features = repeated_indexes(feature_table)
    duplicated_labels = repeated_indexes(label_table)
    assert duplicated_features.index.has_duplicates
    assert duplicated_labels.index.has_duplicates

    split = splits.training_split(
        duplicated_features, duplicated_labels, prediction_month=JANUARY_2010
    )
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS
    assert len(split.training_features) == JANUARY_TRAINING_OBSERVATIONS
    assert len(split.training_labels) == JANUARY_TRAINING_OBSERVATIONS
    assert len(split.prediction_features) == features.COHORT_SIZE
    assert split.training_months[-1] == NOVEMBER_2009
    assert split.latest_label_available_at == NOVEMBER_LABEL_AVAILABLE


def test_repeated_indexes_give_the_identical_split(tables):
    """Every returned table, timestamp and trace row matches the reset-index result."""
    feature_table, label_table = tables
    canonical = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    repeated = splits.training_split(
        repeated_indexes(feature_table),
        repeated_indexes(label_table),
        prediction_month=JANUARY_2010,
    )
    assert_same_split(repeated, canonical)


def test_rows_shuffled_without_resetting_the_index_are_identical(tables):
    """Shuffling keeps the duplicated labels, so selection cannot lean on them."""
    feature_table, label_table = tables
    canonical = splits.training_split(feature_table, label_table, prediction_month=FEBRUARY_2010)
    shuffled_features = repeated_indexes(feature_table).sample(frac=1.0, random_state=20100129)
    shuffled_labels = repeated_indexes(label_table).sample(frac=1.0, random_state=20091231)
    assert shuffled_features.index.has_duplicates

    shuffled = splits.training_split(
        shuffled_features, shuffled_labels, prediction_month=FEBRUARY_2010
    )
    assert_same_split(shuffled, canonical)
    assert len(shuffled.training_features) == FEBRUARY_TRAINING_OBSERVATIONS


def test_repeated_indexes_keep_features_and_labels_aligned(tables):
    feature_table, label_table = tables
    split = splits.training_split(
        repeated_indexes(feature_table),
        repeated_indexes(label_table),
        prediction_month=JANUARY_2010,
    )
    keys = ["ticker", "entry_month"]
    pd.testing.assert_frame_equal(split.training_features[keys], split.training_labels[keys])
    pd.testing.assert_frame_equal(split.training_targets()[keys], split.training_predictors()[keys])
    assert list(split.training_features.index) == list(range(JANUARY_TRAINING_OBSERVATIONS))


def test_a_real_duplicate_key_still_fails_among_repeated_indexes(tables):
    """An incidental index repeat is fine; a repeated observation is not."""
    feature_table, label_table = tables
    duplicated_features = repeated_indexes(feature_table)
    extra = duplicated_features.loc[
        (duplicated_features["ticker"] == "XLB")
        & (duplicated_features["entry_month"] == NOVEMBER_2009)
    ]
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(
            pd.concat([duplicated_features, extra]),
            repeated_indexes(label_table),
            prediction_month=JANUARY_2010,
        )
    assert excinfo.value.rules == {"features.duplicate_key"}
    assert "XLB|2009-11" in str(excinfo.value)


def test_the_group_accessors_accept_repeated_indexes(tables):
    feature_table, _ = tables
    duplicated = repeated_indexes(feature_table)
    assert splits.entry_months(duplicated) == splits.entry_months(feature_table)
    group = splits.month_group(duplicated, NOVEMBER_2009)
    assert list(group["ticker"]) == list(data.UNIVERSE)
    pd.testing.assert_frame_equal(group, splits.month_group(feature_table, NOVEMBER_2009))
    pd.testing.assert_frame_equal(
        splits.monthly_feature_groups(duplicated), splits.monthly_feature_groups(feature_table)
    )


# --- P2-2: a training cohort's own features must predate the cutoff -------

# The reviewer's reproduction: November 2009's nine cutoffs moved to an instant after
# the January 2010 prediction cutoff of 2009-12-31 18:00 EST.
FUTURE_FEATURE_ASOF = pd.Timestamp("2010-03-31T22:00:00Z")


def test_a_future_dated_feature_cohort_is_rejected(tables):
    """A matured label does not admit a cohort whose own features postdate the cutoff."""
    feature_table, label_table = tables
    selected = feature_table["entry_month"] == NOVEMBER_2009
    assert int(selected.sum()) == features.COHORT_SIZE
    feature_table.loc[selected, "feature_asof"] = FUTURE_FEATURE_ASOF
    assert FUTURE_FEATURE_ASOF > JANUARY_CUTOFF

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"splits.feature_not_available_at_cutoff"}
    message = str(excinfo.value)
    assert "2009-11" in message
    assert "2010-03-31T22:00:00+00:00" in message


def test_the_whole_cohort_is_checked_not_only_one_row(tables):
    """All nine rows moved together is the case a per-row consistency check misses."""
    feature_table, label_table = tables
    whole = feature_table.copy()
    whole.loc[whole["entry_month"] == NOVEMBER_2009, "feature_asof"] = FUTURE_FEATURE_ASOF
    groups = splits.monthly_feature_groups(whole).set_index("entry_month")
    # The cohort is internally consistent: one cutoff, nine rows. Only the comparison
    # with the prediction cutoff can reject it.
    assert groups.loc[NOVEMBER_2009, "observations"] == features.COHORT_SIZE
    assert groups.loc[NOVEMBER_2009, "feature_asof"] == FUTURE_FEATURE_ASOF
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(whole, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"splits.feature_not_available_at_cutoff"}

    # One row alone is a different defect, and keeps its own rule.
    single = feature_table.copy()
    one_row = (single["entry_month"] == NOVEMBER_2009) & (single["ticker"] == "XLB")
    single.loc[one_row, "feature_asof"] = FUTURE_FEATURE_ASOF
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(single, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.inconsistent_month_metadata"}


def test_a_valid_historical_cutoff_remains_eligible(tables):
    """The guard rejects only metadata that postdates the prediction cutoff."""
    feature_table, label_table = tables
    selected = feature_table["entry_month"] == NOVEMBER_2009
    feature_table.loc[selected, "feature_asof"] = JANUARY_CUTOFF.tz_convert("UTC") - pd.Timedelta(
        1, unit="ns"
    )

    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert NOVEMBER_2009 in set(split.training_months)
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS
    assert len(split.training_features) == JANUARY_TRAINING_OBSERVATIONS


def test_a_feature_cutoff_equal_to_the_prediction_cutoff_is_rejected(tables):
    """Two months never share a cutoff on the pinned calendar, so equality is invalid."""
    feature_table, label_table = tables
    selected = feature_table["entry_month"] == NOVEMBER_2009
    feature_table.loc[selected, "feature_asof"] = JANUARY_CUTOFF.tz_convert("UTC")

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"splits.feature_not_available_at_cutoff"}


def test_the_feature_guard_reads_instants_not_offsets(tables):
    """The same future instant written in New York time is rejected identically."""
    feature_table, label_table = tables
    feature_table["feature_asof"] = feature_table["feature_asof"].dt.tz_convert(NY)
    assert str(feature_table["feature_asof"].dtype.tz) != "UTC"
    new_york_spelling = FUTURE_FEATURE_ASOF.tz_convert(NY)
    assert new_york_spelling == FUTURE_FEATURE_ASOF
    feature_table.loc[feature_table["entry_month"] == NOVEMBER_2009, "feature_asof"] = (
        new_york_spelling
    )

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"splits.feature_not_available_at_cutoff"}


def test_strict_label_maturity_is_unchanged_by_the_feature_guard(tables):
    """December 2009 is still excluded for its label, not for its cutoff."""
    feature_table, label_table = tables
    split = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    groups = splits.monthly_feature_groups(feature_table).set_index("entry_month")
    assert groups.loc[DECEMBER_2009, "feature_asof"] < split.prediction_feature_asof
    assert trace_reason(split, DECEMBER_2009) == splits.REASON_LABEL_IMMATURE


def test_no_future_dated_cohort_reaches_the_returned_training_set(tables):
    """The independent check over the returned tables, exercised directly.

    ``_check_admitted`` re-verifies what is actually returned, so a selection bug
    cannot pass a future-dated cohort through. It is unreachable from
    :func:`training_split`, whose eligibility construction rejects such metadata
    first, so it is called here with hand-built tables.
    """
    feature_table, label_table = tables
    admitted_features = splits.month_group(feature_table, NOVEMBER_2009)
    admitted_labels = splits.month_group(label_table, NOVEMBER_2009)
    cutoff = JANUARY_CUTOFF.tz_convert("UTC")

    # Sound inputs pass and report the cohort's availability instant.
    latest = splits._check_admitted(admitted_labels, admitted_features, cutoff, JANUARY_2010)
    assert latest == NOVEMBER_LABEL_AVAILABLE

    future_features = admitted_features.copy()
    future_features["feature_asof"] = FUTURE_FEATURE_ASOF
    with pytest.raises(data.DataContractError) as excinfo:
        splits._check_admitted(admitted_labels, future_features, cutoff, JANUARY_2010)
    assert excinfo.value.rules == {"splits.feature_not_available_at_cutoff"}
    assert "XLB|2009-11" in str(excinfo.value)

    future_labels = admitted_labels.copy()
    future_labels["label_available_at"] = FUTURE_FEATURE_ASOF
    with pytest.raises(data.DataContractError) as excinfo:
        splits._check_admitted(future_labels, admitted_features, cutoff, JANUARY_2010)
    assert excinfo.value.rules == {"splits.future_label_admitted"}

    with pytest.raises(data.DataContractError) as excinfo:
        splits._check_admitted(
            admitted_labels.sort_values("ticker", ascending=False),
            admitted_features,
            cutoff,
            JANUARY_2010,
        )
    assert excinfo.value.rules == {"splits.misaligned_training_tables"}

    with pytest.raises(data.DataContractError) as excinfo:
        splits._check_admitted(admitted_labels, admitted_features, cutoff, NOVEMBER_2009)
    assert excinfo.value.rules == {"splits.training_month_not_earlier"}


# --- P2-3: a required timestamp must be present, not merely typed ---------


@pytest.mark.parametrize("column", ["feature_asof", "execution_at", "entry_session"])
def test_a_whole_cohort_of_null_feature_timestamps_is_rejected(tables, column):
    """Nine nulls are internally consistent, so only a presence check rejects them."""
    feature_table, label_table = tables
    selected = feature_table["entry_month"] == NOVEMBER_2009
    assert int(selected.sum()) == features.COHORT_SIZE
    feature_table.loc[selected, column] = pd.NaT

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"features.missing_timestamp"}
    message = str(excinfo.value)
    assert f"XLB|2009-11|{column}" in message
    assert "XLE|2009-11" in message


@pytest.mark.parametrize(
    "column", ["label_available_at", "label_end", "execution_at", "entry_session", "exit_session"]
)
def test_a_whole_cohort_of_null_label_timestamps_is_rejected(tables, column):
    feature_table, label_table = tables
    label_table.loc[label_table["entry_month"] == NOVEMBER_2009, column] = pd.NaT

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"labels.missing_timestamp"}
    assert f"XLB|2009-11|{column}" in str(excinfo.value)


def test_a_null_availability_cohort_is_never_treated_as_immature(tables):
    """An absent instant is neither matured nor immature: it has no answer."""
    feature_table, label_table = tables
    label_table.loc[label_table["entry_month"] == NOVEMBER_2009, "label_available_at"] = pd.NaT

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"labels.missing_timestamp"}
    # Not silently reclassified as unresolved or immature, and not admitted.
    for reason in (splits.REASON_LABEL_UNRESOLVED, splits.REASON_LABEL_IMMATURE):
        assert reason not in str(excinfo.value)


@pytest.mark.parametrize(
    ("table", "column", "rule"),
    [
        ("features", "feature_asof", "features.missing_timestamp"),
        ("features", "execution_at", "features.missing_timestamp"),
        ("features", "entry_session", "features.missing_timestamp"),
        ("labels", "label_available_at", "labels.missing_timestamp"),
        ("labels", "label_end", "labels.missing_timestamp"),
        ("labels", "exit_session", "labels.missing_timestamp"),
    ],
)
def test_a_partially_null_cohort_is_rejected(tables, table, column, rule):
    """One null row in an otherwise sound month is rejected, naming that row."""
    feature_table, label_table = tables
    target = feature_table if table == "features" else label_table
    one_row = (target["entry_month"] == NOVEMBER_2009) & (target["ticker"] == "XLV")
    target.loc[one_row, column] = pd.NaT

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {rule}
    assert f"XLV|2009-11|{column}" in str(excinfo.value)


@pytest.mark.parametrize("table", ["features", "labels"])
def test_a_null_entry_month_is_rejected(tables, table):
    """Rejected before any month is formatted, so the diagnostic is actionable."""
    feature_table, label_table = tables
    target = feature_table if table == "features" else label_table
    target.loc[target.index[0], "entry_month"] = pd.NaT

    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {f"{table}.missing_month_label"}
    assert "entry_month" in str(excinfo.value)


def test_an_absent_label_cohort_differs_from_a_malformed_one(tables):
    """Absence is traced as unresolved; a supplied-but-null cohort is an error."""
    feature_table, label_table = tables
    absent = label_table.loc[label_table["entry_month"] != NOVEMBER_2009]
    split = splits.training_split(feature_table, absent, prediction_month=JANUARY_2010)
    assert trace_reason(split, NOVEMBER_2009) == splits.REASON_LABEL_UNRESOLVED
    assert NOVEMBER_2009 not in set(split.training_months)
    assert len(split.training_months) == JANUARY_TRAINING_MONTHS - 1
    # The trace keeps NaT as the placeholder for a genuinely absent cohort.
    row = split.trace.loc[split.trace["entry_month"] == NOVEMBER_2009].iloc[0]
    assert pd.isna(row["label_available_at"])
    assert int(row["label_observations"]) == 0
    assert int(row["feature_observations"]) == features.COHORT_SIZE

    malformed = label_table.copy()
    malformed.loc[malformed["entry_month"] == NOVEMBER_2009, "label_available_at"] = pd.NaT
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, malformed, prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"labels.missing_timestamp"}


def test_null_timestamps_cannot_bypass_the_january_reference_counts(tables):
    """Whatever is nulled, the admitted set is never larger than the sound one."""
    feature_table, label_table = tables
    sound = splits.training_split(feature_table, label_table, prediction_month=JANUARY_2010)
    assert len(sound.training_months) == JANUARY_TRAINING_MONTHS
    assert len(sound.training_features) == JANUARY_TRAINING_OBSERVATIONS
    assert sound.training_features["feature_asof"].notna().all()
    assert sound.training_labels["label_available_at"].notna().all()
    assert (sound.training_features["feature_asof"] < sound.prediction_feature_asof).all()
    assert (sound.training_labels["label_available_at"] < sound.prediction_feature_asof).all()


# --- P3: a genuinely empty, correctly typed label table -------------------


def test_an_empty_label_table_is_accepted_when_empty_training_is_allowed(tables):
    """The state before any cohort's exit has resolved: inputs, but nothing to fit."""
    feature_table, label_table = tables
    empty = label_table.iloc[0:0]
    split = splits.training_split(
        feature_table, empty, prediction_month=JANUARY_2010, allow_empty_training=True
    )

    assert split.training_months == ()
    assert split.training_month_ids == ()
    assert split.latest_label_available_at is None
    assert split.training_features.empty
    assert split.training_labels.empty
    assert len(split.prediction_features) == features.COHORT_SIZE
    assert sorted(split.prediction_features["ticker"]) == sorted(data.UNIVERSE)
    assert split.prediction_feature_asof == JANUARY_CUTOFF
    # Correctly typed, not merely empty.
    assert list(split.training_labels.columns) == list(features.LABELS_COLUMNS)
    assert split.training_labels["label_available_at"].dtype == data.UTC_TIMESTAMP_DTYPE
    assert split.training_features["feature_asof"].dtype == data.UTC_TIMESTAMP_DTYPE
    assert split.training_labels["entry_month"].dtype == data.SESSION_DATE_DTYPE
    assert split.training_predictors().empty
    assert split.training_targets().empty


def test_an_empty_label_table_traces_the_whole_history_as_unresolved(tables):
    feature_table, label_table = tables
    split = splits.training_split(
        feature_table,
        label_table.iloc[0:0],
        prediction_month=JANUARY_2010,
        allow_empty_training=True,
    )
    trace = split.trace
    assert len(trace) == FIXTURE_FEATURE_MONTHS
    assert not trace["eligible"].any()
    assert trace["label_available_at"].isna().all()
    assert trace["label_available_at"].dtype == data.UTC_TIMESTAMP_DTYPE
    assert set(trace["label_observations"]) == {0}
    assert trace_reason(split, JANUARY_2000) == splits.REASON_LABEL_UNRESOLVED
    assert trace_reason(split, NOVEMBER_2009) == splits.REASON_LABEL_UNRESOLVED
    assert trace_reason(split, JANUARY_2010) == splits.REASON_PREDICTION_MONTH
    assert trace_reason(split, FEBRUARY_2010) == splits.REASON_NOT_EARLIER


def test_an_empty_label_table_still_fails_when_training_is_required(tables):
    """The default is unchanged: an empty label table cannot train."""
    feature_table, label_table = tables
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(feature_table, label_table.iloc[0:0], prediction_month=JANUARY_2010)
    assert excinfo.value.rules == {"labels.no_observations"}

    with pytest.raises(data.DataContractError) as excinfo:
        splits.monthly_label_groups(label_table.iloc[0:0])
    assert excinfo.value.rules == {"labels.no_observations"}


def test_only_a_well_formed_empty_label_table_is_accepted(tables):
    """Emptiness is not a licence to skip the schema."""
    feature_table, label_table = tables
    empty = label_table.iloc[0:0]

    groups = splits.monthly_label_groups(empty, allow_empty=True)
    assert groups.empty
    assert list(groups.columns) == list(splits.LABEL_GROUP_COLUMNS)
    assert groups["label_available_at"].dtype == data.UTC_TIMESTAMP_DTYPE
    assert groups["entry_session"].dtype == data.SESSION_DATE_DTYPE
    assert groups["observations"].dtype == "int64"

    with pytest.raises(data.DataContractError) as excinfo:
        splits.monthly_label_groups(empty.drop(columns=["label_available_at"]), allow_empty=True)
    assert excinfo.value.rules == {"labels.required_columns"}

    naive = empty.copy()
    naive["label_available_at"] = naive["label_available_at"].dt.tz_localize(None)
    with pytest.raises(data.DataContractError) as excinfo:
        splits.monthly_label_groups(naive, allow_empty=True)
    assert excinfo.value.rules == {"labels.naive_timestamp"}


def test_a_malformed_nonempty_label_table_still_fails_with_empty_training_allowed(tables):
    """allow_empty_training relaxes emptiness only, never validation."""
    feature_table, label_table = tables
    label_table.loc[label_table["entry_month"] == NOVEMBER_2009, "label_available_at"] = pd.NaT
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(
            feature_table,
            label_table,
            prediction_month=JANUARY_2010,
            allow_empty_training=True,
        )
    assert excinfo.value.rules == {"labels.missing_timestamp"}


def test_an_empty_feature_table_is_always_rejected(tables):
    """There is no prediction batch without a feature cohort."""
    feature_table, label_table = tables
    with pytest.raises(data.DataContractError) as excinfo:
        splits.training_split(
            feature_table.iloc[0:0],
            label_table,
            prediction_month=JANUARY_2010,
            allow_empty_training=True,
        )
    assert excinfo.value.rules == {"features.no_observations"}


def test_month_group_output_is_accepted_as_input(tables):
    """A returned group keeps the contract dtypes, so it round-trips.

    Assigning the month as a scalar would narrow ``entry_month`` to microsecond
    resolution, and the group would then be refused by these same functions.
    """
    feature_table, _ = tables
    group = splits.month_group(feature_table, NOVEMBER_2009)
    assert group["entry_month"].dtype == data.SESSION_DATE_DTYPE
    assert group["feature_asof"].dtype == data.UTC_TIMESTAMP_DTYPE
    assert splits.entry_months(group) == (NOVEMBER_2009,)
    groups = splits.monthly_feature_groups(group)
    assert len(groups) == 1
    assert int(groups["observations"].iloc[0]) == features.COHORT_SIZE
