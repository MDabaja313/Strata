"""STR-005 label, boundary, and temporal-leakage tests.

The label fixture gives the nine ETFs entry-to-exit returns of
``0.00, 0.25, 0.50, ... 2.00``. Those nine values sum to 9.00, so the cross-sectional
mean is exactly 1.00 and each relative label is ``raw - 1.00``. Every value is a
multiple of 0.25 and therefore exact in binary floating point, so the expectations
below are stated as literals rather than recomputed.

All offline and deterministic.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from conftest import monthly_ladder_close, synthetic_prices

from strata import data, features

ENTRY_MONTH = pd.Timestamp("2010-01-01")
ENTRY_SESSION = pd.Timestamp("2010-01-04")
EXIT_SESSION = pd.Timestamp("2010-02-01")

# Hand-assigned entry-to-exit returns, one per ETF, in universe order.
COHORT_RETURNS: dict[str, float] = {
    "XLB": 0.00,
    "XLE": 0.25,
    "XLF": 0.50,
    "XLI": 0.75,
    "XLK": 1.00,
    "XLP": 1.25,
    "XLU": 1.50,
    "XLV": 1.75,
    "XLY": 2.00,
}
COHORT_MEAN = 1.00
ENTRY_LEVEL = 100.0


def label_close(returns: dict[str, float] = COHORT_RETURNS) -> Callable[..., float]:
    """Flat at 100 through the entry session, stepping to 100*(1+r) on the exit."""

    def close(ticker: str, session: pd.Timestamp, index: int) -> float:
        if session >= EXIT_SESSION:
            return ENTRY_LEVEL * (1.0 + returns[ticker])
        return ENTRY_LEVEL

    return close


@pytest.fixture
def label_prices(feature_calendar):
    return synthetic_prices(feature_calendar, tickers=data.UNIVERSE, close_fn=label_close())


@pytest.fixture
def labels(label_prices, feature_calendar):
    return features.build_labels(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )


# --- raw and relative returns --------------------------------------------


def test_raw_returns_are_entry_to_exit_adjusted_ratios(labels):
    observed = dict(zip(labels["ticker"], labels["raw_return"], strict=True))
    for ticker, expected in COHORT_RETURNS.items():
        assert observed[ticker] == pytest.approx(expected, abs=1e-12), ticker


def test_relative_labels_subtract_the_nine_etf_cross_sectional_mean(labels):
    observed = dict(zip(labels["ticker"], labels["relative_label"], strict=True))
    for ticker, raw in COHORT_RETURNS.items():
        assert observed[ticker] == pytest.approx(raw - COHORT_MEAN, abs=1e-12), ticker
    # The mean of the nine raw returns is exactly 1.00 by construction.
    assert float(labels["raw_return"].mean()) == pytest.approx(COHORT_MEAN, abs=1e-12)


def test_relative_labels_sum_to_zero(labels):
    """A property of demeaning, independent of the fixture values."""
    assert float(labels["relative_label"].sum()) == pytest.approx(0.0, abs=1e-12)


def test_demeaning_preserves_the_realized_ranking(labels):
    raw_order = labels.sort_values("raw_return")["ticker"].tolist()
    relative_order = labels.sort_values("relative_label")["ticker"].tolist()
    assert raw_order == relative_order
    assert raw_order == list(COHORT_RETURNS)


def test_the_cohort_mean_comes_from_exactly_nine_etfs(labels):
    assert len(labels) == 9 == features.COHORT_SIZE
    assert sorted(labels["ticker"]) == sorted(data.UNIVERSE)
    assert "SPY" not in set(labels["ticker"])


def test_spy_prices_do_not_enter_the_cohort_mean(feature_calendar):
    """An extreme SPY return must not move the nine-ETF mean."""
    returns = dict(COHORT_RETURNS)
    returns["SPY"] = 99.0
    prices = synthetic_prices(
        feature_calendar, tickers=(*data.UNIVERSE, "SPY"), close_fn=label_close(returns)
    )
    labels = features.build_labels(prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH])
    assert len(labels) == 9
    assert float(labels["raw_return"].mean()) == pytest.approx(COHORT_MEAN, abs=1e-12)


# --- schema, keys, and timestamps ----------------------------------------


def test_label_table_schema_and_keys(labels):
    assert list(labels.columns) == list(features.LABELS_COLUMNS)
    assert not labels.duplicated(subset=list(features.LABELS_KEY)).any()
    assert labels["entry_month"].dtype == data.SESSION_DATE_DTYPE
    for column in ("execution_at", "label_end", "label_available_at"):
        assert str(labels[column].dtype.tz) == "UTC"
    for column in features.LABEL_VALUE_COLUMNS:
        assert labels[column].dtype == "float64"
        assert np.isfinite(labels[column]).all()


def test_label_rows_carry_the_january_2010_boundaries(labels):
    row = labels.iloc[0]
    assert row["entry_session"] == ENTRY_SESSION
    assert row["exit_session"] == EXIT_SESSION
    assert row["execution_at"] == pd.Timestamp("2010-01-04 21:00", tz="UTC")
    assert row["label_end"] == pd.Timestamp("2010-02-01 21:00", tz="UTC")
    assert row["label_available_at"] == pd.Timestamp("2010-02-01 23:00", tz="UTC")

    local = row["label_available_at"].tz_convert(data.EXCHANGE_TIMEZONE)
    assert local.strftime("%Y-%m-%d %H:%M") == "2010-02-01 18:00"


def test_label_availability_follows_the_exit_close(labels):
    row = labels.iloc[0]
    assert row["execution_at"] < row["label_end"] < row["label_available_at"]


def test_the_exit_of_one_cohort_is_the_entry_of_the_next(label_prices, feature_calendar):
    """Consecutive cohorts share a boundary session, as the protocol specifies."""
    frame = features.build_labels(
        label_prices,
        calendar=feature_calendar,
        entry_months=["2010-01-01", "2010-02-01"],
    )
    january = frame[frame["entry_month"] == pd.Timestamp("2010-01-01")].iloc[0]
    february = frame[frame["entry_month"] == pd.Timestamp("2010-02-01")].iloc[0]
    assert january["exit_session"] == february["entry_session"] == EXIT_SESSION
    assert january["label_end"] == february["execution_at"]


def test_several_entry_months_are_keyed_independently(label_prices, feature_calendar):
    months = features.entry_month_range("2010-01-01", "2010-03-01")
    frame = features.build_labels(label_prices, calendar=feature_calendar, entry_months=months)
    assert len(frame) == len(months) * 9
    assert not frame.duplicated(subset=list(features.LABELS_KEY)).any()


# --- incomplete cohorts ---------------------------------------------------


def test_a_cohort_short_of_nine_tickers_is_rejected(label_prices, feature_calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_labels(
            label_prices,
            calendar=feature_calendar,
            entry_months=[ENTRY_MONTH],
            tickers=data.UNIVERSE[:8],
        )
    assert excinfo.value.rules == {"labels.incomplete_cohort"}
    assert "complete 9-asset cohort" in str(excinfo.value)


def test_a_missing_entry_price_rejects_the_whole_cohort(label_prices, feature_calendar):
    """No member is silently excluded, so the mean is never computed over eight."""
    pruned = label_prices[
        ~((label_prices["ticker"] == "XLF") & (label_prices["session_date"] == ENTRY_SESSION))
    ].reset_index(drop=True)
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_labels(pruned, calendar=feature_calendar, entry_months=[ENTRY_MONTH])
    assert excinfo.value.rules == {"labels.incomplete_cohort"}
    assert "XLF|2010-01-04|entry" in str(excinfo.value)


def test_a_missing_exit_price_rejects_the_whole_cohort(label_prices, feature_calendar):
    pruned = label_prices[
        ~((label_prices["ticker"] == "XLU") & (label_prices["session_date"] == EXIT_SESSION))
    ].reset_index(drop=True)
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_labels(pruned, calendar=feature_calendar, entry_months=[ENTRY_MONTH])
    assert excinfo.value.rules == {"labels.incomplete_cohort"}
    assert "XLU|2010-02-01|exit" in str(excinfo.value)


def test_an_unresolved_exit_month_is_rejected(label_prices, feature_calendar):
    """The last entry month whose exit lies beyond the calendar cannot be labelled."""
    short = data.build_session_calendar("2008-11-01", "2010-02-15")
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_labels(label_prices, calendar=short, entry_months=["2010-02-01"])
    assert excinfo.value.rules == {"calendar.month_coverage"}


def test_duplicate_entry_months_are_rejected(label_prices, feature_calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_labels(
            label_prices,
            calendar=feature_calendar,
            entry_months=[ENTRY_MONTH, ENTRY_MONTH],
        )
    assert excinfo.value.rules == {"labels.duplicate_key"}


# --- approved universe membership ----------------------------------------

# The ranking cohort is fixed, so counting tickers is not enough: most of the requests
# below hold nine distinct tickers and are still not the approved universe. A different
# ordering of the approved nine, by contrast, is the same cohort.
APPROVED = data.UNIVERSE
SHUFFLED_UNIVERSE = ("XLK", "XLY", "XLB", "XLU", "XLF", "XLV", "XLE", "XLP", "XLI")

# Hand-stated from COHORT_RETURNS: dropping XLY leaves 0.00 + 0.25 + ... + 1.75 = 7.00.
EIGHT_ETF_SUM = 7.00
SPY_RETURN = 99.0
# The mean a cohort of those eight plus SPY would have had. It is not 1.00, which is why
# the substitution has to be rejected rather than demeaned.
SUBSTITUTED_MEAN = (EIGHT_ETF_SUM + SPY_RETURN) / 9.0


def test_the_membership_fixtures_are_what_they_claim():
    """Guards the cases below: a permutation, and a sum stated by hand."""
    assert sorted(SHUFFLED_UNIVERSE) == sorted(APPROVED)
    assert SHUFFLED_UNIVERSE != APPROVED
    assert sum(COHORT_RETURNS[ticker] for ticker in APPROVED[:-1]) == EIGHT_ETF_SUM
    assert APPROVED[-1] == "XLY"


def test_the_approved_universe_in_canonical_order_is_accepted(label_prices, feature_calendar):
    frame = features.build_labels(
        label_prices,
        calendar=feature_calendar,
        entry_months=[ENTRY_MONTH],
        tickers=APPROVED,
    )
    assert list(frame["ticker"]) == list(APPROVED)
    observed = dict(zip(frame["ticker"], frame["relative_label"], strict=True))
    for ticker, raw in COHORT_RETURNS.items():
        assert observed[ticker] == pytest.approx(raw - COHORT_MEAN, abs=1e-12), ticker


def test_a_reordered_approved_universe_is_the_same_cohort(label_prices, feature_calendar):
    """Membership is compared without regard to order, and results do not depend on it."""
    canonical = features.build_labels(
        label_prices,
        calendar=feature_calendar,
        entry_months=[ENTRY_MONTH],
        tickers=APPROVED,
    )
    shuffled = features.build_labels(
        label_prices,
        calendar=feature_calendar,
        entry_months=[ENTRY_MONTH],
        tickers=SHUFFLED_UNIVERSE,
    )
    pd.testing.assert_frame_equal(canonical, shuffled)
    assert float(shuffled["raw_return"].mean()) == pytest.approx(COHORT_MEAN, abs=1e-12)


def test_substituting_spy_for_xly_is_rejected(feature_calendar):
    """The reviewer's reproduction: nine distinct tickers, one of them the benchmark."""
    returns = dict(COHORT_RETURNS)
    returns["SPY"] = SPY_RETURN
    prices = synthetic_prices(
        feature_calendar, tickers=(*APPROVED, "SPY"), close_fn=label_close(returns)
    )
    substituted = (*APPROVED[:-1], "SPY")
    assert len(set(substituted)) == features.COHORT_SIZE

    with pytest.raises(data.DataContractError) as excinfo:
        features.build_labels(
            prices,
            calendar=feature_calendar,
            entry_months=[ENTRY_MONTH],
            tickers=substituted,
        )
    assert excinfo.value.rules == {"labels.incomplete_cohort"}
    message = str(excinfo.value)
    assert "missing: XLY" in message
    assert "unexpected: SPY" in message
    assert "benchmark" in message

    # The approved cohort over the same prices is unaffected, and no label was demeaned
    # by the mean the substituted cohort would have produced.
    labels = features.build_labels(prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH])
    assert sorted(labels["ticker"]) == sorted(APPROVED)
    assert float(labels["raw_return"].mean()) == pytest.approx(COHORT_MEAN, abs=1e-12)
    assert SUBSTITUTED_MEAN == pytest.approx(11.777777777777779, abs=1e-12)
    observed = dict(zip(labels["ticker"], labels["relative_label"], strict=True))
    for ticker in APPROVED[:-1]:
        raw = COHORT_RETURNS[ticker]
        assert observed[ticker] == pytest.approx(raw - COHORT_MEAN, abs=1e-12), ticker
        assert abs(observed[ticker] - (raw - SUBSTITUTED_MEAN)) > 1.0, ticker


@pytest.mark.parametrize(
    ("tickers", "expected_keys"),
    [
        pytest.param((*APPROVED[:-1], "SPY"), ("missing|XLY", "unexpected|SPY"), id="spy_for_xly"),
        pytest.param(
            (*APPROVED[:-1], "QQQ"), ("missing|XLY", "unexpected|QQQ"), id="unsupported_for_xly"
        ),
        pytest.param(APPROVED[:-1], ("missing|XLY",), id="xly_absent"),
        pytest.param((*APPROVED, "XLB"), ("duplicate|XLB",), id="duplicate_request"),
        pytest.param(
            (*APPROVED[:-1], "XLB"), ("missing|XLY", "duplicate|XLB"), id="duplicate_hiding_a_gap"
        ),
        pytest.param((), tuple(f"missing|{ticker}" for ticker in APPROVED), id="empty_request"),
    ],
)
def test_only_the_approved_universe_builds_labels(
    label_prices, feature_calendar, tickers, expected_keys
):
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_labels(
            label_prices,
            calendar=feature_calendar,
            entry_months=[ENTRY_MONTH],
            tickers=tickers,
        )
    assert excinfo.value.rules == {"labels.incomplete_cohort"}
    assert excinfo.value.violations[0].keys == expected_keys


# An approved cohort whose execution prices are incomplete is still rejected; see
# test_a_missing_entry_price_rejects_the_whole_cohort and its exit-side counterpart
# above, which exercise the completeness checks the membership check runs before.


# --- temporal leakage -----------------------------------------------------


def test_mutating_prices_after_the_cutoff_cannot_change_features(feature_calendar):
    """A fixed source vintage: later prices move, earlier features do not."""
    prices = synthetic_prices(
        feature_calendar, tickers=data.UNIVERSE, close_fn=monthly_ladder_close()
    )
    before = features.build_features(prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH])

    mutated = prices.copy()
    after_cutoff = mutated["session_date"] > pd.Timestamp("2009-12-31")
    assert bool(after_cutoff.any())
    mutated.loc[after_cutoff, "adjusted_close"] *= 3.0
    mutated.loc[after_cutoff, "raw_close"] *= 3.0

    after = features.build_features(mutated, calendar=feature_calendar, entry_months=[ENTRY_MONTH])
    pd.testing.assert_frame_equal(after, before)


def test_mutating_prices_after_the_cutoff_does_change_labels(label_prices, feature_calendar):
    """Forward labels may change for a mutated vintage; that is the asymmetry."""
    before = features.build_labels(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )

    mutated = label_prices.copy()
    on_exit = mutated["session_date"] == EXIT_SESSION
    mutated.loc[on_exit, "adjusted_close"] *= 2.0

    after = features.build_labels(mutated, calendar=feature_calendar, entry_months=[ENTRY_MONTH])
    assert not np.allclose(after["raw_return"], before["raw_return"])


def test_mutating_the_entry_price_cannot_change_features(feature_calendar):
    """Protocol step 2: prediction never uses the following execution price."""
    prices = synthetic_prices(
        feature_calendar, tickers=data.UNIVERSE, close_fn=monthly_ladder_close()
    )
    before = features.build_features(prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH])

    mutated = prices.copy()
    on_entry = mutated["session_date"] == ENTRY_SESSION
    mutated.loc[on_entry, "adjusted_close"] *= 10.0

    after = features.build_features(mutated, calendar=feature_calendar, entry_months=[ENTRY_MONTH])
    pd.testing.assert_frame_equal(after, before)


def test_every_feature_input_session_precedes_the_cutoff(feature_calendar):
    frame = features.build_features(
        synthetic_prices(feature_calendar, tickers=["XLB"], close_fn=monthly_ladder_close()),
        calendar=feature_calendar,
        entry_months=[ENTRY_MONTH],
        tickers=["XLB"],
    )
    row = frame.iloc[0]
    # The latest price any feature reads is the signal session's close, which is
    # strictly before the cutoff instant and before execution.
    assert data.session_close(feature_calendar, row["signal_session"]) < row["feature_asof"]
    assert row["feature_asof"] < row["execution_at"]


# --- predictor / label separation ----------------------------------------


def test_the_feature_table_carries_no_future_dependent_column(label_prices, feature_calendar):
    frame = features.build_features(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    for column in features.FUTURE_DEPENDENT_COLUMNS:
        assert column not in frame.columns
    features.assert_no_future_columns(frame)


def test_the_predictor_matrix_is_keys_plus_the_six_features(label_prices, feature_calendar):
    frame = features.build_features(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    matrix = features.predictor_matrix(frame)
    assert list(matrix.columns) == [*features.FEATURES_KEY, *features.FEATURE_NAMES]
    # Even the execution timestamp, which is known in advance, is excluded.
    assert "execution_at" not in matrix.columns
    assert "feature_asof" not in matrix.columns


@pytest.mark.parametrize("column", features.FUTURE_DEPENDENT_COLUMNS)
def test_a_leaked_future_column_is_rejected(label_prices, feature_calendar, column):
    frame = features.build_features(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    frame[column] = 0.0
    with pytest.raises(data.DataContractError) as excinfo:
        features.predictor_matrix(frame)
    assert excinfo.value.rules == {"features.future_column_leak"}
    assert column in str(excinfo.value)


def test_the_joined_audit_view_is_rejected_as_a_predictor_input(label_prices, feature_calendar):
    frame = features.build_features(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    labels = features.build_labels(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    joined = features.join_observations(frame, labels)

    assert len(joined) == 9
    for column in (*features.FEATURE_NAMES, *features.LABEL_VALUE_COLUMNS):
        assert column in joined.columns
    with pytest.raises(data.DataContractError) as excinfo:
        features.predictor_matrix(joined)
    assert excinfo.value.rules == {"features.future_column_leak"}


def test_joining_mismatched_keys_is_rejected(label_prices, feature_calendar):
    frame = features.build_features(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    labels = features.build_labels(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    with pytest.raises(data.DataContractError) as excinfo:
        features.join_observations(frame[frame["ticker"] != "XLB"], labels)
    assert excinfo.value.rules == {"observations.unmatched_keys"}
    assert "XLB|2010-01" in str(excinfo.value)


# --- shared decision timestamps ------------------------------------------


@pytest.fixture
def observation_tables(label_prices, feature_calendar):
    """The feature and label tables for one entry month, as the audit view joins them."""
    frame = features.build_features(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    labels = features.build_labels(
        label_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    return frame, labels


def test_agreeing_timestamps_join(observation_tables):
    frame, labels = observation_tables
    joined = features.join_observations(frame, labels)

    assert len(joined) == features.COHORT_SIZE
    for column in features.SHARED_TIMESTAMP_COLUMNS:
        # One surviving copy, the features' own, with no _x/_y suffixing.
        assert list(joined.columns).count(column) == 1
        pd.testing.assert_series_equal(joined[column], frame[column])
    assert list(joined["entry_session"].unique()) == [ENTRY_SESSION]


def test_a_conflicting_entry_session_is_rejected(observation_tables):
    frame, labels = observation_tables
    tampered = labels.copy()
    tampered.loc[tampered["ticker"] == "XLF", "entry_session"] = pd.Timestamp("2010-01-05")

    with pytest.raises(data.DataContractError) as excinfo:
        features.join_observations(frame, tampered)
    assert excinfo.value.rules == {"observations.timestamp_conflict"}
    assert excinfo.value.violations[0].keys == ("XLF|2010-01|entry_session",)


def test_a_conflicting_execution_timestamp_is_rejected(observation_tables):
    frame, labels = observation_tables
    tampered = labels.copy()
    shifted = tampered["ticker"] == "XLU"
    tampered.loc[shifted, "execution_at"] = tampered.loc[shifted, "execution_at"] + pd.Timedelta(
        hours=1
    )

    with pytest.raises(data.DataContractError) as excinfo:
        features.join_observations(frame, tampered)
    assert excinfo.value.rules == {"observations.timestamp_conflict"}
    assert excinfo.value.violations[0].keys == ("XLU|2010-01|execution_at",)


def test_the_same_instant_in_another_offset_is_not_a_conflict(observation_tables):
    """``execution_at`` is an instant, so its offset spelling is not a disagreement."""
    frame, labels = observation_tables
    relabelled = labels.copy()
    relabelled["execution_at"] = relabelled["execution_at"].dt.tz_convert(data.EXCHANGE_TIMEZONE)
    assert str(relabelled["execution_at"].dtype.tz) != "UTC"

    joined = features.join_observations(frame, relabelled)
    assert len(joined) == features.COHORT_SIZE
    pd.testing.assert_series_equal(joined["execution_at"], frame["execution_at"])


def test_labels_missing_a_shared_timestamp_cannot_be_joined(observation_tables):
    frame, labels = observation_tables
    with pytest.raises(data.DataContractError) as excinfo:
        features.join_observations(frame, labels.drop(columns=["execution_at"]))
    assert excinfo.value.rules == {"labels.required_columns"}
    assert "execution_at" in str(excinfo.value)


def test_duplicate_observation_keys_are_still_rejected(observation_tables):
    """The unique-key protection is unchanged by the timestamp check."""
    frame, labels = observation_tables
    doubled = pd.concat([labels, labels.iloc[[0]]], ignore_index=True)
    with pytest.raises(data.DataContractError) as excinfo:
        features.join_observations(frame, doubled)
    assert excinfo.value.rules == {"labels.duplicate_key"}


def test_the_timestamp_check_does_not_leak_labels_into_predictors(observation_tables):
    """The joined view stays audit-only: labels never reach the predictor matrix."""
    frame, labels = observation_tables
    joined = features.join_observations(frame, labels)
    for column in features.LABEL_VALUE_COLUMNS:
        assert column in joined.columns

    matrix = features.predictor_matrix(frame)
    assert list(matrix.columns) == [*features.FEATURES_KEY, *features.FEATURE_NAMES]
    for column in (*features.LABEL_VALUE_COLUMNS, *features.FUTURE_DEPENDENT_COLUMNS):
        assert column not in matrix.columns
