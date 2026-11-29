"""``daily_rf`` contract tests.

Expected outcomes are stated here independently of the validator: each test names
the rule and the exact offending session dates that the committed fixture was
built to violate (see ``tests/fixtures/README.md``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strata import data

FIXTURE_SESSIONS = (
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
WARMUP_SESSIONS = FIXTURE_SESSIONS[:2]
REQUIRED_SESSIONS = FIXTURE_SESSIONS[2:]


@pytest.fixture
def window() -> data.CoverageWindow:
    return data.CoverageWindow(
        required_start=pd.Timestamp(FIXTURE_SESSIONS[0]),
        required_end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
        warmup_end=pd.Timestamp(WARMUP_SESSIONS[-1]),
    )


@pytest.fixture
def strict_window() -> data.CoverageWindow:
    return data.CoverageWindow(
        required_start=pd.Timestamp(FIXTURE_SESSIONS[0]),
        required_end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
    )


def _validate(frame, calendar, window):
    return data.validate_daily_rf(frame, calendar=calendar, window=window)


# --- valid input ----------------------------------------------------------


def test_valid_table_passes_without_modification(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    before = frame.copy(deep=True)

    result = _validate(frame, calendar, window)

    assert result.table is frame
    pd.testing.assert_frame_equal(frame, before)
    assert result.snapshot_id == "synthetic-str003-rf"
    assert result.warmup_gaps.empty
    assert [d.strftime("%Y-%m-%d") for d in result.required_sessions] == list(REQUIRED_SESSIONS)


def test_a_genuine_zero_rate_is_valid_input(rf_fixture, calendar, window):
    """A published zero rate is data; an absent rate is an error. They differ."""
    frame = rf_fixture("daily_rf_valid.csv")
    result = _validate(frame, calendar, window)
    zero = result.table.loc[result.table["session_date"] == pd.Timestamp("2009-12-31"), "rf_return"]
    assert zero.tolist() == [0.0]
    assert len(result.table) == len(FIXTURE_SESSIONS)


def test_validation_is_deterministic(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    first = _validate(frame, calendar, window)
    second = _validate(frame, calendar, window)
    pd.testing.assert_frame_equal(first.table, second.table)
    pd.testing.assert_frame_equal(first.warmup_gaps, second.warmup_gaps)


# --- keys -----------------------------------------------------------------


def test_duplicate_session_date_is_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_duplicate_date.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.unique_key"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("2009-12-30",)


# --- sentinels, units, and range -----------------------------------------


def test_source_missing_value_sentinels_are_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_sentinel.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    # A sentinel is reported as a missing value, not as an out-of-range rate.
    assert excinfo.value.rules == {"daily_rf.rf_missing_sentinel"}
    (violation,) = excinfo.value.violations
    assert set(violation.keys) == {"2009-12-29", "2010-01-04"}


def test_every_declared_sentinel_is_detected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    for sentinel in data.RF_MISSING_SENTINELS:
        candidate = frame.copy(deep=True)
        candidate.loc[candidate["session_date"] == pd.Timestamp("2009-12-28"), "rf_return"] = (
            sentinel
        )
        with pytest.raises(data.DataContractError) as excinfo:
            _validate(candidate, calendar, window)
        assert "daily_rf.rf_missing_sentinel" in excinfo.value.rules, sentinel


def test_percent_units_are_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_percent_units.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.rf_decimal_units"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("2009-12-28",)


def test_nonfinite_and_out_of_range_returns_are_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_invalid_values.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.rf_finite", "daily_rf.rf_return_range"}
    keys = {key for v in excinfo.value.violations for key in v.keys}
    assert keys == {"2009-12-30", "2010-01-05"}


def test_a_minus_one_return_is_rejected(rf_fixture, calendar, window):
    """The contract is ``rf_return > -1``, so exactly -1 is invalid."""
    frame = rf_fixture("daily_rf_valid.csv")
    frame.loc[frame["session_date"] == pd.Timestamp("2009-12-30"), "rf_return"] = -1.0
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.rf_return_range"}


def test_infinite_return_is_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    frame.loc[frame["session_date"] == pd.Timestamp("2009-12-30"), "rf_return"] = -np.inf
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.rf_finite"}


def test_the_declared_decimal_bound_is_inclusive(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    frame.loc[frame["session_date"] == pd.Timestamp("2009-12-30"), "rf_return"] = (
        data.RF_MAX_DAILY_DECIMAL
    )
    result = _validate(frame, calendar, window)
    assert len(result.table) == len(FIXTURE_SESSIONS)


# --- coverage -------------------------------------------------------------


def test_missing_required_session_is_rejected_not_zero_filled(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_missing_required_session.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.required_session_coverage"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("2009-12-29",)
    assert "never substituted with zero" in violation.detail
    # The absent session is still absent: validation never inserted a zero rate.
    assert len(frame) == len(FIXTURE_SESSIONS) - 1


def test_declared_warmup_gap_is_reported_not_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_warmup_gap.csv")
    assert len(frame) == len(REQUIRED_SESSIONS)

    result = _validate(frame, calendar, window)

    gaps = [d.strftime("%Y-%m-%d") for d in result.warmup_gaps["session_date"]]
    assert gaps == list(WARMUP_SESSIONS)
    assert len(result.table) == len(REQUIRED_SESSIONS)


def test_the_same_gap_is_rejected_when_no_warmup_is_declared(rf_fixture, calendar, strict_window):
    frame = rf_fixture("daily_rf_warmup_gap.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, strict_window)
    assert excinfo.value.rules == {"daily_rf.required_session_coverage"}
    (violation,) = excinfo.value.violations
    assert set(violation.keys) == set(WARMUP_SESSIONS)


def test_observation_on_a_market_holiday_is_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    holiday = pd.DataFrame(
        {
            "session_date": [pd.Timestamp("2009-12-25")],
            "rf_return": [0.00001],
            "snapshot_id": ["synthetic-str003-rf"],
        }
    )
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(pd.concat([frame, holiday], ignore_index=True), calendar, window)
    assert excinfo.value.rules == {"daily_rf.non_session_observation"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("2009-12-25",)


# --- schema and timestamp contracts --------------------------------------


def test_missing_required_column_is_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv").drop(columns=["rf_return"])
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.required_columns"}
    assert excinfo.value.violations[0].keys == ("rf_return",)


def test_timezone_aware_session_date_is_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    frame["session_date"] = frame["session_date"].dt.tz_localize("UTC")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.session_date_naive"}


def test_string_return_dtype_is_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    frame["rf_return"] = frame["rf_return"].astype(str).astype(object)
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.column_dtype"}


def test_mixed_snapshot_id_is_rejected(rf_fixture, calendar, window):
    frame = rf_fixture("daily_rf_valid.csv")
    frame.loc[0, "snapshot_id"] = "synthetic-str003-rf-v2"
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_rf.snapshot_id_single_valued"}
