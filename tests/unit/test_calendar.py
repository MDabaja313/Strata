"""Pinned XNYS calendar contract tests.

Expected sessions, holidays, and close times come from
``tests/fixtures/xnys_expected_sessions.csv`` and
``tests/fixtures/xnys_expected_holidays.csv``, which were written from published
NYSE history, plus dates named directly in ``docs/research_protocol.md`` and
``docs/validation.md``. Nothing here re-derives an expectation from
``exchange_calendars``, which is the library under test.
"""

from __future__ import annotations

import exchange_calendars as xcals
import pandas as pd
import pytest

from strata import data

# Independently stated, not computed from the library under test.
EXPECTED_EARLY_CLOSES = ("2009-11-27", "2009-12-24")
DECEMBER_2009_LAST_SESSION = pd.Timestamp("2009-12-31")
JANUARY_2010_FIRST_SESSION = pd.Timestamp("2010-01-04")
JANUARY_2010_LAST_SESSION = pd.Timestamp("2010-01-29")
FEBRUARY_2010_FIRST_SESSION = pd.Timestamp("2010-02-01")


def test_pinned_calendar_version_matches_installed_library():
    contract = data.calendar_contract()
    assert contract.name == "XNYS"
    assert contract.timezone == "America/New_York"
    assert contract.library_version == data.PINNED_CALENDAR_VERSION
    assert xcals.__version__ == data.PINNED_CALENDAR_VERSION


def test_pinned_version_drift_is_rejected(monkeypatch):
    monkeypatch.setattr(xcals, "__version__", "0.0.0-not-reviewed")
    with pytest.raises(data.DataContractError) as excinfo:
        data.calendar_contract()
    assert excinfo.value.rules == {"calendar.pinned_version"}
    assert data.PINNED_CALENDAR_VERSION in str(excinfo.value)


def test_sessions_match_independently_stated_expectations(calendar, expected_session_rows):
    expected = [session for session, _ in expected_session_rows]
    observed = [d.strftime("%Y-%m-%d") for d in data.session_index(calendar)]
    assert observed == expected


def test_close_times_match_independently_stated_local_times(calendar, expected_session_rows):
    expected = dict(expected_session_rows)
    local_close = calendar["market_close"].dt.tz_convert(data.EXCHANGE_TIMEZONE)
    observed = {
        session.strftime("%Y-%m-%d"): close.strftime("%H:%M")
        for session, close in zip(calendar["session_date"], local_close, strict=True)
    }
    assert observed == expected


def test_declared_holidays_are_not_sessions(calendar, expected_holidays):
    sessions = set(data.session_index(calendar))
    for holiday in expected_holidays:
        assert pd.Timestamp(holiday) not in sessions


def test_weekday_non_sessions_are_exactly_the_declared_holidays(calendar, expected_holidays):
    sessions = set(data.session_index(calendar))
    weekdays = pd.date_range("2009-11-20", "2010-02-05", freq="B")
    observed = sorted(d.strftime("%Y-%m-%d") for d in weekdays if d not in sessions)
    assert observed == sorted(expected_holidays)


def test_early_closes_are_identified(calendar):
    observed = tuple(d.strftime("%Y-%m-%d") for d in data.early_close_sessions(calendar))
    assert observed == EXPECTED_EARLY_CLOSES


def test_early_close_instant_is_one_pm_new_york(calendar):
    close = data.session_close(calendar, "2009-12-24")
    assert close == pd.Timestamp("2009-12-24 18:00", tz="UTC")
    assert close.tz_convert(data.EXCHANGE_TIMEZONE).strftime("%H:%M") == "13:00"


def test_regular_close_instant_is_four_pm_new_york(calendar):
    close = data.session_close(calendar, "2009-12-31")
    assert close == pd.Timestamp("2009-12-31 21:00", tz="UTC")
    assert close.tz_convert(data.EXCHANGE_TIMEZONE).strftime("%H:%M") == "16:00"


def test_month_boundaries_for_january_2010(calendar):
    assert data.last_session_of_month(calendar, 2009, 12) == DECEMBER_2009_LAST_SESSION
    assert data.first_session_of_month(calendar, 2010, 1) == JANUARY_2010_FIRST_SESSION
    assert data.last_session_of_month(calendar, 2010, 1) == JANUARY_2010_LAST_SESSION
    assert data.first_session_of_month(calendar, 2010, 2) == FEBRUARY_2010_FIRST_SESSION


def test_feature_cutoffs_are_six_pm_new_york_on_the_last_session(calendar):
    december_cutoff = data.feature_cutoff_at(data.last_session_of_month(calendar, 2009, 12))
    january_cutoff = data.feature_cutoff_at(data.last_session_of_month(calendar, 2010, 1))
    assert december_cutoff == pd.Timestamp("2009-12-31 23:00", tz="UTC")
    assert january_cutoff == pd.Timestamp("2010-01-29 23:00", tz="UTC")
    assert december_cutoff.tz_convert(data.EXCHANGE_TIMEZONE).strftime("%Y-%m-%d %H:%M") == (
        "2009-12-31 18:00"
    )


def test_january_2010_cutoff_precedes_the_entry_session_close(calendar):
    cutoff = data.feature_cutoff_at(data.last_session_of_month(calendar, 2009, 12))
    entry_close = data.session_close(calendar, data.first_session_of_month(calendar, 2010, 1))
    assert cutoff < entry_close
    assert cutoff > data.session_close(calendar, DECEMBER_2009_LAST_SESSION)


def test_session_dates_are_naive_labels_and_timestamps_are_utc_instants(calendar):
    assert calendar["session_date"].dtype == data.SESSION_DATE_DTYPE
    assert isinstance(calendar["market_open"].dtype, pd.DatetimeTZDtype)
    assert str(calendar["market_open"].dtype.tz) == "UTC"
    assert str(calendar["market_close"].dtype.tz) == "UTC"


def test_build_is_deterministic(calendar):
    rebuilt = data.build_session_calendar("2009-11-20", "2010-02-05")
    pd.testing.assert_frame_equal(rebuilt, calendar)


def test_unknown_session_lookup_is_rejected(calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        data.session_close(calendar, "2009-12-25")
    assert excinfo.value.rules == {"calendar.unknown_session"}


def test_timezone_aware_session_label_is_rejected(calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        data.session_close(calendar, pd.Timestamp("2009-12-31", tz="UTC"))
    assert excinfo.value.rules == {"session_label.session_date_naive"}


def test_naive_close_timestamps_are_rejected(calendar):
    broken = calendar.copy()
    broken["market_close"] = broken["market_close"].dt.tz_localize(None)
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_session_calendar(broken)
    assert excinfo.value.rules == {"calendar.timestamp_timezone_aware"}


def test_non_utc_close_timestamps_are_rejected(calendar):
    broken = calendar.copy()
    broken["market_close"] = broken["market_close"].dt.tz_convert(data.EXCHANGE_TIMEZONE)
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_session_calendar(broken)
    assert excinfo.value.rules == {"calendar.timestamp_timezone_utc"}


def test_timezone_aware_session_date_column_is_rejected(calendar):
    broken = calendar.copy()
    broken["session_date"] = broken["session_date"].dt.tz_localize("UTC")
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_session_calendar(broken)
    assert excinfo.value.rules == {"calendar.session_date_naive"}


def test_unordered_sessions_are_rejected(calendar):
    broken = calendar.iloc[::-1].reset_index(drop=True)
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_session_calendar(broken)
    assert excinfo.value.rules == {"calendar.ordered_sessions"}


def test_duplicate_sessions_are_rejected(calendar):
    broken = pd.concat([calendar, calendar.iloc[[5]]], ignore_index=True)
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_session_calendar(broken)
    assert "calendar.unique_key" in excinfo.value.rules


def test_mixed_calendar_version_is_rejected(calendar):
    broken = calendar.copy()
    broken.loc[0, "calendar_version"] = "9.9.9"
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_session_calendar(broken)
    assert excinfo.value.rules == {"calendar.calendar_version_single_valued"}


def test_close_before_open_is_rejected(calendar):
    broken = calendar.copy()
    broken.loc[3, "market_close"] = broken.loc[3, "market_open"]
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_session_calendar(broken)
    assert excinfo.value.rules == {"calendar.session_times_ordered"}


def test_window_outside_the_calendar_range_is_rejected(calendar):
    window = data.CoverageWindow(
        required_start=pd.Timestamp("2009-11-20"),
        required_end=pd.Timestamp("2010-03-01"),
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.expected_sessions(calendar, window)
    assert excinfo.value.rules == {"calendar.calendar_range"}


def test_expected_sessions_excludes_holidays_inside_the_window(calendar):
    window = data.CoverageWindow(
        required_start=pd.Timestamp("2009-12-22"),
        required_end=pd.Timestamp("2010-01-05"),
    )
    observed = [d.strftime("%Y-%m-%d") for d in data.expected_sessions(calendar, window)]
    assert observed == [
        "2009-12-22",
        "2009-12-23",
        "2009-12-24",
        "2009-12-28",
        "2009-12-29",
        "2009-12-30",
        "2009-12-31",
        "2010-01-04",
        "2010-01-05",
    ]


def test_month_without_sessions_in_range_is_rejected(calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        data.last_session_of_month(calendar, 2010, 6)
    assert excinfo.value.rules == {"calendar.month_coverage"}


def test_inverted_window_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        data.CoverageWindow(
            required_start=pd.Timestamp("2010-01-05"),
            required_end=pd.Timestamp("2009-12-22"),
        )
    assert excinfo.value.rules == {"coverage_window.window_order"}


def test_warmup_end_outside_the_window_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        data.CoverageWindow(
            required_start=pd.Timestamp("2009-12-22"),
            required_end=pd.Timestamp("2010-01-05"),
            warmup_end=pd.Timestamp("2010-02-01"),
        )
    assert excinfo.value.rules == {"coverage_window.warmup_bounds"}


def test_calendar_covers_history_older_than_the_library_default_bounds():
    """exchange_calendars defaults to ~20 years; the bounds must be requested.

    The research window starts in December 1998, so a clipped calendar would
    understate the expected sessions and silently excuse missing vendor records.
    """
    early = data.build_session_calendar("1998-12-01", "1999-01-31")
    sessions = data.session_index(early)

    # Independently stated NYSE facts for December 1998.
    assert sessions[0] == pd.Timestamp("1998-12-01")
    assert pd.Timestamp("1998-12-25") not in set(sessions)  # Christmas, observed Friday
    assert pd.Timestamp("1999-01-01") not in set(sessions)  # New Year's Day
    assert pd.Timestamp("1999-01-18") not in set(sessions)  # Martin Luther King Jr. Day
    assert data.last_session_of_month(early, 1998, 12) == pd.Timestamp("1998-12-31")
    assert data.first_session_of_month(early, 1999, 1) == pd.Timestamp("1999-01-04")
    # 1998-12-24 was a 13:00 early close.
    assert pd.Timestamp("1998-12-24") in set(data.early_close_sessions(early))


def test_long_research_window_calendar_is_contiguous_from_1998():
    calendar = data.build_session_calendar("1998-12-01", "2026-02-10")
    sessions = data.session_index(calendar)
    assert sessions[0] == pd.Timestamp("1998-12-01")
    assert sessions[-1] >= pd.Timestamp("2026-01-30")
    assert sessions.is_monotonic_increasing
    assert not sessions.has_duplicates
