"""``daily_prices`` contract tests.

Expected outcomes are stated here independently of the validator: each test names
the rule and the exact offending keys that the committed fixture was built to
violate (see ``tests/fixtures/README.md``), rather than recomputing them with the
implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from strata import data

# Independently stated fixture facts.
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
FIXTURE_TICKERS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "SPY")


@pytest.fixture
def window() -> data.CoverageWindow:
    return data.CoverageWindow(
        required_start=pd.Timestamp(FIXTURE_SESSIONS[0]),
        required_end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
        warmup_end=pd.Timestamp(WARMUP_SESSIONS[-1]),
    )


@pytest.fixture
def strict_window() -> data.CoverageWindow:
    """The same span with no declared warm-up: every session is required."""
    return data.CoverageWindow(
        required_start=pd.Timestamp(FIXTURE_SESSIONS[0]),
        required_end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
    )


def _validate(frame, calendar, window, **kwargs):
    return data.validate_daily_prices(frame, calendar=calendar, window=window, **kwargs)


# --- valid input ----------------------------------------------------------


def test_valid_fixture_has_the_expected_shape(price_fixture):
    frame = price_fixture("daily_prices_valid.csv")
    assert len(frame) == len(FIXTURE_TICKERS) * len(FIXTURE_SESSIONS) == 90
    assert sorted(set(frame["ticker"])) == sorted(FIXTURE_TICKERS)
    assert [d.strftime("%Y-%m-%d") for d in sorted(set(frame["session_date"]))] == list(
        FIXTURE_SESSIONS
    )


def test_valid_table_passes_without_modification(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    before = frame.copy(deep=True)

    result = _validate(frame, calendar, window)

    assert result.table is frame
    pd.testing.assert_frame_equal(frame, before)
    assert result.snapshot_id == "synthetic-str003-prices"
    assert result.warmup_gaps.empty
    assert [d.strftime("%Y-%m-%d") for d in result.required_sessions] == list(REQUIRED_SESSIONS)
    assert [d.strftime("%Y-%m-%d") for d in result.warmup_sessions] == list(WARMUP_SESSIONS)


def test_validation_is_deterministic(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    first = _validate(frame, calendar, window)
    second = _validate(frame, calendar, window)
    pd.testing.assert_frame_equal(first.table, second.table)
    pd.testing.assert_frame_equal(first.warmup_gaps, second.warmup_gaps)
    assert list(first.required_sessions) == list(second.required_sessions)


def test_corporate_action_metadata_is_preserved(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    result = _validate(frame, calendar, window)
    table = result.table
    dividend = table.loc[
        (table["ticker"] == "XLB") & (table["session_date"] == pd.Timestamp("2009-12-23")),
        "dividend",
    ]
    split = table.loc[
        (table["ticker"] == "XLE") & (table["session_date"] == pd.Timestamp("2010-01-04")),
        "split_ratio",
    ]
    assert dividend.tolist() == [0.42]
    assert split.tolist() == [2.0]
    # 0.0 is the provider convention for "no action", and it is accepted as-is.
    assert (table["dividend"] == 0.0).sum() == 89
    assert (table["split_ratio"] == 0.0).sum() == 89


def test_extra_history_outside_the_window_is_permitted(price_fixture, calendar, window):
    """A snapshot legitimately holds sessions before the declared window."""
    frame = price_fixture("daily_prices_valid.csv")
    earlier = frame[frame["session_date"] == pd.Timestamp("2009-12-22")].copy()
    earlier["session_date"] = pd.Timestamp("2009-12-21")
    extended = pd.concat([earlier, frame], ignore_index=True)

    result = _validate(extended, calendar, window)

    assert len(result.table) == 100
    assert result.warmup_gaps.empty


# --- duplicate keys -------------------------------------------------------


def test_duplicate_key_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_duplicate_key.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.unique_key"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("XLK|2009-12-29",)


# --- invalid numeric values ----------------------------------------------


def test_invalid_prices_are_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_invalid_prices.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {
        "daily_prices.price_positive",
        "daily_prices.price_finite",
    }
    keys = {rule_keys for v in excinfo.value.violations for rule_keys in v.keys}
    assert keys == {"XLF|2009-12-28", "XLI|2009-12-30", "XLP|2009-12-31"}


def test_infinite_price_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    frame.loc[
        (frame["ticker"] == "XLU") & (frame["session_date"] == pd.Timestamp("2009-12-30")),
        "adjusted_close",
    ] = np.inf
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.price_finite"}
    assert excinfo.value.violations[0].keys == ("XLU|2009-12-30",)


def test_invalid_corporate_action_metadata_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_invalid_actions.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {
        "daily_prices.corporate_action_nonnegative",
        "daily_prices.corporate_action_finite",
    }
    keys = {key for v in excinfo.value.violations for key in v.keys}
    assert keys == {"XLB|2009-12-23", "XLE|2010-01-04"}


# --- coverage -------------------------------------------------------------


def test_missing_required_session_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_missing_required_session.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.required_session_coverage"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("XLE|2009-12-29",)


def test_missing_expected_ticker_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_missing_ticker.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.expected_ticker_coverage"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("XLY",)


def test_unexpected_ticker_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    extra = frame[frame["ticker"] == "XLB"].copy()
    extra["ticker"] = "XLRE"
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(pd.concat([frame, extra], ignore_index=True), calendar, window)
    assert excinfo.value.rules == {"daily_prices.unexpected_ticker"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("XLRE",)


def test_a_session_missing_for_every_ticker_is_not_treated_as_a_holiday(
    price_fixture, calendar, window
):
    """Expected sessions come from the pinned calendar, never from the vendor rows."""
    frame = price_fixture("daily_prices_valid.csv")
    pruned = frame[frame["session_date"] != pd.Timestamp("2009-12-29")].reset_index(drop=True)
    assert len(pruned) == 80

    with pytest.raises(data.DataContractError) as excinfo:
        _validate(pruned, calendar, window)

    assert excinfo.value.rules == {"daily_prices.required_session_coverage"}
    (violation,) = excinfo.value.violations
    assert set(violation.keys) == {f"{ticker}|2009-12-29" for ticker in FIXTURE_TICKERS}


def test_observation_on_a_market_holiday_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_holiday_row.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.non_session_observation"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("2009-12-25",)


def test_observation_outside_the_pinned_calendar_range_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    stray = frame[frame["session_date"] == pd.Timestamp("2009-12-22")].copy()
    stray["session_date"] = pd.Timestamp("2010-03-01")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(pd.concat([frame, stray], ignore_index=True), calendar, window)
    assert excinfo.value.rules == {"daily_prices.calendar_range"}


# --- declared warm-up versus required coverage ---------------------------


def test_declared_warmup_gap_is_reported_not_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_warmup_gap.csv")
    assert len(frame) == 88

    result = _validate(frame, calendar, window)

    gaps = [
        (ticker, session.strftime("%Y-%m-%d"))
        for ticker, session in result.warmup_gaps.itertuples(index=False, name=None)
    ]
    assert gaps == [("XLB", "2009-12-22"), ("XLB", "2009-12-23")]
    assert len(result.table) == 88  # nothing was imputed to close the gap


def test_the_same_gap_is_rejected_when_no_warmup_is_declared(
    price_fixture, calendar, strict_window
):
    frame = price_fixture("daily_prices_warmup_gap.csv")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, strict_window)
    assert excinfo.value.rules == {"daily_prices.required_session_coverage"}
    (violation,) = excinfo.value.violations
    assert set(violation.keys) == {"XLB|2009-12-22", "XLB|2009-12-23"}


def test_a_gap_after_the_warmup_boundary_is_still_rejected(price_fixture, calendar, window):
    """The warm-up exemption stops exactly at the declared boundary."""
    frame = price_fixture("daily_prices_valid.csv")
    pruned = frame[
        ~(
            (frame["ticker"] == "XLB")
            & frame["session_date"].isin([pd.Timestamp("2009-12-23"), pd.Timestamp("2009-12-24")])
        )
    ].reset_index(drop=True)

    with pytest.raises(data.DataContractError) as excinfo:
        _validate(pruned, calendar, window)

    assert excinfo.value.rules == {"daily_prices.required_session_coverage"}
    (violation,) = excinfo.value.violations
    assert violation.keys == ("XLB|2009-12-24",)


# --- schema and timestamp contracts --------------------------------------


def test_missing_required_column_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv").drop(columns=["adjusted_close"])
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.required_columns"}
    assert excinfo.value.violations[0].keys == ("adjusted_close",)


def test_timezone_aware_session_date_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    frame["session_date"] = frame["session_date"].dt.tz_localize("America/New_York")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.session_date_naive"}


def test_string_session_date_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    frame["session_date"] = frame["session_date"].dt.strftime("%Y-%m-%d").astype(object)
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.column_dtype"}


def test_intraday_session_date_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    frame["session_date"] = pd.to_datetime(frame["session_date"].dt.strftime("%Y-%m-%d 16:00:00"))
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.session_date_normalized"}


def test_integer_price_dtype_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    frame["raw_close"] = frame["raw_close"].round().astype("int64")
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.column_dtype"}


def test_blank_snapshot_id_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    frame.loc[0, "snapshot_id"] = "  "
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.identifier_value"}


def test_mixed_snapshot_id_is_rejected(price_fixture, calendar, window):
    frame = price_fixture("daily_prices_valid.csv")
    frame.loc[0, "snapshot_id"] = "synthetic-str003-prices-v2"
    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)
    assert excinfo.value.rules == {"daily_prices.snapshot_id_single_valued"}


def test_independent_violations_are_reported_together(price_fixture, calendar, window):
    """One pass reports every violated rule, so a fix list is actionable at once."""
    frame = price_fixture("daily_prices_valid.csv")
    duplicate = frame[
        (frame["ticker"] == "XLK") & (frame["session_date"] == pd.Timestamp("2009-12-29"))
    ]
    frame = pd.concat([frame, duplicate], ignore_index=True)
    frame.loc[
        (frame["ticker"] == "XLV") & (frame["session_date"] == pd.Timestamp("2009-12-30")),
        "raw_close",
    ] = -1.0

    with pytest.raises(data.DataContractError) as excinfo:
        _validate(frame, calendar, window)

    assert excinfo.value.rules == {
        "daily_prices.unique_key",
        "daily_prices.price_positive",
    }


def test_expected_tickers_are_the_universe_plus_the_benchmark():
    assert data.UNIVERSE == ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
    assert data.BENCHMARK == "SPY"
    assert data.EXPECTED_PRICE_TICKERS == (*data.UNIVERSE, "SPY")
    assert len(data.EXPECTED_PRICE_TICKERS) == 10


def test_a_narrower_expected_universe_can_be_declared(price_fixture, calendar, window):
    """Expected coverage is declared per call; it is never inferred from the data."""
    frame = price_fixture("daily_prices_valid.csv")
    subset = frame[frame["ticker"].isin(["XLB", "XLE"])].reset_index(drop=True)
    result = _validate(subset, calendar, window, expected_tickers=("XLB", "XLE"))
    assert len(result.table) == 18
