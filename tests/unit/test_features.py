"""STR-005 feature formula tests.

Expected values are derived by hand from the fixture construction, not recomputed
with the implementation. Three purpose-built synthetic paths isolate the three
feature families:

* **monthly ladder** — the close is constant within a calendar month and doubles at
  each month boundary, so ``P[t-k] = base * 2 ** (i - k)`` and every monthly ratio is
  an exact power of two. An off-by-one month is therefore unmistakable: 11 intervals
  give 2047, 10 would give 1023 and 12 would give 4095.
* **single step** — the close is flat and steps once by a ratio ``1 + c``, so exactly
  one of the 63 daily returns is non-zero. With 62 zero returns and one equal to
  ``c``, the sum of squared deviations is ``c**2 * 62 / 63``, so the ddof=1 sample
  variance is ``c**2 / 63`` and the annualized volatility is
  ``c / sqrt(63) * sqrt(252) = 2 * c`` exactly, because ``252 / 63 == 4``.
* **single spike** — the close is flat with one one-session peak, so the trailing high
  is the peak and ``distance_high_252`` is ``base / peak - 1`` exactly.

All offline and deterministic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import monthly_ladder_close, spike_close, step_close, synthetic_prices

from strata import data, features

# Independently stated boundary facts for the January 2010 decision, taken from
# docs/research_protocol.md rather than from the calendar code.
ENTRY_MONTH = pd.Timestamp("2010-01-01")
SIGNAL_SESSION = pd.Timestamp("2009-12-31")
ENTRY_SESSION = pd.Timestamp("2010-01-04")
EXIT_SESSION = pd.Timestamp("2010-02-01")

# Positions within the fixture calendar, confirmed independently below.
SIGNAL_POSITION = 292
OLDEST_HIGH_SESSION = pd.Timestamp("2009-01-02")  # 252nd close back, inclusive
FIRST_EXCLUDED_HIGH_SESSION = pd.Timestamp("2008-12-31")  # 253rd back, excluded
OLDEST_VOLATILITY_RETURN_SESSION = pd.Timestamp("2009-10-02")  # 63rd return back


@pytest.fixture
def ladder_prices(feature_calendar):
    return synthetic_prices(
        feature_calendar, tickers=data.UNIVERSE, close_fn=monthly_ladder_close()
    )


def _single(frame, column):
    assert len(frame) == 1
    return float(frame[column].iloc[0])


def _features(prices, calendar, ticker="XLB", entry_month=ENTRY_MONTH):
    return features.build_features(
        prices, calendar=calendar, entry_months=[entry_month], tickers=[ticker]
    )


# --- fixture self-checks --------------------------------------------------


def test_the_fixture_calendar_supports_january_2010_warmup(feature_calendar):
    sessions = data.session_index(feature_calendar)
    position = {session: index for index, session in enumerate(sessions)}

    assert position[SIGNAL_SESSION] == SIGNAL_POSITION
    # Enough history for the deepest daily window and the twelfth monthly anchor.
    assert SIGNAL_POSITION + 1 >= features.HIGH_LOOKBACK_CLOSES
    assert sessions[SIGNAL_POSITION - features.HIGH_LOOKBACK_CLOSES + 1] == (OLDEST_HIGH_SESSION)
    assert sessions[SIGNAL_POSITION - features.HIGH_LOOKBACK_CLOSES] == (
        FIRST_EXCLUDED_HIGH_SESSION
    )
    assert sessions[SIGNAL_POSITION - features.VOLATILITY_RETURNS + 1] == (
        OLDEST_VOLATILITY_RETURN_SESSION
    )


def test_declared_window_constants_match_the_protocol():
    assert features.VOLATILITY_RETURNS == 63
    assert features.VOLATILITY_CLOSES == 64  # 63 returns need 64 closes
    assert features.VOLATILITY_DDOF == 1
    assert features.TRADING_DAYS_PER_YEAR == 252
    assert features.HIGH_LOOKBACK_CLOSES == 252
    assert features.MOMENTUM_SKIP_MONTHS == 1
    assert features.FEATURE_NAMES == (
        "mom_12_skip1",
        "mom_6_skip1",
        "return_3m",
        "return_1m",
        "volatility_63",
        "distance_high_252",
    )
    # The annualization factor is exactly 4 under the square root, which is what
    # makes the step-fixture volatility exactly 2c.
    assert features.TRADING_DAYS_PER_YEAR / features.VOLATILITY_RETURNS == 4.0


# --- monthly formulas -----------------------------------------------------


def test_momentum_12_skips_one_month_and_spans_eleven_intervals(ladder_prices, feature_calendar):
    """P[t-1] / P[t-12] - 1 over a doubling ladder is 2**11 - 1 = 2047."""
    value = _single(_features(ladder_prices, feature_calendar), "mom_12_skip1")
    assert value == 2.0**11 - 1
    assert value == 2047.0
    # An unskipped 12-month momentum would be 2**12 - 1, a 10-interval span 2**10 - 1.
    assert value != 2.0**12 - 1
    assert value != 2.0**10 - 1


def test_momentum_6_skips_one_month_and_spans_five_intervals(ladder_prices, feature_calendar):
    """P[t-1] / P[t-6] - 1 over a doubling ladder is 2**5 - 1 = 31."""
    value = _single(_features(ladder_prices, feature_calendar), "mom_6_skip1")
    assert value == 2.0**5 - 1
    assert value == 31.0
    assert value != 2.0**6 - 1


def test_return_3m_spans_three_intervals_from_the_signal_month(ladder_prices, feature_calendar):
    """P[t] / P[t-3] - 1 is 2**3 - 1 = 7: unlike momentum, it is not skipped."""
    value = _single(_features(ladder_prices, feature_calendar), "return_3m")
    assert value == 2.0**3 - 1
    assert value == 7.0


def test_return_1m_spans_one_interval_from_the_signal_month(ladder_prices, feature_calendar):
    value = _single(_features(ladder_prices, feature_calendar), "return_1m")
    assert value == 2.0**1 - 1
    assert value == 1.0


def test_monthly_anchors_are_month_end_sessions_not_calendar_month_ends(
    feature_calendar,
):
    """The anchors are last *exchange sessions*; 2009-11-30 and 2009-06-30 are both
    month ends that happen to be sessions, but 2010-01-31 is a Sunday."""
    assert data.last_session_of_month(feature_calendar, 2009, 12) == SIGNAL_SESSION
    assert data.last_session_of_month(feature_calendar, 2009, 11) == pd.Timestamp("2009-11-30")
    assert data.last_session_of_month(feature_calendar, 2009, 6) == pd.Timestamp("2009-06-30")
    assert data.last_session_of_month(feature_calendar, 2008, 12) == pd.Timestamp("2008-12-31")
    assert data.last_session_of_month(feature_calendar, 2010, 1) == pd.Timestamp("2010-01-29")


def test_a_different_signal_month_shifts_every_anchor(ladder_prices, feature_calendar):
    """The February cohort reads one month later, so the ratios are unchanged but the
    anchors move: a constant ladder makes the invariance the point."""
    january = _features(ladder_prices, feature_calendar, entry_month="2010-01-01")
    february = _features(ladder_prices, feature_calendar, entry_month="2010-02-01")

    assert float(february["mom_12_skip1"].iloc[0]) == 2047.0
    assert january["signal_session"].iloc[0] == SIGNAL_SESSION
    assert february["signal_session"].iloc[0] == pd.Timestamp("2010-01-29")


# --- volatility -----------------------------------------------------------


@pytest.mark.parametrize("step", [0.05, 0.02, -0.04])
def test_volatility_uses_63_returns_with_ddof_one(feature_calendar, step):
    """One non-zero return among 63 gives an annualized volatility of exactly 2|c|."""
    prices = synthetic_prices(
        feature_calendar,
        tickers=["XLB"],
        close_fn=step_close("2009-11-02", 1.0 + step),
    )
    value = _single(_features(prices, feature_calendar), "volatility_63")
    assert value == pytest.approx(2 * abs(step), rel=1e-9)

    # A population standard deviation would give c * sqrt(62 * 252) / 63 instead,
    # which differs in the third decimal: the ddof is pinned, not incidental.
    population = abs(step) * np.sqrt(62 * 252) / 63
    assert value != pytest.approx(population, rel=1e-6)


def test_the_oldest_of_the_63_returns_is_included(feature_calendar):
    """A step on the 63rd return back is inside the window."""
    prices = synthetic_prices(
        feature_calendar,
        tickers=["XLB"],
        close_fn=step_close(OLDEST_VOLATILITY_RETURN_SESSION.strftime("%Y-%m-%d"), 1.05),
    )
    assert _single(_features(prices, feature_calendar), "volatility_63") == pytest.approx(
        0.10, rel=1e-9
    )


def test_a_return_just_outside_the_63_is_excluded(feature_calendar):
    """A step one session earlier leaves all 63 returns zero, so volatility is zero.

    This pins the window at exactly 63 returns drawn from 64 closes: the step's own
    close becomes the oldest close used, contributing no return.
    """
    sessions = data.session_index(feature_calendar)
    just_outside = sessions[SIGNAL_POSITION - features.VOLATILITY_RETURNS]
    prices = synthetic_prices(
        feature_calendar,
        tickers=["XLB"],
        close_fn=step_close(just_outside.strftime("%Y-%m-%d"), 1.05),
    )
    assert _single(_features(prices, feature_calendar), "volatility_63") == 0.0


def test_a_constant_price_has_zero_volatility(feature_calendar):
    prices = synthetic_prices(feature_calendar, tickers=["XLB"], close_fn=lambda t, s, i: 50.0)
    assert _single(_features(prices, feature_calendar), "volatility_63") == 0.0


# --- trailing high --------------------------------------------------------


def test_distance_high_uses_the_252_close_window_inclusive_of_the_current_close(
    feature_calendar,
):
    prices = synthetic_prices(
        feature_calendar,
        tickers=["XLB"],
        close_fn=spike_close(OLDEST_HIGH_SESSION.strftime("%Y-%m-%d"), 125.0),
    )
    # 100 / 125 - 1 = -0.2, derived from the fixture levels alone.
    assert _single(_features(prices, feature_calendar), "distance_high_252") == (
        pytest.approx(-0.20, rel=1e-12)
    )


def test_a_peak_just_outside_the_252_window_is_excluded(feature_calendar):
    prices = synthetic_prices(
        feature_calendar,
        tickers=["XLB"],
        close_fn=spike_close(FIRST_EXCLUDED_HIGH_SESSION.strftime("%Y-%m-%d"), 125.0),
    )
    # The window no longer sees the peak, so the flat close is its own maximum.
    assert _single(_features(prices, feature_calendar), "distance_high_252") == 0.0


def test_the_current_close_counts_toward_its_own_high(feature_calendar):
    """A peak on the signal session itself gives a distance of exactly zero."""
    prices = synthetic_prices(
        feature_calendar,
        tickers=["XLB"],
        close_fn=spike_close(SIGNAL_SESSION.strftime("%Y-%m-%d"), 125.0),
    )
    assert _single(_features(prices, feature_calendar), "distance_high_252") == 0.0


def test_a_monotonically_rising_price_sits_at_its_high(ladder_prices, feature_calendar):
    assert _single(_features(ladder_prices, feature_calendar), "distance_high_252") == 0.0


# --- schema, keys, and boundaries ----------------------------------------


def test_feature_table_schema_and_keys(ladder_prices, feature_calendar):
    frame = features.build_features(
        ladder_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    assert list(frame.columns) == list(features.FEATURES_COLUMNS)
    assert len(frame) == len(data.UNIVERSE)
    assert not frame.duplicated(subset=list(features.FEATURES_KEY)).any()
    assert sorted(frame["ticker"]) == sorted(data.UNIVERSE)

    assert frame["entry_month"].dtype == data.SESSION_DATE_DTYPE
    assert frame["signal_month"].dtype == data.SESSION_DATE_DTYPE
    assert str(frame["feature_asof"].dtype.tz) == "UTC"
    assert str(frame["execution_at"].dtype.tz) == "UTC"
    for name in features.FEATURE_NAMES:
        assert frame[name].dtype == "float64"
        assert np.isfinite(frame[name]).all()


def test_feature_rows_carry_the_january_2010_boundaries(ladder_prices, feature_calendar):
    frame = features.build_features(
        ladder_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    row = frame.iloc[0]
    assert row["signal_month"] == pd.Timestamp("2009-12-01")
    assert row["signal_session"] == SIGNAL_SESSION
    assert row["entry_session"] == ENTRY_SESSION
    assert row["feature_asof"] == pd.Timestamp("2009-12-31 23:00", tz="UTC")
    assert row["execution_at"] == pd.Timestamp("2010-01-04 21:00", tz="UTC")
    local = row["feature_asof"].tz_convert(data.EXCHANGE_TIMEZONE)
    assert local.strftime("%Y-%m-%d %H:%M") == "2009-12-31 18:00"


def test_the_cutoff_agrees_with_the_shared_calendar_helper(feature_calendar):
    """features.py and data.py must not drift on the 18:00 boundary."""
    timing = features.decision_timing(feature_calendar, ENTRY_MONTH)
    assert timing.feature_asof == data.feature_cutoff_at(SIGNAL_SESSION).tz_convert("UTC")
    assert features.AVAILABILITY_LOCAL_TIME == data.FEATURE_CUTOFF_LOCAL_TIME


def test_several_entry_months_are_keyed_independently(ladder_prices, feature_calendar):
    months = features.entry_month_range("2010-01-01", "2010-03-01")
    frame = features.build_features(ladder_prices, calendar=feature_calendar, entry_months=months)
    assert len(frame) == len(months) * len(data.UNIVERSE)
    assert not frame.duplicated(subset=list(features.FEATURES_KEY)).any()
    assert sorted(frame["entry_month"].unique()) == sorted(pd.Timestamp(m) for m in months)


def test_spy_is_not_a_default_feature_ticker(ladder_prices, feature_calendar):
    frame = features.build_features(
        ladder_prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH]
    )
    assert "SPY" not in set(frame["ticker"])
    assert data.BENCHMARK not in set(features.FEATURES_COLUMNS)


# --- insufficient history ------------------------------------------------


def test_a_ticker_listed_too_late_fails_on_its_missing_monthly_anchor(feature_calendar):
    """The realistic warm-up failure: no history reaches back twelve months."""
    late = data.build_session_calendar("2009-06-01", "2010-04-30")
    prices = synthetic_prices(late, tickers=["XLB"], close_fn=monthly_ladder_close())
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            prices, calendar=feature_calendar, entry_months=[ENTRY_MONTH], tickers=["XLB"]
        )
    assert excinfo.value.rules == {"features.missing_session_observation"}
    assert "XLB|2008-12-31" in str(excinfo.value)


def test_insufficient_daily_history_is_rejected(ladder_prices, feature_calendar):
    """Monthly anchors alone are not enough: the daily windows need their closes.

    Keeping only the twelve month-end anchor sessions satisfies every monthly
    lookup, so this isolates the daily-history rule from the monthly one.
    """
    anchors = {
        data.last_session_of_month(feature_calendar, month.year, month.month)
        for month in pd.date_range("2008-11-01", "2010-01-01", freq="MS")
    }
    sparse = ladder_prices[
        (ladder_prices["ticker"] == "XLB") & ladder_prices["session_date"].isin(anchors)
    ].reset_index(drop=True)
    assert len(sparse) < features.VOLATILITY_CLOSES

    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            sparse, calendar=feature_calendar, entry_months=[ENTRY_MONTH], tickers=["XLB"]
        )
    assert excinfo.value.rules == {"features.insufficient_daily_history"}
    assert "64 closes" in str(excinfo.value)


def test_a_gap_inside_the_daily_window_is_rejected_not_stretched(ladder_prices, feature_calendar):
    """A missing session must fail rather than silently widen the window."""
    pruned = ladder_prices[
        ~(
            (ladder_prices["ticker"] == "XLB")
            & (ladder_prices["session_date"] == pd.Timestamp("2009-11-02"))
        )
    ].reset_index(drop=True)
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            pruned, calendar=feature_calendar, entry_months=[ENTRY_MONTH], tickers=["XLB"]
        )
    assert excinfo.value.rules == {"features.incomplete_daily_window"}
    assert "2009-11-02" in str(excinfo.value)


def test_a_missing_monthly_anchor_is_rejected(ladder_prices, feature_calendar):
    pruned = ladder_prices[
        ~(
            (ladder_prices["ticker"] == "XLB")
            & (ladder_prices["session_date"] == pd.Timestamp("2008-12-31"))
        )
    ].reset_index(drop=True)
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            pruned, calendar=feature_calendar, entry_months=[ENTRY_MONTH], tickers=["XLB"]
        )
    assert excinfo.value.rules == {"features.missing_session_observation"}
    assert "XLB|2008-12-31" in str(excinfo.value)


def test_a_calendar_too_short_for_the_monthly_anchors_is_rejected(ladder_prices):
    short = data.build_session_calendar("2009-06-01", "2010-04-30")
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            ladder_prices, calendar=short, entry_months=[ENTRY_MONTH], tickers=["XLB"]
        )
    assert excinfo.value.rules == {"calendar.month_coverage"}


def test_an_unknown_ticker_is_rejected(ladder_prices, feature_calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            ladder_prices,
            calendar=feature_calendar,
            entry_months=[ENTRY_MONTH],
            tickers=["XLRE"],
        )
    assert excinfo.value.rules == {"features.missing_ticker"}


# --- keys and invalid inputs ---------------------------------------------


def test_duplicate_entry_months_are_rejected(ladder_prices, feature_calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            ladder_prices,
            calendar=feature_calendar,
            entry_months=[ENTRY_MONTH, ENTRY_MONTH],
        )
    assert excinfo.value.rules == {"features.duplicate_key"}


def test_duplicate_price_observations_are_rejected(ladder_prices, feature_calendar):
    duplicated = pd.concat([ladder_prices, ladder_prices.iloc[[0]]], ignore_index=True)
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            duplicated,
            calendar=feature_calendar,
            entry_months=[ENTRY_MONTH],
            tickers=[str(ladder_prices["ticker"].iloc[0])],
        )
    assert excinfo.value.rules == {"features.duplicate_key"}


def test_no_entry_months_is_rejected(ladder_prices, feature_calendar):
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(ladder_prices, calendar=feature_calendar, entry_months=[])
    assert excinfo.value.rules == {"features.no_entry_months"}


def test_a_timezone_aware_month_label_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        features.month_label(pd.Timestamp("2010-01-01", tz="UTC"))
    assert excinfo.value.rules == {"month_label.month_label_naive"}


def test_an_inverted_month_range_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        features.entry_month_range("2010-03-01", "2010-01-01")
    assert excinfo.value.rules == {"entry_month_range.month_order"}


def test_month_labels_normalize_to_the_first_of_the_month():
    assert features.month_label("2010-01-29") == pd.Timestamp("2010-01-01")
    assert features.shift_months("2010-01-15", -1) == pd.Timestamp("2009-12-01")
    assert features.shift_months("2010-01-15", -12) == pd.Timestamp("2009-01-01")
    assert features.shift_months("2010-12-01", 1) == pd.Timestamp("2011-01-01")
    assert features.shift_months("2010-01-01", -13) == pd.Timestamp("2008-12-01")


def test_a_price_table_with_the_wrong_schema_is_rejected(feature_calendar, ladder_prices):
    broken = ladder_prices.drop(columns=["adjusted_close"])
    with pytest.raises(data.DataContractError) as excinfo:
        features.build_features(
            broken, calendar=feature_calendar, entry_months=[ENTRY_MONTH], tickers=["XLB"]
        )
    assert excinfo.value.rules == {"daily_prices.required_columns"}
