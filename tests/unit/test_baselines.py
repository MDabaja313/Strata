"""STR-008 momentum and benchmark baseline tests.

Every expectation is derived independently of the implementation: from the closed
forms in ``docs/portfolio_accounting.md``, from stated score vectors whose ranking is
read off by eye, or from the rebalance equation solved by hand for a sign pattern this
file states and then checks for self-consistency. Nothing here calls the engine twice
and compares it with itself.

The recurring constants are the protocol's: 100,000 of initial cash, a 10 bps primary
fee, and the four predefined cost scenarios. Every price is synthetic. No real market
data is read, no performance figure is computed, and the reserved 2018-2025 holdout is
never evaluated -- the one fixture that uses dates in that window prices them
synthetically, purely to show that an independently started portfolio begins in cash.

All offline and deterministic.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext

import numpy as np
import pandas as pd
import pytest
from conftest import (
    descending_scores,
    flat_close,
    momentum_feature_table,
    stepped_close,
    synthetic_prices,
)

from strata import data, features, portfolio, splits
from strata.data import DataContractError

getcontext().prec = 60

C = portfolio.PRIMARY_COST_RATE  # 0.0010
V0 = portfolio.DEFAULT_INITIAL_CASH  # 100,000
UNIVERSE = data.UNIVERSE
ALL_TICKERS = (*UNIVERSE, data.BENCHMARK)

# The four-month synthetic run window every ledger test below shares: January through
# April 2010 entries, with the terminal exit at the first May 2010 session.
RUN_MONTHS = features.entry_month_range("2010-01-01", "2010-04-01")

# --- independently stated contract arithmetic -----------------------------

# Fixture A, for nine and for three holdings: the entry equation is V_plus = V0/(1+c).
ENTRY_NAV = V0 / 1.001  # 99,900.099900
ENTRY_NINTH = ENTRY_NAV / 9  # 11,100.011100
ENTRY_THIRD = ENTRY_NAV / 3  # 33,300.033300
ENTRY_FEE = C * ENTRY_NAV  # 99.900100

# Fixture C: selling one set entirely and buying a disjoint one gives
# V_plus = V_minus (1 - c) / (1 + c), with both legs paying the fee.
REPLACEMENT_RATIO = (1 - C) / (1 + C)

# Fixture D: a flat-price round trip keeps (1 - c)/(1 + c) of initial wealth.
ROUND_TRIP_CASH = V0 * (1 - C) / (1 + C)  # 99,800.199800

# Fixture E: a +10% path to the terminal exit.
GAIN_EXIT_CASH = ENTRY_NAV * 1.10 * (1 - C)
GAIN_INTERVAL_RETURN = 1.10 * (1 - C) / (1 + C) - 1  # 0.097802197802

# The equal-weight drift fixture. From nine equal holdings of ENTRY_NINTH, four ETFs
# gain 25% and five lose 10%, so the pre-trade vector is (1.25u, 0.9u) and
# V_minus = u * (4*1.25 + 5*0.9) = 9.5u. Writing the absolute-trade sum out for the
# stated pattern -- the four risers sell, the five fallers buy --
#
#   V + c * [ (5*w*V - 4.5u) + (5u - 4*w*V) ] = V_minus,   w = 1/9
#
# collapses to V (1 + c/9) = V_minus - 0.5 c u, hence the closed form below. The
# pattern is self-consistent because 0.9u < V/9 < 1.25u for every scenario rate, which
# the test asserts rather than assumes.
DRIFT_UP = 1.25
DRIFT_DOWN = 0.90
DRIFT_RATIOS = {
    ticker: (DRIFT_UP if ticker in ("XLB", "XLE", "XLF", "XLI") else DRIFT_DOWN)
    for ticker in UNIVERSE
}


def drift_fixture(cost: float) -> dict[str, float]:
    """The equal-weight drift boundary, solved from the contract by hand at one rate."""
    entry = V0 / (1 + cost)
    unit = entry / 9
    pre_nav = 9.5 * unit
    post_nav = (pre_nav - 0.5 * cost * unit) / (1 + cost / 9)
    target = post_nav / 9
    sells = 4 * (DRIFT_UP * unit - target)
    buys = 5 * (target - DRIFT_DOWN * unit)
    return {
        "entry_nav": entry,
        "unit": unit,
        "pre_nav": pre_nav,
        "post_nav": post_nav,
        "target": target,
        "risen": DRIFT_UP * unit,
        "fallen": DRIFT_DOWN * unit,
        "notional": buys + sells,
        "fee": cost * (buys + sells),
        "final_cash": post_nav * (1 - cost),
    }


def close_to(expected: float, scale: float | None = None) -> float:
    """The contract's conservation tolerance at the quantity's own scale."""
    return portfolio.tolerance(abs(expected) if scale is None else abs(scale))


# --- fixtures -------------------------------------------------------------


@pytest.fixture
def scores_ascending_then_reversed() -> dict[str, dict[str, float]]:
    """Strict ranking in alphabetical order, then reversed, then two tied months."""
    tied = dict.fromkeys(UNIVERSE, 0.05)
    return {
        "2010-01": descending_scores(list(UNIVERSE)),
        "2010-02": descending_scores(list(reversed(UNIVERSE))),
        "2010-03": tied,
        "2010-04": tied,
    }


@pytest.fixture
def momentum_features(portfolio_calendar, scores_ascending_then_reversed) -> pd.DataFrame:
    return momentum_feature_table(portfolio_calendar, scores_ascending_then_reversed)


@pytest.fixture
def flat_prices(portfolio_calendar) -> pd.DataFrame:
    return synthetic_prices(portfolio_calendar, tickers=ALL_TICKERS, close_fn=flat_close(100.0))


@pytest.fixture
def drift_prices(portfolio_calendar) -> pd.DataFrame:
    """Flat until the February boundary, then four risers and five fallers."""
    return synthetic_prices(
        portfolio_calendar,
        tickers=ALL_TICKERS,
        close_fn=stepped_close("2010-02-01", DRIFT_RATIOS),
    )


@pytest.fixture
def momentum(momentum_features, portfolio_calendar) -> portfolio.BaselinePlan:
    return portfolio.momentum_plan(
        momentum_features, calendar=portfolio_calendar, entry_months=RUN_MONTHS
    )


@pytest.fixture
def equal_weight(portfolio_calendar) -> portfolio.BaselinePlan:
    return portfolio.equal_weight_plan(calendar=portfolio_calendar, entry_months=RUN_MONTHS)


@pytest.fixture
def spy(portfolio_calendar) -> portfolio.BaselinePlan:
    return portfolio.spy_plan(calendar=portfolio_calendar, entry_months=RUN_MONTHS)


def selected_tickers(targets: pd.DataFrame, month: str) -> list[str]:
    """The tickers holding a positive target weight in one month, in ticker order."""
    rows = targets.loc[targets["entry_month"] == pd.Timestamp(f"{month}-01")]
    return sorted(rows.loc[rows["weight"] > 0.0, "ticker"])


# =========================================================================
# 1. Momentum top-three ranking
# =========================================================================


def test_a_known_score_vector_selects_exactly_the_expected_three(
    momentum_features, portfolio_calendar
):
    """The three highest mom_12_skip1 scores are held at one third each."""
    targets = portfolio.momentum_targets(momentum_features, calendar=portfolio_calendar)

    # January's scores descend alphabetically from XLB, so the first three win.
    assert selected_tickers(targets, "2010-01") == ["XLB", "XLE", "XLF"]
    # February's reverse them, so the last three do.
    assert selected_tickers(targets, "2010-02") == ["XLU", "XLV", "XLY"]

    january = targets.loc[targets["entry_month"] == pd.Timestamp("2010-01-01")]
    assert len(january) == len(UNIVERSE)
    held = january.loc[january["weight"] > 0.0, "weight"].to_list()
    assert held == [1 / 3, 1 / 3, 1 / 3]
    assert january.loc[january["weight"] == 0.0, "ticker"].to_list() == [
        "XLI",
        "XLK",
        "XLP",
        "XLU",
        "XLV",
        "XLY",
    ]


def test_every_month_states_all_nine_candidates_including_the_zero_weights(
    momentum_features, portfolio_calendar
):
    """A target table is a full cross-section, not only the holdings."""
    targets = portfolio.momentum_targets(momentum_features, calendar=portfolio_calendar)
    counts = targets.groupby("entry_month")["ticker"].count()
    assert counts.to_list() == [len(UNIVERSE)] * 4
    for month in counts.index:
        rows = targets.loc[targets["entry_month"] == month]
        assert sorted(rows["ticker"]) == sorted(UNIVERSE)
        assert (rows["weight"] >= 0.0).all()


def test_exact_ties_are_broken_by_ascending_ticker(portfolio_calendar):
    """With every score equal, the three alphabetically first ETFs are held."""
    tied = momentum_feature_table(portfolio_calendar, {"2010-01": dict.fromkeys(UNIVERSE, 0.05)})
    assert selected_tickers(
        portfolio.momentum_targets(tied, calendar=portfolio_calendar), "2010-01"
    ) == ["XLB", "XLE", "XLF"]


def test_a_tie_at_the_selection_boundary_is_broken_by_ascending_ticker(portfolio_calendar):
    """Three ETFs tie for the last two places; the two earlier tickers take them."""
    scores = dict.fromkeys(UNIVERSE, 0.01)
    scores["XLK"] = 0.50  # the outright winner
    for ticker in ("XLY", "XLE", "XLU"):
        scores[ticker] = 0.20  # a three-way tie for ranks two, three and four
    table = momentum_feature_table(portfolio_calendar, {"2010-01": scores})
    ranking = portfolio.rank_cross_section(
        portfolio.momentum_scores(table, calendar=portfolio_calendar),
        strategy_id=portfolio.STRATEGY_MOMENTUM,
    )
    assert ranking["ticker"].to_list()[:4] == ["XLK", "XLE", "XLU", "XLY"]
    assert selected_tickers(portfolio.targets_from_ranking(ranking), "2010-01") == [
        "XLE",
        "XLK",
        "XLU",
    ]


def test_a_score_change_changes_the_holdings(momentum_features, portfolio_calendar):
    """Reversing the score order replaces the whole portfolio, by name."""
    targets = portfolio.momentum_targets(momentum_features, calendar=portfolio_calendar)
    january = set(selected_tickers(targets, "2010-01"))
    february = set(selected_tickers(targets, "2010-02"))
    assert january.isdisjoint(february)
    # March's tie returns to the alphabetical three, so the change is not sticky.
    assert selected_tickers(targets, "2010-03") == ["XLB", "XLE", "XLF"]


def test_row_order_cannot_change_the_selection(momentum_features, portfolio_calendar):
    """The sort key is (-score, ticker) alone, so the input's order is irrelevant."""
    shuffled = momentum_features.sample(frac=1.0, random_state=7).reset_index(drop=True)
    assert not shuffled.equals(momentum_features)
    expected = portfolio.momentum_targets(momentum_features, calendar=portfolio_calendar)
    pd.testing.assert_frame_equal(
        portfolio.momentum_targets(shuffled, calendar=portfolio_calendar), expected
    )


def test_a_missing_score_fails_explicitly(momentum_features, portfolio_calendar):
    """Eight scores are not a cohort: the month is refused, not ranked short."""
    short = momentum_features.loc[momentum_features["ticker"] != "XLK"]
    with pytest.raises(DataContractError, match="incomplete_cohort"):
        portfolio.momentum_targets(short, calendar=portfolio_calendar)


def test_a_duplicate_score_fails_explicitly(momentum_features, portfolio_calendar):
    """A repeated ticker would weight one ETF twice; it is refused."""
    doubled = pd.concat(
        [momentum_features, momentum_features.loc[momentum_features["ticker"] == "XLK"].head(1)],
        ignore_index=True,
    )
    with pytest.raises(DataContractError, match="incomplete_cohort"):
        portfolio.momentum_targets(doubled, calendar=portfolio_calendar)


def test_an_unknown_ticker_fails_explicitly(momentum_features, portfolio_calendar):
    """The universe is the protocol's exact list; a substitution is refused."""
    substituted = momentum_features.copy()
    substituted.loc[substituted["ticker"] == "XLK", "ticker"] = "XLRE"
    with pytest.raises(DataContractError, match="incomplete_cohort"):
        portfolio.momentum_targets(substituted, calendar=portfolio_calendar)


def test_spy_is_never_a_ranking_candidate(portfolio_calendar):
    """SPY is the benchmark. A tenth candidate is refused by name."""
    scores = {**dict.fromkeys(UNIVERSE, 0.01), data.BENCHMARK: 0.99}
    table = momentum_feature_table(portfolio_calendar, {"2010-01": scores})
    with pytest.raises(DataContractError, match="benchmark_is_not_a_candidate"):
        portfolio.momentum_targets(table, calendar=portfolio_calendar)


def test_a_nonfinite_score_fails_explicitly(momentum_features, portfolio_calendar):
    """A NaN score is an error, never imputed and never ranked."""
    broken = momentum_features.copy()
    broken.loc[broken.index[0], "mom_12_skip1"] = float("nan")
    with pytest.raises(DataContractError, match="nonfinite_mom_12_skip1"):
        portfolio.momentum_targets(broken, calendar=portfolio_calendar)
    infinite = momentum_features.copy()
    infinite.loc[infinite.index[0], "mom_12_skip1"] = float("inf")
    with pytest.raises(DataContractError, match="nonfinite_mom_12_skip1"):
        portfolio.momentum_targets(infinite, calendar=portfolio_calendar)


def test_an_incomplete_decision_month_cannot_be_run(momentum_features, portfolio_calendar):
    """A run whose window needs a month the table lacks is refused."""
    partial = momentum_features.loc[momentum_features["entry_month"] != pd.Timestamp("2010-03-01")]
    with pytest.raises(DataContractError, match="missing_entry_month"):
        portfolio.momentum_plan(partial, calendar=portfolio_calendar, entry_months=RUN_MONTHS)


def test_a_label_or_forward_return_cannot_enter_the_ranking(momentum_features, portfolio_calendar):
    """A features table with labels joined in is refused, not quietly trimmed."""
    labels = pd.DataFrame(
        {
            "ticker": momentum_features["ticker"],
            "entry_month": momentum_features["entry_month"],
            "raw_return": 0.07,
            "relative_label": 0.01,
        }
    )
    joined = momentum_features.merge(labels, on=["ticker", "entry_month"], how="left")
    with pytest.raises(DataContractError, match="future_column_leak"):
        portfolio.momentum_targets(joined, calendar=portfolio_calendar)

    for column in features.FUTURE_DEPENDENT_COLUMNS:
        leaked = momentum_features.copy()
        leaked[column] = momentum_features["execution_at"]
        with pytest.raises(DataContractError, match="future_column_leak"):
            portfolio.momentum_targets(leaked, calendar=portfolio_calendar)


def test_a_cutoff_that_is_not_the_calendars_own_is_refused(momentum_features, portfolio_calendar):
    """A feature_asof after the approved cutoff would rank on unavailable data."""
    late = momentum_features.copy()
    late["feature_asof"] = late["feature_asof"] + pd.Timedelta(hours=1)
    with pytest.raises(DataContractError, match="signal_cutoff_mismatch"):
        portfolio.momentum_plan(late, calendar=portfolio_calendar, entry_months=RUN_MONTHS)

    moved = momentum_features.copy()
    moved["execution_at"] = moved["execution_at"] + pd.Timedelta(hours=1)
    with pytest.raises(DataContractError, match="signal_cutoff_mismatch"):
        portfolio.momentum_plan(moved, calendar=portfolio_calendar, entry_months=RUN_MONTHS)

    shifted = momentum_features.copy()
    shifted["entry_session"] = shifted["entry_session"] + pd.Timedelta(days=7)
    with pytest.raises(DataContractError, match="signal_cutoff_mismatch"):
        portfolio.momentum_plan(shifted, calendar=portfolio_calendar, entry_months=RUN_MONTHS)


def test_a_signal_at_or_after_its_own_execution_is_refused(momentum_features, portfolio_calendar):
    """A score known only at the trade cannot decide that trade."""
    late = momentum_features.copy()
    late["feature_asof"] = late["execution_at"]
    with pytest.raises(DataContractError, match="signal_after_execution"):
        portfolio.momentum_scores(late, calendar=portfolio_calendar)


def test_the_approved_cutoff_is_the_calendars_own_instant(portfolio_calendar):
    """January 2010 ranks on December 31, 2009 at 18:00 New York and trades January 4."""
    timing = features.decision_timing(portfolio_calendar, "2010-01-01")
    assert timing.signal_session == pd.Timestamp("2009-12-31")
    assert timing.feature_asof == pd.Timestamp("2009-12-31 18:00", tz="America/New_York")
    assert timing.entry_session == pd.Timestamp("2010-01-04")
    assert timing.execution_at == pd.Timestamp("2010-01-04 16:00", tz="America/New_York")


def test_momentum_ranks_the_approved_window_and_nothing_else(momentum_features, portfolio_calendar):
    """Only mom_12_skip1 decides. Changing the other five features changes nothing."""
    assert portfolio.MOMENTUM_SCORE_COLUMN == "mom_12_skip1"
    altered = momentum_features.copy()
    for name in features.FEATURE_NAMES:
        if name != portfolio.MOMENTUM_SCORE_COLUMN:
            altered[name] = -99.0
    pd.testing.assert_frame_equal(
        portfolio.momentum_targets(altered, calendar=portfolio_calendar),
        portfolio.momentum_targets(momentum_features, calendar=portfolio_calendar),
    )


def test_the_momentum_score_is_the_feature_as_computed(momentum_features, portfolio_calendar):
    """The score column is read, never recomputed."""
    scores = portfolio.momentum_scores(momentum_features, calendar=portfolio_calendar)
    merged = scores.merge(
        momentum_features[["ticker", "entry_month", "mom_12_skip1"]],
        on=["ticker", "entry_month"],
    )
    assert len(merged) == len(scores)
    assert (merged["score"] == merged["mom_12_skip1"]).all()


# =========================================================================
# 2. Equal-weight nine ETFs
# =========================================================================


def test_nine_weights_sum_to_one_within_the_established_tolerance(equal_weight):
    """Nine float ninths miss one by about 1e-16, three orders inside the gate."""
    for month, group in equal_weight.targets.groupby("entry_month"):
        total = math.fsum(group["weight"])
        assert abs(total - 1.0) <= portfolio.WEIGHT_SUM_TOLERANCE, month
        assert group["weight"].to_list() == [1 / 9] * 9
    assert len(equal_weight.targets) == 9 * len(RUN_MONTHS)


def test_equal_weight_targets_are_restated_every_month(equal_weight):
    """Targets reset monthly: one explicit nine-row instruction per entry month."""
    months = sorted(equal_weight.targets["entry_month"].unique())
    assert [pd.Timestamp(month) for month in months] == list(RUN_MONTHS)
    assert len(equal_weight.boundaries) == len(RUN_MONTHS)


def test_initial_holdings_are_funded_after_the_entry_fee(
    equal_weight, flat_prices, portfolio_calendar
):
    """Fixture A for nine: each holding is (V0/1.001)/9 and no cash is left over."""
    ledger = portfolio.run_baseline(
        equal_weight, flat_prices, calendar=portfolio_calendar, cost_rate=C
    )
    entry = ledger.cost_events.iloc[0]
    assert entry["event_type"] == portfolio.EVENT_ENTRY
    assert entry["pre_nav"] == pytest.approx(V0)
    assert entry["post_nav"] == pytest.approx(ENTRY_NAV, abs=close_to(ENTRY_NAV))
    assert entry["fee"] == pytest.approx(ENTRY_FEE, abs=close_to(ENTRY_FEE, ENTRY_NAV))
    assert entry["cash_after"] == 0.0
    assert entry["traded_notional"] == pytest.approx(ENTRY_NAV, abs=close_to(ENTRY_NAV))

    session = pd.Timestamp("2010-01-04")
    post = ledger.holdings.loc[
        (ledger.holdings["session_date"] == session)
        & (ledger.holdings["event_phase"] == portfolio.PHASE_POST)
    ]
    assert len(post) == 9
    for value in post["value"]:
        assert value == pytest.approx(ENTRY_NINTH, abs=close_to(ENTRY_NINTH))
    # Purchases plus the fee exhaust the initial cash exactly, with nothing injected.
    assert math.fsum(post["value"]) + entry["fee"] == pytest.approx(V0, abs=close_to(V0))


def test_identical_returns_leave_the_targets_already_met(portfolio_calendar, equal_weight):
    """When all nine move together the weights never drift, so nothing is traded."""
    ratios = dict.fromkeys(UNIVERSE, 1.3)
    prices = synthetic_prices(
        portfolio_calendar, tickers=UNIVERSE, close_fn=stepped_close("2010-02-01", ratios)
    )
    ledger = portfolio.run_baseline(equal_weight, prices, calendar=portfolio_calendar, cost_rate=C)
    internal = ledger.cost_events.iloc[1:-1]
    assert list(internal["event_type"]) == [portfolio.EVENT_REBALANCE] * 3
    assert list(internal["traded_notional"]) == [0.0, 0.0, 0.0]
    assert list(internal["fee"]) == [0.0, 0.0, 0.0]
    # Only the entry and the terminal sale cost anything: V0/(1+c) * 1.3 * (1-c).
    expected = ENTRY_NAV * 1.3 * (1 - C)
    assert ledger.final_cash == pytest.approx(expected, abs=close_to(expected))
    assert ledger.total_fees == pytest.approx(
        ENTRY_FEE + C * ENTRY_NAV * 1.3, abs=close_to(ENTRY_FEE, expected)
    )


def test_unequal_returns_create_drift_and_real_rebalance_trades(
    equal_weight, drift_prices, portfolio_calendar
):
    """Unchanged target numbers still require trades once prices move apart."""
    expected = drift_fixture(C)
    ledger = portfolio.run_baseline(
        equal_weight, drift_prices, calendar=portfolio_calendar, cost_rate=C
    )
    boundary = pd.Timestamp("2010-02-01")
    event = ledger.cost_events.loc[ledger.cost_events["boundary"] == boundary].iloc[0]

    # The stated sign pattern holds: the four risers sell and the five fallers buy.
    assert expected["fallen"] < expected["target"] < expected["risen"]

    assert event["pre_nav"] == pytest.approx(expected["pre_nav"], abs=close_to(expected["pre_nav"]))
    assert event["post_nav"] == pytest.approx(
        expected["post_nav"], abs=close_to(expected["post_nav"])
    )
    assert event["traded_notional"] == pytest.approx(
        expected["notional"], abs=close_to(expected["notional"])
    )
    assert event["fee"] == pytest.approx(expected["fee"], abs=close_to(expected["fee"], 1e5))
    assert event["traded_notional"] > 0.0

    trades = ledger.trades.loc[ledger.trades["boundary"] == boundary].set_index("ticker")
    for ticker, ratio in DRIFT_RATIOS.items():
        row = trades.loc[ticker]
        # The execution day's return belongs to the old holdings: the pre-trade value
        # already carries that session's step.
        assert row["pre_value"] == pytest.approx(
            ratio * expected["unit"], abs=close_to(expected["unit"])
        )
        assert row["post_value"] == pytest.approx(
            expected["target"], abs=close_to(expected["target"])
        )
        assert bool(row["signed_trade"] < 0.0) == (ratio == DRIFT_UP)

    assert ledger.final_cash == pytest.approx(
        expected["final_cash"], abs=close_to(expected["final_cash"])
    )


@pytest.mark.parametrize("cost", portfolio.COST_SCENARIOS)
def test_drift_costs_match_the_independently_calculated_fixture(
    cost, equal_weight, drift_prices, portfolio_calendar
):
    """The hand-solved closed form holds at every predefined scenario rate."""
    expected = drift_fixture(cost)
    ledger = portfolio.run_baseline(
        equal_weight, drift_prices, calendar=portfolio_calendar, cost_rate=cost
    )
    event = ledger.cost_events.loc[
        ledger.cost_events["boundary"] == pd.Timestamp("2010-02-01")
    ].iloc[0]
    assert expected["fallen"] <= expected["target"] <= expected["risen"]
    assert event["post_nav"] == pytest.approx(
        expected["post_nav"], abs=close_to(expected["post_nav"])
    )
    assert event["fee"] == pytest.approx(expected["fee"], abs=close_to(1.0, 1e5))
    assert ledger.final_cash == pytest.approx(
        expected["final_cash"], abs=close_to(expected["final_cash"])
    )
    if cost == 0.0:
        assert ledger.total_fees == 0.0
        assert ledger.final_cash == pytest.approx(expected["pre_nav"], abs=close_to(1e5))


def test_equal_weight_adds_no_cash_leverage_or_substitution(equal_weight):
    """Nine ETFs, nonnegative weights summing to one, and no tenth instrument."""
    assert sorted(equal_weight.targets["ticker"].unique()) == sorted(UNIVERSE)
    assert data.BENCHMARK not in set(equal_weight.targets["ticker"])
    assert (equal_weight.targets["weight"] >= 0.0).all()
    assert (equal_weight.targets["weight"] <= 1.0).all()


# =========================================================================
# 3. SPY buy-and-hold
# =========================================================================


def test_spy_states_one_target_not_a_monthly_instruction(spy):
    """A repeated monthly SPY target would read as a rebalance instruction."""
    assert len(spy.targets) == 1
    row = spy.targets.iloc[0]
    assert row["ticker"] == data.BENCHMARK
    assert row["weight"] == 1.0
    assert row["entry_month"] == RUN_MONTHS[0]
    assert len(spy.boundaries) == 1
    assert spy.boundaries[0].session_date == pd.Timestamp("2010-01-04")


def test_spy_trades_exactly_twice(spy, flat_prices, portfolio_calendar):
    """One purchase and one terminal sale: two trading events, and no others."""
    ledger = portfolio.run_baseline(spy, flat_prices, calendar=portfolio_calendar, cost_rate=C)
    assert list(ledger.cost_events["event_type"]) == [
        portfolio.EVENT_ENTRY,
        portfolio.EVENT_LIQUIDATION,
    ]
    assert len(ledger.trades) == 2
    assert set(ledger.trades["ticker"]) == {data.BENCHMARK}
    assert list(ledger.trades["boundary"]) == [
        pd.Timestamp("2010-01-04"),
        pd.Timestamp("2010-05-03"),
    ]
    assert (ledger.daily_nav["event_type"] == portfolio.EVENT_MARK).sum() == len(
        ledger.daily_nav
    ) - 2


def test_spy_pays_no_internal_monthly_fee(spy, drift_prices, portfolio_calendar):
    """Every session between the two trades is fee-free, prices moving or not."""
    ledger = portfolio.run_baseline(spy, drift_prices, calendar=portfolio_calendar, cost_rate=C)
    interior = ledger.daily_nav.iloc[1:-1]
    assert (interior["fee"] == 0.0).all()
    assert ledger.total_fees == pytest.approx(
        ENTRY_FEE + C * ENTRY_NAV, abs=close_to(ENTRY_FEE, 1e5)
    )
    # Monthly reporting boundaries are marks, not trades.
    for boundary in spy.reporting:
        row = ledger.daily_nav.loc[ledger.daily_nav["session_date"] == boundary.session_date]
        assert row["event_type"].item() == portfolio.EVENT_MARK
        assert row["fee"].item() == 0.0
        assert row["marked_nav"].item() == row["post_event_nav"].item()


def test_a_flat_spy_round_trip_matches_the_accounting_formula(spy, flat_prices, portfolio_calendar):
    """Fixture D: flat prices leave V0 (1-c)/(1+c) = 99,800.199800 in cash."""
    ledger = portfolio.run_baseline(spy, flat_prices, calendar=portfolio_calendar, cost_rate=C)
    assert ledger.final_cash == pytest.approx(ROUND_TRIP_CASH, abs=close_to(ROUND_TRIP_CASH))
    assert ledger.wealth_return == pytest.approx((1 - C) / (1 + C) - 1, abs=1e-15)
    # Both fees are the same size on a flat path, and neither is counted twice.
    assert list(ledger.cost_events["fee"]) == pytest.approx([ENTRY_FEE, ENTRY_FEE])


def test_spy_compounds_its_daily_returns(spy, portfolio_calendar):
    """Marked NAV each session is the funded holding times that session's price ratio."""

    def geometric(ticker: str, session: pd.Timestamp, index: int) -> float:
        return 100.0 * (1.01**index)

    prices = synthetic_prices(portfolio_calendar, tickers=(data.BENCHMARK,), close_fn=geometric)
    ledger = portfolio.run_baseline(spy, prices, calendar=portfolio_calendar, cost_rate=C)

    closes = prices.set_index("session_date")["adjusted_close"]
    entry_close = closes.loc[pd.Timestamp("2010-01-04")]
    for row in ledger.daily_nav.itertuples(index=False):
        if row.session_date == pd.Timestamp("2010-05-03"):
            continue
        expected = ENTRY_NAV * closes.loc[row.session_date] / entry_close
        if row.session_date == pd.Timestamp("2010-01-04"):
            assert row.marked_nav == pytest.approx(V0)  # cash, before the purchase
        else:
            assert row.marked_nav == pytest.approx(expected, abs=close_to(expected))
        assert row.post_event_nav == pytest.approx(expected, abs=close_to(expected))

    terminal_close = closes.loc[pd.Timestamp("2010-05-03")]
    expected_cash = ENTRY_NAV * (terminal_close / entry_close) * (1 - C)
    assert ledger.final_cash == pytest.approx(expected_cash, abs=close_to(expected_cash))


def test_terminal_wealth_equals_the_compounded_monthly_returns(
    spy, drift_prices, portfolio_calendar
):
    """Fixture E's attribution, split across read-only monthly intervals."""
    ledger = portfolio.run_baseline(spy, drift_prices, calendar=portfolio_calendar, cost_rate=C)
    assert len(ledger.interval_returns) == len(RUN_MONTHS)
    assert ledger.compounded_interval_return == pytest.approx(ledger.wealth_return, abs=1e-15)
    assert abs(ledger.interval_reconciliation_residual) <= portfolio.tolerance(1.0)

    product = Decimal(1)
    for value in ledger.interval_returns["net_return"]:
        product *= Decimal(1) + Decimal(float(value))
    assert float(product) == pytest.approx(ledger.final_cash / V0, abs=1e-15)

    # SPY is flat until February, so the first interval is the entry fee alone and the
    # last carries the terminal sale.
    first = ledger.interval_returns.iloc[0]
    assert first["net_return"] == pytest.approx(-C / (1 + C), abs=1e-15)
    assert bool(ledger.interval_returns.iloc[-1]["terminal"]) is True


def test_a_gaining_spy_interval_matches_fixture_e(portfolio_calendar):
    """A single interval of +10% to the exit: 1.10 * (0.999/1.001) - 1."""
    one_month = features.entry_month_range("2010-01-01", "2010-01-01")
    plan = portfolio.spy_plan(calendar=portfolio_calendar, entry_months=one_month)
    assert plan.reporting == ()
    prices = synthetic_prices(
        portfolio_calendar,
        tickers=(data.BENCHMARK,),
        close_fn=stepped_close("2010-01-05", {data.BENCHMARK: 1.10}),
    )
    ledger = portfolio.run_baseline(plan, prices, calendar=portfolio_calendar, cost_rate=C)
    assert ledger.final_cash == pytest.approx(GAIN_EXIT_CASH, abs=close_to(GAIN_EXIT_CASH))
    assert ledger.interval_returns["net_return"].item() == pytest.approx(
        GAIN_INTERVAL_RETURN, abs=1e-14
    )


def test_spy_monthly_intervals_use_the_strategies_own_boundaries(spy, portfolio_calendar):
    """Each reporting boundary is a first exchange-session close of its month."""
    months = [boundary.entry_month for boundary in spy.reporting]
    assert months == list(RUN_MONTHS[1:])
    for boundary in spy.reporting:
        timing = features.decision_timing(portfolio_calendar, boundary.entry_month)
        assert boundary.session_date == timing.entry_session
    assert spy.liquidation_session == pd.Timestamp("2010-05-03")
    assert not hasattr(spy.reporting[0], "weights")


# =========================================================================
# 4. Reporting boundaries as a contract-preserving extension
# =========================================================================


def test_without_reporting_boundaries_one_interval_opens_per_trade(
    equal_weight, flat_prices, portfolio_calendar
):
    """The STR-007 default is unchanged: a monthly strategy supplies none."""
    assert equal_weight.reporting == ()
    ledger = portfolio.run_baseline(
        equal_weight, flat_prices, calendar=portfolio_calendar, cost_rate=C
    )
    assert len(ledger.interval_returns) == len(equal_weight.boundaries)


def test_a_reporting_boundary_opens_an_interval_without_trading(
    spy, flat_prices, portfolio_calendar
):
    """Three read-only boundaries turn one holding interval into four."""
    ledger = portfolio.run_baseline(spy, flat_prices, calendar=portfolio_calendar, cost_rate=C)
    assert len(spy.reporting) == 3
    assert len(ledger.interval_returns) == 4
    assert len(ledger.cost_events) == 2  # entry and liquidation only
    assert len(ledger.trades) == 2
    starts = ledger.interval_returns["start_nav"].to_list()
    ends = ledger.interval_returns["end_nav"].to_list()
    # One interval's end is the next one's start, exactly, so nothing is double counted.
    assert starts[1:] == ends[:-1]


def test_a_reporting_boundary_may_not_fall_on_an_execution_boundary(
    flat_prices, portfolio_calendar
):
    """A monthly report is not a trade and must not be represented as one."""
    boundaries = [
        portfolio.Boundary(
            entry_month=pd.Timestamp("2010-01-01"),
            session_date=pd.Timestamp("2010-01-04"),
            weights={data.BENCHMARK: 1.0},
        )
    ]
    clashing = [
        portfolio.ReportingBoundary(
            entry_month=pd.Timestamp("2010-02-01"), session_date=pd.Timestamp("2010-01-04")
        )
    ]
    with pytest.raises(DataContractError, match="reporting_boundary_trades"):
        portfolio.run_ledger(
            flat_prices.loc[flat_prices["ticker"] == data.BENCHMARK],
            calendar=portfolio_calendar,
            boundaries=boundaries,
            reporting_boundaries=clashing,
            liquidation_session=pd.Timestamp("2010-05-03"),
            cost_rate=C,
            strategy_id="probe",
        )


@pytest.mark.parametrize(
    ("session", "rule"),
    [
        ("2010-01-04", "reporting_boundary_trades"),
        ("2010-05-03", "reporting_boundary_window"),
    ],
)
def test_a_reporting_boundary_outside_the_held_window_is_refused(
    session, rule, flat_prices, portfolio_calendar
):
    """Nothing is held before the first trade or after the terminal sale."""
    boundaries = [
        portfolio.Boundary(
            entry_month=pd.Timestamp("2010-01-01"),
            session_date=pd.Timestamp("2010-01-04"),
            weights={data.BENCHMARK: 1.0},
        )
    ]
    with pytest.raises(DataContractError, match=rule):
        portfolio.run_ledger(
            flat_prices.loc[flat_prices["ticker"] == data.BENCHMARK],
            calendar=portfolio_calendar,
            boundaries=boundaries,
            reporting_boundaries=[
                portfolio.ReportingBoundary(
                    entry_month=pd.Timestamp("2010-02-01"), session_date=pd.Timestamp(session)
                )
            ],
            liquidation_session=pd.Timestamp("2010-05-03"),
            cost_rate=C,
            strategy_id="probe",
        )


def test_a_repeated_reporting_month_or_session_is_refused(flat_prices, portfolio_calendar):
    """One session opens one interval, and one month opens one cohort."""
    boundaries = [
        portfolio.Boundary(
            entry_month=pd.Timestamp("2010-01-01"),
            session_date=pd.Timestamp("2010-01-04"),
            weights={data.BENCHMARK: 1.0},
        )
    ]
    spy_prices = flat_prices.loc[flat_prices["ticker"] == data.BENCHMARK]

    def run(reporting):
        portfolio.run_ledger(
            spy_prices,
            calendar=portfolio_calendar,
            boundaries=boundaries,
            reporting_boundaries=reporting,
            liquidation_session=pd.Timestamp("2010-05-03"),
            cost_rate=C,
            strategy_id="probe",
        )

    twice = portfolio.ReportingBoundary(
        entry_month=pd.Timestamp("2010-02-01"), session_date=pd.Timestamp("2010-02-01")
    )
    with pytest.raises(DataContractError, match="duplicate_reporting_boundary"):
        run([twice, twice])
    with pytest.raises(DataContractError, match="duplicate_entry_month"):
        run(
            [
                twice,
                portfolio.ReportingBoundary(
                    entry_month=pd.Timestamp("2010-02-01"),
                    session_date=pd.Timestamp("2010-03-01"),
                ),
            ]
        )
    with pytest.raises(DataContractError, match="duplicate_entry_month"):
        run(
            [
                portfolio.ReportingBoundary(
                    entry_month=pd.Timestamp("2010-01-01"),
                    session_date=pd.Timestamp("2010-02-01"),
                )
            ]
        )


def test_reporting_months_must_ascend_with_their_sessions(flat_prices, portfolio_calendar):
    """A month reported out of order would break the telescoping attribution."""
    boundaries = [
        portfolio.Boundary(
            entry_month=pd.Timestamp("2010-01-01"),
            session_date=pd.Timestamp("2010-01-04"),
            weights={data.BENCHMARK: 1.0},
        )
    ]
    with pytest.raises(DataContractError, match="entry_month_order"):
        portfolio.run_ledger(
            flat_prices.loc[flat_prices["ticker"] == data.BENCHMARK],
            calendar=portfolio_calendar,
            boundaries=boundaries,
            reporting_boundaries=[
                portfolio.ReportingBoundary(
                    entry_month=pd.Timestamp("2010-04-01"),
                    session_date=pd.Timestamp("2010-02-01"),
                ),
                portfolio.ReportingBoundary(
                    entry_month=pd.Timestamp("2010-03-01"),
                    session_date=pd.Timestamp("2010-03-01"),
                ),
            ],
            liquidation_session=pd.Timestamp("2010-05-03"),
            cost_rate=C,
            strategy_id="probe",
        )


def test_a_reporting_boundary_must_be_a_calendar_session(flat_prices, portfolio_calendar):
    """A report cannot land on a day the exchange was closed."""
    boundaries = [
        portfolio.Boundary(
            entry_month=pd.Timestamp("2010-01-01"),
            session_date=pd.Timestamp("2010-01-04"),
            weights={data.BENCHMARK: 1.0},
        )
    ]
    with pytest.raises(DataContractError, match="session_not_in_calendar"):
        portfolio.run_ledger(
            flat_prices.loc[flat_prices["ticker"] == data.BENCHMARK],
            calendar=portfolio_calendar,
            boundaries=boundaries,
            reporting_boundaries=[
                portfolio.ReportingBoundary(
                    entry_month=pd.Timestamp("2010-02-01"),
                    session_date=pd.Timestamp("2010-02-06"),  # a Saturday
                )
            ],
            liquidation_session=pd.Timestamp("2010-05-03"),
            cost_rate=C,
            strategy_id="probe",
        )


# =========================================================================
# 5. Cross-strategy comparability
# =========================================================================


def test_the_three_baselines_share_entry_exit_and_terminal_sessions(
    momentum, equal_weight, spy, portfolio_calendar
):
    """Comparability starts with identical boundaries, derived from one calendar."""
    plans = (momentum, equal_weight, spy)
    for plan in plans:
        assert plan.entry_months == tuple(RUN_MONTHS)
        assert plan.liquidation_session == pd.Timestamp("2010-05-03")
        assert plan.boundaries[0].session_date == pd.Timestamp("2010-01-04")
    traded = {plan.strategy_id: plan.trade_sessions for plan in plans}
    assert traded[portfolio.STRATEGY_MOMENTUM] == traded[portfolio.STRATEGY_EQUAL_WEIGHT]
    # SPY trades only twice; its other monthly boundaries are read-only.
    assert traded[portfolio.STRATEGY_SPY] == (
        pd.Timestamp("2010-01-04"),
        pd.Timestamp("2010-05-03"),
    )
    reporting = {boundary.session_date for boundary in spy.reporting}
    assert reporting | set(traded[portfolio.STRATEGY_SPY]) == set(
        traded[portfolio.STRATEGY_MOMENTUM]
    )


def test_every_baseline_reports_the_same_monthly_intervals(
    momentum, equal_weight, spy, drift_prices, portfolio_calendar
):
    """SPY's read-only intervals line up with the monthly strategies' traded ones."""
    ledgers = [
        portfolio.run_baseline(plan, drift_prices, calendar=portfolio_calendar, cost_rate=C)
        for plan in (momentum, equal_weight, spy)
    ]
    stacked = portfolio.aligned_interval_returns(ledgers)
    assert len(stacked) == 3 * len(RUN_MONTHS)
    assert sorted(stacked["strategy_id"].unique()) == sorted(portfolio.BASELINE_STRATEGY_IDS)
    for ledger in ledgers:
        assert ledger.initial_cash == V0
        assert ledger.cost_rate == C
        assert list(ledger.interval_returns["entry_month"]) == list(RUN_MONTHS)
        assert ledger.compounded_interval_return == pytest.approx(ledger.wealth_return, abs=1e-14)


def test_misaligned_intervals_are_refused_not_silently_compared(
    equal_weight, drift_prices, portfolio_calendar
):
    """A shorter window is not comparable, and saying so is the point of the check."""
    short = portfolio.equal_weight_plan(calendar=portfolio_calendar, entry_months=RUN_MONTHS[:2])
    full = portfolio.run_baseline(
        equal_weight, drift_prices, calendar=portfolio_calendar, cost_rate=C
    )
    partial = portfolio.run_baseline(short, drift_prices, calendar=portfolio_calendar, cost_rate=C)
    with pytest.raises(DataContractError, match="interval_misalignment"):
        portfolio.aligned_interval_returns([full, partial])


def test_each_cost_scenario_keeps_its_own_independent_ledger(
    equal_weight, drift_prices, portfolio_calendar
):
    """Four rates, four ledgers, and no constant drag between them."""
    ledgers = portfolio.run_cost_scenarios(equal_weight, drift_prices, calendar=portfolio_calendar)
    assert tuple(ledgers) == portfolio.COST_SCENARIOS
    for rate, ledger in ledgers.items():
        assert ledger.cost_rate == rate
        assert ledger.initial_cash == V0
        assert ledger.final_cash == pytest.approx(
            drift_fixture(rate)["final_cash"], abs=close_to(1e5)
        )
        assert (ledger.cost_events["cost_rate"] == rate).all()

    gross = ledgers[0.0]
    assert gross.total_fees == 0.0
    # The holdings a net scenario can fund differ, so the gap between terminal wealths
    # is not the fees paid: it also includes the returns those dollars no longer earn.
    net = ledgers[C]
    gap = gross.final_cash - net.final_cash
    assert gap != pytest.approx(net.total_fees, abs=1e-6)
    # And the gap is not proportional to the rate either.
    five = gross.final_cash - ledgers[0.0005].final_cash
    assert gap != pytest.approx(2.0 * five, abs=1e-6)


def test_a_duplicate_cost_rate_is_refused(equal_weight, drift_prices, portfolio_calendar):
    with pytest.raises(DataContractError, match="duplicate_cost_rate"):
        portfolio.run_cost_scenarios(
            equal_weight, drift_prices, calendar=portfolio_calendar, cost_rates=(C, C)
        )


def test_event_ordering_on_an_execution_day_is_mark_then_trade(
    equal_weight, drift_prices, portfolio_calendar
):
    """The pre phase carries the day's return; the post phase carries the targets."""
    ledger = portfolio.run_baseline(
        equal_weight, drift_prices, calendar=portfolio_calendar, cost_rate=C
    )
    boundary = pd.Timestamp("2010-02-01")
    expected = drift_fixture(C)
    phases = ledger.holdings.loc[ledger.holdings["session_date"] == boundary]
    pre = phases.loc[phases["event_phase"] == portfolio.PHASE_PRE].set_index("ticker")
    post = phases.loc[phases["event_phase"] == portfolio.PHASE_POST].set_index("ticker")
    assert pre.loc["XLB", "value"] == pytest.approx(
        DRIFT_UP * expected["unit"], abs=close_to(expected["unit"])
    )
    assert post.loc["XLB", "value"] == pytest.approx(
        expected["target"], abs=close_to(expected["target"])
    )
    row = ledger.daily_nav.loc[ledger.daily_nav["session_date"] == boundary].iloc[0]
    assert row["marked_nav"] == pytest.approx(expected["pre_nav"], abs=close_to(1e5))
    assert row["post_event_nav"] == pytest.approx(expected["post_nav"], abs=close_to(1e5))
    assert row["marked_nav"] - row["fee"] == pytest.approx(row["post_event_nav"], abs=close_to(1e5))


def test_the_run_begins_and_ends_in_cash(
    momentum, equal_weight, spy, flat_prices, portfolio_calendar
):
    """Each baseline opens from the same cash and closes entirely into cash."""
    for plan in (momentum, equal_weight, spy):
        ledger = portfolio.run_baseline(plan, flat_prices, calendar=portfolio_calendar, cost_rate=C)
        first = ledger.daily_nav.iloc[0]
        assert first["marked_nav"] == V0  # the pre-trade cash anchor
        last = ledger.daily_nav.iloc[-1]
        assert last["event_type"] == portfolio.EVENT_LIQUIDATION
        assert last["risky_value"] == 0.0
        assert last["cash"] == pytest.approx(ledger.final_cash)


# =========================================================================
# 6. Windows, continuity, and the reserved holdout
# =========================================================================


def test_the_development_window_runs_from_january_2010_to_the_january_2018_exit(
    development_calendar,
):
    """96 entry cohorts, one continuous schedule, and a single terminal exit."""
    months = splits.development_entry_months()
    assert len(months) == 96
    assert months[0] == pd.Timestamp("2010-01-01")
    assert months[-1] == pd.Timestamp("2017-12-01")

    plans = (
        portfolio.equal_weight_plan(calendar=development_calendar, entry_months=months),
        portfolio.spy_plan(calendar=development_calendar, entry_months=months),
    )
    for plan in plans:
        assert plan.liquidation_session == pd.Timestamp("2018-01-02")
    equal, benchmark = plans
    assert len(equal.boundaries) == 96
    assert equal.boundaries[0].session_date == pd.Timestamp("2010-01-04")
    assert equal.boundaries[-1].session_date == pd.Timestamp("2017-12-01")
    # SPY buys once and reports 95 further months without trading.
    assert len(benchmark.boundaries) == 1
    assert len(benchmark.reporting) == 95
    assert [b.session_date for b in benchmark.boundaries] + [
        r.session_date for r in benchmark.reporting
    ] == [b.session_date for b in equal.boundaries]


def test_the_reporting_blocks_do_not_appear_in_the_schedule(development_calendar):
    """2012, 2014 and 2016 start no new portfolio: they are reporting labels only."""
    months = splits.development_entry_months()
    plan = portfolio.equal_weight_plan(calendar=development_calendar, entry_months=months)
    assert [boundary.entry_month for boundary in plan.boundaries] == list(months)
    block_starts = {block.first_entry_month for block in splits.REPORTING_BLOCKS}
    assert len(block_starts) == 4
    for month in block_starts:
        if month == months[0]:
            continue
        assert month in {boundary.entry_month for boundary in plan.boundaries}


def test_a_block_boundary_rebalances_and_does_not_reset_holdings(development_calendar):
    """Crossing into 2012 is a rebalance: one entry, one liquidation, cash only there."""
    calendar = data.build_session_calendar("2011-10-01", "2012-02-29")
    months = features.entry_month_range("2011-11-01", "2012-01-01")
    assert splits.reporting_block("2011-12-01").label != splits.reporting_block("2012-01-01").label

    plan = portfolio.equal_weight_plan(calendar=calendar, entry_months=months)
    prices = synthetic_prices(
        calendar, tickers=UNIVERSE, close_fn=stepped_close("2012-01-03", DRIFT_RATIOS)
    )
    ledger = portfolio.run_baseline(plan, prices, calendar=calendar, cost_rate=C)

    assert list(ledger.cost_events["event_type"]) == [
        portfolio.EVENT_ENTRY,
        portfolio.EVENT_REBALANCE,
        portfolio.EVENT_REBALANCE,
        portfolio.EVENT_LIQUIDATION,
    ]
    january = ledger.cost_events.iloc[2]
    assert january["boundary"] == pd.Timestamp("2012-01-03")
    assert january["event_type"] == portfolio.EVENT_REBALANCE
    assert january["traded_notional"] > 0.0  # drift, not a fresh entry
    # Capital is never returned to cash in the middle of the run: the only cash the
    # path holds is the pre-entry anchor and the terminal proceeds.
    interior = ledger.daily_nav.iloc[:-1]
    assert interior["marked_nav"].iloc[0] == V0
    assert (interior["cash"] == 0.0).all()
    assert (interior["risky_value"] > 0.0).all()
    assert ledger.daily_nav["cash"].iloc[-1] == pytest.approx(ledger.final_cash)
    # One cohort's exit NAV is the next one's start NAV: the portfolio is continuous.
    starts = ledger.interval_returns["start_nav"].to_list()
    ends = ledger.interval_returns["end_nav"].to_list()
    assert starts[1:] == ends[:-1]
    assert starts[0] == V0


def test_a_final_window_portfolio_begins_in_cash(continuity_calendar):
    """An independently started portfolio inherits nothing: synthetic prices only."""
    development = features.entry_month_range("2017-11-01", "2017-12-01")
    final = features.entry_month_range("2018-01-01", "2018-02-01")
    prices = synthetic_prices(
        continuity_calendar, tickers=UNIVERSE, close_fn=stepped_close("2017-12-01", DRIFT_RATIOS)
    )

    first = portfolio.run_baseline(
        portfolio.equal_weight_plan(calendar=continuity_calendar, entry_months=development),
        prices,
        calendar=continuity_calendar,
        cost_rate=C,
    )
    second = portfolio.run_baseline(
        portfolio.equal_weight_plan(calendar=continuity_calendar, entry_months=final),
        prices,
        calendar=continuity_calendar,
        cost_rate=C,
    )

    assert first.daily_nav["session_date"].iloc[-1] == pd.Timestamp("2018-01-02")
    assert second.daily_nav["session_date"].iloc[0] == pd.Timestamp("2018-01-02")
    assert first.final_cash != pytest.approx(V0)  # the first window did move

    opening = second.daily_nav.iloc[0]
    assert opening["event_type"] == portfolio.EVENT_ENTRY
    assert opening["marked_nav"] == V0
    assert second.initial_cash == V0
    assert second.cost_events.iloc[0]["cash_before"] == V0
    held = second.holdings.loc[
        (second.holdings["session_date"] == pd.Timestamp("2018-01-02"))
        & (second.holdings["event_phase"] == portfolio.PHASE_PRE)
    ]
    assert list(held["value"]) == [0.0] * 9
    assert list(held["units"]) == [0.0] * 9


def test_the_holdout_window_is_never_opened_by_default():
    """No helper assumes a window: every plan requires explicit entry months."""
    for builder in (portfolio.equal_weight_plan, portfolio.spy_plan):
        with pytest.raises(TypeError):
            builder()  # type: ignore[call-arg]
    assert splits.FINAL_HOLDOUT_FIRST_ENTRY_MONTH == pd.Timestamp("2018-01-01")
    assert splits.DEVELOPMENT_LAST_ENTRY_MONTH == pd.Timestamp("2017-12-01")


@pytest.mark.parametrize(
    ("months", "rule"),
    [
        ((), "no_entry_months"),
        (("2010-01-01", "2010-03-01"), "entry_month_gap"),
        (("2010-02-01", "2010-01-01"), "entry_month_order"),
        (("2010-01-01", "2010-01-01"), "duplicate_entry_month"),
    ],
)
def test_an_invalid_run_window_is_refused(months, rule, portfolio_calendar):
    """A continuous portfolio holds through every month of its window."""
    with pytest.raises(DataContractError, match=rule):
        portfolio.equal_weight_plan(calendar=portfolio_calendar, entry_months=months)


def test_a_price_table_missing_a_held_ticker_is_refused(spy, flat_prices, portfolio_calendar):
    """SPY cannot be held if SPY is not priced."""
    without = flat_prices.loc[flat_prices["ticker"] != data.BENCHMARK]
    with pytest.raises(DataContractError, match="missing_ticker"):
        portfolio.run_baseline(spy, without, calendar=portfolio_calendar, cost_rate=C)


def test_the_strategy_identifiers_are_stable_and_distinct(momentum, equal_weight, spy):
    """Ledgers, targets and traces are keyed by these strings downstream."""
    assert portfolio.BASELINE_STRATEGY_IDS == (
        "momentum_top3",
        "equal_weight_nine",
        "spy_buy_and_hold",
    )
    ids = {plan.strategy_id for plan in (momentum, equal_weight, spy)}
    assert ids == set(portfolio.BASELINE_STRATEGY_IDS)
    for plan in (momentum, equal_weight, spy):
        assert set(plan.targets["strategy_id"]) == {plan.strategy_id}


def test_momentum_and_a_later_model_share_one_ranking_rule(momentum_features, portfolio_calendar):
    """rank_cross_section takes any score table; the allocation rule is the same one."""
    scores = portfolio.momentum_scores(momentum_features, calendar=portfolio_calendar)
    negated = scores.assign(score=-scores["score"])
    mirrored = portfolio.rank_cross_section(negated, strategy_id="probe")
    assert set(mirrored["strategy_id"]) == {"probe"}
    best = mirrored.loc[mirrored["entry_month"] == pd.Timestamp("2010-01-01")]
    # January's scores descended alphabetically, so negating them reverses the ranking.
    assert best.loc[best["selected"], "ticker"].to_list() == ["XLY", "XLV", "XLU"]
    assert portfolio.targets_from_ranking(mirrored)["weight"].max() == pytest.approx(1 / 3)


def test_momentum_wealth_follows_the_replacement_fixtures(
    momentum, flat_prices, portfolio_calendar
):
    """Entry, two complete replacements, one no-trade boundary, terminal liquidation.

    With flat prices the chain is closed form: V0/(1+c), then two factors of
    (1-c)/(1+c) as each month sells one set outright and buys a disjoint one, then a
    boundary already at its targets, then (1-c) at the exit.
    """
    ledger = portfolio.run_baseline(momentum, flat_prices, calendar=portfolio_calendar, cost_rate=C)
    expected = V0 * (1 - C) ** 3 / (1 + C) ** 3
    assert ledger.final_cash == pytest.approx(expected, abs=close_to(expected))

    events = ledger.cost_events.set_index("boundary")
    february = events.loc[pd.Timestamp("2010-02-01")]
    replaced = ENTRY_NAV * REPLACEMENT_RATIO
    assert february["post_nav"] == pytest.approx(replaced, abs=close_to(replaced))
    assert february["traded_notional"] == pytest.approx(ENTRY_NAV + replaced, abs=close_to(1e5))
    # April repeats March's tied selection, so an unchanged portfolio trades nothing.
    april = events.loc[pd.Timestamp("2010-04-01")]
    assert april["traded_notional"] == 0.0
    assert april["fee"] == 0.0
    assert april["pre_nav"] == april["post_nav"]


def test_each_momentum_boundary_holds_exactly_three_names(
    momentum, flat_prices, portfolio_calendar
):
    """Three ETFs at one third each, with the other six held at nothing."""
    ledger = portfolio.run_baseline(momentum, flat_prices, calendar=portfolio_calendar, cost_rate=C)
    for boundary in (b.session_date for b in momentum.boundaries):
        post = ledger.holdings.loc[
            (ledger.holdings["session_date"] == boundary)
            & (ledger.holdings["event_phase"] == portfolio.PHASE_POST)
        ]
        held = post.loc[post["value"] > 0.0]
        assert len(held) == 3, boundary
        assert math.fsum(held["value"]) == pytest.approx(
            float(post["value"].sum()), abs=close_to(1e5)
        )
        for weight in held["weight"]:
            assert weight == pytest.approx(1 / 3, abs=1e-12)


@pytest.mark.parametrize("cost", portfolio.COST_SCENARIOS)
def test_the_momentum_replacement_chain_holds_at_every_scenario_rate(
    cost, momentum, flat_prices, portfolio_calendar
):
    """V0 (1-c)^3 / (1+c)^3 at each predefined rate, with zero cost preserving NAV."""
    ledger = portfolio.run_baseline(
        momentum, flat_prices, calendar=portfolio_calendar, cost_rate=cost
    )
    expected = V0 * (1 - cost) ** 3 / (1 + cost) ** 3
    assert ledger.final_cash == pytest.approx(expected, abs=close_to(expected))
    if cost == 0.0:
        # With no fees, entry, replacement and liquidation all preserve NAV exactly.
        assert ledger.final_cash == pytest.approx(V0, abs=close_to(V0))
        assert ledger.total_fees == 0.0
    else:
        assert ledger.final_cash < V0


def test_all_three_baselines_run_every_scenario_on_the_same_boundaries(
    momentum, equal_weight, spy, drift_prices, portfolio_calendar
):
    """Identical cash, boundaries, fee schedule and liquidation convention throughout."""
    runs = {
        plan.strategy_id: portfolio.run_cost_scenarios(
            plan, drift_prices, calendar=portfolio_calendar
        )
        for plan in (momentum, equal_weight, spy)
    }
    for rate in portfolio.COST_SCENARIOS:
        ledgers = [runs[name][rate] for name in portfolio.BASELINE_STRATEGY_IDS]
        assert len(portfolio.aligned_interval_returns(ledgers)) == 3 * len(RUN_MONTHS)
        for ledger in ledgers:
            assert ledger.initial_cash == V0
            assert ledger.cost_rate == rate
            assert ledger.daily_nav["session_date"].iloc[0] == pd.Timestamp("2010-01-04")
            assert ledger.daily_nav["session_date"].iloc[-1] == pd.Timestamp("2010-05-03")
            assert ledger.daily_nav["event_type"].iloc[-1] == portfolio.EVENT_LIQUIDATION
            assert ledger.daily_nav["risky_value"].iloc[-1] == 0.0
            assert ledger.compounded_interval_return == pytest.approx(
                ledger.wealth_return, abs=1e-14
            )
            assert (ledger.cost_events["fee"] >= 0.0).all()
            if rate == 0.0:
                assert ledger.total_fees == 0.0
        # SPY still trades twice, whatever the rate.
        assert len(runs[portfolio.STRATEGY_SPY][rate].trades) == 2


# =========================================================================
# 7. Codex review corrections (STR-008 round one)
# =========================================================================

MOMENTUM_ENTRY_POINTS = ("momentum_targets", "momentum_plan")


def momentum_targets_from(
    entry_point: str, table: pd.DataFrame, *, calendar: pd.DataFrame, entry_months
) -> pd.DataFrame:
    """Produce the momentum targets table through one of the two public entry points."""
    if entry_point == "momentum_targets":
        return portfolio.momentum_targets(table, calendar=calendar, entry_months=entry_months)
    return portfolio.momentum_plan(table, calendar=calendar, entry_months=entry_months).targets


@pytest.fixture
def tied_features(portfolio_calendar) -> pd.DataFrame:
    """Four months of nine tied scores, so the tie rule decides every selection."""
    tied = dict.fromkeys(UNIVERSE, 0.05)
    return momentum_feature_table(
        portfolio_calendar, {month.strftime("%Y-%m"): dict(tied) for month in RUN_MONTHS}
    )


# --- P2-1: the approved strategy cannot be redefined ----------------------


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_nine_tied_scores_select_exactly_three_alphabetically(
    entry_point, tied_features, portfolio_calendar
):
    """Through either public entry point: XLB, XLE and XLF, at one third each."""
    targets = momentum_targets_from(
        entry_point, tied_features, calendar=portfolio_calendar, entry_months=RUN_MONTHS
    )
    for month in RUN_MONTHS:
        rows = targets.loc[targets["entry_month"] == month]
        held = rows.loc[rows["weight"] > 0.0]
        assert sorted(held["ticker"]) == ["XLB", "XLE", "XLF"], month
        assert held["weight"].to_list() == [1 / 3] * 3, month
        assert len(rows) == len(UNIVERSE)
        assert math.fsum(rows["weight"]) == pytest.approx(1.0, abs=portfolio.WEIGHT_SUM_TOLERANCE)


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_a_selection_size_cannot_be_requested_through_a_strategy_entry_point(
    entry_point, tied_features, portfolio_calendar
):
    """`top_k` is not part of either momentum API: asking for one is a TypeError."""
    with pytest.raises(TypeError, match="top_k"):
        if entry_point == "momentum_targets":
            portfolio.momentum_targets(tied_features, calendar=portfolio_calendar, top_k=1)  # type: ignore[call-arg]
        else:
            portfolio.momentum_plan(
                tied_features,
                calendar=portfolio_calendar,
                entry_months=RUN_MONTHS,
                top_k=1,  # type: ignore[call-arg]
            )


def test_a_reserved_identifier_cannot_publish_a_different_portfolio(
    tied_features, portfolio_calendar
):
    """One holding is not momentum_top3 under another setting; it is another strategy."""
    scores = portfolio.momentum_scores(tied_features, calendar=portfolio_calendar)
    assert portfolio.APPROVED_SELECTION_SIZE[portfolio.STRATEGY_MOMENTUM] == 3

    with pytest.raises(DataContractError, match="reserved_strategy_selection_size"):
        portfolio.rank_cross_section(scores, strategy_id=portfolio.STRATEGY_MOMENTUM, top_k=1)

    # Nor by relabelling a legitimately ranked single-name portfolio afterwards.
    relabelled = portfolio.rank_cross_section(scores, strategy_id="probe", top_k=1).assign(
        strategy_id=portfolio.STRATEGY_MOMENTUM
    )
    with pytest.raises(DataContractError, match="reserved_strategy_selection_size"):
        portfolio.targets_from_ranking(relabelled)


@pytest.mark.parametrize("top_k", [1, 2, 3, 5, 9])
def test_the_generic_ranking_helper_stays_parameterized(top_k, tied_features, portfolio_calendar):
    """`rank_cross_section` keeps its configurable size for a future legitimate use."""
    scores = portfolio.momentum_scores(tied_features, calendar=portfolio_calendar)
    ranking = portfolio.rank_cross_section(scores, strategy_id="probe", top_k=top_k)
    per_month = ranking.groupby("entry_month")["selected"].sum()
    assert per_month.to_list() == [top_k] * len(RUN_MONTHS)
    targets = portfolio.targets_from_ranking(ranking)
    held = targets.loc[targets["weight"] > 0.0]
    assert len(held) == top_k * len(RUN_MONTHS)
    assert held["weight"].unique().tolist() == [pytest.approx(1.0 / top_k)]
    # Ties still resolve alphabetically, whatever the size.
    january = held.loc[held["entry_month"] == RUN_MONTHS[0]]
    assert sorted(january["ticker"]) == sorted(UNIVERSE)[:top_k]


@pytest.mark.parametrize("top_k", [0, -1, 10])
def test_an_out_of_range_selection_size_is_refused(top_k, tied_features, portfolio_calendar):
    scores = portfolio.momentum_scores(tied_features, calendar=portfolio_calendar)
    with pytest.raises(DataContractError, match="top_k_range"):
        portfolio.rank_cross_section(scores, strategy_id="probe", top_k=top_k)


# --- P2-2: the pinned cutoff binds both entry points ----------------------


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_a_valid_prior_month_cutoff_succeeds(entry_point, momentum_features, portfolio_calendar):
    """The approved cutoff is 18:00 New York on the preceding month's last session."""
    targets = momentum_targets_from(
        entry_point, momentum_features, calendar=portfolio_calendar, entry_months=RUN_MONTHS
    )
    assert len(targets) == len(UNIVERSE) * len(RUN_MONTHS)
    for month in RUN_MONTHS:
        timing = features.decision_timing(portfolio_calendar, month)
        assert timing.feature_asof.tz_convert("America/New_York").hour == 18
        assert timing.feature_asof < timing.execution_at


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
@pytest.mark.parametrize(
    "offset",
    ["one_second_before_execution", "one_second_after_cutoff", "one_second_before_cutoff"],
)
def test_a_cutoff_that_is_not_the_approved_instant_is_refused(
    entry_point, offset, momentum_features, portfolio_calendar
):
    """Both entry points enforce the same rule: merely preceding execution is not enough."""
    table = momentum_features.copy()
    second = pd.Timedelta("1s")
    if offset == "one_second_before_execution":
        table["feature_asof"] = table["execution_at"] - second
        # The weaker rule this replaced would have accepted it.
        assert (table["feature_asof"] < table["execution_at"]).all()
    elif offset == "one_second_after_cutoff":
        table["feature_asof"] = table["feature_asof"] + second
    else:
        table["feature_asof"] = table["feature_asof"] - second
    with pytest.raises(DataContractError, match="signal_cutoff_mismatch"):
        momentum_targets_from(
            entry_point, table, calendar=portfolio_calendar, entry_months=RUN_MONTHS
        )


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_missing_or_inconsistent_decision_timestamps_are_refused(
    entry_point, momentum_features, portfolio_calendar
):
    """A cohort that disagrees with itself about its own cutoff cannot be ranked."""
    for column in portfolio.DECISION_TIMESTAMP_COLUMNS:
        dropped = momentum_features.drop(columns=[column])
        with pytest.raises(DataContractError, match="required_columns"):
            momentum_targets_from(
                entry_point, dropped, calendar=portfolio_calendar, entry_months=RUN_MONTHS
            )

    inconsistent = momentum_features.copy()
    position = inconsistent.index[0]
    inconsistent.loc[position, "feature_asof"] = inconsistent.loc[
        position, "feature_asof"
    ] + pd.Timedelta("1h")
    with pytest.raises(DataContractError, match="signal_cutoff_mismatch"):
        momentum_targets_from(
            entry_point, inconsistent, calendar=portfolio_calendar, entry_months=RUN_MONTHS
        )


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_an_early_close_entry_session_uses_the_pinned_calendars_own_time(
    entry_point, early_close_calendar
):
    """July 3, 2017 opened its month and closed at 13:00; 16:00 is refused."""
    assert pd.Timestamp("2017-07-03") in set(data.early_close_sessions(early_close_calendar))
    timing = features.decision_timing(early_close_calendar, "2017-07-01")
    assert timing.entry_session == pd.Timestamp("2017-07-03")
    assert timing.execution_at == pd.Timestamp("2017-07-03 13:00", tz="America/New_York")
    assert timing.signal_session == pd.Timestamp("2017-06-30")

    months = features.entry_month_range("2017-07-01", "2017-07-01")
    table = momentum_feature_table(
        early_close_calendar, {"2017-07": descending_scores(list(UNIVERSE))}
    )
    targets = momentum_targets_from(
        entry_point, table, calendar=early_close_calendar, entry_months=months
    )
    assert selected_tickers(targets, "2017-07") == ["XLB", "XLE", "XLF"]

    regular = table.copy()
    regular["execution_at"] = pd.Timestamp("2017-07-03 16:00", tz="America/New_York")
    with pytest.raises(DataContractError, match="signal_cutoff_mismatch"):
        momentum_targets_from(
            entry_point, regular, calendar=early_close_calendar, entry_months=months
        )


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_a_holiday_cannot_be_an_entry_session(entry_point, momentum_features, portfolio_calendar):
    """January 1 is a holiday: the January 2010 cohort executes on January 4."""
    assert pd.Timestamp("2010-01-01") not in set(data.session_index(portfolio_calendar))
    calendar_day = momentum_features.copy()
    january = calendar_day["entry_month"] == pd.Timestamp("2010-01-01")
    calendar_day.loc[january, "entry_session"] = pd.Timestamp("2010-01-01")
    with pytest.raises(DataContractError, match="signal_cutoff_mismatch"):
        momentum_targets_from(
            entry_point, calendar_day, calendar=portfolio_calendar, entry_months=RUN_MONTHS
        )


def test_both_momentum_entry_points_enforce_equivalent_cutoff_rules(
    momentum_features, portfolio_calendar
):
    """One shared validated path, so the two public APIs cannot diverge again."""
    plan = portfolio.momentum_plan(
        momentum_features, calendar=portfolio_calendar, entry_months=RUN_MONTHS
    )
    direct = portfolio.momentum_targets(
        momentum_features, calendar=portfolio_calendar, entry_months=RUN_MONTHS
    )
    pd.testing.assert_frame_equal(plan.targets, direct)

    broken = momentum_features.copy()
    broken["feature_asof"] = broken["execution_at"] - pd.Timedelta("1s")
    errors = []
    for call in (
        lambda: portfolio.momentum_targets(
            broken, calendar=portfolio_calendar, entry_months=RUN_MONTHS
        ),
        lambda: portfolio.momentum_plan(
            broken, calendar=portfolio_calendar, entry_months=RUN_MONTHS
        ),
        lambda: portfolio.momentum_targets(broken, calendar=portfolio_calendar),
    ):
        with pytest.raises(DataContractError) as caught:
            call()
        errors.append(str(caught.value))
    assert len({error for error in errors}) == 1


# --- P2-3: only the requested cohorts are read ----------------------------


def test_an_unrequested_cohorts_defect_cannot_fail_or_change_a_run(
    momentum_features, portfolio_calendar
):
    """March's scores belong to March. A January-February run must not read them."""
    window = RUN_MONTHS[:2]
    clean = portfolio.momentum_plan(
        momentum_features, calendar=portfolio_calendar, entry_months=window
    )
    assert list(clean.targets["entry_month"].unique()) == list(window)

    march = momentum_features["entry_month"] == pd.Timestamp("2010-03-01")
    variants = {}
    nan = momentum_features.copy()
    nan.loc[march, "mom_12_skip1"] = float("nan")
    variants["nonfinite March"] = nan
    short = momentum_features.loc[~(march & (momentum_features["ticker"] == "XLK"))]
    variants["incomplete March"] = short
    late = momentum_features.copy()
    late.loc[march, "feature_asof"] = late.loc[march, "execution_at"]
    variants["March cutoff at execution"] = late
    swapped = momentum_features.copy()
    swapped.loc[march, "mom_12_skip1"] = [
        99.0 if ticker in ("XLU", "XLV", "XLY") else 0.0 for ticker in swapped.loc[march, "ticker"]
    ]
    variants["March scores rewritten"] = swapped

    for label, table in variants.items():
        plan = portfolio.momentum_plan(table, calendar=portfolio_calendar, entry_months=window)
        pd.testing.assert_frame_equal(plan.targets, clean.targets, obj=label)
        pd.testing.assert_frame_equal(plan.ranking, clean.ranking, obj=label)
        assert plan.boundaries == clean.boundaries, label
        assert plan.liquidation_session == clean.liquidation_session, label
        assert plan.entry_months == clean.entry_months, label
        pd.testing.assert_frame_equal(
            portfolio.momentum_targets(table, calendar=portfolio_calendar, entry_months=window),
            clean.targets,
            obj=label,
        )


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_requesting_the_defective_cohort_fails_with_the_right_error(
    entry_point, momentum_features, portfolio_calendar
):
    """Validation is strict for every requested month, and skips none of them."""
    march = momentum_features["entry_month"] == pd.Timestamp("2010-03-01")
    nan = momentum_features.copy()
    nan.loc[march, "mom_12_skip1"] = float("nan")
    with pytest.raises(DataContractError, match="nonfinite_mom_12_skip1"):
        momentum_targets_from(
            entry_point, nan, calendar=portfolio_calendar, entry_months=RUN_MONTHS[:3]
        )

    short = momentum_features.loc[~(march & (momentum_features["ticker"] == "XLK"))]
    with pytest.raises(DataContractError, match="incomplete_cohort"):
        momentum_targets_from(
            entry_point, short, calendar=portfolio_calendar, entry_months=RUN_MONTHS[:3]
        )


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
@pytest.mark.parametrize("month", ["2010-01-01", "2010-02-01"])
def test_a_malformed_requested_cohort_fails(
    entry_point, month, momentum_features, portfolio_calendar
):
    """A defect inside the window is an error, never an automatic exclusion."""
    window = RUN_MONTHS[:2]
    mask = momentum_features["entry_month"] == pd.Timestamp(month)
    broken = momentum_features.copy()
    broken.loc[mask, "mom_12_skip1"] = float("inf")
    with pytest.raises(DataContractError, match="nonfinite_mom_12_skip1"):
        momentum_targets_from(entry_point, broken, calendar=portfolio_calendar, entry_months=window)

    missing = momentum_features.loc[~mask]
    with pytest.raises(DataContractError, match="missing_entry_month"):
        momentum_targets_from(
            entry_point, missing, calendar=portfolio_calendar, entry_months=window
        )


@pytest.mark.parametrize("entry_point", MOMENTUM_ENTRY_POINTS)
def test_a_requested_month_absent_from_the_table_is_refused(
    entry_point, momentum_features, portfolio_calendar
):
    """An absent cohort fails explicitly rather than shortening the run in silence."""
    longer = features.entry_month_range("2010-01-01", "2010-05-01")
    with pytest.raises(DataContractError, match="missing_entry_month"):
        momentum_targets_from(
            entry_point, momentum_features, calendar=portfolio_calendar, entry_months=longer
        )


def test_shuffled_rows_and_extra_valid_months_leave_the_window_unchanged(
    momentum_features, portfolio_calendar, development_calendar
):
    """Selection depends on the requested cross-sections alone, in any row order.

    The wider calendar is the same pinned XNYS schedule over a longer range, so the
    decision timing of every month here is identical; it only lets a May 2010 cohort
    exist, which the four-month fixture calendar cannot resolve an exit for.
    """
    window = RUN_MONTHS[:2]
    expected = portfolio.momentum_plan(
        momentum_features, calendar=portfolio_calendar, entry_months=window
    )
    shuffled = momentum_features.sample(frac=1.0, random_state=19).reset_index(drop=True)
    assert not shuffled.equals(momentum_features)
    actual = portfolio.momentum_plan(shuffled, calendar=portfolio_calendar, entry_months=window)
    pd.testing.assert_frame_equal(actual.targets, expected.targets)
    pd.testing.assert_frame_equal(actual.ranking, expected.ranking)
    assert actual.boundaries == expected.boundaries

    # A further valid month the run does not request changes nothing either.
    assert features.decision_timing(development_calendar, "2010-01-01") == features.decision_timing(
        portfolio_calendar, "2010-01-01"
    )
    extra = momentum_feature_table(
        development_calendar, {"2010-05": descending_scores(list(reversed(UNIVERSE)))}
    )
    widened = pd.concat([momentum_features, extra], ignore_index=True)
    enlarged = portfolio.momentum_plan(widened, calendar=development_calendar, entry_months=window)
    pd.testing.assert_frame_equal(enlarged.targets, expected.targets)
    pd.testing.assert_frame_equal(enlarged.ranking, expected.ranking)
    assert enlarged.boundaries == expected.boundaries
    assert enlarged.liquidation_session == expected.liquidation_session


def test_no_entry_months_requests_every_cohort_and_validates_each(
    momentum_features, portfolio_calendar
):
    """Omitting the window means every month in the table, each validated strictly."""
    everything = portfolio.momentum_targets(momentum_features, calendar=portfolio_calendar)
    windowed = portfolio.momentum_targets(
        momentum_features, calendar=portfolio_calendar, entry_months=RUN_MONTHS
    )
    pd.testing.assert_frame_equal(everything, windowed)

    march = momentum_features["entry_month"] == pd.Timestamp("2010-03-01")
    nan = momentum_features.copy()
    nan.loc[march, "mom_12_skip1"] = float("nan")
    with pytest.raises(DataContractError, match="nonfinite_mom_12_skip1"):
        portfolio.momentum_targets(nan, calendar=portfolio_calendar)


# =========================================================================
# 8. Codex review corrections (STR-008 round two): selection flags
# =========================================================================


@pytest.fixture
def momentum_ranking(portfolio_calendar) -> pd.DataFrame:
    """A valid single-month momentum ranking, strictly ordered XLB first."""
    table = momentum_feature_table(
        portfolio_calendar, {"2010-01": descending_scores(list(UNIVERSE))}
    )
    scores = portfolio.momentum_scores(table, calendar=portfolio_calendar)
    return portfolio.rank_cross_section(scores, strategy_id=portfolio.STRATEGY_MOMENTUM)


def with_fourth_flag(ranking: pd.DataFrame, value: object) -> pd.DataFrame:
    """Replace the fourth-ranked selection flag, in an object column."""
    tampered = ranking.copy()
    tampered["selected"] = tampered["selected"].astype(object)
    tampered.loc[tampered["rank"] == 4, "selected"] = value
    return tampered


def test_a_missing_fourth_selection_flag_cannot_fund_a_fourth_holding(momentum_ranking):
    """The exact reproduction: a NaN flag funded XLI and summed the month to 4/3.

    Counting and allocating read the column twice, and the two readings disagreed:
    ``sum`` skipped the missing value, so the reserved-size check still saw three,
    while ``bool(float("nan"))`` is ``True``, so the fourth name was funded.
    """
    tampered = with_fourth_flag(momentum_ranking, float("nan"))
    # The premise, stated independently of the engine.
    assert tampered.loc[tampered["rank"] == 4, "selected"].isna().all()
    assert int(tampered.groupby(["strategy_id", "entry_month"])["selected"].sum().iloc[0]) == 3
    assert bool(float("nan")) is True

    outcome = None
    with pytest.raises(DataContractError, match="invalid_selection_flag") as caught:
        outcome = portfolio.targets_from_ranking(tampered)
    assert outcome is None

    message = str(caught.value)
    assert "XLI" in message  # the offending row is named
    assert "2010-01" in message
    assert portfolio.STRATEGY_MOMENTUM in message
    assert "float=nan" in message


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("python_nan", float("nan")),
        ("numpy_nan", np.nan),
        ("pandas_na", pd.NA),
        ("none", None),
        ("numeric_zero", 0),
        ("numeric_one", 1),
        ("numpy_float", np.float64(1.0)),
        ("string_false", "False"),
        ("string_true", "True"),
        ("empty_string", ""),
    ],
)
def test_a_non_boolean_selection_flag_is_refused_not_coerced(label, value, momentum_ranking):
    """Having a truth value is not the same as stating a decision."""
    with pytest.raises(DataContractError, match="invalid_selection_flag"):
        portfolio.targets_from_ranking(with_fourth_flag(momentum_ranking, value))


def test_a_null_in_a_nullable_boolean_column_is_refused(momentum_ranking):
    """The same rule applies to pandas' own boolean dtype, not only object columns."""
    nullable = momentum_ranking.copy()
    nullable["selected"] = pd.array(
        [True, True, True, None, False, False, False, False, False], dtype="boolean"
    )
    assert nullable["selected"].dtype == pd.BooleanDtype()
    with pytest.raises(DataContractError, match="invalid_selection_flag"):
        portfolio.targets_from_ranking(nullable)


@pytest.mark.parametrize("dtype", ["int64", "float64", "str"])
def test_a_whole_column_of_non_booleans_is_refused(dtype, momentum_ranking):
    """A column of 0/1 or of "True"/"False" is not a selection."""
    recast = momentum_ranking.copy()
    recast["selected"] = recast["selected"].astype(dtype)
    with pytest.raises(DataContractError, match="invalid_selection_flag"):
        portfolio.targets_from_ranking(recast)


def test_a_genuine_fourth_selection_is_refused_under_the_reserved_identifier(
    momentum_ranking,
):
    """Four real holdings is the reserved-size finding, caught by its own rule."""
    fourth = momentum_ranking.copy()
    fourth.loc[fourth["rank"] == 4, "selected"] = True
    with pytest.raises(DataContractError, match="reserved_strategy_selection_size"):
        portfolio.targets_from_ranking(fourth)


def test_a_ranking_that_selects_nothing_is_refused(momentum_ranking):
    """An empty portfolio cannot be published; it is not a target table."""
    nothing = momentum_ranking.copy()
    nothing["selected"] = False
    with pytest.raises(DataContractError, match="selection_size"):
        portfolio.targets_from_ranking(nothing)


@pytest.mark.parametrize("flavour", ["numpy_bool_column", "python_bools", "pandas_boolean"])
def test_every_genuine_boolean_representation_is_accepted(flavour, momentum_ranking):
    """Three holdings at one third each, six at zero, and the month sums to one."""
    frame = momentum_ranking.copy()
    if flavour == "python_bools":
        frame["selected"] = [bool(value) for value in frame["selected"]]
        frame["selected"] = frame["selected"].astype(object)
        assert all(isinstance(value, bool) for value in frame["selected"])
    elif flavour == "pandas_boolean":
        frame["selected"] = pd.array([bool(value) for value in frame["selected"]], dtype="boolean")
    else:
        assert frame["selected"].dtype == np.dtype(bool)
        assert all(isinstance(value, bool | np.bool_) for value in frame["selected"])

    targets = portfolio.targets_from_ranking(frame)
    held = targets.loc[targets["weight"] > 0.0]
    assert sorted(held["ticker"]) == ["XLB", "XLE", "XLF"]
    assert held["weight"].to_list() == [1 / 3] * 3
    assert len(held) == 3
    zeros = targets.loc[targets["weight"] == 0.0]
    assert sorted(zeros["ticker"]) == ["XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    assert len(zeros) == 6
    assert math.fsum(targets["weight"]) == pytest.approx(1.0, abs=portfolio.WEIGHT_SUM_TOLERANCE)


def test_np_bool_objects_in_an_object_column_are_accepted(momentum_ranking):
    """A NumPy boolean is a boolean, whatever the column's dtype says.

    Built as an object array of ``np.bool_`` scalars, because pandas unboxes its own
    boolean columns to Python ``bool`` on iteration and would not exercise the
    ``np.bool_`` branch otherwise.
    """
    frame = momentum_ranking.copy()
    boxed = np.empty(len(frame), dtype=object)
    for position, value in enumerate(frame["selected"]):
        boxed[position] = np.bool_(value)
    frame["selected"] = boxed
    assert frame["selected"].dtype == np.dtype(object)
    assert all(isinstance(value, np.bool_) for value in frame["selected"])
    assert not any(type(value) is bool for value in frame["selected"])
    targets = portfolio.targets_from_ranking(frame)
    pd.testing.assert_frame_equal(targets, portfolio.targets_from_ranking(momentum_ranking))


@pytest.mark.parametrize("top_k", [1, 2, 5, 9])
def test_a_separately_identified_strategy_keeps_its_configurable_size(top_k, portfolio_calendar):
    """Validated flags do not restrict the generic helper's approved configurability."""
    table = momentum_feature_table(
        portfolio_calendar, {"2010-01": descending_scores(list(UNIVERSE))}
    )
    scores = portfolio.momentum_scores(table, calendar=portfolio_calendar)
    ranking = portfolio.rank_cross_section(scores, strategy_id="probe", top_k=top_k)
    targets = portfolio.targets_from_ranking(ranking)
    held = targets.loc[targets["weight"] > 0.0]
    assert len(held) == top_k
    assert sorted(held["ticker"]) == sorted(UNIVERSE)[:top_k]
    assert held["weight"].unique().tolist() == [pytest.approx(1.0 / top_k)]
    assert math.fsum(targets["weight"]) == pytest.approx(1.0, abs=portfolio.WEIGHT_SUM_TOLERANCE)


def test_validated_flags_leave_tie_breaking_unchanged(portfolio_calendar):
    """Nine tied scores still resolve to XLB, XLE and XLF, at one third each."""
    tied = momentum_feature_table(portfolio_calendar, {"2010-01": dict.fromkeys(UNIVERSE, 0.05)})
    targets = portfolio.momentum_targets(tied, calendar=portfolio_calendar)
    held = targets.loc[targets["weight"] > 0.0]
    assert held["ticker"].to_list() == ["XLB", "XLE", "XLF"]
    assert held["weight"].to_list() == [1 / 3] * 3
    assert math.fsum(targets["weight"]) == pytest.approx(1.0, abs=portfolio.WEIGHT_SUM_TOLERANCE)
