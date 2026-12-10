"""STR-007 exact self-financing accounting tests.

Every expectation is derived independently from ``docs/portfolio_accounting.md`` --
from the specification's own closed forms, or by hand from stated price levels -- and
never by calling the engine twice. Where the contract prints a six-decimal figure, the
assertion is against the unrounded analytic value and the printed figure is quoted
beside it.

The recurring constants are the contract's: 100,000 of initial cash and a 10 bps fee,
for which an initial entry invests ``100000 / 1.001`` and pays ``0.1 / 1.001`` hundred
in fees. All prices here are synthetic. No real market data and no holdout outcome is
read, and no strategy is evaluated: the engine is driven only by the boundaries,
targets, prices and cost rate each test supplies.

All offline and deterministic.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from decimal import Decimal, getcontext

import numpy as np
import pandas as pd
import pytest
from conftest import flat_close, monthly_boundaries, path_close, synthetic_prices

from strata import data, portfolio

getcontext().prec = 60

C = portfolio.PRIMARY_COST_RATE  # 0.0010, the protocol's primary cost scenario
V0 = portfolio.DEFAULT_INITIAL_CASH  # 100,000

# --- independently stated contract arithmetic -----------------------------

# Fixture A: the entry equation reduces to V_plus = V0 / (1 + c).
ENTRY_NAV = V0 / 1.001  # 99,900.099900
ENTRY_HOLDING = ENTRY_NAV / 3  # 33,300.033300
ENTRY_FEE = C * ENTRY_NAV  # 99.900100

# Fixture B: for the spec's sign pattern, K = c * (50000 - (100000 - K) / 3), so
# K * (1 - c/3) = c * (50000 - 100000/3). Solved here, not by the engine.
DRIFT_FEE = C * (50_000.0 - 100_000.0 / 3) / (1 - C / 3)  # 16.672224
DRIFT_NAV = 100_000.0 - DRIFT_FEE  # 99,983.327776
DRIFT_TARGET = DRIFT_NAV / 3  # 33,327.775925

# Fixture C: selling everything and buying a disjoint set gives V(1+c) = V_minus - cV,
# hence V_plus = V_minus (1 - c) / (1 + c).
REPLACEMENT_NAV = 100_000.0 * (1 - C) / (1 + C)  # 99,800.199800
REPLACEMENT_NOTIONAL = 100_000.0 + REPLACEMENT_NAV  # 199,800.199800
REPLACEMENT_FEE = C * REPLACEMENT_NOTIONAL  # 199.800200

# Fixture D: a flat-price round trip keeps (1 - c) / (1 + c) of initial wealth.
ROUND_TRIP_CASH = V0 * (1 - C) / (1 + C)  # 99,800.199800
ROUND_TRIP_RETURN = (1 - C) / (1 + C) - 1  # -0.001998001998

# Fixture E: a +10% path to the terminal exit.
BOUNDARY_RETURN = 1.10 * (0.999 / 1.001) - 1  # 0.097802197802

THIRDS = {"XLB": 1 / 3, "XLE": 1 / 3, "XLF": 1 / 3}
EXACT = 1e-12  # relative tolerance for values the contract makes analytically exact


def ledger_for(
    calendar: pd.DataFrame,
    *,
    close_fn,
    schedule,
    liquidation: str | pd.Timestamp = None,
    tickers=("XLB", "XLE", "XLF", "XLI"),
    cost_rate: float = C,
    initial_cash: float = V0,
    strategy_id: str = "fixture",
    risk_free: pd.DataFrame | None = None,
) -> portfolio.Ledger:
    """Run one scenario over synthetic prices and a monthly boundary schedule."""
    prices = synthetic_prices(calendar, tickers=tickers, close_fn=close_fn)
    return portfolio.run_ledger(
        prices,
        calendar=calendar,
        boundaries=monthly_boundaries(calendar, schedule),
        liquidation_session=liquidation,
        cost_rate=cost_rate,
        initial_cash=initial_cash,
        strategy_id=strategy_id,
        risk_free=risk_free,
    )


@pytest.fixture
def first_sessions(portfolio_calendar):
    """The first exchange session of each month the fixtures execute on."""
    return {
        f"{year}-{month:02d}": data.first_session_of_month(portfolio_calendar, year, month)
        for year, month in ((2010, 1), (2010, 2), (2010, 3), (2010, 4), (2010, 5))
    }


def event_rows(ledger: portfolio.Ledger, event_type: str) -> pd.DataFrame:
    return ledger.cost_events.loc[ledger.cost_events["event_type"] == event_type]


# --- Fixture A: initial entry ---------------------------------------------


def test_fixture_a_initial_entry_solves_the_contract_values():
    """V_plus = V0 / (1 + c): purchases and the fee together exhaust the cash."""
    solution = portfolio.solve_rebalance(
        {}, THIRDS, cash=V0, cost_rate=C, event_type=portfolio.EVENT_ENTRY
    )

    assert solution.post_nav == pytest.approx(ENTRY_NAV, rel=EXACT)
    assert solution.post_nav == pytest.approx(99_900.099900, abs=1e-6)
    for ticker in THIRDS:
        assert solution.post_values[ticker] == pytest.approx(ENTRY_HOLDING, rel=EXACT)
        assert solution.post_values[ticker] == pytest.approx(33_300.033300, abs=1e-6)
    assert solution.fee == pytest.approx(ENTRY_FEE, rel=EXACT)
    assert solution.fee == pytest.approx(99.900100, abs=1e-6)
    assert solution.traded_notional == pytest.approx(ENTRY_NAV, rel=EXACT)
    # Purchases plus the fee are exactly the starting cash: nothing is funded outside.
    assert solution.traded_notional + solution.fee == pytest.approx(V0, rel=EXACT)
    assert abs(solution.cash_after) <= portfolio.tolerance(V0)
    assert abs(solution.root_residual) <= portfolio.tolerance(V0)


def test_fixture_a_entry_holds_exact_target_weights_and_no_negative_cash():
    solution = portfolio.solve_rebalance({}, THIRDS, cash=V0, cost_rate=C)
    for ticker in THIRDS:
        assert solution.post_values[ticker] / solution.post_nav == pytest.approx(1 / 3, rel=EXACT)
    assert solution.cash_after <= portfolio.tolerance(V0)
    assert all(value >= 0.0 for value in solution.post_values.values())


@pytest.mark.parametrize("scale", [0.0001, 0.37, 1.0, 12.5, 1_000.0])
def test_fixture_a_entry_is_scale_invariant(scale):
    """Positive rescaling changes the dollars, never the proportions."""
    solution = portfolio.solve_rebalance({}, THIRDS, cash=V0 * scale, cost_rate=C)
    assert solution.post_nav == pytest.approx(ENTRY_NAV * scale, rel=EXACT)
    assert solution.fee == pytest.approx(ENTRY_FEE * scale, rel=EXACT)
    assert solution.post_nav / (V0 * scale) == pytest.approx(1 / 1.001, rel=EXACT)


def test_fixture_a_entry_through_the_ledger(portfolio_calendar, first_sessions):
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-01": THIRDS},
        liquidation=first_sessions["2010-02"],
    )
    entry = event_rows(ledger, portfolio.EVENT_ENTRY).iloc[0]

    assert entry["pre_nav"] == pytest.approx(V0, rel=EXACT)
    assert entry["post_nav"] == pytest.approx(ENTRY_NAV, rel=EXACT)
    assert entry["fee"] == pytest.approx(ENTRY_FEE, rel=EXACT)
    assert entry["cash_before"] == pytest.approx(V0, rel=EXACT)
    assert abs(entry["cash_after"]) <= portfolio.tolerance(V0)
    # The first daily row's marked NAV is the pre-trade cash anchor.
    first = ledger.daily_nav.iloc[0]
    assert first["marked_nav"] == pytest.approx(V0, rel=EXACT)
    assert first["event_type"] == portfolio.EVENT_ENTRY
    assert first["post_event_nav"] == pytest.approx(ENTRY_NAV, rel=EXACT)


# --- Fixture B: drift with unchanged target weights -----------------------


def test_fixture_b_unchanged_targets_still_require_trades():
    """Drifted weights (0.40, 0.35, 0.25) are rebalanced back to thirds."""
    pre = {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0}
    solution = portfolio.solve_rebalance(pre, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, cost_rate=C)

    assert solution.pre_nav == pytest.approx(100_000.0, rel=EXACT)
    assert solution.fee == pytest.approx(DRIFT_FEE, rel=EXACT)
    assert solution.fee == pytest.approx(16.672224, abs=1e-6)
    assert solution.post_nav == pytest.approx(DRIFT_NAV, rel=EXACT)
    assert solution.post_nav == pytest.approx(99_983.327776, abs=1e-6)
    for ticker in pre:
        assert solution.post_values[ticker] == pytest.approx(DRIFT_TARGET, rel=EXACT)
        assert solution.post_values[ticker] == pytest.approx(33_327.775925, abs=1e-6)


def test_fixture_b_trades_and_notional_match_the_contract():
    pre = {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0}
    solution = portfolio.solve_rebalance(pre, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, cost_rate=C)

    assert solution.trades["A"] == pytest.approx(DRIFT_TARGET - 40_000.0, rel=EXACT)
    assert solution.trades["A"] == pytest.approx(-6_672.224075, abs=1e-6)
    assert solution.trades["B"] == pytest.approx(-1_672.224075, abs=1e-6)
    assert solution.trades["C"] == pytest.approx(+8_327.775925, abs=1e-6)
    expected_notional = (
        (40_000.0 - DRIFT_TARGET) + (35_000.0 - DRIFT_TARGET) + (DRIFT_TARGET - 25_000.0)
    )
    assert solution.traded_notional == pytest.approx(expected_notional, rel=EXACT)
    assert solution.traded_notional == pytest.approx(16_672.224075, abs=1e-6)
    # The net sale proceeds fund the fee exactly: two sales, one purchase, no cash left.
    sales = -(solution.trades["A"] + solution.trades["B"])
    assert sales - solution.trades["C"] == pytest.approx(solution.fee, rel=1e-9)
    assert abs(solution.root_residual) <= portfolio.tolerance(solution.pre_nav)
    assert abs(solution.cash_residual) <= portfolio.tolerance(solution.pre_nav)


def test_fixture_b_arises_from_the_stated_return_path():
    """+20%, +5% and -25% on three equal holdings produce (40000, 35000, 25000)."""
    equal = 100_000.0 / 3
    assert equal * 1.20 == pytest.approx(40_000.0, rel=EXACT)
    assert equal * 1.05 == pytest.approx(35_000.0, rel=EXACT)
    assert equal * 0.75 == pytest.approx(25_000.0, rel=EXACT)
    drifted = portfolio.solve_rebalance(
        {"A": equal * 1.20, "B": equal * 1.05, "C": equal * 0.75},
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        cost_rate=C,
    )
    assert drifted.post_nav == pytest.approx(DRIFT_NAV, rel=1e-9)
    assert drifted.pre_values["A"] / drifted.pre_nav == pytest.approx(0.40, rel=1e-9)
    assert drifted.pre_values["B"] / drifted.pre_nav == pytest.approx(0.35, rel=1e-9)
    assert drifted.pre_values["C"] / drifted.pre_nav == pytest.approx(0.25, rel=1e-9)


def test_a_portfolio_already_at_its_targets_trades_nothing():
    """The solver's exact no-trade root: V_plus = V_minus, D = 0, K = 0."""
    at_target = {"A": 11_111.0, "B": 11_111.0, "C": 11_111.0}
    solution = portfolio.solve_rebalance(
        at_target, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, cost_rate=C
    )
    assert solution.traded_notional == 0.0
    assert solution.fee == 0.0
    assert solution.post_nav == pytest.approx(solution.pre_nav, rel=EXACT)
    assert solution.traded_notional_ratio == 0.0
    assert all(trade == pytest.approx(0.0, abs=1e-9) for trade in solution.trades.values())


# --- Fixture C: complete replacement --------------------------------------


def test_fixture_c_complete_replacement_pays_on_both_legs():
    pre = {"A": 30_000.0, "B": 45_000.0, "C": 25_000.0, "D": 0.0, "E": 0.0, "F": 0.0}
    solution = portfolio.solve_rebalance(pre, {"D": 1 / 3, "E": 1 / 3, "F": 1 / 3}, cost_rate=C)

    assert solution.post_nav == pytest.approx(REPLACEMENT_NAV, rel=EXACT)
    assert solution.post_nav == pytest.approx(99_800.199800, abs=1e-6)
    assert solution.traded_notional == pytest.approx(REPLACEMENT_NOTIONAL, rel=EXACT)
    assert solution.traded_notional == pytest.approx(199_800.199800, abs=1e-6)
    assert solution.fee == pytest.approx(REPLACEMENT_FEE, rel=EXACT)
    assert solution.fee == pytest.approx(199.800200, abs=1e-6)
    # Sales are the whole old portfolio; purchases are reduced to fund the fee.
    sales = -sum(trade for trade in solution.trades.values() if trade < 0)
    purchases = sum(trade for trade in solution.trades.values() if trade > 0)
    assert sales == pytest.approx(100_000.0, rel=EXACT)
    assert purchases == pytest.approx(REPLACEMENT_NAV, rel=EXACT)
    assert sales - purchases == pytest.approx(solution.fee, rel=1e-9)


def test_fixture_c_costs_about_twenty_basis_points_not_two_hundred_dollars():
    """The fee is charged on both legs, so it is not the single-leg 200 dollars."""
    pre = {"A": 30_000.0, "B": 45_000.0, "C": 25_000.0}
    solution = portfolio.solve_rebalance(pre, {"D": 1 / 3, "E": 1 / 3, "F": 1 / 3}, cost_rate=C)
    assert solution.fee > 199.0
    assert solution.fee != pytest.approx(200.0, abs=1e-3)
    assert solution.traded_notional_ratio == pytest.approx(1.998001998, abs=1e-9)
    assert solution.half_turnover_ratio == pytest.approx(0.999000999, abs=1e-9)


def test_partial_overlap_nets_dollar_changes_before_fees():
    """Only the actual dollar change of an overlapping holding is charged."""
    pre = {"A": 40_000.0, "B": 30_000.0, "C": 30_000.0, "D": 0.0}
    weights = {"B": 0.5, "C": 0.2, "D": 0.3}
    solution = portfolio.solve_rebalance(pre, weights, cost_rate=C)

    post = solution.post_nav
    expected = {
        "A": -40_000.0,
        "B": 0.5 * post - 30_000.0,
        "C": 0.2 * post - 30_000.0,
        "D": 0.3 * post,
    }
    for ticker, trade in expected.items():
        assert solution.trades[ticker] == pytest.approx(trade, rel=1e-9)
    assert solution.traded_notional == pytest.approx(
        sum(abs(trade) for trade in expected.values()), rel=1e-9
    )
    assert solution.fee == pytest.approx(C * solution.traded_notional, rel=EXACT)
    # B's full 50% target is not traded, only its change from 30,000.
    assert abs(solution.trades["B"]) < 0.5 * post
    assert abs(solution.root_residual) <= portfolio.tolerance(solution.pre_nav)


# --- Fixture D: liquidation and the flat-price round trip ------------------


def test_fixture_d_liquidating_a_marked_portfolio_costs_exactly_the_fee():
    """100,000 of marked holdings at 10 bps leaves 99,900 in cash."""
    solution = portfolio.solve_liquidation(
        {"A": 50_000.0, "B": 30_000.0, "C": 20_000.0}, cost_rate=C
    )
    assert solution.fee == pytest.approx(100.0, rel=EXACT)
    assert solution.cash_after == pytest.approx(99_900.0, rel=EXACT)
    assert solution.post_nav == pytest.approx(99_900.0, rel=EXACT)
    assert solution.traded_notional == pytest.approx(100_000.0, rel=EXACT)
    assert all(value == 0.0 for value in solution.post_values.values())
    assert solution.event_type == portfolio.EVENT_LIQUIDATION


def test_fixture_d_liquidating_fixture_as_holdings_is_a_different_number():
    """Fixture A's holdings are already cost-reduced, so they realize less."""
    entry = portfolio.solve_rebalance({}, THIRDS, cash=V0, cost_rate=C)
    exit_solution = portfolio.solve_liquidation(dict(entry.post_values), cost_rate=C)

    assert exit_solution.cash_after == pytest.approx(ROUND_TRIP_CASH, rel=EXACT)
    assert exit_solution.cash_after == pytest.approx(99_800.199800, abs=1e-6)
    assert exit_solution.cash_after != pytest.approx(99_900.0, abs=1.0)
    # Each leg is charged once, and the two fees are equal on a flat path.
    assert entry.fee == pytest.approx(ENTRY_FEE, rel=EXACT)
    assert exit_solution.fee == pytest.approx(ENTRY_FEE, rel=EXACT)
    assert entry.fee + exit_solution.fee == pytest.approx(2 * 99.900100, abs=1e-6)


def test_fixture_d_flat_price_round_trip_through_the_ledger(portfolio_calendar, first_sessions):
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-01": THIRDS},
        liquidation=first_sessions["2010-03"],
    )
    assert ledger.final_cash == pytest.approx(ROUND_TRIP_CASH, rel=EXACT)
    assert ledger.final_cash == pytest.approx(99_800.199800, abs=1e-6)
    assert ledger.wealth_return == pytest.approx(ROUND_TRIP_RETURN, rel=1e-9)
    assert ledger.wealth_return == pytest.approx(-0.001998001998, abs=1e-12)
    # Exactly two fee events, and no third charged on holding the resulting cash.
    assert list(ledger.cost_events["event_type"]) == [
        portfolio.EVENT_ENTRY,
        portfolio.EVENT_LIQUIDATION,
    ]
    assert ledger.total_fees == pytest.approx(2 * ENTRY_FEE, rel=EXACT)
    assert float(ledger.daily_nav["fee"].sum()) == pytest.approx(ledger.total_fees, rel=EXACT)


def test_no_new_portfolio_is_opened_at_the_terminal_boundary(portfolio_calendar, first_sessions):
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-01": THIRDS, "2010-02": THIRDS},
        liquidation=first_sessions["2010-03"],
    )
    last = ledger.daily_nav.iloc[-1]
    assert last["event_type"] == portfolio.EVENT_LIQUIDATION
    assert last["risky_value"] == pytest.approx(0.0, abs=1e-9)
    assert last["cash"] == pytest.approx(ledger.final_cash, rel=EXACT)
    final_holdings = ledger.holdings.loc[
        (ledger.holdings["session_date"] == last["session_date"])
        & (ledger.holdings["event_phase"] == portfolio.PHASE_POST)
    ]
    assert (final_holdings["value"] == 0.0).all()
    assert (final_holdings["units"] == 0.0).all()
    # The liquidation session carries no entry or rebalance.
    assert ledger.cost_events.loc[
        ledger.cost_events["boundary"] == last["session_date"], "event_type"
    ].tolist() == [portfolio.EVENT_LIQUIDATION]


# --- Fixture E: boundary return attribution -------------------------------


def test_fixture_e_terminal_interval_return_is_exact(portfolio_calendar, first_sessions):
    """A +10% path from fixture A's entry to the terminal exit."""
    exit_session = first_sessions["2010-03"]
    sessions = list(data.session_index(portfolio_calendar))
    entry_index = sessions.index(first_sessions["2010-01"])
    exit_index = sessions.index(exit_session)
    levels = [100.0] * (exit_index + 1)
    for position in range(entry_index + 1, exit_index + 1):
        levels[position] = 110.0

    ledger = ledger_for(
        portfolio_calendar,
        close_fn=path_close({ticker: levels for ticker in THIRDS}),
        schedule={"2010-01": THIRDS},
        liquidation=exit_session,
    )
    interval = ledger.interval_returns.iloc[0]

    assert interval["net_return"] == pytest.approx(BOUNDARY_RETURN, rel=1e-12)
    assert interval["net_return"] == pytest.approx(0.097802197802, abs=1e-12)
    assert interval["start_nav"] == pytest.approx(V0, rel=EXACT)
    assert interval["end_nav"] == pytest.approx(ENTRY_NAV * 1.10 * 0.999, rel=EXACT)
    assert bool(interval["terminal"])
    assert ledger.final_cash == pytest.approx(ENTRY_NAV * 1.10 * 0.999, rel=EXACT)
    # Exit value before liquidation, then the terminal fee on that value.
    liquidation = event_rows(ledger, portfolio.EVENT_LIQUIDATION).iloc[0]
    assert liquidation["pre_nav"] == pytest.approx(ENTRY_NAV * 1.10, rel=EXACT)
    assert liquidation["fee"] == pytest.approx(C * ENTRY_NAV * 1.10, rel=EXACT)


def test_old_holdings_earn_the_execution_day_return_and_new_ones_do_not(
    portfolio_calendar, first_sessions
):
    """The jump on a rebalance session accrues to what was held, not to what is bought."""
    sessions = list(data.session_index(portfolio_calendar))
    entry_index = sessions.index(first_sessions["2010-01"])
    rebalance_index = sessions.index(first_sessions["2010-02"])
    terminal = first_sessions["2010-03"]
    terminal_index = sessions.index(terminal)

    # XLB is held first and jumps 50% on the rebalance session; XLI is bought there and
    # doubles on that same session, which the new holding must not receive.
    xlb = [100.0] * (terminal_index + 1)
    xli = [100.0] * (terminal_index + 1)
    for position in range(rebalance_index, terminal_index + 1):
        xlb[position] = 150.0
        xli[position] = 200.0

    ledger = ledger_for(
        portfolio_calendar,
        close_fn=path_close({"XLB": xlb, "XLI": xli}),
        schedule={"2010-01": {"XLB": 1.0}, "2010-02": {"XLI": 1.0}},
        liquidation=terminal,
    )
    rebalance = event_rows(ledger, portfolio.EVENT_REBALANCE).iloc[0]

    # Marked pre-trade NAV carries XLB's execution-day +50%.
    assert rebalance["pre_nav"] == pytest.approx(ENTRY_NAV * 1.5, rel=EXACT)
    expected_post = ENTRY_NAV * 1.5 * (1 - C) / (1 + C)
    assert rebalance["post_nav"] == pytest.approx(expected_post, rel=EXACT)

    # The new XLI holding is worth exactly the solved NAV at that close, and XLI's own
    # +100% on that session does not touch it.
    nav = ledger.daily_nav.set_index("session_date")
    assert nav.loc[sessions[rebalance_index], "post_event_nav"] == pytest.approx(
        expected_post, rel=EXACT
    )
    assert nav.loc[sessions[rebalance_index + 1], "marked_nav"] == pytest.approx(
        expected_post, rel=EXACT
    )
    assert ledger.final_cash == pytest.approx(expected_post * (1 - C), rel=EXACT)
    assert entry_index < rebalance_index


def test_multiple_intervals_telescope_to_final_wealth(portfolio_calendar, first_sessions):
    sessions = list(data.session_index(portfolio_calendar))
    terminal = first_sessions["2010-04"]
    levels = [100.0 + 0.5 * position for position in range(len(sessions))]

    ledger = ledger_for(
        portfolio_calendar,
        close_fn=path_close({"XLB": levels, "XLE": list(reversed(levels))}),
        schedule={
            "2010-01": THIRDS,
            "2010-02": {"XLB": 0.5, "XLI": 0.5},
            "2010-03": {"XLE": 0.25, "XLF": 0.25, "XLI": 0.5},
        },
        liquidation=terminal,
    )
    assert len(ledger.interval_returns) == 3
    compounded = float(np.prod(1.0 + ledger.interval_returns["net_return"].to_numpy()))
    assert compounded == pytest.approx(ledger.final_cash / V0, rel=1e-12)
    assert ledger.compounded_interval_return == pytest.approx(ledger.wealth_return, rel=1e-12)
    assert abs(ledger.interval_reconciliation_residual) <= portfolio.tolerance(1.0)
    # One interval's exit NAV is the next one's start NAV, so no fee is double counted.
    rows = ledger.interval_returns
    for position in range(len(rows) - 1):
        assert rows.iloc[position]["end_nav"] == pytest.approx(
            rows.iloc[position + 1]["start_nav"], rel=EXACT
        )
    assert bool(rows.iloc[-1]["terminal"])
    assert not rows.iloc[:-1]["terminal"].any()


def test_each_internal_fee_is_charged_exactly_once(portfolio_calendar, first_sessions):
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=path_close({"XLB": [100.0 + position for position in range(200)]}),
        schedule={"2010-01": THIRDS, "2010-02": THIRDS, "2010-03": THIRDS},
        liquidation=first_sessions["2010-04"],
    )
    assert len(ledger.cost_events) == 4
    assert not ledger.cost_events["boundary"].duplicated().any()
    assert float(ledger.daily_nav["fee"].sum()) == pytest.approx(ledger.total_fees, rel=EXACT)
    # A fee appears on its own boundary and nowhere else.
    fee_sessions = set(ledger.daily_nav.loc[ledger.daily_nav["fee"] > 0, "session_date"])
    assert fee_sessions == set(ledger.cost_events["boundary"])
    # Each cohort's own entry fee sits inside its interval, never in its neighbour's.
    for row in ledger.cost_events.itertuples(index=False):
        if row.event_type == portfolio.EVENT_LIQUIDATION:
            continue
        assert row.pre_nav - row.fee == pytest.approx(row.post_nav, rel=1e-9)


def test_fee_events_remain_visible_in_the_daily_path(portfolio_calendar, first_sessions):
    """Flat prices: every drawdown in the daily path is a fee, and it is visible."""
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-01": THIRDS},
        liquidation=first_sessions["2010-03"],
    )
    # Interleave the marked and post-event values into the event path a drawdown walks.
    path = [V0]
    for row in ledger.daily_nav.itertuples(index=False):
        path.extend([row.marked_nav, row.post_event_nav])
    running_max = np.maximum.accumulate(np.asarray(path))
    drawdown = float(np.min(np.asarray(path) / running_max - 1.0))

    assert drawdown < 0.0
    assert drawdown == pytest.approx(ROUND_TRIP_RETURN, rel=1e-9)
    entry = ledger.daily_nav.iloc[0]
    assert entry["post_event_nav"] < entry["marked_nav"]


# --- the exact solver -----------------------------------------------------


@pytest.mark.parametrize(
    ("pre", "weights"),
    [
        ({"A": 0.0, "B": 0.0}, {"A": 0.5, "B": 0.5}),
        ({"A": 100.0, "B": 0.0}, {"A": 0.5, "B": 0.5}),
        ({"A": 1e-9, "B": 1e9}, {"A": 0.5, "B": 0.5}),
        ({"A": 33.0, "B": 33.0, "C": 34.0}, {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}),
        ({"A": 70.0, "B": 30.0}, {"A": 0.3, "B": 0.7}),
        ({"A": 50.0, "B": 50.0}, {"C": 1.0}),
        ({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}, {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4}),
    ],
)
@pytest.mark.parametrize("cost_rate", portfolio.COST_SCENARIOS)
def test_the_solved_root_satisfies_the_contract_equation(pre, weights, cost_rate):
    """Check the equation itself, independently of how the root was found."""
    cash = 10.0
    solution = portfolio.solve_rebalance(pre, weights, cash=cash, cost_rate=cost_rate)
    pre_nav = cash + sum(pre.values())
    restated = solution.post_nav + cost_rate * math.fsum(
        abs(weights.get(ticker, 0.0) * solution.post_nav - value)
        for ticker, value in solution.pre_values.items()
    )
    assert restated == pytest.approx(pre_nav, rel=1e-12)
    assert 0.0 <= solution.post_nav <= pre_nav + portfolio.tolerance(pre_nav)
    assert solution.fee == pytest.approx(cost_rate * solution.traded_notional, rel=EXACT)
    assert abs(solution.cash_residual) <= portfolio.tolerance(pre_nav)
    assert solution.post_nav == pytest.approx(pre_nav - solution.fee, rel=1e-12)


def test_zero_cost_preserves_wealth_exactly():
    solution = portfolio.solve_rebalance(
        {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0},
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        cost_rate=0.0,
    )
    assert solution.post_nav == solution.pre_nav
    assert solution.fee == 0.0
    assert solution.root_residual == 0.0
    assert solution.traded_notional > 0.0
    liquidation = portfolio.solve_liquidation({"A": 100_000.0}, cost_rate=0.0)
    assert liquidation.cash_after == 100_000.0
    assert liquidation.fee == 0.0


def test_zero_cost_conservation_through_the_ledger(portfolio_calendar, first_sessions):
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-01": THIRDS, "2010-02": {"XLE": 0.5, "XLI": 0.5}},
        liquidation=first_sessions["2010-03"],
        cost_rate=0.0,
    )
    assert ledger.final_cash == pytest.approx(V0, rel=EXACT)
    assert ledger.total_fees == 0.0
    assert ledger.wealth_return == pytest.approx(0.0, abs=1e-12)
    # With no fee, every event preserves NAV to within the contract's tolerance; the
    # residue is the representation of a third of a dollar, not an accounting loss.
    drift = (ledger.daily_nav["marked_nav"] - ledger.daily_nav["post_event_nav"]).abs()
    assert float(drift.max()) <= portfolio.tolerance(V0)


def test_holdings_stay_fractional_and_unrounded(portfolio_calendar, first_sessions):
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(level=137.4231),
        schedule={"2010-01": THIRDS},
        liquidation=first_sessions["2010-02"],
    )
    post = ledger.holdings.loc[
        (ledger.holdings["event_phase"] == portfolio.PHASE_POST)
        & (ledger.holdings["ticker"] == "XLB")
    ].iloc[0]
    assert post["value"] == pytest.approx(ENTRY_HOLDING, rel=EXACT)
    assert post["value"] != round(float(post["value"]), 2)
    assert post["units"] == pytest.approx(ENTRY_HOLDING / 137.4231, rel=EXACT)
    assert post["units"] != round(float(post["units"]), 4)


# --- rejected inputs ------------------------------------------------------


@pytest.mark.parametrize(
    "weights",
    [
        {"A": -0.5, "B": 1.5},
        {"A": float("nan"), "B": 1.0},
        {"A": float("inf"), "B": 0.0},
        {"A": 0.5, "B": 0.4},
        {"A": 0.6, "B": 0.6},
        {},
    ],
)
def test_invalid_target_weights_are_rejected(weights):
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance({"A": 100.0, "B": 100.0}, weights, cost_rate=C)
    assert excinfo.value.rules <= {"portfolio.invalid_weight", "portfolio.weight_sum"}
    assert excinfo.value.rules


@pytest.mark.parametrize("cost_rate", [-0.001, 1.0, 1.5, float("nan"), float("inf")])
def test_a_cost_rate_outside_the_unit_interval_is_rejected(cost_rate):
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance({}, {"A": 1.0}, cash=V0, cost_rate=cost_rate)
    assert excinfo.value.rules == {"portfolio.cost_rate_range"}


@pytest.mark.parametrize("initial_cash", [0.0, -100.0, float("nan"), float("inf")])
def test_nonpositive_initial_cash_is_rejected(portfolio_calendar, first_sessions, initial_cash):
    with pytest.raises(data.DataContractError) as excinfo:
        ledger_for(
            portfolio_calendar,
            close_fn=flat_close(),
            schedule={"2010-01": THIRDS},
            liquidation=first_sessions["2010-02"],
            initial_cash=initial_cash,
        )
    assert excinfo.value.rules == {"portfolio.nonpositive_nav"}


def test_a_nonpositive_pre_trade_nav_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance({"A": 0.0}, {"A": 1.0}, cash=0.0, cost_rate=C)
    assert excinfo.value.rules == {"portfolio.nonpositive_nav"}


def test_a_negative_pre_trade_holding_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance({"A": -1.0, "B": 100.0}, {"A": 0.5, "B": 0.5}, cost_rate=C)
    assert excinfo.value.rules == {"portfolio.invalid_pre_value"}


@pytest.mark.parametrize("level", [0.0, -100.0, float("nan"), float("inf")])
def test_nonpositive_or_nonfinite_prices_are_rejected(portfolio_calendar, first_sessions, level):
    def close(ticker, session, index):
        return level if ticker == "XLE" and index == 5 else 100.0

    with pytest.raises(data.DataContractError) as excinfo:
        ledger_for(
            portfolio_calendar,
            close_fn=close,
            schedule={"2010-01": THIRDS},
            liquidation=first_sessions["2010-02"],
        )
    assert excinfo.value.rules == {"daily_prices.nonpositive_price"}


def test_a_missing_price_row_is_rejected(portfolio_calendar, first_sessions):
    """A gap inside the run window is an error, never forward-filled."""
    prices = synthetic_prices(
        portfolio_calendar, tickers=("XLB", "XLE", "XLF"), close_fn=flat_close()
    )
    inside_window = pd.Timestamp("2010-01-15")
    assert first_sessions["2010-01"] < inside_window < first_sessions["2010-02"]
    dropped = prices.loc[
        ~((prices["ticker"] == "XLE") & (prices["session_date"] == inside_window))
    ].reset_index(drop=True)
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.run_ledger(
            dropped,
            calendar=portfolio_calendar,
            boundaries=monthly_boundaries(portfolio_calendar, {"2010-01": THIRDS}),
            liquidation_session=first_sessions["2010-02"],
            cost_rate=C,
            strategy_id="fixture",
        )
    assert excinfo.value.rules <= {"daily_prices.missing_price", "daily_prices.missing_session"}
    assert excinfo.value.rules


def test_duplicate_price_keys_are_rejected(portfolio_calendar, first_sessions):
    prices = synthetic_prices(
        portfolio_calendar, tickers=("XLB", "XLE", "XLF"), close_fn=flat_close()
    )
    doubled = pd.concat([prices, prices.iloc[[0]]], ignore_index=True)
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.run_ledger(
            doubled,
            calendar=portfolio_calendar,
            boundaries=monthly_boundaries(portfolio_calendar, {"2010-01": THIRDS}),
            liquidation_session=first_sessions["2010-02"],
            cost_rate=C,
            strategy_id="fixture",
        )
    assert excinfo.value.rules == {"daily_prices.duplicate_key"}


def test_unsorted_price_rows_give_the_identical_ledger(portfolio_calendar, first_sessions):
    """Row order is incidental; the keys identify the price."""
    prices = synthetic_prices(
        portfolio_calendar,
        tickers=("XLB", "XLE", "XLF"),
        close_fn=path_close({"XLB": [100.0 + position for position in range(200)]}),
    )
    arguments = {
        "calendar": portfolio_calendar,
        "boundaries": monthly_boundaries(
            portfolio_calendar, {"2010-01": THIRDS, "2010-02": THIRDS}
        ),
        "liquidation_session": first_sessions["2010-03"],
        "cost_rate": C,
        "strategy_id": "fixture",
    }
    ordered = portfolio.run_ledger(prices, **arguments)
    shuffled = portfolio.run_ledger(
        prices.sample(frac=1.0, random_state=20100104).reset_index(drop=True), **arguments
    )
    assert shuffled.final_cash == ordered.final_cash
    pd.testing.assert_frame_equal(shuffled.daily_nav, ordered.daily_nav)
    pd.testing.assert_frame_equal(shuffled.holdings, ordered.holdings)
    pd.testing.assert_frame_equal(shuffled.cost_events, ordered.cost_events)
    pd.testing.assert_frame_equal(shuffled.interval_returns, ordered.interval_returns)


def test_a_boundary_off_the_calendar_is_rejected(portfolio_calendar, first_sessions):
    """2010-01-01 is a holiday and 2010-01-02 a Saturday: neither executes a trade."""
    prices = synthetic_prices(
        portfolio_calendar, tickers=("XLB", "XLE", "XLF"), close_fn=flat_close()
    )
    for closed in ("2010-01-01", "2010-01-02", "2010-01-18"):
        with pytest.raises(data.DataContractError) as excinfo:
            portfolio.run_ledger(
                prices,
                calendar=portfolio_calendar,
                boundaries=[
                    portfolio.Boundary(pd.Timestamp("2010-01-01"), pd.Timestamp(closed), THIRDS)
                ],
                liquidation_session=first_sessions["2010-02"],
                cost_rate=C,
                strategy_id="fixture",
            )
        assert excinfo.value.rules == {"portfolio.session_not_in_calendar"}


def test_duplicated_unordered_and_late_boundaries_are_rejected(portfolio_calendar, first_sessions):
    prices = synthetic_prices(
        portfolio_calendar, tickers=("XLB", "XLE", "XLF"), close_fn=flat_close()
    )
    january, february, march = (
        first_sessions[month] for month in ("2010-01", "2010-02", "2010-03")
    )

    def attempt(boundaries, liquidation):
        with pytest.raises(data.DataContractError) as excinfo:
            portfolio.run_ledger(
                prices,
                calendar=portfolio_calendar,
                boundaries=boundaries,
                liquidation_session=liquidation,
                cost_rate=C,
                strategy_id="fixture",
            )
        return excinfo.value.rules

    one = portfolio.Boundary(pd.Timestamp("2010-01-01"), january, THIRDS)
    two = portfolio.Boundary(pd.Timestamp("2010-02-01"), february, THIRDS)

    assert attempt([one, one], march) == {"portfolio.duplicate_boundary"}
    assert attempt([two, one], march) == {"portfolio.boundary_order"}
    assert attempt(
        [one, portfolio.Boundary(pd.Timestamp("2010-01-01"), february, THIRDS)], march
    ) == {"portfolio.duplicate_entry_month"}
    assert attempt(
        [
            portfolio.Boundary(pd.Timestamp("2010-02-01"), january, THIRDS),
            portfolio.Boundary(pd.Timestamp("2010-01-01"), february, THIRDS),
        ],
        march,
    ) == {"portfolio.entry_month_order"}
    # The terminal exit must follow the last boundary, not coincide with it.
    assert attempt([one, two], february) == {"portfolio.liquidation_order"}
    assert attempt([one, two], january) == {"portfolio.liquidation_order"}
    assert attempt([], march) == {"portfolio.no_boundaries"}


def test_a_target_on_an_unpriced_ticker_is_rejected(portfolio_calendar, first_sessions):
    prices = synthetic_prices(
        portfolio_calendar, tickers=("XLB", "XLE", "XLF"), close_fn=flat_close()
    )
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.run_ledger(
            prices,
            calendar=portfolio_calendar,
            boundaries=monthly_boundaries(portfolio_calendar, {"2010-01": {"SPY": 1.0}}),
            liquidation_session=first_sessions["2010-02"],
            cost_rate=C,
            strategy_id="fixture",
        )
    assert excinfo.value.rules == {"portfolio.unknown_ticker"}
    assert "SPY" in str(excinfo.value)


def test_a_missing_strategy_id_is_rejected(portfolio_calendar, first_sessions):
    with pytest.raises(data.DataContractError) as excinfo:
        ledger_for(
            portfolio_calendar,
            close_fn=flat_close(),
            schedule={"2010-01": THIRDS},
            liquidation=first_sessions["2010-02"],
            strategy_id="   ",
        )
    assert excinfo.value.rules == {"portfolio.missing_strategy_id"}


# --- ledger shape and reconciliation --------------------------------------


@pytest.fixture
def worked_ledger(portfolio_calendar, first_sessions):
    """A three-cohort run on a changing return path, for the ledger-shape checks."""
    sessions = list(data.session_index(portfolio_calendar))
    return ledger_for(
        portfolio_calendar,
        close_fn=path_close(
            {
                "XLB": [100.0 * (1.0 + 0.004 * position) for position in range(len(sessions))],
                "XLE": [100.0 * (1.0 - 0.002 * position) for position in range(len(sessions))],
                "XLF": [
                    100.0 + 7.0 * math.sin(position / 5.0) for position in range(len(sessions))
                ],
            }
        ),
        schedule={
            "2010-01": THIRDS,
            "2010-02": {"XLB": 0.5, "XLE": 0.3, "XLI": 0.2},
            "2010-03": {"XLF": 1.0},
        },
        liquidation=first_sessions["2010-04"],
    )


def test_the_ledger_tables_carry_their_contract_columns_and_keys(worked_ledger):
    assert list(worked_ledger.daily_nav.columns) == list(portfolio.DAILY_NAV_COLUMNS)
    assert list(worked_ledger.holdings.columns) == list(portfolio.HOLDINGS_COLUMNS)
    assert list(worked_ledger.trades.columns) == list(portfolio.TRADES_COLUMNS)
    assert list(worked_ledger.cost_events.columns) == list(portfolio.COST_EVENTS_COLUMNS)
    assert list(worked_ledger.interval_returns.columns) == list(portfolio.INTERVAL_RETURNS_COLUMNS)
    for frame, key in (
        (worked_ledger.daily_nav, portfolio.DAILY_NAV_KEY),
        (worked_ledger.holdings, portfolio.HOLDINGS_KEY),
        (worked_ledger.trades, portfolio.TRADES_KEY),
        (worked_ledger.cost_events, portfolio.COST_EVENTS_KEY),
        (worked_ledger.interval_returns, portfolio.INTERVAL_RETURNS_KEY),
    ):
        assert not frame.duplicated(subset=list(key)).any()
    assert set(worked_ledger.daily_nav["event_type"]) <= set(portfolio.EVENT_TYPES)
    assert set(worked_ledger.holdings["event_phase"]) == set(portfolio.EVENT_PHASES)
    assert worked_ledger.daily_nav["session_date"].dtype == data.SESSION_DATE_DTYPE
    assert str(worked_ledger.interval_returns["entry_at"].dtype.tz) == "UTC"


def test_every_session_records_both_phases_and_reconciles(worked_ledger):
    nav = worked_ledger.daily_nav.set_index("session_date")
    holdings = worked_ledger.holdings
    for phase, column in ((portfolio.PHASE_POST, "post_event_nav"),):
        summed = (
            holdings.loc[holdings["event_phase"] == phase].groupby("session_date")["value"].sum()
        )
        cash = nav["cash"]
        assert ((summed + cash - nav[column]).abs() < 1e-6).all()
    pre = holdings.loc[holdings["event_phase"] == portfolio.PHASE_PRE]
    assert len(pre) == len(nav) * 4
    assert (holdings["value"] >= 0.0).all()
    assert (holdings["units"] >= 0.0).all()


def test_each_boundary_conserves_cash_and_holdings(worked_ledger):
    for row in worked_ledger.cost_events.itertuples(index=False):
        limit = portfolio.tolerance(row.pre_nav)
        assert abs(row.pre_nav - row.fee - row.post_nav) <= limit
        assert abs(row.root_residual) <= limit
        assert abs(row.cash_residual) <= limit
        assert row.fee == pytest.approx(row.cost_rate * row.traded_notional, rel=1e-12)
        assert row.traded_notional_ratio == pytest.approx(
            row.traded_notional / row.pre_nav, rel=1e-12
        )
        assert row.half_turnover_ratio == pytest.approx(0.5 * row.traded_notional_ratio, rel=EXACT)
        if row.event_type != portfolio.EVENT_LIQUIDATION:
            assert abs(row.cash_after) <= limit
    assert worked_ledger.max_root_residual <= portfolio.tolerance(V0)
    assert worked_ledger.max_cash_residual <= portfolio.tolerance(V0)


def test_the_trade_ledger_covers_every_holding_and_target(worked_ledger):
    for boundary, block in worked_ledger.trades.groupby("boundary"):
        assert len(block) == 4
        event = worked_ledger.cost_events.loc[worked_ledger.cost_events["boundary"] == boundary]
        traded = float(block["signed_trade"].abs().sum())
        assert traded == pytest.approx(float(event["traded_notional"].iloc[0]), rel=1e-12)
        assert (block["pre_value"] + block["signed_trade"] - block["post_value"]).abs().max() < 1e-9
        if event["event_type"].iloc[0] == portfolio.EVENT_LIQUIDATION:
            assert (block["target_weight"] == 0.0).all()
            assert (block["post_value"] == 0.0).all()
        else:
            assert float(block["target_weight"].sum()) == pytest.approx(1.0, abs=1e-9)


def test_intervals_reconcile_on_a_changing_return_path(worked_ledger):
    assert len(worked_ledger.interval_returns) == 3
    assert worked_ledger.compounded_interval_return == pytest.approx(
        worked_ledger.wealth_return, rel=1e-12
    )
    assert abs(worked_ledger.interval_reconciliation_residual) <= portfolio.tolerance(1.0)
    assert worked_ledger.interval_returns["start_nav"].gt(0).all()
    assert worked_ledger.interval_returns["rf_return"].isna().all()


# --- cost scenarios -------------------------------------------------------


def test_each_cost_scenario_funds_its_own_trades(portfolio_calendar, first_sessions):
    """Net wealth is not the gross curve minus a constant drag."""
    sessions = list(data.session_index(portfolio_calendar))
    close_fn = path_close({"XLB": [100.0 * 1.003**position for position in range(len(sessions))]})
    schedule = {"2010-01": THIRDS, "2010-02": {"XLB": 0.5, "XLI": 0.5}, "2010-03": THIRDS}
    runs = {
        rate: ledger_for(
            portfolio_calendar,
            close_fn=close_fn,
            schedule=schedule,
            liquidation=first_sessions["2010-04"],
            cost_rate=rate,
        )
        for rate in portfolio.COST_SCENARIOS
    }

    gross = runs[0.0]
    assert gross.total_fees == 0.0
    wealth = [runs[rate].final_cash for rate in portfolio.COST_SCENARIOS]
    assert wealth == sorted(wealth, reverse=True)
    for rate in portfolio.COST_SCENARIOS[1:]:
        net = runs[rate]
        shortfall = gross.final_cash - net.final_cash
        # Fees paid and the terminal wealth gap are different quantities: the dollars
        # paid out also stop earning, and on this rising path that compounds the gap.
        # A constant subtraction from the gross curve would make the two equal.
        assert shortfall != pytest.approx(net.total_fees, rel=1e-6)
        assert net.total_fees > 0.0
        # The funded holdings themselves differ, scenario by scenario.
        assert net.holdings["value"].sum() != gross.holdings["value"].sum()


def test_the_wealth_gap_can_be_smaller_than_the_fees_paid(portfolio_calendar, first_sessions):
    """On a falling path the fees forgo losses, so the gap is *below* fees paid.

    The gap's sign against fees paid depends on the returns that follow each fee, so
    neither direction may be asserted in general, and the gap is never a restatement
    of the fees. The same engine shows the opposite ordering on a rising path.
    """
    sessions = list(data.session_index(portfolio_calendar))
    falling = [100.0 * 0.97**position for position in range(len(sessions))]
    arguments = {
        "close_fn": path_close(dict.fromkeys(("XLB", "XLE", "XLF", "XLI"), falling)),
        "schedule": {"2010-01": THIRDS, "2010-02": {"XLB": 0.5, "XLI": 0.5}, "2010-03": THIRDS},
        "liquidation": first_sessions["2010-04"],
    }
    gross = ledger_for(portfolio_calendar, cost_rate=0.0, **arguments)
    net = ledger_for(portfolio_calendar, cost_rate=C, **arguments)

    gap = gross.final_cash - net.final_cash
    assert gross.final_cash < V0  # the path really does fall
    assert net.total_fees > 0.0
    assert 0.0 < gap < net.total_fees
    # Each scenario still funds itself exactly, whichever way the gap sits.
    assert net.max_cash_residual <= portfolio.tolerance(V0)
    assert net.compounded_interval_return == pytest.approx(net.wealth_return, rel=1e-12)


@pytest.mark.parametrize("scale", [0.5, 2.5, 1_000.0])
def test_the_ledger_is_scale_invariant(portfolio_calendar, first_sessions, scale):
    sessions = list(data.session_index(portfolio_calendar))
    arguments = {
        "close_fn": path_close({"XLB": [100.0 + position for position in range(len(sessions))]}),
        "schedule": {"2010-01": THIRDS, "2010-02": {"XLE": 0.4, "XLI": 0.6}},
        "liquidation": first_sessions["2010-03"],
    }
    base = ledger_for(portfolio_calendar, **arguments)
    scaled = ledger_for(portfolio_calendar, initial_cash=V0 * scale, **arguments)

    assert scaled.final_cash == pytest.approx(base.final_cash * scale, rel=1e-12)
    assert scaled.wealth_return == pytest.approx(base.wealth_return, rel=1e-12)
    assert scaled.total_fees == pytest.approx(base.total_fees * scale, rel=1e-12)
    assert scaled.cost_events["traded_notional_ratio"].tolist() == pytest.approx(
        base.cost_events["traded_notional_ratio"].tolist(), rel=1e-12
    )


# --- genericity for STR-008 -----------------------------------------------


def test_a_single_boundary_represents_buy_and_hold(portfolio_calendar, first_sessions):
    """One entry, daily marking, one terminal sale: no monthly trades at all."""
    sessions = list(data.session_index(portfolio_calendar))
    levels = [100.0 * 1.002**position for position in range(len(sessions))]
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=path_close({"XLB": levels}),
        schedule={"2010-01": {"XLB": 1.0}},
        liquidation=first_sessions["2010-04"],
        strategy_id="buy_and_hold",
    )
    assert list(ledger.cost_events["event_type"]) == [
        portfolio.EVENT_ENTRY,
        portfolio.EVENT_LIQUIDATION,
    ]
    assert len(ledger.interval_returns) == 1
    assert bool(ledger.interval_returns.iloc[0]["terminal"])
    entry_index = sessions.index(first_sessions["2010-01"])
    exit_index = sessions.index(first_sessions["2010-04"])
    growth = levels[exit_index] / levels[entry_index]
    assert ledger.final_cash == pytest.approx(ENTRY_NAV * growth * (1 - C), rel=1e-12)
    assert set(ledger.daily_nav["event_type"]) == {
        portfolio.EVENT_ENTRY,
        portfolio.EVENT_MARK,
        portfolio.EVENT_LIQUIDATION,
    }


def test_nonuniform_and_nine_asset_targets_are_supported(portfolio_calendar, first_sessions):
    ninths = dict.fromkeys(data.UNIVERSE, 1 / 9)
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-01": ninths, "2010-02": {"XLB": 0.7, "XLY": 0.3}},
        liquidation=first_sessions["2010-03"],
        tickers=data.UNIVERSE,
        strategy_id="equal_weight",
    )
    entry = event_rows(ledger, portfolio.EVENT_ENTRY).iloc[0]
    assert entry["post_nav"] == pytest.approx(ENTRY_NAV, rel=1e-9)
    post = ledger.holdings.loc[
        (ledger.holdings["session_date"] == entry["boundary"])
        & (ledger.holdings["event_phase"] == portfolio.PHASE_POST)
    ]
    assert len(post) == 9
    assert post["value"].tolist() == pytest.approx([ENTRY_NAV / 9] * 9, rel=1e-9)


def test_the_risk_free_column_is_filled_only_when_supplied(portfolio_calendar, first_sessions):
    """RF compounds over entry < session <= exit, and is unavailable when absent."""
    sessions = data.session_index(portfolio_calendar)
    rf = pd.DataFrame(
        {
            "session_date": pd.DatetimeIndex(sessions).astype(data.SESSION_DATE_DTYPE),
            "rf_return": np.full(len(sessions), 0.0001),
        }
    )
    arguments = {
        "close_fn": flat_close(),
        "schedule": {"2010-01": THIRDS, "2010-02": THIRDS},
        "liquidation": first_sessions["2010-03"],
    }
    without = ledger_for(portfolio_calendar, **arguments)
    assert without.interval_returns["rf_return"].isna().all()

    with_rf = ledger_for(portfolio_calendar, risk_free=rf, **arguments)
    first = with_rf.interval_returns.iloc[0]
    held = [
        session for session in sessions if first["entry_session"] < session <= first["exit_session"]
    ]
    assert float(first["rf_return"]) == pytest.approx(1.0001 ** len(held) - 1.0, rel=1e-12)
    assert len(held) > 0

    # A rate missing from inside an interval is an error, not a substituted zero.
    gap = rf.loc[rf["session_date"] != pd.Timestamp("2010-01-15")]
    with pytest.raises(data.DataContractError) as excinfo:
        ledger_for(portfolio_calendar, risk_free=gap, **arguments)
    assert excinfo.value.rules == {"daily_rf.missing_session"}
    assert "2010-01-15" in str(excinfo.value)


def test_a_percentage_risk_free_column_is_rejected(portfolio_calendar, first_sessions):
    sessions = data.session_index(portfolio_calendar)
    rf = pd.DataFrame(
        {
            "session_date": pd.DatetimeIndex(sessions).astype(data.SESSION_DATE_DTYPE),
            "rf_return": np.full(len(sessions), -99.99),
        }
    )
    with pytest.raises(data.DataContractError) as excinfo:
        ledger_for(
            portfolio_calendar,
            close_fn=flat_close(),
            schedule={"2010-01": THIRDS},
            liquidation=first_sessions["2010-02"],
            risk_free=rf,
        )
    assert excinfo.value.rules == {"daily_rf.invalid_rf_return"}


def test_weight_drift_is_preserved_until_the_next_scheduled_rebalance(
    portfolio_calendar, first_sessions
):
    """Non-boundary sessions only mark: no target reset and no fee."""
    sessions = list(data.session_index(portfolio_calendar))
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=path_close({"XLB": [100.0 * 1.01**position for position in range(len(sessions))]}),
        schedule={"2010-01": THIRDS, "2010-02": THIRDS},
        liquidation=first_sessions["2010-03"],
    )
    entry = first_sessions["2010-01"]
    rebalance = first_sessions["2010-02"]
    between = [session for session in sessions if entry < session < rebalance]
    assert len(between) > 5

    marks = ledger.daily_nav.loc[ledger.daily_nav["session_date"].isin(between)]
    assert (marks["event_type"] == portfolio.EVENT_MARK).all()
    assert (marks["fee"] == 0.0).all()
    assert (marks["marked_nav"] == marks["post_event_nav"]).all()
    assert not ledger.trades["boundary"].isin(between).any()

    # XLB rises while the others are flat, so its weight drifts upward every day and
    # is never pushed back to a third until the February boundary.
    held = ledger.holdings
    drifting = held.loc[
        (held["ticker"] == "XLB")
        & (held["event_phase"] == portfolio.PHASE_POST)
        & (held["session_date"].isin(between))
    ].sort_values("session_date")
    weights = drifting["weight"].to_numpy()
    assert (np.diff(weights) > 0).all()
    assert weights[-1] > 1 / 3
    reset = held.loc[
        (held["ticker"] == "XLB")
        & (held["event_phase"] == portfolio.PHASE_POST)
        & (held["session_date"] == rebalance)
    ]
    assert float(reset["weight"].iloc[0]) == pytest.approx(1 / 3, rel=1e-9)


def test_dividend_and_split_columns_never_credit_the_ledger(portfolio_calendar, first_sessions):
    """The adjusted-close proxy already reflects distributions; cash is not added."""
    prices = synthetic_prices(
        portfolio_calendar, tickers=("XLB", "XLE", "XLF"), close_fn=flat_close()
    )
    with_actions = prices.copy()
    with_actions["dividend"] = 5.0
    with_actions["split_ratio"] = 2.0

    arguments = {
        "calendar": portfolio_calendar,
        "boundaries": monthly_boundaries(portfolio_calendar, {"2010-01": THIRDS}),
        "liquidation_session": first_sessions["2010-03"],
        "cost_rate": C,
        "strategy_id": "fixture",
    }
    plain = portfolio.run_ledger(prices, **arguments)
    credited = portfolio.run_ledger(with_actions, **arguments)

    assert credited.final_cash == plain.final_cash
    assert credited.final_cash == pytest.approx(ROUND_TRIP_CASH, rel=EXACT)
    pd.testing.assert_frame_equal(credited.daily_nav, plain.daily_nav)


def test_the_run_window_starts_at_the_first_boundary(portfolio_calendar, first_sessions):
    """Sessions before the first entry are not marked: the portfolio did not exist."""
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-02": THIRDS},
        liquidation=first_sessions["2010-04"],
    )
    assert ledger.daily_nav["session_date"].min() == first_sessions["2010-02"]
    assert ledger.daily_nav["session_date"].max() == first_sessions["2010-04"]
    assert not (ledger.daily_nav["session_date"] < first_sessions["2010-02"]).any()
    assert ledger.daily_nav.iloc[0]["marked_nav"] == pytest.approx(V0, rel=EXACT)


# ===========================================================================
# Codex review corrections
# ===========================================================================


def decimal_reference(values, weights, cash, cost):
    """An independent 60-digit solution: root, trades, traded notional and fee.

    Shares no arithmetic and no logic with the engine. ``Decimal(value)`` converts each
    binary input exactly; the equation is rearranged straight from the contract::

        V * [1 + c * (W_B - W_S)] + c * [sum_S v - sum_B v] - V_minus = 0

    Every buy/sell pattern the breakpoints and the interval's ends admit is solved, and
    one is accepted only when the pattern holding at its own root is the pattern that
    produced it. At 60 digits there is nothing to round, so that fixed point is decided
    without slack, and without the engine's segment selection, conditioning or accuracy
    rules.

    ``V_minus`` is the pre-trade NAV a float64 ledger holds: the correctly rounded sum,
    which is the only representable one and the figure every conservation check in the
    contract is written against. Solving from the exact real sum instead would solve an
    equation whose ``V_minus`` cannot be represented, and would charge the solver for
    the rounding of an addition.
    """
    v = [Decimal(value) for value in values]
    w = [Decimal(weight) for weight in weights]
    c = Decimal(cost)
    pre = Decimal(math.fsum([cash, *values]))

    def pattern_at(pivot):
        return tuple(weight * pivot >= value for value, weight in zip(v, w))

    edges = sorted({Decimal(0), pre, *(a / b for a, b in zip(v, w) if b > 0)})
    pivots = sorted({*edges, *((x + y) / 2 for x, y in zip(edges, edges[1:]))})

    for pivot in pivots:
        pattern = pattern_at(pivot)
        numerator = pre + sum(
            ((c * value) if buying else (-c * value)) for value, buying in zip(v, pattern)
        )
        slope = 1 + sum(
            (c * weight if buying else -c * weight) for weight, buying in zip(w, pattern)
        )
        if slope == 0:
            continue
        root = numerator / slope
        if pattern_at(root) != pattern or not Decimal(0) <= root <= pre:
            continue
        trades = [weight * root - value for value, weight in zip(v, w)]
        notional = sum((abs(trade) for trade in trades), Decimal(0))
        return root, trades, notional, c * notional
    raise AssertionError("the reference found no self-consistent pattern")


def decimal_root(values, weights, cash, cost):
    """The reference root alone, for comparisons that need only the NAV."""
    return decimal_reference(values, weights, cash, cost)[0]


def exactly_at_target(values, weights, cash):
    """Whether the state is the contract's no-trade case in the arithmetic performed.

    Stated here independently of the engine: every holding equal to its target share
    of the pre-trade NAV, with no cash waiting, so ``w_i * V_minus - v_i`` is zero for
    every asset by construction rather than by approximation.
    """
    pre_nav = cash + math.fsum(values)
    return cash == 0.0 and all(weight * pre_nav == value for value, weight in zip(values, weights))


def assert_settled(solution):
    """The contract's no-trade outcome, asserted exactly rather than to a tolerance."""
    assert solution.post_nav == solution.pre_nav
    assert solution.traded_notional == 0.0
    assert solution.fee == 0.0
    assert solution.cash_after == 0.0
    assert solution.cash_residual == 0.0
    assert solution.root_residual == 0.0
    assert all(trade == 0.0 for trade in solution.trades.values())
    assert solution.post_values == solution.pre_values


# Shapes the contract names, plus the ones the reviewer's probes exercised.
SOLVER_CASES = {
    "drift_unchanged_targets": ([40_000.0, 35_000.0, 25_000.0], [1 / 3, 1 / 3, 1 / 3], 0.0),
    "full_replacement": ([100_000.0, 0.0], [0.0, 1.0], 0.0),
    "entry_from_cash": ([0.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3], 100_000.0),
    "partial_overlap": ([40_000.0, 30_000.0, 30_000.0, 0.0], [0.0, 0.5, 0.2, 0.3], 0.0),
    "root_on_a_breakpoint": ([50.0, 50.0], [0.5, 0.5], 0.0),
    "equal_breakpoints": ([100.0, 100.0, 100.0], [1 / 3, 1 / 3, 1 / 3], 0.0),
    "two_equal_breakpoints": ([60.0, 60.0, 30.0], [0.5, 0.5, 0.0], 0.0),
    "just_below_a_breakpoint": ([50.000000001, 49.999999999], [0.5, 0.5], 0.0),
    "just_above_a_breakpoint": ([49.999999999, 50.000000001], [0.5, 0.5], 0.0),
    "tiny_nav": ([1e-4, 2e-4], [0.5, 0.5], 0.0),
    "huge_nav": ([4e8, 6e8], [0.5, 0.5], 0.0),
    "nonuniform": ([1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4], 0.0),
}

# Through the protocol's rates, the reviewer's 0.99, and on towards the limit.
SOLVER_RATES = (
    0.0,
    0.0005,
    0.0010,
    0.0025,
    0.25,
    0.5,
    0.9,
    0.99,
    0.999,
    0.9999,
    0.99999,
    1 - 1e-9,
    1 - 1e-12,
    1 - 1e-15,
    1 - 2**-52,
    1 - 2**-53,
)


# --- P2-1: the root near the fee limit ------------------------------------


@pytest.mark.parametrize("case", sorted(SOLVER_CASES))
@pytest.mark.parametrize("cost_rate", SOLVER_RATES)
def test_the_solved_root_matches_a_decimal_reference(case, cost_rate):
    """Either the root is right to the accuracy claimed, or it is refused outright.

    ``root_accuracy_bound`` is the accuracy double precision can deliver for a solve:
    an ulp of input uncertainty moves the root by ``1 / slope`` ulps. Asserting against
    it, rather than against a fixed figure, is what makes this check meaningful at both
    ends of the cost domain.
    """
    values, weights, cash = SOLVER_CASES[case]
    tickers = [f"T{index}" for index in range(len(values))]
    reference = decimal_root(values, weights, cash, cost_rate)

    try:
        solution = portfolio.solve_rebalance(
            dict(zip(tickers, values)),
            dict(zip(tickers, weights)),
            cash=cash,
            cost_rate=cost_rate,
        )
    except data.DataContractError as error:
        # A refusal is only acceptable as a declared representability limit.
        assert error.rules == {"portfolio.root_not_representable"}
        assert cost_rate > 0.999
        return

    if exactly_at_target(values, weights, cash):
        # The contract's no-trade clause governs here, and this reference does not:
        # it treats the weights as exact reals, where a sum an ulp below 1 demands a
        # tiny rebalance. In the arithmetic the engine actually performs, every trade
        # is identically zero, the equation is satisfied exactly, and the contract's
        # answer is V_plus = V_minus. See the no-trade tests below.
        assert_settled(solution)
        return

    error_dollars = float(abs(Decimal(solution.post_nav) - reference))
    assert error_dollars <= solution.root_accuracy_bound, (
        f"{case} at c={cost_rate}: root {solution.post_nav!r} is {error_dollars:.3e} from "
        f"the reference {float(reference):.17g}, beyond the claimed "
        f"{solution.root_accuracy_bound:.3e}"
    )
    # Conservation holds at this event's own NAV, as well as the value being right.
    limit = portfolio.tolerance(solution.pre_nav)
    assert abs(solution.root_residual) <= limit
    assert abs(solution.cash_residual) <= limit
    assert solution.slope >= 1.0 - cost_rate - 1e-15


@pytest.mark.parametrize("case", sorted(SOLVER_CASES))
def test_the_protocol_cost_rates_solve_to_near_machine_precision(case):
    """At the registered scenarios the root is exact to a few parts in 1e11 of NAV."""
    values, weights, cash = SOLVER_CASES[case]
    tickers = [f"T{index}" for index in range(len(values))]
    for cost_rate in portfolio.COST_SCENARIOS:
        solution = portfolio.solve_rebalance(
            dict(zip(tickers, values)),
            dict(zip(tickers, weights)),
            cash=cash,
            cost_rate=cost_rate,
        )
        reference = decimal_root(values, weights, cash, cost_rate)
        relative = float(abs(Decimal(solution.post_nav) - reference)) / max(
            float(reference), 1e-300
        )
        assert relative <= 1e-14
        assert solution.slope > 0.99


def test_a_materially_wrong_root_is_not_excused_by_a_small_residual():
    """A residual near zero cannot vouch for a root near the cost limit.

    ``v = (100, 100, 100)`` against thirds at ``c = 1 - 2**-52``. The earlier
    arrangement computed ``(V_minus - c * (sold - bought)) / (1 + c * (W_B - W_S))``,
    whose numerator cancels to almost nothing there, and returned 256.0. Because the
    equation's slope has fallen to ``1 - c``, that wrong value satisfies the equation
    to a residual of zero: the residual is the slope times the error, so a small slope
    makes a small residual cheap. This asserts the arithmetic of that trap, and that
    the engine does not fall into it.
    """
    values, weights = [100.0, 100.0, 100.0], [1 / 3, 1 / 3, 1 / 3]
    cost_rate = 1 - 2**-52

    # The discredited value satisfies the equation to well inside the tolerance.
    stale = 256.0
    residual = portfolio._equation_residual(stale, values, weights, 300.0, cost_rate)
    assert abs(residual) <= portfolio.tolerance(300.0)

    # This particular portfolio is exactly at its targets, so the no-trade clause
    # answers it outright, at any cost rate, and 256.0 is nowhere near the answer.
    solution = portfolio.solve_rebalance(
        {"A": 100.0, "B": 100.0, "C": 100.0},
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        cost_rate=cost_rate,
    )
    assert_settled(solution)
    assert solution.post_nav == 300.0
    assert abs(stale - solution.post_nav) > 40.0


def test_a_drifted_portfolio_at_the_cost_limit_is_refused_not_guessed():
    """Where there is a genuine trade to solve, an unusable solve is refused."""
    cost_rate = 1 - 2**-52
    values, weights = [40_000.0, 35_000.0, 25_000.0], [1 / 3, 1 / 3, 1 / 3]
    assert not exactly_at_target(values, weights, 0.0)

    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance(
            {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0},
            {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
            cost_rate=cost_rate,
        )
    assert excinfo.value.rules == {"portfolio.root_not_representable"}


def test_a_wrong_segment_is_caught_by_self_consistency():
    """The reviewer's other case: a root taken from the wrong branch is refused."""
    values, weights = [40_000.0, 35_000.0, 25_000.0], [1 / 3, 1 / 3, 1 / 3]
    cost_rate = 1 - 2**-53
    # The exact root lies on the all-sells branch, far from the 75,000 breakpoint the
    # double-precision buy/sell split lands on.
    reference = float(decimal_root(values, weights, 0.0, cost_rate))
    assert reference == pytest.approx(66_666.666666667, rel=1e-9)
    assert abs(reference - 75_000.0) > 8_000.0

    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance(
            {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0},
            {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
            cost_rate=cost_rate,
        )
    assert excinfo.value.rules == {"portfolio.root_not_representable"}


@pytest.mark.parametrize("cost_rate", [0.9, 0.99, 0.999, 0.9999, 1 - 1e-9])
def test_high_but_representable_fees_still_solve_and_conserve(cost_rate):
    """Beyond 0.99 the engine still returns a root, and it still funds itself."""
    solution = portfolio.solve_rebalance(
        {"A": 30_000.0, "B": 45_000.0, "C": 25_000.0},
        {"D": 1 / 3, "E": 1 / 3, "F": 1 / 3},
        cost_rate=cost_rate,
    )
    expected = 100_000.0 * (1 - cost_rate) / (1 + cost_rate)
    assert solution.post_nav == pytest.approx(expected, rel=1e-12)
    assert abs(solution.cash_residual) <= portfolio.tolerance(100_000.0)
    assert solution.fee == pytest.approx(cost_rate * solution.traded_notional, rel=EXACT)
    assert solution.post_nav + solution.fee == pytest.approx(100_000.0, rel=1e-12)


def test_a_root_exactly_on_a_breakpoint_is_solved_not_clamped():
    """An at-target portfolio puts every breakpoint on the root itself."""
    for cost_rate in (0.0, C, 0.25, 0.9):
        solution = portfolio.solve_rebalance(
            {"A": 50.0, "B": 50.0}, {"A": 0.5, "B": 0.5}, cost_rate=cost_rate
        )
        assert solution.post_nav == pytest.approx(100.0, rel=EXACT)
        assert solution.traded_notional == 0.0
        assert solution.fee == 0.0
        reference = float(decimal_root([50.0, 50.0], [0.5, 0.5], 0.0, cost_rate))
        assert solution.post_nav == pytest.approx(reference, rel=1e-15)


def test_the_zero_cost_root_is_the_pre_trade_nav_exactly():
    for case in sorted(SOLVER_CASES):
        values, weights, cash = SOLVER_CASES[case]
        tickers = [f"T{index}" for index in range(len(values))]
        solution = portfolio.solve_rebalance(
            dict(zip(tickers, values)), dict(zip(tickers, weights)), cash=cash, cost_rate=0.0
        )
        assert solution.post_nav == solution.pre_nav
        assert solution.fee == 0.0
        assert solution.root_residual == 0.0
        assert solution.slope == pytest.approx(1.0, rel=1e-15)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
def test_the_root_is_accurate_at_every_positive_nav_scale(scale):
    values = [40_000.0 * scale, 35_000.0 * scale, 25_000.0 * scale]
    weights = [1 / 3, 1 / 3, 1 / 3]
    solution = portfolio.solve_rebalance(
        dict(zip(["A", "B", "C"], values)), dict(zip(["A", "B", "C"], weights)), cost_rate=C
    )
    reference = decimal_root(values, weights, 0.0, C)
    assert float(abs(Decimal(solution.post_nav) - reference)) <= solution.root_accuracy_bound
    assert solution.post_nav == pytest.approx(DRIFT_NAV * scale, rel=1e-12)
    assert abs(solution.cash_residual) <= portfolio.tolerance(solution.pre_nav)


# --- P2-2: conservation at each event's own NAV scale ---------------------


@pytest.fixture
def collapsing_ledger(portfolio_calendar, first_sessions):
    """A run that opens at a billion and falls four orders before it ends.

    The spread is the point: a tolerance taken once from the opening or closing wealth
    is a thousand times looser than the one an intermediate boundary deserves.
    """
    sessions = list(data.session_index(portfolio_calendar))
    collapse = [100.0 * 0.85**position for position in range(len(sessions))]
    return ledger_for(
        portfolio_calendar,
        close_fn=path_close(dict.fromkeys(("XLB", "XLE", "XLF", "XLI"), collapse)),
        schedule={"2010-01": THIRDS, "2010-02": {"XLB": 0.5, "XLI": 0.5}, "2010-03": THIRDS},
        liquidation=first_sessions["2010-04"],
        initial_cash=1e9,
        strategy_id="collapsing",
    )


def test_the_collapsing_ledger_spans_the_scales_the_finding_needs(collapsing_ledger):
    """Guards the injections below: the run really does change scale by orders."""
    nav = collapsing_ledger.daily_nav
    assert collapsing_ledger.initial_cash == 1e9
    assert float(nav["marked_nav"].max()) >= 1e9
    assert float(nav["marked_nav"].min()) <= 1e6
    run_wide = portfolio.tolerance(
        max(collapsing_ledger.initial_cash, collapsing_ledger.final_cash)
    )
    smallest = portfolio.tolerance(float(nav["marked_nav"].min()))
    assert run_wide / smallest > 100.0
    # And the real ledger passes: per-event tolerances raise nothing on sound books.
    portfolio._check_reconciliation(collapsing_ledger)


def smallest_nav_session(ledger):
    """The session whose marked NAV is smallest, and that NAV."""
    nav = ledger.daily_nav
    row = nav.loc[nav["marked_nav"].idxmin()]
    return row["session_date"], float(row["marked_nav"])


def injection_for(ledger, scale):
    """An error that passes the run-wide tolerance and fails the event's own.

    Returned together with both tolerances so each test states why it must fail.
    """
    run_wide = portfolio.tolerance(max(ledger.initial_cash, ledger.final_cash))
    event = portfolio.tolerance(scale)
    assert event < run_wide
    injected = 0.5 * run_wide
    assert injected < run_wide
    assert injected > event
    return injected, run_wide, event


def test_a_small_scale_nav_error_is_not_hidden_by_a_large_run(collapsing_ledger):
    """The finding itself: an intermediate error a run-wide tolerance would accept."""
    session, scale = smallest_nav_session(collapsing_ledger)
    injected, run_wide, event = injection_for(collapsing_ledger, scale)

    tampered = collapsing_ledger.daily_nav.copy()
    row = tampered.index[tampered["session_date"] == session][0]
    tampered.loc[row, "post_event_nav"] = tampered.loc[row, "post_event_nav"] + injected

    with pytest.raises(data.DataContractError) as excinfo:
        portfolio._check_reconciliation(replace(collapsing_ledger, daily_nav=tampered))
    assert excinfo.value.rules == {"portfolio.nav_conservation"}
    message = str(excinfo.value)
    assert session.strftime("%Y-%m-%d") in message
    assert "scale=" in message and "tolerance=" in message
    # Stated explicitly: this would have passed the tolerance the old check used.
    assert injected < run_wide
    assert injected > event


def test_a_small_scale_holdings_error_is_not_hidden_by_a_large_run(collapsing_ledger):
    session, scale = smallest_nav_session(collapsing_ledger)
    injected, _, _ = injection_for(collapsing_ledger, scale)

    tampered = collapsing_ledger.holdings.copy()
    selector = (tampered["session_date"] == session) & (
        tampered["event_phase"] == portfolio.PHASE_POST
    )
    row = tampered.index[selector][0]
    tampered.loc[row, "value"] = tampered.loc[row, "value"] + injected

    with pytest.raises(data.DataContractError) as excinfo:
        portfolio._check_reconciliation(replace(collapsing_ledger, holdings=tampered))
    assert excinfo.value.rules == {"portfolio.holdings_reconciliation"}
    assert session.strftime("%Y-%m-%d") in str(excinfo.value)


@pytest.mark.parametrize(
    ("column", "rule"),
    [
        ("root_residual", "portfolio.root_residual"),
        ("cash_residual", "portfolio.cash_residual"),
    ],
)
def test_a_small_scale_boundary_residual_is_not_hidden_by_a_large_run(
    collapsing_ledger, column, rule
):
    events = collapsing_ledger.cost_events
    row = events.index[events["pre_nav"].idxmin() == events.index][0]
    smallest = events.loc[events["pre_nav"].idxmin()]
    injected, run_wide, event = injection_for(collapsing_ledger, float(smallest["pre_nav"]))

    tampered = events.copy()
    tampered.loc[row, column] = injected

    with pytest.raises(data.DataContractError) as excinfo:
        portfolio._check_reconciliation(replace(collapsing_ledger, cost_events=tampered))
    assert excinfo.value.rules == {rule}
    assert f"{injected:+.6e}" in str(excinfo.value)
    assert injected < run_wide


def test_a_boundary_nav_that_does_not_net_its_fee_is_rejected(collapsing_ledger):
    events = collapsing_ledger.cost_events
    smallest = events["pre_nav"].idxmin()
    injected, _, _ = injection_for(collapsing_ledger, float(events.loc[smallest, "pre_nav"]))

    tampered = events.copy()
    tampered.loc[smallest, "post_nav"] = tampered.loc[smallest, "post_nav"] + injected
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio._check_reconciliation(replace(collapsing_ledger, cost_events=tampered))
    assert excinfo.value.rules == {"portfolio.event_nav_conservation"}


def test_the_recorded_cash_after_must_match_the_cash_carried(collapsing_ledger):
    """The accepted cash-carry decision, enforced rather than assumed."""
    events = collapsing_ledger.cost_events
    # As built, the two agree exactly: a funded rebalance carries the contract's zero.
    carried = collapsing_ledger.daily_nav.set_index("session_date")["cash"]
    for row in events.itertuples(index=False):
        assert row.cash_after == pytest.approx(float(carried.loc[row.boundary]), abs=1e-12)
        if row.event_type != portfolio.EVENT_LIQUIDATION:
            assert row.cash_after == 0.0
            # The measured residual is kept, and it is not the carried value.
            assert abs(row.cash_residual) <= portfolio.tolerance(row.pre_nav)

    smallest = events["pre_nav"].idxmin()
    injected, _, _ = injection_for(collapsing_ledger, float(events.loc[smallest, "pre_nav"]))
    tampered = events.copy()
    tampered.loc[smallest, "cash_after"] = injected
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio._check_reconciliation(replace(collapsing_ledger, cost_events=tampered))
    assert excinfo.value.rules == {"portfolio.cash_after_disagreement"}


@pytest.mark.parametrize("cost_rate", portfolio.COST_SCENARIOS)
def test_a_collapsing_run_reconciles_at_every_scale_and_cost(
    portfolio_calendar, first_sessions, cost_rate
):
    """Valid small residuals at small NAVs are accepted, scenario by scenario."""
    sessions = list(data.session_index(portfolio_calendar))
    collapse = [100.0 * 0.85**position for position in range(len(sessions))]
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=path_close(dict.fromkeys(("XLB", "XLE", "XLF", "XLI"), collapse)),
        schedule={"2010-01": THIRDS, "2010-02": {"XLB": 0.5, "XLI": 0.5}, "2010-03": THIRDS},
        liquidation=first_sessions["2010-04"],
        initial_cash=1e9,
        cost_rate=cost_rate,
    )
    for row in ledger.cost_events.itertuples(index=False):
        limit = portfolio.tolerance(row.pre_nav)
        assert abs(row.root_residual) <= limit
        assert abs(row.cash_residual) <= limit
        assert abs(row.pre_nav - row.fee - row.post_nav) <= limit
    nav = ledger.daily_nav
    per_row = portfolio.CONSERVATION_TOLERANCE_SCALE * np.maximum(
        nav["marked_nav"].abs().to_numpy(), 1.0
    )
    discrepancy = (nav["marked_nav"] - nav["fee"] - nav["post_event_nav"]).abs().to_numpy()
    assert (discrepancy <= per_row).all()
    assert ledger.compounded_interval_return == pytest.approx(ledger.wealth_return, rel=1e-12)


# --- weight sums consistent with conservation -----------------------------


@pytest.mark.parametrize(
    "weights",
    [
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        dict.fromkeys(data.UNIVERSE, 1 / 9),
        {"A": 0.5, "B": 0.5},
        {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4},
        {"A": 1.0},
        {"A": 1 / 7, "B": 2 / 7, "C": 4 / 7},
    ],
)
def test_ordinary_float_weight_sums_are_accepted(weights):
    """Every ordinary allocation passes, however its fractions happen to round.

    Summed exactly, nine ninths and three thirds do come back to 1.0 -- the exact sum
    of those doubles is a tie that rounds there -- but nothing in the contract promises
    that, and weights built by other arithmetic land an ulp or two away. The gate has
    to pass all of them while still being tight enough for conservation.
    """
    total = math.fsum(weights.values())
    assert abs(total - 1.0) <= portfolio.WEIGHT_SUM_TOLERANCE
    solution = portfolio.solve_rebalance({}, weights, cash=V0, cost_rate=C)
    assert solution.post_nav == pytest.approx(ENTRY_NAV, rel=1e-12)
    assert abs(solution.cash_residual) <= portfolio.tolerance(V0)


@pytest.mark.parametrize("deficit", [5e-10, 1e-9, 1e-7, 1e-4])
def test_a_weight_sum_that_would_break_conservation_is_rejected(deficit):
    """The reviewer's 0.9999999995 case: refused up front, not left to the solve.

    A sum short by eps leaves eps * V_plus of cash behind, so a sum that passed
    validation and then failed cash conservation was an inconsistency between two
    tolerances. The weight gate is now the tighter of the two.
    """
    weights = {"A": 0.5 - deficit, "B": 0.5}
    assert abs(math.fsum(weights.values()) - 1.0) == pytest.approx(deficit, rel=1e-6)
    # Unchecked, this sum would leave deficit * V_plus behind at a 100,000 NAV.
    assert deficit * ENTRY_NAV > portfolio.tolerance(V0)

    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance({}, weights, cash=V0, cost_rate=C)
    assert excinfo.value.rules == {"portfolio.weight_sum"}
    assert "sum to 1" in str(excinfo.value)


def test_the_weight_tolerance_cannot_admit_a_conservation_failure():
    """Any sum the gate accepts stays inside the conservation tolerance at any NAV."""
    for nav in (1.0, 100.0, V0, 1e9, 1e12):
        worst_cash_left = portfolio.WEIGHT_SUM_TOLERANCE * nav
        assert worst_cash_left <= portfolio.tolerance(nav)
    # And the gate is far looser than the float noise it has to tolerate: an ulp near
    # one is about 2e-16, three orders inside the gate.
    assert 4.0 * sys.float_info.epsilon < portfolio.WEIGHT_SUM_TOLERANCE / 100.0
    assert abs(math.fsum([1 / 9] * 9) - 1.0) <= portfolio.WEIGHT_SUM_TOLERANCE


def test_weights_are_still_not_normalized():
    """An accepted sum is used as given, never rescaled to exactly one."""
    weights = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    solution = portfolio.solve_rebalance({}, weights, cash=V0, cost_rate=C)
    assert solution.target_weights == weights
    assert math.fsum(solution.target_weights.values()) == math.fsum(weights.values())


# --- P2-A: exact multi-asset no-trade states ------------------------------

# The reviewer's reproduction: two assets at 0.3/0.7 of a 99 NAV. The segment quotient
# lands one ulp below 99, which turned into 1.78e-14 of phantom turnover and a fee on
# it, at the protocol's own 25 bps.
TWO_ASSET_SETTLED = ({"A": 0.3 * 99.0, "B": 0.7 * 99.0}, {"A": 0.3, "B": 0.7})


@pytest.mark.parametrize("cost_rate", [0.0, 0.0005, 0.0010, 0.0025, 0.25, 0.9, 0.99])
def test_an_exactly_balanced_two_asset_portfolio_never_trades(cost_rate):
    """The reproduced defect: no fee, at any valid rate, on an unchanged portfolio."""
    values, weights = TWO_ASSET_SETTLED
    assert exactly_at_target(list(values.values()), list(weights.values()), 0.0)

    solution = portfolio.solve_rebalance(values, weights, cost_rate=cost_rate)
    assert_settled(solution)
    assert solution.pre_nav == 99.0
    assert solution.post_nav == 99.0
    assert solution.post_values["A"] == 0.3 * 99.0
    assert solution.post_values["B"] == 0.7 * 99.0
    assert solution.traded_notional_ratio == 0.0
    assert solution.half_turnover_ratio == 0.0


@pytest.mark.parametrize(
    ("values", "weights"),
    [
        ({"A": 50.0, "B": 50.0}, {"A": 0.5, "B": 0.5}),
        ({"A": 0.3 * 99.0, "B": 0.7 * 99.0}, {"A": 0.3, "B": 0.7}),
        ({"A": 0.25 * 100.0, "B": 0.75 * 100.0}, {"A": 0.25, "B": 0.75}),
        (
            {"A": 100.0, "B": 100.0, "C": 100.0},
            {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        ),
        (
            {"A": 0.2 * 1000.0, "B": 0.3 * 1000.0, "C": 0.5 * 1000.0},
            {"A": 0.2, "B": 0.3, "C": 0.5},
        ),
        (
            dict(zip(data.UNIVERSE, [(1 / 9) * 900.0] * 9)),
            dict.fromkeys(data.UNIVERSE, 1 / 9),
        ),
        (
            dict(zip(data.UNIVERSE, [(1 / 9) * 100_000.0] * 9)),
            dict.fromkeys(data.UNIVERSE, 1 / 9),
        ),
    ],
)
@pytest.mark.parametrize("cost_rate", [0.0, 0.0010, 0.0025, 0.5, 0.99])
def test_exactly_balanced_portfolios_of_any_size_never_trade(values, weights, cost_rate):
    """Two, three and nine assets, including floating-point thirds and ninths."""
    if not exactly_at_target(list(values.values()), list(weights.values()), 0.0):
        pytest.skip("these fractions do not land exactly on target in binary")
    solution = portfolio.solve_rebalance(values, weights, cost_rate=cost_rate)
    assert_settled(solution)
    for ticker, value in values.items():
        assert solution.post_values[ticker] == value
    assert solution.pre_nav == math.fsum(values.values())


def test_a_portfolio_one_ulp_from_target_still_trades():
    """Exact equality, not an approximate threshold: a real trade is still charged."""
    values, weights = TWO_ASSET_SETTLED
    nudged = dict(values)
    nudged["A"] = math.nextafter(values["A"], math.inf)
    assert nudged["A"] != values["A"]
    assert not exactly_at_target(list(nudged.values()), list(weights.values()), 0.0)

    solution = portfolio.solve_rebalance(nudged, weights, cost_rate=C)
    assert solution.traded_notional > 0.0
    assert solution.fee > 0.0
    assert solution.fee == pytest.approx(C * solution.traded_notional, rel=EXACT)
    # The trade is one ulp of NAV, so its fee is far below an ulp of NAV too: V_plus
    # cannot be told from V_minus at this scale and may land either side of it. What
    # matters is that the trade was charged for rather than suppressed.
    assert solution.post_nav == pytest.approx(
        solution.pre_nav - solution.fee, abs=solution.root_accuracy_bound
    )
    assert abs(solution.cash_residual) <= portfolio.tolerance(solution.pre_nav)


def test_a_slightly_drifted_portfolio_performs_its_genuine_trades():
    """One percent of drift is a real rebalance, not a no-trade state."""
    solution = portfolio.solve_rebalance({"A": 29.0, "B": 70.0}, {"A": 0.3, "B": 0.7}, cost_rate=C)
    assert not exactly_at_target([29.0, 70.0], [0.3, 0.7], 0.0)
    pre_nav = 99.0
    assert solution.pre_nav == pytest.approx(pre_nav, rel=EXACT)
    # Independently: A must be bought and B sold, and the fee is on both legs.
    assert solution.trades["A"] > 0.0
    assert solution.trades["B"] < 0.0
    expected_notional = abs(0.3 * solution.post_nav - 29.0) + abs(0.7 * solution.post_nav - 70.0)
    assert solution.traded_notional == pytest.approx(expected_notional, rel=1e-12)
    assert solution.fee == pytest.approx(C * expected_notional, rel=EXACT)
    assert solution.post_nav == pytest.approx(pre_nav - solution.fee, rel=1e-12)


def test_unchanged_targets_after_drift_still_rebalance():
    """Fixture B's property survives the no-trade path: drift is not a settled state."""
    solution = portfolio.solve_rebalance(
        {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0},
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        cost_rate=C,
    )
    assert not exactly_at_target([40_000.0, 35_000.0, 25_000.0], [1 / 3] * 3, 0.0)
    assert solution.post_nav == pytest.approx(DRIFT_NAV, rel=EXACT)
    assert solution.fee == pytest.approx(DRIFT_FEE, rel=EXACT)
    assert solution.traded_notional == pytest.approx(16_672.224075, abs=1e-6)


def test_entry_and_replacement_are_not_mistaken_for_no_trade_states():
    """Cash waiting to be invested is a purchase, and a disjoint target is a trade."""
    entry = portfolio.solve_rebalance({}, THIRDS, cash=V0, cost_rate=C)
    assert entry.fee == pytest.approx(ENTRY_FEE, rel=EXACT)
    assert entry.traded_notional == pytest.approx(ENTRY_NAV, rel=EXACT)

    # Even holding exact target values, cash on the side must still be invested.
    with_cash = portfolio.solve_rebalance(
        {"A": 50.0, "B": 50.0}, {"A": 0.5, "B": 0.5}, cash=10.0, cost_rate=C
    )
    assert with_cash.traded_notional > 0.0
    assert with_cash.fee > 0.0
    assert abs(with_cash.cash_residual) <= portfolio.tolerance(with_cash.pre_nav)

    replacement = portfolio.solve_rebalance(
        {"A": 30_000.0, "B": 45_000.0, "C": 25_000.0},
        {"D": 1 / 3, "E": 1 / 3, "F": 1 / 3},
        cost_rate=C,
    )
    assert replacement.post_nav == pytest.approx(REPLACEMENT_NAV, rel=EXACT)
    assert replacement.fee == pytest.approx(REPLACEMENT_FEE, rel=EXACT)


def test_a_no_trade_state_invents_no_cash_or_holdings():
    """Nothing is funded from outside, and nothing is conjured, at any rate."""
    values, weights = TWO_ASSET_SETTLED
    for cost_rate in (0.0, C, 0.9, 0.99):
        solution = portfolio.solve_rebalance(values, weights, cost_rate=cost_rate)
        assert solution.cash_after == 0.0
        assert math.fsum(solution.post_values.values()) == math.fsum(values.values())
        assert all(value >= 0.0 for value in solution.post_values.values())
        assert solution.post_nav == solution.pre_nav


def test_a_settled_ledger_charges_only_entry_and_liquidation(portfolio_calendar, first_sessions):
    """Through the engine: flat prices and unchanged targets add no middle fee."""
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(),
        schedule={"2010-01": THIRDS, "2010-02": THIRDS, "2010-03": THIRDS},
        liquidation=first_sessions["2010-04"],
    )
    rebalances = ledger.cost_events.loc[
        ledger.cost_events["event_type"] == portfolio.EVENT_REBALANCE
    ]
    assert len(rebalances) == 2
    assert (rebalances["traded_notional"] == 0.0).all()
    assert (rebalances["fee"] == 0.0).all()
    assert (rebalances["pre_nav"] == rebalances["post_nav"]).all()
    assert ledger.total_fees == pytest.approx(2 * ENTRY_FEE, rel=EXACT)
    assert ledger.final_cash == pytest.approx(ROUND_TRIP_CASH, rel=EXACT)


# --- P2-B: the slope is checked before it is divided by -------------------

# A weight sum two ulps above 1 -- well inside the 1e-13 gate -- drives the all-sells
# slope to exactly zero at this cost rate.
ZERO_SLOPE_WEIGHTS = {"A": 0.5000000000000002, "B": 0.5}
ZERO_SLOPE_RATE = 1 - 2**-52


def test_the_unusable_slope_case_is_reachable_through_valid_inputs():
    """Guards the test below: these inputs pass every other gate.

    Under the earlier ``(1 - c * W_S) + c * W_B`` the cancellation collapsed this
    slope to exactly 0.0, and dividing raised ZeroDivisionError. The stable
    rearrangement resolves it instead, to about 5e-32 -- still orders below the noise
    floor of the weights, so it is still refused, but no longer a degenerate zero
    manufactured by the arithmetic.
    """
    total = math.fsum(ZERO_SLOPE_WEIGHTS.values())
    assert abs(total - 1.0) <= portfolio.WEIGHT_SUM_TOLERANCE
    assert 0.0 <= ZERO_SLOPE_RATE < 1.0
    _, slope = portfolio._segment_terms(
        [50.0, 50.0], list(ZERO_SLOPE_WEIGHTS.values()), 0.0, ZERO_SLOPE_RATE, 10.0
    )
    assert 0.0 <= slope < 1e-30
    assert not portfolio._usable_slope(slope, total)
    # The discredited expression is what produced the exact zero.
    unstable = (1.0 - ZERO_SLOPE_RATE * total) + ZERO_SLOPE_RATE * 0.0
    assert unstable == 0.0


def test_an_unusable_slope_is_refused_structurally_not_by_zero_division():
    """The reproduced defect raised ZeroDivisionError out of a private helper."""
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance(
            {"A": 50.0, "B": 50.0}, ZERO_SLOPE_WEIGHTS, cost_rate=ZERO_SLOPE_RATE
        )
    assert excinfo.value.rules == {"portfolio.root_not_representable"}
    assert "slope" in str(excinfo.value)


def test_segment_terms_never_divides():
    """The terms come back unreduced, so no caller can be surprised by the slope.

    Demonstrated on a slope of exactly zero. No weight vector the contract accepts
    reaches one any more, so it is built here by handing the private helper a weight of
    2 at a cost rate of 0.5, where ``(1 - c) + c * (1 - W)`` is ``0.5 - 0.5``. The
    helper's contract is to return the two lines whatever they are; deciding whether
    the slope can be divided by belongs to :func:`_usable_slope`.
    """
    numerator, slope = portfolio._terms_for_pattern([50.0], [2.0], 0.0, 0.5, (False,), 0.0)
    assert slope == 0.0  # would have raised ZeroDivisionError had it divided
    assert math.isfinite(numerator)
    assert not portfolio._usable_slope(slope, 2.0)

    # And on the valid inputs that previously produced that zero.
    numerator, slope = portfolio._segment_terms(
        [50.0, 50.0], list(ZERO_SLOPE_WEIGHTS.values()), 0.0, ZERO_SLOPE_RATE, 10.0
    )
    assert math.isfinite(numerator)
    assert not portfolio._usable_slope(slope, math.fsum(ZERO_SLOPE_WEIGHTS.values()))


@pytest.mark.parametrize(
    "slope",
    [0.0, -0.0, -1e-16, -1e-3, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_unusable_slopes_are_rejected(slope):
    """Zero, negative and nonfinite slopes are all unusable, by one predicate."""
    assert not portfolio._usable_slope(slope, 1.0)


@pytest.mark.parametrize("slope", [1e-14, 1e-9, 1e-3, 0.5, 1.0, 2.0])
def test_small_but_conditioned_slopes_are_kept(slope):
    """A small slope is not by itself a refusal: only one at the noise floor is."""
    assert portfolio._usable_slope(slope, 1.0)
    assert slope > portfolio._CONDITION_ULPS * sys.float_info.epsilon


def test_a_negative_slope_segment_cannot_supply_the_root():
    """With a weight sum above 1 near the limit, some segments slope downwards.

    Those segments contradict the strictly increasing equation the contract relies on,
    so they cannot have produced its root. They are passed over, and the root that is
    returned comes from a sound segment and matches the Decimal reference.
    """
    weights = {"A": 0.5 + 1e-14, "B": 0.5}
    values = {"A": 50.0, "B": 50.0}
    total = math.fsum(weights.values())
    assert abs(total - 1.0) <= portfolio.WEIGHT_SUM_TOLERANCE

    downward = [
        pivot
        for pivot in (0.0, 25.0, 50.0, 75.0, 100.0)
        if portfolio._segment_terms(
            list(values.values()), list(weights.values()), 0.0, ZERO_SLOPE_RATE, pivot
        )[1]
        <= 0.0
    ]
    assert downward, "expected at least one downward-sloping segment"

    solution = portfolio.solve_rebalance(values, weights, cost_rate=ZERO_SLOPE_RATE)
    assert solution.slope > 0.0
    reference = decimal_root(list(values.values()), list(weights.values()), 0.0, ZERO_SLOPE_RATE)
    error_dollars = float(abs(Decimal(solution.post_nav) - reference))
    assert error_dollars <= solution.root_accuracy_bound
    assert abs(solution.cash_residual) <= portfolio.tolerance(solution.pre_nav)


def test_an_exact_no_trade_state_survives_an_ill_conditioned_segment():
    """The interaction the review flags: recognition comes before the gates.

    At this cost rate the segment through an at-target portfolio has a slope at the
    noise floor, and solving it would be refused. The state needs no solve, so it is
    answered exactly instead of rejected for the conditioning of a calculation that
    was never required.
    """
    values, weights = {"A": 50.0, "B": 50.0}, {"A": 0.5, "B": 0.5}
    _, slope = portfolio._segment_terms([50.0, 50.0], [0.5, 0.5], 0.0, ZERO_SLOPE_RATE, 10.0)
    assert not portfolio._usable_slope(slope, 1.0)

    solution = portfolio.solve_rebalance(values, weights, cost_rate=ZERO_SLOPE_RATE)
    assert_settled(solution)
    assert solution.post_nav == 100.0
    # The equation is satisfied exactly at V_minus, which is why no solve was needed.
    assert (
        portfolio._equation_residual(100.0, [50.0, 50.0], [0.5, 0.5], 100.0, ZERO_SLOPE_RATE) == 0.0
    )


@pytest.mark.parametrize("cost_rate", [1 - 2**-52, 1 - 2**-53, math.nextafter(1.0, 0.0)])
def test_the_highest_representable_fees_either_solve_or_refuse_cleanly(cost_rate):
    """No NaN, no infinity, no unstructured error at the top of the valid domain."""
    assert 0.0 <= cost_rate < 1.0
    try:
        solution = portfolio.solve_rebalance(
            {"A": 30_000.0, "B": 45_000.0, "C": 25_000.0},
            {"D": 1 / 3, "E": 1 / 3, "F": 1 / 3},
            cost_rate=cost_rate,
        )
    except data.DataContractError as error:
        assert error.rules == {"portfolio.root_not_representable"}
        return
    assert math.isfinite(solution.post_nav)
    assert math.isfinite(solution.fee)
    assert solution.post_nav >= 0.0
    reference = decimal_root(
        [30_000.0, 45_000.0, 25_000.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1 / 3, 1 / 3, 1 / 3],
        0.0,
        cost_rate,
    )
    assert float(abs(Decimal(solution.post_nav) - reference)) <= solution.root_accuracy_bound


# --- the one-ulp root accuracy finding ------------------------------------

# Exactly representable weights summing to exactly one, and the exact target holdings
# of a 100 NAV. Moving either holding one ulp in either direction is a genuine, if
# tiny, rebalance: not a no-trade state, and not to be suppressed as one.
ULP_WEIGHTS = {"A": 0.5, "B": 0.5}
ULP_TARGET = {"A": 50.0, "B": 50.0}

# Measured ceilings, in ulps of the reference NAV, over 2,194 solved cases spanning
# every shape and rate in this file: the worst is 1.996 ulps, at c = 0.999. Both
# budgets are therefore flat and tight. They were not always: while the slope was
# computed as (1 - c * W_S) + c * W_B, and the weight total rounded before its
# deviation from one was taken, the error at high cost rates ran to millions of ulps
# and could only be accommodated by a budget scaled by 1 / slope. Correcting the
# arithmetic removed the need for that, and a flat budget is what keeps the comparison
# able to fail.
REGISTERED_ULP_BUDGET = 2.0
EXTREME_ULP_BUDGET = 4.0

# Cost rates the matrix requires: the registered scenarios, the rate from the finding,
# and rates up to the largest representable double below one.
ULP_RATES = (
    0.0,
    0.0005,
    0.0010,
    0.0025,
    0.99999999,
    1 - 1e-12,
    1 - 2**-52,
    math.nextafter(1.0, 0.0),
)


def one_ulp_cases():
    """The four perturbations the finding names, each with a readable label."""
    for ticker in ("A", "B"):
        for direction, label in ((math.inf, "up"), (-math.inf, "down")):
            values = dict(ULP_TARGET)
            values[ticker] = math.nextafter(ULP_TARGET[ticker], direction)
            yield f"{ticker}-{label}", values


def nav_error_ulps(got, reference_value):
    """How many ulps of the reference the answer sits from it."""
    scale = math.ulp(float(reference_value)) if float(reference_value) else math.ulp(1.0)
    return float(abs(Decimal(got) - reference_value)) / scale


def weight_sum_is_exact(weights):
    """Whether these weight doubles sum to exactly one as real numbers.

    Dyadic weights such as 0.5 or 0.375 do; 1/3 and 0.49 do not, and their exact sum
    sits an ulp or so from one. That difference is invisible at ordinary cost rates and
    decisive near the limit, because the slope is ``1 - c * W_S`` and ``1 / slope``
    carries any uncertainty in ``W_S`` straight into the root.
    """
    return sum((Decimal(weight) for weight in weights), Decimal(0)) == 1


def nav_budget_ulps(solution, weights, cost_rate):
    """The accuracy to require of a NAV, in ulps of the reference.

    A couple of ulps at the registered cost scenarios and four anywhere else, whatever
    the slope and whether or not the weights sum to exactly one. Both terms that used
    to degrade near the cost limit are now computed accurately: ``1 - c`` exactly, and
    the weights' deviation from one as an exact difference rather than a rounded
    total. The budget no longer has to widen with the conditioning, so it stays a
    figure a wrong answer can exceed.
    """
    del solution, weights  # the budget no longer depends on the conditioning
    if cost_rate in portfolio.COST_SCENARIOS:
        return REGISTERED_ULP_BUDGET
    return EXTREME_ULP_BUDGET


def assert_matches_reference(solution, values, weights, cash, cost_rate, budget):
    """Assert NAV, every trade, the notional and the fee against the Decimal oracle.

    The NAV is checked in ulps of the reference, which is the only scale-free measure
    of a computed real number. The trades, the notional and the fee are checked
    absolutely at the scale their own arithmetic permits: each is a difference of
    values around the NAV, so no implementation can place them closer than a few ulps
    of that NAV, and the fee carries the cost rate as well.
    """
    ordered = [values[ticker] for ticker in sorted(values)]
    ordered_weights = [weights.get(ticker, 0.0) for ticker in sorted(values)]
    root, trades, notional, fee = decimal_reference(ordered, ordered_weights, cash, cost_rate)

    assert nav_error_ulps(solution.post_nav, root) <= budget, (
        f"NAV {solution.post_nav!r} is {nav_error_ulps(solution.post_nav, root):.2f} ulps "
        f"from the reference {float(root):.17g}, above the {budget} ulp budget"
    )
    # The trades, the notional and the fee are differences of values around the NAV, so
    # they inherit exactly the NAV's uncertainty: the same budget, expressed in dollars
    # at the larger of the NAV and the notional, since a two-sided turnover is the
    # bigger number and carries its own ulp.
    money = budget * math.ulp(max(abs(solution.pre_nav), abs(solution.traded_notional), 1.0))
    for ticker, expected in zip(sorted(values), trades):
        assert abs(Decimal(solution.trades[ticker]) - expected) <= Decimal(money), ticker
    assert abs(Decimal(solution.traded_notional) - notional) <= Decimal(money)
    assert abs(Decimal(solution.fee) - fee) <= Decimal(money) * Decimal(max(cost_rate, 1e-300))
    # And the contract's own identity, at this event's scale.
    assert abs(solution.post_nav + solution.fee - solution.pre_nav) <= portfolio.tolerance(
        solution.pre_nav
    )


@pytest.mark.parametrize("label,values", list(one_ulp_cases()), ids=lambda x: x)
@pytest.mark.parametrize("cost_rate", ULP_RATES)
def test_a_holding_one_ulp_from_target_is_solved_or_refused(label, values, cost_rate):
    """The finding's four cases, against the independent reference at every rate.

    Before the correction the two upward cases returned 100.0 at c = 0.99999999, where
    the reference says 99.999999289457278: an error of seven tenths of a microdollar,
    with a fee of 7.1e-15 against a true 7.1e-07, eight orders out. Every existing
    check passed it, because the equation's slope had fallen to 1 - c and the residual
    is the slope times the error.
    """
    if isinstance(values, str):  # pytest passes the id through for the label parameter
        pytest.skip("label parameter")
    assert not exactly_at_target(list(values.values()), list(ULP_WEIGHTS.values()), 0.0)

    try:
        solution = portfolio.solve_rebalance(values, ULP_WEIGHTS, cost_rate=cost_rate)
    except data.DataContractError as error:
        assert error.rules == {"portfolio.root_not_representable"}
        assert cost_rate > 0.99, "a registered cost scenario must not be refused"
        return

    budget = nav_budget_ulps(solution, list(ULP_WEIGHTS.values()), cost_rate)
    assert_matches_reference(solution, values, ULP_WEIGHTS, 0.0, cost_rate, budget)
    assert solution.traded_notional > 0.0, "a one ulp trade is still a trade"
    assert solution.fee == pytest.approx(cost_rate * solution.traded_notional, rel=EXACT)


def test_the_reproduced_case_returns_the_reference_nav_and_fee():
    """The exact figures from the finding, stated as literals.

    ``A`` one ulp above its target of 50 in a 100 NAV, at c = 0.99999999. The engine
    must now return the reference NAV to within an ulp and the reference fee, rather
    than V_minus and a fee eight orders too small.
    """
    values = {"A": math.nextafter(50.0, math.inf), "B": 50.0}
    cost_rate = 0.99999999
    solution = portfolio.solve_rebalance(values, ULP_WEIGHTS, cost_rate=cost_rate)
    root, trades, notional, fee = decimal_reference(
        [values["A"], values["B"]], [0.5, 0.5], 0.0, cost_rate
    )

    assert float(root) == pytest.approx(99.999999289457278, abs=1e-9)
    assert solution.post_nav == pytest.approx(99.999999289457278, abs=1e-9)
    assert nav_error_ulps(solution.post_nav, root) <= 1.0
    assert solution.fee == pytest.approx(7.105e-07, rel=1e-3)
    assert float(fee) == pytest.approx(7.105e-07, rel=1e-3)
    # The value the engine used to return, and the fee that went with it.
    assert solution.post_nav != 100.0
    assert solution.fee > 1e-10


def test_the_rounded_pre_trade_nav_is_what_the_equation_is_anchored_on():
    """Why the old answer was wrong, asserted directly.

    ``pre_nav`` is the correctly rounded sum of the holdings and can sit half an ulp
    from their exact total. A numerator built from the holdings alone anchors the
    equation on that exact total instead, and the gap is amplified by ``1 / (1 - c)``
    into the root: at c = 0.99999999 it is a hundred million times.
    """
    values = [math.nextafter(50.0, math.inf), 50.0]
    pre_nav = math.fsum(values)
    excess = portfolio._sum_excess(values, 0.0, pre_nav)

    assert pre_nav == 100.0
    assert excess == math.ulp(50.0)  # the exact total exceeds pre_nav by half an ulp
    assert excess > 0.0
    amplification = excess / (1 - 0.99999999)
    assert amplification == pytest.approx(7.105e-07, rel=1e-3)
    # Which is exactly the size of the error the finding reported.
    assert abs(100.0 - 99.999999289457278) == pytest.approx(amplification, rel=1e-3)


def test_the_exact_no_trade_control_is_unchanged():
    """The control case: the exact target allocation still trades nothing."""
    for cost_rate in ULP_RATES:
        solution = portfolio.solve_rebalance(ULP_TARGET, ULP_WEIGHTS, cost_rate=cost_rate)
        assert_settled(solution)
        assert solution.post_nav == 100.0


@pytest.mark.parametrize("nav", [1.0, 3.0, 100.0, 1024.0, 1e5, 1e9])
@pytest.mark.parametrize("cost_rate", [0.0010, 0.0025, 0.99999999])
def test_one_ulp_accuracy_holds_at_every_nav_scale(nav, cost_rate):
    """Several positive NAV scales, with dyadic weights that stay exact."""
    weights = {"A": 0.375, "B": 0.625}
    base = {"A": 0.375 * nav, "B": 0.625 * nav}
    if math.fsum(base.values()) != nav:
        pytest.skip("this scale does not land on an exact target allocation")
    for ticker in ("A", "B"):
        for direction in (math.inf, -math.inf):
            values = dict(base)
            values[ticker] = math.nextafter(base[ticker], direction)
            try:
                solution = portfolio.solve_rebalance(values, weights, cost_rate=cost_rate)
            except data.DataContractError as error:
                assert error.rules == {"portfolio.root_not_representable"}
                continue
            budget = (
                REGISTERED_ULP_BUDGET
                if cost_rate in portfolio.COST_SCENARIOS
                else EXTREME_ULP_BUDGET
            )
            assert_matches_reference(solution, values, weights, 0.0, cost_rate, budget)


@pytest.mark.parametrize(
    ("label", "values", "weights"),
    [
        (
            "breakpoint adjacent",
            {"A": math.nextafter(50.0, math.inf), "B": 49.0, "C": 1.0},
            {"A": 0.5, "B": 0.49, "C": 0.01},
        ),
        (
            "genuinely drifted",
            {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0},
            dict(zip("ABC", [1 / 3] * 3)),
        ),
        (
            "partial overlap",
            {"A": 40.0, "B": 30.0, "C": 30.0, "D": 0.0},
            {"B": 0.5, "C": 0.2, "D": 0.3},
        ),
        ("full replacement", {"A": 100.0, "B": 0.0}, {"B": 1.0}),
        (
            "nonuniform",
            {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0},
            dict(zip("ABCD", [0.1, 0.2, 0.3, 0.4])),
        ),
        ("tiny buyer", {"A": 50.0, "B": 49.0, "C": 0.0}, {"A": 0.5, "B": 0.4375, "C": 0.0625}),
    ],
)
@pytest.mark.parametrize("cost_rate", [0.0, 0.0010, 0.0025, 0.99, 0.99999999, 1 - 1e-12])
def test_drifted_and_breakpoint_shapes_match_the_reference(label, values, weights, cost_rate):
    """The same independent comparison on shapes that are nowhere near their targets."""
    if exactly_at_target(
        [values[key] for key in sorted(values)],
        [weights.get(key, 0.0) for key in sorted(values)],
        0.0,
    ):
        # A weight such as 0.49 can land exactly on target in binary even where it does
        # not in the reals. The no-trade clause governs those, as its own tests assert.
        assert_settled(portfolio.solve_rebalance(values, weights, cost_rate=cost_rate))
        return
    try:
        solution = portfolio.solve_rebalance(values, weights, cost_rate=cost_rate)
    except data.DataContractError as error:
        assert error.rules == {"portfolio.root_not_representable"}
        assert cost_rate > 0.99
        return
    budget = nav_budget_ulps(solution, [weights.get(key, 0.0) for key in sorted(values)], cost_rate)
    assert_matches_reference(solution, values, weights, 0.0, cost_rate, budget)


def test_a_root_from_a_branch_that_does_not_hold_at_it_is_refused():
    """The self-consistency hole the review asked about, closed.

    Comparing only the re-derived *value* lets a degenerate branch confirm itself:
    with the weights summing to one, both the all-buy and the all-sell patterns return
    ``V_minus`` whatever the cost rate, so such a branch reproduces its own answer even
    when the trades at that NAV are not the ones it assumed. The solver therefore
    requires the pattern holding at a root to be the pattern that produced it, which is
    a comparison of booleans and cannot be satisfied by arithmetic agreeing with
    itself.
    """
    values = [50.0, 50.0]
    weights = [0.5, 0.5]
    excess = 0.0
    for cost_rate in (0.001, 0.5, 0.99):
        for degenerate in ((True, True), (False, False)):
            numerator, slope = portfolio._terms_for_pattern(
                values, weights, 0.0, cost_rate, degenerate, excess
            )
            # Both degenerate branches return V_minus, so each re-derives its own answer.
            assert numerator / slope == pytest.approx(100.0, rel=1e-15)
            assert portfolio._pattern(values, weights, numerator / slope) == (True, True)
    # Which is why the pattern, not the value, is what the solver requires to agree.
    drifted = {"A": 40_000.0, "B": 35_000.0, "C": 25_000.0}
    thirds = dict(zip("ABC", [1 / 3] * 3))
    with pytest.raises(data.DataContractError) as excinfo:
        portfolio.solve_rebalance(drifted, thirds, cost_rate=1 - 2**-52)
    assert excinfo.value.rules == {"portfolio.root_not_representable"}


def test_the_fixed_point_allowance_is_plain_ulps_not_the_conditioning_claim():
    """The gate's allowance must be tight enough to mean something.

    Scaled by ``1 / slope`` it exceeded a dollar at a cost rate of ``1 - 1e-12``, which
    checks nothing. A root the solver returns re-derives bit for bit, so the allowance
    is plain ulps of the root.
    """
    assert portfolio._ROOT_FIXED_POINT_ULPS == 64.0
    tight = portfolio._ROOT_FIXED_POINT_ULPS * sys.float_info.epsilon * 100.0
    loose = tight / 1e-12
    assert tight < 1e-11
    assert loose > 1.0
    # Measured: a returned root re-derives exactly, far inside the tight allowance.
    solution = portfolio.solve_rebalance(
        {"A": math.nextafter(50.0, math.inf), "B": 50.0}, ULP_WEIGHTS, cost_rate=0.99999999
    )
    pattern = portfolio._pattern(
        [solution.pre_values["A"], solution.pre_values["B"]], [0.5, 0.5], solution.post_nav
    )
    excess = portfolio._sum_excess(
        [solution.pre_values["A"], solution.pre_values["B"]], 0.0, solution.pre_nav
    )
    numerator, slope = portfolio._terms_for_pattern(
        [solution.pre_values["A"], solution.pre_values["B"]],
        [0.5, 0.5],
        0.0,
        0.99999999,
        pattern,
        excess,
    )
    assert numerator / slope == solution.post_nav


# --- the pre-trade NAV must be one correctly rounded sum ------------------


def single_rounded_nav(values, cash):
    """The contractual pre-trade NAV: one correctly rounded sum of cash and holdings."""
    return math.fsum([cash, *values])


def test_adding_cash_to_a_rounded_holding_total_rounds_twice():
    """The reproduction's premise, stated before the engine is involved.

    ``cash + fsum(values)`` rounds the holdings and then rounds again. For these
    inputs the two answers differ by an ulp, and the equation's slope at this cost
    rate turns that ulp into seven tenths of a microdollar.
    """
    ulp = math.ulp(50.0)
    values = [math.nextafter(50.0, math.inf), 50.0]
    two_step = ulp + math.fsum(values)
    one_sum = math.fsum([ulp, *values])

    assert one_sum == 100.00000000000001
    assert two_step == 100.0
    assert one_sum != two_step
    assert abs(one_sum - two_step) == math.ulp(100.0)


def test_the_cash_plus_holdings_reproduction_matches_the_reference():
    """The reviewer's exact inputs, against the independent oracle.

    Before the correction the engine's pre-trade NAV was 100.0 rather than
    100.00000000000001, and its post-cost NAV came out at 99.99999928945726 with a fee
    seven tenths of a microdollar adrift.
    """
    ulp = math.ulp(50.0)
    values = {"A": math.nextafter(50.0, math.inf), "B": 50.0}
    weights = {"A": 0.5, "B": 0.5}
    cost_rate = 0.99999999

    solution = portfolio.solve_rebalance(values, weights, cash=ulp, cost_rate=cost_rate)
    root, trades, notional, fee = decimal_reference(
        [values["A"], values["B"]], [0.5, 0.5], ulp, cost_rate
    )

    assert solution.pre_nav == 100.00000000000001
    assert solution.pre_nav == single_rounded_nav(list(values.values()), ulp)
    assert solution.post_nav == pytest.approx(100.00000000000001, abs=1e-12)
    assert nav_error_ulps(solution.post_nav, root) <= REGISTERED_ULP_BUDGET
    assert solution.post_nav != pytest.approx(99.99999928945726, abs=1e-9)
    assert abs(Decimal(solution.fee) - fee) <= Decimal(1e-20)
    assert abs(Decimal(solution.traded_notional) - notional) <= Decimal(1e-14)
    assert abs(solution.cash_residual) <= portfolio.tolerance(solution.pre_nav)


@pytest.mark.parametrize(
    "cash",
    [
        0.0,
        math.ulp(50.0),
        math.ulp(50.0) / 2,
        math.ulp(50.0) * 3,
        math.ulp(100.0),
        1e-9,
        0.5,
        1_000.0,
    ],
)
@pytest.mark.parametrize("cost_rate", [0.0, 0.0010, 0.0025, 0.99999999, 1 - 1e-12])
def test_cash_of_any_size_uses_the_single_rounded_nav(cash, cost_rate):
    """Zero cash, one ulp of cash, and materially positive cash alike."""
    values = {"A": math.nextafter(50.0, math.inf), "B": 50.0}
    weights = {"A": 0.5, "B": 0.5}
    try:
        solution = portfolio.solve_rebalance(values, weights, cash=cash, cost_rate=cost_rate)
    except data.DataContractError as error:
        assert error.rules == {"portfolio.root_not_representable"}
        return

    assert solution.pre_nav == single_rounded_nav(list(values.values()), cash)
    budget = nav_budget_ulps(solution, list(weights.values()), cost_rate)
    assert_matches_reference(solution, values, weights, cash, cost_rate, budget)


@pytest.mark.parametrize(
    "values",
    [
        {"A": math.nextafter(50.0, math.inf), "B": 50.0},
        {"A": 50.0, "B": math.nextafter(50.0, -math.inf)},
        {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
        {"A": 0.1, "B": 0.2, "C": 0.30000000000000004},
        {"A": 1e16, "B": 1.0},
    ],
)
def test_holdings_that_round_differently_when_cash_is_added_separately(values):
    """Two or more holdings whose total depends on where cash joins the sum."""
    cash = math.ulp(float(max(values.values())))
    two_step = cash + math.fsum(values.values())
    one_sum = math.fsum([cash, *values.values()])
    weights = dict.fromkeys(values, 1.0 / len(values))
    if abs(math.fsum(weights.values()) - 1.0) > portfolio.WEIGHT_SUM_TOLERANCE:
        pytest.skip("these weights do not sum to one closely enough to be valid")

    solution = portfolio.solve_rebalance(values, weights, cash=cash, cost_rate=C)
    assert solution.pre_nav == one_sum
    root, _, _, _ = decimal_reference(
        [values[key] for key in sorted(values)],
        [weights[key] for key in sorted(values)],
        cash,
        C,
    )
    assert nav_error_ulps(solution.post_nav, root) <= REGISTERED_ULP_BUDGET
    if one_sum != two_step:
        # The case the correction is about: the old anchor was a different number.
        assert abs(one_sum - two_step) > 0.0


def test_initial_entry_and_partial_rebalance_keep_the_single_rounded_nav():
    """Entry is all cash and a partial rebalance is a mix; both anchor the same way."""
    entry = portfolio.solve_rebalance({}, THIRDS, cash=V0, cost_rate=C)
    assert entry.pre_nav == math.fsum([V0])
    assert entry.pre_nav == V0
    assert entry.post_nav == pytest.approx(ENTRY_NAV, rel=EXACT)

    values = {"A": 40.0, "B": 30.0, "C": 30.0, "D": 0.0}
    weights = {"B": 0.5, "C": 0.2, "D": 0.3}
    cash = math.ulp(100.0)
    partial = portfolio.solve_rebalance(values, weights, cash=cash, cost_rate=C)
    assert partial.pre_nav == single_rounded_nav(list(values.values()), cash)
    assert_matches_reference(partial, values, weights, cash, C, REGISTERED_ULP_BUDGET)


def test_the_ledger_marks_nav_with_one_rounded_sum(portfolio_calendar, first_sessions):
    """The reported ledger values use the same anchor the solver does."""
    ledger = ledger_for(
        portfolio_calendar,
        close_fn=flat_close(level=137.4231),
        schedule={"2010-01": THIRDS, "2010-02": THIRDS},
        liquidation=first_sessions["2010-03"],
    )
    holdings = ledger.holdings
    for row in ledger.daily_nav.itertuples(index=False):
        for phase, column in (
            (portfolio.PHASE_PRE, "marked_nav"),
            (portfolio.PHASE_POST, "post_event_nav"),
        ):
            block = holdings.loc[
                (holdings["session_date"] == row.session_date) & (holdings["event_phase"] == phase)
            ]
            cash = (
                row.cash
                if phase == portfolio.PHASE_POST
                else getattr(row, column) - math.fsum(block["value"])
            )
            expected = math.fsum([cash, *block["value"]])
            assert getattr(row, column) == pytest.approx(expected, abs=1e-9)


# --- the mixed buy/sell slope must keep its precision ---------------------


def exact_slope(weights, pattern, cost):
    """The segment slope at 60 digits, from the contract's own definition."""
    buy = sum((Decimal(w) for w, b in zip(weights, pattern) if b), Decimal(0))
    sell = sum((Decimal(w) for w, b in zip(weights, pattern) if not b), Decimal(0))
    return 1 - Decimal(cost) * sell + Decimal(cost) * buy


def test_the_tiny_buy_weight_reproduction_matches_the_reference():
    """The reviewer's exact inputs: a buy weight of 2**-30 at c = 0.99999999.

    Before the correction the engine returned 84.29823104325881 against a reference of
    84.29823110944038, 4.66 million ulps out, because ``1 - c * W_S`` lost its
    significant digits before the buy term was added.
    """
    values = {"A": 0.0, "B": 100.0}
    weights = {"A": 2**-30, "B": 1.0 - 2**-30}
    cost_rate = 0.99999999
    assert math.fsum(weights.values()) == 1.0
    assert Decimal(weights["A"]) + Decimal(weights["B"]) == 1  # exact, not just rounded

    solution = portfolio.solve_rebalance(values, weights, cost_rate=cost_rate)
    root, trades, notional, fee = decimal_reference(
        [0.0, 100.0], list(weights.values()), 0.0, cost_rate
    )

    assert float(root) == pytest.approx(84.29823110944038, abs=1e-9)
    assert solution.post_nav == pytest.approx(84.29823110944038, abs=1e-9)
    assert nav_error_ulps(solution.post_nav, root) <= REGISTERED_ULP_BUDGET
    assert solution.post_nav != pytest.approx(84.29823104325881, abs=1e-11)
    # The slope itself is now the exactly rounded one.
    pattern = portfolio._pattern([0.0, 100.0], list(weights.values()), solution.post_nav)
    _, slope = portfolio._terms_for_pattern(
        [0.0, 100.0], list(weights.values()), 0.0, cost_rate, pattern, 0.0
    )
    assert slope == pytest.approx(
        float(exact_slope(list(weights.values()), pattern, cost_rate)), rel=1e-15
    )
    assert_matches_reference(solution, values, weights, 0.0, cost_rate, REGISTERED_ULP_BUDGET)


@pytest.mark.parametrize("exponent", [10, 20, 30, 40, 52])
@pytest.mark.parametrize("cost_rate", [0.0, 0.0010, 0.0025, 0.99, 0.99999999, 1 - 1e-12])
def test_small_and_large_buy_weights_keep_their_precision(exponent, cost_rate):
    """Smaller and larger buy weights, all exactly representable and summing to one."""
    buy = 2.0**-exponent
    weights = {"A": buy, "B": 1.0 - buy}
    values = {"A": 0.0, "B": 100.0}
    assert Decimal(weights["A"]) + Decimal(weights["B"]) == 1

    try:
        solution = portfolio.solve_rebalance(values, weights, cost_rate=cost_rate)
    except data.DataContractError as error:
        assert error.rules == {"portfolio.root_not_representable"}
        return
    pattern = portfolio._pattern([0.0, 100.0], list(weights.values()), solution.post_nav)
    _, slope = portfolio._terms_for_pattern(
        [0.0, 100.0], list(weights.values()), 0.0, cost_rate, pattern, 0.0
    )
    reference_slope = float(exact_slope(list(weights.values()), pattern, cost_rate))
    if reference_slope:
        assert slope == pytest.approx(reference_slope, rel=1e-14)
    assert_matches_reference(solution, values, weights, 0.0, cost_rate, REGISTERED_ULP_BUDGET)


@pytest.mark.parametrize(
    ("label", "values", "weights", "cash"),
    [
        (
            "three dyadic",
            {"A": 0.0, "B": 50.0, "C": 50.0},
            {"A": 2**-20, "B": 0.5, "C": 0.5 - 2**-20},
            0.0,
        ),
        (
            "four dyadic",
            {"A": 0.0, "B": 40.0, "C": 30.0, "D": 30.0},
            {"A": 2**-30, "B": 0.25, "C": 0.25, "D": 0.5 - 2**-30},
            0.0,
        ),
        ("thirds", {"A": 40.0, "B": 35.0, "C": 25.0}, dict(zip("ABC", [1 / 3] * 3)), 0.0),
        ("ninths", dict(zip(data.UNIVERSE, [10.0] * 9)), dict.fromkeys(data.UNIVERSE, 1 / 9), 0.0),
        (
            "nonuniform",
            {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0},
            dict(zip("ABCD", [0.125, 0.25, 0.5, 0.125])),
            0.0,
        ),
        ("mixed with cash", {"A": 0.0, "B": 90.0}, {"A": 2**-30, "B": 1.0 - 2**-30}, 10.0),
        (
            "partial overlap",
            {"A": 40.0, "B": 30.0, "C": 30.0, "D": 0.0},
            {"B": 0.5, "C": 0.25, "D": 0.25},
            0.0,
        ),
        ("complete replacement", {"A": 100.0, "B": 0.0}, {"B": 1.0}, 0.0),
        ("root on a breakpoint", {"A": 50.0, "B": 50.0}, {"A": 0.5, "B": 0.5}, 0.0),
        (
            "adjacent to a breakpoint",
            {"A": math.nextafter(50.0, math.inf), "B": 50.0},
            {"A": 0.5, "B": 0.5},
            0.0,
        ),
    ],
)
@pytest.mark.parametrize("cost_rate", [0.0, 0.0005, 0.0010, 0.0025, 0.99999999, 1 - 1e-12])
def test_the_stable_slope_holds_across_shapes_and_rates(label, values, weights, cash, cost_rate):
    """The full matrix the correction has to keep: shapes, cash, and rates."""
    if exactly_at_target(
        [values[key] for key in sorted(values)],
        [weights.get(key, 0.0) for key in sorted(values)],
        cash,
    ):
        assert_settled(portfolio.solve_rebalance(values, weights, cash=cash, cost_rate=cost_rate))
        return
    try:
        solution = portfolio.solve_rebalance(values, weights, cash=cash, cost_rate=cost_rate)
    except data.DataContractError as error:
        assert error.rules == {"portfolio.root_not_representable"}
        assert cost_rate > 0.99
        return
    budget = nav_budget_ulps(solution, [weights.get(key, 0.0) for key in sorted(values)], cost_rate)
    assert_matches_reference(solution, values, weights, cash, cost_rate, budget)


def test_the_slope_identity_holds_for_weight_sums_that_are_not_exactly_one():
    """The rearrangement carries the deviation of the stored weights from one.

    ``slope = (1 - c) + c * (1 - W) + 2 * c * W_B`` is derived from
    ``1 - c * W_S + c * W_B`` by substituting ``W_S = W - W_B``; nothing in it assumes
    ``W`` is one. Checked against the contract's own definition at 60 digits for
    weights that sum above and below one, and for exactly representable ones.
    """
    vectors = (
        [0.5, 0.5],
        [2**-30, 1.0 - 2**-30],
        [1 / 3, 1 / 3, 1 / 3],
        [1 / 9] * 9,
        [0.5 + 1e-14, 0.5],
        [0.5 - 1e-14, 0.5],
        [0.5000000000000002, 0.5],
        [0.1, 0.2, 0.3, 0.4],
    )
    # Both categories must be present, or the identity is only shown for the easy one.
    assert any(weight_sum_is_exact(vector) for vector in vectors)
    assert any(not weight_sum_is_exact(vector) for vector in vectors)

    for weights in vectors:
        total = math.fsum(weights)
        assert abs(total - 1.0) <= portfolio.WEIGHT_SUM_TOLERANCE
        for cost_rate in (0.0, C, 0.5, 0.99, 0.99999999, 1 - 1e-12):
            for pattern in (
                tuple([True] * len(weights)),
                tuple([False] * len(weights)),
                tuple(index == 0 for index in range(len(weights))),
            ):
                _, slope = portfolio._terms_for_pattern(
                    [10.0] * len(weights), weights, 0.0, cost_rate, pattern, 0.0
                )
                wanted = exact_slope(weights, pattern, cost_rate)
                if wanted == 0:
                    assert abs(slope) < 1e-30
                    continue
                assert abs(Decimal(slope) - wanted) <= abs(wanted) * Decimal(1e-13), (
                    f"weights={weights} c={cost_rate} pattern={pattern}: "
                    f"{slope!r} vs {float(wanted)!r}"
                )
