"""Exact self-financing portfolio accounting for Strata (STR-007).

This module implements ``docs/portfolio_accounting.md`` as written. It owns the
responsibilities ``docs/architecture.md`` assigns to ``portfolio.py``: marking holdings
to daily adjusted closes, solving post-cost target weights, funding every fee from
inside the portfolio, and keeping a reconciliable ledger. It fits no model, ranks no
score, chooses no target, and computes no performance metric.

**Self-financing.** At every boundary the fee is paid out of the portfolio, so the
post-cost NAV solves

``V_plus + c * sum_i |w_i * V_plus - v_i| = V_minus``

where ``v_i`` are pre-trade values already marked to that session's close, ``w_i`` are
target fractions of the *post-cost* NAV, and ``c`` is the per-dollar fee. Buying
``V_minus`` of targets and deducting the fee afterwards is invalid and is not what
happens here. The left side is continuous and strictly increasing with slope at least
``1 - c``, and it brackets ``V_minus`` on ``[0, V_minus]``, so the root is unique;
:func:`solve_rebalance` finds it exactly by walking the function's own breakpoints,
with no optimizer and no iteration to a tolerance.

**Event order.** On every session each existing holding is marked first, so the
execution day's return belongs to the old holdings and newly bought holdings start
earning only afterwards. A boundary session then records its pre-trade state, solves,
debits the fee, and sets the targets. The terminal session marks, sells everything to
cash, and opens nothing.

**Ledger.** :class:`Ledger` carries the five tables ``docs/data_dictionary.md``
describes -- ``daily_nav``, ``holdings``, ``trades``, ``cost_events`` and
``interval_returns`` -- with pre-trade and post-event values side by side at each
timestamp, so a later drawdown calculation can still see a fee and no fee can be
charged into two adjacent intervals. Every boundary reports its own root and cash
residuals rather than asserting correctness silently.

Nothing is rounded: holdings stay fractional, and no internal value is rounded to
cents or shares. Each cost scenario funds its own trades, so a net result is never a
flat subtraction from a gross equity curve.

This module evaluates no strategy and reads no holdout outcome. It is driven entirely
by the boundaries, targets, prices, and cost rate its caller supplies.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strata import data
from strata.data import DataContractError, Violation

# --- contract constants ---------------------------------------------------

# The protocol's default starting wealth. Results are invariant to positive rescaling.
DEFAULT_INITIAL_CASH = 100_000.0

# Per-dollar fee on actual purchases and sales. 10 bps is the protocol's primary case;
# the others are predefined sensitivity scenarios, never model-selection inputs.
PRIMARY_COST_RATE = 0.0010
COST_SCENARIOS: tuple[float, ...] = (0.0, 0.0005, 0.0010, 0.0025)

# Conservation tolerance from the accounting contract: 1e-12 * max(V_minus, 1).
CONSERVATION_TOLERANCE_SCALE = 1e-12

# Target weights are supplied, never normalized here. This allows only the rounding a
# sum of a few fractions accumulates, not a materially wrong allocation.
WEIGHT_SUM_TOLERANCE = 1e-9

# What happened at a session's close, after its holdings were marked.
EVENT_ENTRY = "entry"
EVENT_REBALANCE = "rebalance"
EVENT_MARK = "mark"
EVENT_LIQUIDATION = "liquidation"
EVENT_TYPES: tuple[str, ...] = (EVENT_ENTRY, EVENT_REBALANCE, EVENT_MARK, EVENT_LIQUIDATION)

# Holdings are recorded twice per session: as marked, and after that session's event.
PHASE_PRE = "pre"
PHASE_POST = "post"
EVENT_PHASES: tuple[str, ...] = (PHASE_PRE, PHASE_POST)

DAILY_NAV_KEY: tuple[str, ...] = ("strategy_id", "cost_rate", "session_date")
DAILY_NAV_COLUMNS: tuple[str, ...] = (
    *DAILY_NAV_KEY,
    "event_type",
    "marked_nav",
    "post_event_nav",
    "cash",
    "risky_value",
    "fee",
)

HOLDINGS_KEY: tuple[str, ...] = (
    "strategy_id",
    "cost_rate",
    "session_date",
    "event_phase",
    "ticker",
)
HOLDINGS_COLUMNS: tuple[str, ...] = (*HOLDINGS_KEY, "adjusted_close", "units", "value", "weight")

TRADES_KEY: tuple[str, ...] = ("strategy_id", "cost_rate", "boundary", "ticker")
TRADES_COLUMNS: tuple[str, ...] = (
    *TRADES_KEY,
    "event_type",
    "pre_value",
    "target_weight",
    "signed_trade",
    "post_value",
)

COST_EVENTS_KEY: tuple[str, ...] = ("strategy_id", "cost_rate", "boundary")
COST_EVENTS_COLUMNS: tuple[str, ...] = (
    *COST_EVENTS_KEY,
    "entry_month",
    "event_type",
    "pre_nav",
    "post_nav",
    "cash_before",
    "cash_after",
    "traded_notional",
    "traded_notional_ratio",
    "half_turnover_ratio",
    "fee",
    "root_residual",
    "cash_residual",
)

INTERVAL_RETURNS_KEY: tuple[str, ...] = ("strategy_id", "cost_rate", "entry_month")
INTERVAL_RETURNS_COLUMNS: tuple[str, ...] = (
    *INTERVAL_RETURNS_KEY,
    "entry_session",
    "exit_session",
    "entry_at",
    "exit_at",
    "start_nav",
    "end_nav",
    "net_return",
    "rf_return",
    "terminal",
)


def _raise(table: str, rule: str, detail: str, keys: Sequence[str] = ()) -> None:
    raise DataContractError([Violation(rule=rule, table=table, detail=detail, keys=tuple(keys))])


def _session_id(value: object) -> str:
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def tolerance(scale: float) -> float:
    """The contract's conservation tolerance at a given NAV scale."""
    return CONSERVATION_TOLERANCE_SCALE * max(abs(float(scale)), 1.0)


# --- the exact rebalance solve --------------------------------------------


@dataclass(frozen=True)
class RebalanceSolution:
    """One boundary's exact post-cost solution, with its own conservation evidence.

    ``trades`` are signed dollar changes keyed by ticker: ``w_i * post_nav - v_i``.
    ``traded_notional`` is the actual gross dollars traded, ``sum |trade_i|``, which is
    what the fee is charged on. ``root_residual`` is the solved equation's residual and
    ``cash_residual`` is what cash remains after funding the trades and the fee; both
    should be zero within :func:`tolerance`.
    """

    pre_nav: float
    post_nav: float
    cash_before: float
    cash_after: float
    pre_values: Mapping[str, float]
    post_values: Mapping[str, float]
    trades: Mapping[str, float]
    target_weights: Mapping[str, float]
    traded_notional: float
    fee: float
    cost_rate: float
    root_residual: float
    cash_residual: float
    event_type: str

    @property
    def traded_notional_ratio(self) -> float:
        """Actual traded notional over pre-trade NAV, ``D / V_minus``.

        This is the full two-sided measure. Half-turnover is
        :attr:`half_turnover_ratio` and is labelled as such; the two are never both
        called turnover.
        """
        return self.traded_notional / self.pre_nav if self.pre_nav else 0.0

    @property
    def half_turnover_ratio(self) -> float:
        """Explicitly one half of :attr:`traded_notional_ratio`."""
        return 0.5 * self.traded_notional_ratio


def _equation_residual(
    post_nav: float, values: Sequence[float], weights: Sequence[float], pre_nav: float, cost: float
) -> float:
    """``V + c * sum |w_i V - v_i| - V_minus``, the function whose root is sought."""
    traded = sum(abs(weight * post_nav - value) for value, weight in zip(values, weights))
    return post_nav + cost * traded - pre_nav


def _solve_post_cost_nav(
    values: Sequence[float], weights: Sequence[float], pre_nav: float, cost: float
) -> float:
    """Return the exact root of the post-cost NAV equation on ``[0, pre_nav]``.

    The equation is piecewise linear in ``V``, bending only where an asset switches
    between being bought and being sold, at ``V = v_i / w_i``. Those breakpoints are
    enumerated, the bracketing segment is found by evaluating the residual at them, and
    that segment is solved in closed form. The result is exact rather than iterated to
    a tolerance, and deterministic: no search order, no starting guess, no optimizer.
    """
    if cost == 0.0:
        # The fee term vanishes and the equation collapses to V = V_minus.
        return pre_nav

    breakpoints = sorted(
        {
            value / weight
            for value, weight in zip(values, weights)
            if weight > 0.0 and 0.0 < value / weight < pre_nav
        }
    )
    points = [0.0, *breakpoints, pre_nav]

    for lower, upper in zip(points, points[1:]):
        if (
            _equation_residual(lower, values, weights, pre_nav, cost) <= 0.0
            and _equation_residual(upper, values, weights, pre_nav, cost) >= 0.0
        ):
            # Inside this segment every asset's trade keeps one sign, so the residual
            # is a line; take the signs at the midpoint, where none is ambiguous.
            midpoint = 0.5 * (lower + upper)
            buy_weight = sum(
                weight for value, weight in zip(values, weights) if weight * midpoint >= value
            )
            sell_weight = sum(
                weight for value, weight in zip(values, weights) if weight * midpoint < value
            )
            bought = sum(
                value for value, weight in zip(values, weights) if weight * midpoint >= value
            )
            sold = sum(value for value, weight in zip(values, weights) if weight * midpoint < value)
            slope = 1.0 + cost * (buy_weight - sell_weight)
            intercept = cost * (sold - bought)
            return (pre_nav - intercept) / slope

    # Unreachable: the residual is continuous, increasing, negative at 0 and
    # nonnegative at pre_nav, so some segment brackets the root.
    _raise(  # pragma: no cover - defensive
        "portfolio",
        "unbracketed_root",
        (
            f"the post-cost NAV equation was not bracketed on [0, {pre_nav}] at cost "
            f"{cost}; this contradicts the contract's monotonicity argument"
        ),
    )
    raise AssertionError  # pragma: no cover - _raise always raises


def solve_rebalance(
    pre_values: Mapping[str, float],
    target_weights: Mapping[str, float],
    *,
    cash: float = 0.0,
    cost_rate: float,
    event_type: str = EVENT_REBALANCE,
) -> RebalanceSolution:
    """Solve one boundary exactly: post-cost NAV, signed trades, and the funded fee.

    ``pre_values`` are the marked pre-trade values of every asset the engine knows
    about, including zeros; ``target_weights`` are fractions of the post-cost NAV and
    must be nonnegative and sum to one. Targets are compared against these drifted
    values, never against a previous target vector, so unchanged target percentages
    still produce trades after prices move, and a portfolio already at its targets
    trades nothing.

    Raises :class:`DataContractError` for an invalid cost rate, invalid weights,
    negative holdings, a nonpositive NAV, or a solution that fails the contract's
    conservation tolerance.
    """
    _check_cost_rate(cost_rate)
    tickers = tuple(sorted(set(pre_values) | set(target_weights)))
    values = [
        _finite_nonnegative(pre_values.get(ticker, 0.0), ticker, "pre_value") for ticker in tickers
    ]
    weights = [
        _finite_nonnegative(target_weights.get(ticker, 0.0), ticker, "weight") for ticker in tickers
    ]
    _check_weight_sum(weights)
    cash_before = _finite_nonnegative(cash, "cash", "cash")

    pre_nav = cash_before + math.fsum(values)
    if not (pre_nav > 0.0):
        _raise(
            "portfolio",
            "nonpositive_nav",
            f"pre-trade NAV must be positive to rebalance; it is {pre_nav}",
        )

    post_nav = _solve_post_cost_nav(values, weights, pre_nav, cost_rate)
    trades = [weight * post_nav - value for value, weight in zip(values, weights)]
    traded_notional = math.fsum(abs(trade) for trade in trades)
    fee = cost_rate * traded_notional
    post_values = [weight * post_nav for weight in weights]
    cash_after = cash_before - math.fsum(trades) - fee
    root_residual = _equation_residual(post_nav, values, weights, pre_nav, cost_rate)

    limit = tolerance(pre_nav)
    if abs(root_residual) > limit:
        _raise(
            "portfolio",
            "root_residual",
            (
                f"the post-cost NAV solution leaves residual {root_residual!r}, above the "
                f"conservation tolerance {limit!r}"
            ),
        )
    if abs(cash_after) > limit:
        _raise(
            "portfolio",
            "cash_residual",
            (
                f"a rebalance must be self-financing and leave no cash; {cash_after!r} "
                f"remains, above the conservation tolerance {limit!r}"
            ),
        )
    if any(value < 0.0 for value in post_values):
        _raise(  # pragma: no cover - nonnegative weights make this unreachable
            "portfolio",
            "negative_holding",
            "a post-trade holding is negative; no shorting or leverage is permitted",
        )

    return RebalanceSolution(
        pre_nav=pre_nav,
        post_nav=post_nav,
        cash_before=cash_before,
        cash_after=cash_after,
        pre_values=dict(zip(tickers, values)),
        post_values=dict(zip(tickers, post_values)),
        trades=dict(zip(tickers, trades)),
        target_weights=dict(zip(tickers, weights)),
        traded_notional=traded_notional,
        fee=fee,
        cost_rate=cost_rate,
        root_residual=root_residual,
        cash_residual=cash_after,
        event_type=event_type,
    )


def solve_liquidation(
    pre_values: Mapping[str, float], *, cash: float = 0.0, cost_rate: float
) -> RebalanceSolution:
    """Sell every risky holding to cash: a separate event, not a fully invested solve.

    ``x_i = -v_i``, ``D = sum v_i``, ``K = c * D``, and the proceeds land in cash:
    ``B_plus = B + (1 - c) * sum v_i``. No second fee is charged on holding the
    resulting cash, and no replacement portfolio is opened.
    """
    _check_cost_rate(cost_rate)
    tickers = tuple(sorted(pre_values))
    values = [_finite_nonnegative(pre_values[ticker], ticker, "pre_value") for ticker in tickers]
    cash_before = _finite_nonnegative(cash, "cash", "cash")

    risky = math.fsum(values)
    pre_nav = cash_before + risky
    traded_notional = risky
    fee = cost_rate * traded_notional
    cash_after = cash_before + risky - fee
    post_nav = cash_after

    limit = tolerance(pre_nav if pre_nav > 0 else 1.0)
    conservation = post_nav + fee - pre_nav
    if abs(conservation) > limit:
        _raise(  # pragma: no cover - exact arithmetic makes this unreachable
            "portfolio",
            "cash_residual",
            f"liquidation does not conserve wealth; residual {conservation!r}",
        )

    return RebalanceSolution(
        pre_nav=pre_nav,
        post_nav=post_nav,
        cash_before=cash_before,
        cash_after=cash_after,
        pre_values=dict(zip(tickers, values)),
        post_values=dict.fromkeys(tickers, 0.0),
        trades={ticker: -value for ticker, value in zip(tickers, values)},
        target_weights=dict.fromkeys(tickers, 0.0),
        traded_notional=traded_notional,
        fee=fee,
        cost_rate=cost_rate,
        root_residual=conservation,
        cash_residual=conservation,
        event_type=EVENT_LIQUIDATION,
    )


# --- input validation -----------------------------------------------------


def _check_cost_rate(cost_rate: object) -> float:
    value = float(cost_rate)  # type: ignore[arg-type]
    if not math.isfinite(value) or value < 0.0 or value >= 1.0:
        _raise(
            "portfolio",
            "cost_rate_range",
            f"the cost rate must be finite and in [0, 1); it is {cost_rate!r}",
        )
    return value


def _finite_nonnegative(value: object, key: str, label: str) -> float:
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or number < 0.0:
        _raise(
            "portfolio",
            f"invalid_{label}",
            f"{label} must be finite and nonnegative; {key} is {value!r}",
            (key,),
        )
    return number


def _check_weight_sum(weights: Sequence[float]) -> None:
    total = math.fsum(weights)
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        _raise(
            "portfolio",
            "weight_sum",
            (
                f"target weights must sum to 1 within {WEIGHT_SUM_TOLERANCE}; they sum to "
                f"{total!r}. No tactical cash allocation or leverage is permitted"
            ),
        )


@dataclass(frozen=True)
class Boundary:
    """One execution boundary: the session a cohort's targets are traded into.

    ``entry_month`` identifies the cohort, ``session_date`` is the exchange session
    whose close executes it, and ``weights`` are its target fractions of post-cost NAV.
    A caller with no monthly trading -- a buy-and-hold benchmark -- supplies exactly
    one boundary and lets the engine mark every session until liquidation.
    """

    entry_month: pd.Timestamp
    session_date: pd.Timestamp
    weights: Mapping[str, float]


def _price_panel(prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Return adjusted closes as a session-by-ticker panel, validating completeness."""
    data.validate_price_schema(prices)
    frame = prices[["ticker", "session_date", "adjusted_close"]].copy()

    duplicated = frame.duplicated(subset=["ticker", "session_date"], keep=False)
    if bool(duplicated.any()):
        offenders = frame.loc[duplicated, ["ticker", "session_date"]].drop_duplicates()
        _raise(
            "daily_prices",
            "duplicate_key",
            "key (ticker, session_date) is duplicated; a price would be ambiguous",
            tuple(
                f"{row.ticker}|{_session_id(row.session_date)}"
                for row in offenders.itertuples(index=False)
            ),
        )

    closes = frame["adjusted_close"].to_numpy(dtype="float64")
    invalid = ~np.isfinite(closes) | (closes <= 0.0)
    if invalid.any():
        offenders = frame.loc[invalid, ["ticker", "session_date"]]
        _raise(
            "daily_prices",
            "nonpositive_price",
            (
                "adjusted_close must be finite and strictly positive; a missing, zero, or "
                "negative price is an error, never filled or carried forward"
            ),
            tuple(
                f"{row.ticker}|{_session_id(row.session_date)}"
                for row in offenders.itertuples(index=False)
            ),
        )

    panel = frame.pivot(index="session_date", columns="ticker", values="adjusted_close")
    panel = panel.sort_index().sort_index(axis=1)

    missing_sessions = [session for session in sessions if session not in panel.index]
    if missing_sessions:
        _raise(
            "daily_prices",
            "missing_session",
            (
                "the price table is missing sessions the run window requires; expected "
                "sessions come from the pinned calendar, never from whichever rows exist"
            ),
            tuple(_session_id(session) for session in missing_sessions[:8]),
        )

    window = panel.loc[sessions]
    absent = window.isna()
    if bool(absent.to_numpy().any()):
        offenders = [
            f"{ticker}|{_session_id(session)}"
            for session in window.index
            for ticker in window.columns
            if bool(absent.loc[session, ticker])
        ]
        _raise(
            "daily_prices",
            "missing_price",
            (
                "every ticker needs a price on every session in the run window; a gap is "
                "an error, never forward-filled"
            ),
            tuple(offenders[:8]),
        )
    return window


def _run_sessions(
    calendar: pd.DataFrame,
    boundaries: Sequence[Boundary],
    liquidation_session: pd.Timestamp,
) -> pd.DatetimeIndex:
    """Validate the boundary schedule against the calendar and return the run window."""
    if not boundaries:
        _raise("portfolio", "no_boundaries", "at least one execution boundary is required")
    sessions = data.session_index(calendar)
    known = set(sessions)

    off_calendar = [
        _session_id(boundary.session_date)
        for boundary in boundaries
        if pd.Timestamp(boundary.session_date) not in known
    ]
    if pd.Timestamp(liquidation_session) not in known:
        off_calendar.append(_session_id(liquidation_session))
    if off_calendar:
        _raise(
            "portfolio",
            "session_not_in_calendar",
            (
                "every execution boundary must fall on a pinned-calendar session; a trade "
                "cannot execute on a day the exchange was closed"
            ),
            tuple(off_calendar),
        )

    ordered = [pd.Timestamp(boundary.session_date) for boundary in boundaries]
    duplicates = sorted({_session_id(s) for s in ordered if ordered.count(s) > 1})
    if duplicates:
        _raise(
            "portfolio",
            "duplicate_boundary",
            "an execution session appears twice; one session executes one set of targets",
            tuple(duplicates),
        )
    if ordered != sorted(ordered):
        _raise(
            "portfolio",
            "boundary_order",
            "execution boundaries must be supplied in ascending session order",
            tuple(_session_id(s) for s in ordered),
        )

    months = [pd.Timestamp(boundary.entry_month) for boundary in boundaries]
    if len(set(months)) != len(months):
        _raise(
            "portfolio",
            "duplicate_entry_month",
            "an entry month appears twice; one cohort opens at one boundary",
            tuple(pd.Timestamp(month).strftime("%Y-%m") for month in months),
        )
    if months != sorted(months):
        _raise(
            "portfolio",
            "entry_month_order",
            "entry months must ascend with their execution sessions",
            tuple(pd.Timestamp(month).strftime("%Y-%m") for month in months),
        )

    terminal = pd.Timestamp(liquidation_session)
    if terminal <= ordered[-1]:
        _raise(
            "portfolio",
            "liquidation_order",
            (
                f"the terminal liquidation session {_session_id(terminal)} must follow the "
                f"last execution boundary {_session_id(ordered[-1])}; the last cohort is "
                "held to its exit and no new cohort is opened there"
            ),
        )
    return sessions[(sessions >= ordered[0]) & (sessions <= terminal)]


# --- the ledger -----------------------------------------------------------


@dataclass(frozen=True)
class Ledger:
    """One scenario's complete, independently funded accounting record.

    ``daily_nav`` holds one row per session carrying the marked pre-trade NAV and the
    post-event NAV, so a fee is visible in the path and a later drawdown cannot miss
    it. The first row's ``marked_nav`` is the pre-trade cash anchor. ``holdings`` holds
    both phases of every session, ``trades`` and ``cost_events`` hold each boundary's
    detail and residuals, and ``interval_returns`` holds the cohort attribution.
    """

    strategy_id: str
    cost_rate: float
    initial_cash: float
    final_cash: float
    daily_nav: pd.DataFrame
    holdings: pd.DataFrame
    trades: pd.DataFrame
    cost_events: pd.DataFrame
    interval_returns: pd.DataFrame

    @property
    def total_fees(self) -> float:
        """Dollars actually paid in fees.

        Not the difference between this scenario's terminal wealth and a zero-cost
        one: fees also forgo the returns the money would have earned.
        """
        return float(self.cost_events["fee"].sum())

    @property
    def max_root_residual(self) -> float:
        """The largest absolute solver residual over every boundary."""
        return float(self.cost_events["root_residual"].abs().max())

    @property
    def max_cash_residual(self) -> float:
        """The largest absolute unfunded-cash residual over every boundary."""
        return float(self.cost_events["cash_residual"].abs().max())

    @property
    def compounded_interval_return(self) -> float:
        """``prod(1 + r_m) - 1`` over the reported intervals."""
        return float(np.prod(1.0 + self.interval_returns["net_return"].to_numpy())) - 1.0

    @property
    def wealth_return(self) -> float:
        """``final_cash / initial_cash - 1``, measured from the ledger's endpoints."""
        return self.final_cash / self.initial_cash - 1.0

    @property
    def interval_reconciliation_residual(self) -> float:
        """How far compounded interval returns sit from realized wealth.

        A conservation check, not a performance metric: the contract requires these to
        agree, and :func:`run_ledger` has already enforced it.
        """
        return (1.0 + self.compounded_interval_return) - (1.0 + self.wealth_return)


def run_ledger(
    prices: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    boundaries: Sequence[Boundary],
    liquidation_session: object,
    cost_rate: float,
    initial_cash: float = DEFAULT_INITIAL_CASH,
    strategy_id: str,
    risk_free: pd.DataFrame | None = None,
) -> Ledger:
    """Run one self-financing scenario from cash, through its boundaries, back to cash.

    The run window is every pinned-calendar session from the first boundary through
    ``liquidation_session`` inclusive. On each session every existing holding is marked
    to that session's adjusted close first; a boundary session then solves its targets
    against those drifted values and funds its fee from inside the portfolio, and the
    terminal session sells everything to cash.

    ``risk_free`` is optional. When a ``daily_rf`` table is supplied, each interval's
    risk-free holding return is compounded over ``entry < session <= exit``; otherwise
    that column is left unavailable rather than assumed to be zero.

    Raises :class:`DataContractError` for an invalid cost rate, nonpositive initial
    cash, invalid weights, missing or nonpositive prices, a boundary off the calendar,
    duplicated or unordered boundaries, a liquidation that does not follow the last
    boundary, or any conservation residual outside the contract's tolerance.
    """
    cost = _check_cost_rate(cost_rate)
    cash = float(initial_cash)
    if not math.isfinite(cash) or cash <= 0.0:
        _raise(
            "portfolio",
            "nonpositive_nav",
            f"initial cash must be finite and positive; it is {initial_cash!r}",
        )
    if not str(strategy_id).strip():
        _raise("portfolio", "missing_strategy_id", "a non-empty strategy_id is required")

    sessions = _run_sessions(calendar, boundaries, pd.Timestamp(liquidation_session))
    panel = _price_panel(prices, sessions)
    tickers = tuple(panel.columns)
    terminal = pd.Timestamp(liquidation_session)

    unknown = sorted(
        {
            ticker
            for boundary in boundaries
            for ticker in boundary.weights
            if ticker not in set(tickers)
        }
    )
    if unknown:
        _raise(
            "portfolio",
            "unknown_ticker",
            "a target names a ticker the price table does not price",
            tuple(unknown),
        )

    schedule = {pd.Timestamp(boundary.session_date): boundary for boundary in boundaries}
    values = dict.fromkeys(tickers, 0.0)

    nav_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    cost_rows: list[dict[str, object]] = []
    # (entry_month, entry_session, pre-trade NAV) of each open cohort, in order.
    cohorts: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    marked_navs: dict[pd.Timestamp, float] = {}
    previous: pd.Timestamp | None = None

    def _record_holdings(session: pd.Timestamp, phase: str, held: Mapping[str, float], nav: float):
        for ticker in tickers:
            value = held[ticker]
            price = float(panel.loc[session, ticker])
            holding_rows.append(
                {
                    "strategy_id": strategy_id,
                    "cost_rate": cost,
                    "session_date": session,
                    "event_phase": phase,
                    "ticker": ticker,
                    "adjusted_close": price,
                    "units": value / price,
                    "value": value,
                    "weight": value / nav if nav else 0.0,
                }
            )

    for session in sessions:
        # 1. Mark every existing holding to this session's close. The execution day's
        #    return belongs to the holdings that were already there.
        if previous is not None:
            values = {
                ticker: values[ticker]
                * float(panel.loc[session, ticker])
                / float(panel.loc[previous, ticker])
                for ticker in tickers
            }
        marked_risky = math.fsum(values.values())
        marked_nav = cash + marked_risky
        marked_navs[session] = marked_nav
        _record_holdings(session, PHASE_PRE, values, marked_nav)

        # 2. Apply this session's event, if any.
        solution: RebalanceSolution | None = None
        if session == terminal:
            event_type = EVENT_LIQUIDATION
            solution = solve_liquidation(values, cash=cash, cost_rate=cost)
        elif session in schedule:
            event_type = EVENT_ENTRY if not cohorts else EVENT_REBALANCE
            boundary = schedule[session]
            weights = {ticker: float(boundary.weights.get(ticker, 0.0)) for ticker in tickers}
            solution = solve_rebalance(
                values, weights, cash=cash, cost_rate=cost, event_type=event_type
            )
        else:
            event_type = EVENT_MARK

        fee = 0.0
        if solution is not None:
            entry_month = (
                pd.Timestamp(schedule[session].entry_month)
                if session in schedule
                else cohorts[-1][0]
            )
            values = {ticker: solution.post_values[ticker] for ticker in tickers}
            # A funded rebalance leaves no cash: the contract's B_plus is exactly 0,
            # verified to within tolerance by the solve, whose measured residual is
            # recorded in cost_events.cash_residual. The state continues from the
            # contract's zero so a representation error of a few parts in 1e11 cannot
            # accumulate across boundaries or present itself as borrowed cash. Only
            # liquidation genuinely ends holding cash.
            cash = solution.cash_after if event_type == EVENT_LIQUIDATION else 0.0
            fee = solution.fee
            if event_type != EVENT_LIQUIDATION:
                cohorts.append((entry_month, session, solution.pre_nav))
            for ticker in tickers:
                trade_rows.append(
                    {
                        "strategy_id": strategy_id,
                        "cost_rate": cost,
                        "boundary": session,
                        "ticker": ticker,
                        "event_type": event_type,
                        "pre_value": solution.pre_values[ticker],
                        "target_weight": solution.target_weights[ticker],
                        "signed_trade": solution.trades[ticker],
                        "post_value": solution.post_values[ticker],
                    }
                )
            cost_rows.append(
                {
                    "strategy_id": strategy_id,
                    "cost_rate": cost,
                    "boundary": session,
                    "entry_month": entry_month,
                    "event_type": event_type,
                    "pre_nav": solution.pre_nav,
                    "post_nav": solution.post_nav,
                    "cash_before": solution.cash_before,
                    "cash_after": solution.cash_after,
                    "traded_notional": solution.traded_notional,
                    "traded_notional_ratio": solution.traded_notional_ratio,
                    "half_turnover_ratio": solution.half_turnover_ratio,
                    "fee": solution.fee,
                    "root_residual": solution.root_residual,
                    "cash_residual": solution.cash_residual,
                }
            )

        post_risky = math.fsum(values.values())
        post_nav = cash + post_risky
        _record_holdings(session, PHASE_POST, values, post_nav)
        nav_rows.append(
            {
                "strategy_id": strategy_id,
                "cost_rate": cost,
                "session_date": session,
                "event_type": event_type,
                "marked_nav": marked_nav,
                "post_event_nav": post_nav,
                "cash": cash,
                "risky_value": post_risky,
                "fee": fee,
            }
        )
        previous = session

    final_cash = cash
    final_risky = math.fsum(values.values())
    limit = tolerance(max(final_cash, initial_cash))
    if abs(final_risky) > limit:
        _raise(  # pragma: no cover - liquidation zeroes every holding
            "portfolio",
            "unliquidated_holding",
            f"the run must end entirely in cash; {final_risky!r} of risky value remains",
        )

    ledger = Ledger(
        strategy_id=str(strategy_id),
        cost_rate=cost,
        initial_cash=float(initial_cash),
        final_cash=final_cash,
        daily_nav=_typed_daily_nav(nav_rows),
        holdings=_typed_holdings(holding_rows),
        trades=_typed_trades(trade_rows),
        cost_events=_typed_cost_events(cost_rows),
        interval_returns=_typed_intervals(
            _interval_rows(
                strategy_id=str(strategy_id),
                cost_rate=cost,
                cohorts=cohorts,
                marked_navs=marked_navs,
                terminal=terminal,
                final_cash=final_cash,
                calendar=calendar,
                risk_free=risk_free,
                sessions=sessions,
            )
        ),
    )
    _check_reconciliation(ledger)
    return ledger


def _interval_rows(
    *,
    strategy_id: str,
    cost_rate: float,
    cohorts: Sequence[tuple[pd.Timestamp, pd.Timestamp, float]],
    marked_navs: Mapping[pd.Timestamp, float],
    terminal: pd.Timestamp,
    final_cash: float,
    calendar: pd.DataFrame,
    risk_free: pd.DataFrame | None,
    sessions: pd.DatetimeIndex,
) -> list[dict[str, object]]:
    """Attribute each cohort's interval return, with its own entry fee counted once.

    ``start_nav`` is the NAV immediately before that cohort's entry or rebalance, and
    ``end_nav`` is the NAV at its exit *before* the next cohort's fee, or the cash
    realized after terminal liquidation for the last one. Because one cohort's exit
    NAV is the next one's start NAV, the reported returns telescope to realized wealth,
    and no boundary fee is charged into two neighbouring intervals.
    """
    rates = _risk_free_rates(risk_free) if risk_free is not None else None
    rows: list[dict[str, object]] = []
    for index, (entry_month, entry_session, start_nav) in enumerate(cohorts):
        is_terminal = index == len(cohorts) - 1
        exit_session = terminal if is_terminal else cohorts[index + 1][1]
        end_nav = final_cash if is_terminal else marked_navs[exit_session]
        held = sessions[(sessions > entry_session) & (sessions <= exit_session)]
        rows.append(
            {
                "strategy_id": strategy_id,
                "cost_rate": cost_rate,
                "entry_month": entry_month,
                "entry_session": entry_session,
                "exit_session": exit_session,
                "entry_at": data.session_close(calendar, entry_session),
                "exit_at": data.session_close(calendar, exit_session),
                "start_nav": start_nav,
                "end_nav": end_nav,
                "net_return": end_nav / start_nav - 1.0,
                "rf_return": _compound_rf(rates, held) if rates is not None else float("nan"),
                "terminal": is_terminal,
            }
        )
    return rows


def _risk_free_rates(risk_free: pd.DataFrame) -> pd.Series:
    """Return a ``daily_rf`` table as a session-indexed decimal series.

    Only what compounding needs is required here: the two columns, their dtypes,
    unique sessions, and finite decimal rates above -1. Full coverage validation
    against the calendar belongs to STR-003's :func:`strata.data.validate_daily_rf`.
    """
    missing = tuple(
        column for column in ("session_date", "rf_return") if column not in risk_free.columns
    )
    if missing:
        _raise("daily_rf", "required_columns", "the risk-free table lacks columns", missing)
    if risk_free["session_date"].dtype != data.SESSION_DATE_DTYPE:
        _raise(
            "daily_rf",
            "session_label_dtype",
            (
                "'session_date' must be a timezone-naive datetime64 session label column; "
                f"its dtype is '{risk_free['session_date'].dtype}'"
            ),
        )
    frame = risk_free[["session_date", "rf_return"]]
    if bool(frame.duplicated(subset=["session_date"], keep=False).any()):
        _raise("daily_rf", "duplicate_key", "key (session_date) is duplicated")
    rates = frame["rf_return"].to_numpy(dtype="float64")
    invalid = ~np.isfinite(rates) | (rates <= -1.0)
    if invalid.any():
        _raise(
            "daily_rf",
            "invalid_rf_return",
            "rf_return must be a finite decimal return above -1; percentages are not accepted",
            tuple(_session_id(session) for session in frame.loc[invalid, "session_date"][:8]),
        )
    return pd.Series(rates, index=pd.DatetimeIndex(frame["session_date"])).sort_index()


def _compound_rf(rates: pd.Series, held: pd.DatetimeIndex) -> float:
    """Compound the risk-free rate over ``entry < session <= exit``."""
    missing = [session for session in held if session not in rates.index]
    if missing:
        _raise(
            "daily_rf",
            "missing_session",
            (
                "the risk-free table is missing sessions an interval requires; a missing "
                "required date is an error, never a substituted zero rate"
            ),
            tuple(_session_id(session) for session in missing[:8]),
        )
    return float(np.prod(1.0 + rates.loc[held].to_numpy())) - 1.0


def _check_reconciliation(ledger: Ledger) -> None:
    """Verify the finished ledger against the contract's conservation requirements."""
    limit = tolerance(max(ledger.initial_cash, ledger.final_cash))
    nav = ledger.daily_nav

    unfunded = (nav["marked_nav"] - nav["fee"] - nav["post_event_nav"]).abs()
    if float(unfunded.max()) > limit:
        _raise(  # pragma: no cover - each solve already enforces this
            "portfolio",
            "nav_conservation",
            (
                "every session's post-event NAV must be its marked NAV less that session's "
                f"fee; the largest discrepancy is {float(unfunded.max())!r}"
            ),
        )

    holdings = ledger.holdings
    summed = (
        holdings.loc[holdings["event_phase"] == PHASE_POST].groupby("session_date")["value"].sum()
    )
    risky = nav.set_index("session_date")["risky_value"]
    if float((summed - risky).abs().max()) > limit:
        _raise(  # pragma: no cover - both are written from one state
            "portfolio",
            "holdings_reconciliation",
            "the holdings ledger does not sum to the daily risky value",
        )

    if float(ledger.cost_events["root_residual"].abs().max()) > limit:
        _raise(  # pragma: no cover - each solve already enforces this
            "portfolio", "root_residual", "a boundary's solver residual exceeds tolerance"
        )
    if float(ledger.cost_events["cash_residual"].abs().max()) > limit:
        _raise(  # pragma: no cover - each solve already enforces this
            "portfolio", "cash_residual", "a boundary's cash residual exceeds tolerance"
        )

    if abs(ledger.interval_reconciliation_residual) > tolerance(1.0):
        _raise(  # pragma: no cover - the intervals telescope by construction
            "portfolio",
            "interval_reconciliation",
            (
                "compounding the reported interval returns must equal final cash over "
                f"initial cash; the residual is {ledger.interval_reconciliation_residual!r}"
            ),
        )


# --- typed output tables --------------------------------------------------


def _typed(
    rows: Sequence[Mapping[str, object]],
    columns: Sequence[str],
    *,
    sessions: Sequence[str] = (),
    instants: Sequence[str] = (),
    floats: Sequence[str] = (),
    identifiers: Sequence[str] = (),
    booleans: Sequence[str] = (),
    sort: Sequence[str] = (),
) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows), columns=list(columns))
    for column in identifiers:
        frame[column] = frame[column].astype(object)
    for column in sessions:
        frame[column] = pd.to_datetime(frame[column]).astype(data.SESSION_DATE_DTYPE)
    for column in instants:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    for column in floats:
        frame[column] = frame[column].astype("float64")
    for column in booleans:
        frame[column] = frame[column].astype(bool)
    if sort:
        frame = frame.sort_values(list(sort), kind="stable")
    return frame.reset_index(drop=True)


def _typed_daily_nav(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return _typed(
        rows,
        DAILY_NAV_COLUMNS,
        identifiers=("strategy_id", "event_type"),
        sessions=("session_date",),
        floats=("cost_rate", "marked_nav", "post_event_nav", "cash", "risky_value", "fee"),
        sort=DAILY_NAV_KEY,
    )


def _typed_holdings(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return _typed(
        rows,
        HOLDINGS_COLUMNS,
        identifiers=("strategy_id", "event_phase", "ticker"),
        sessions=("session_date",),
        floats=("cost_rate", "adjusted_close", "units", "value", "weight"),
        sort=HOLDINGS_KEY,
    )


def _typed_trades(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return _typed(
        rows,
        TRADES_COLUMNS,
        identifiers=("strategy_id", "ticker", "event_type"),
        sessions=("boundary",),
        floats=("cost_rate", "pre_value", "target_weight", "signed_trade", "post_value"),
        sort=TRADES_KEY,
    )


def _typed_cost_events(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return _typed(
        rows,
        COST_EVENTS_COLUMNS,
        identifiers=("strategy_id", "event_type"),
        sessions=("boundary", "entry_month"),
        floats=(
            "cost_rate",
            "pre_nav",
            "post_nav",
            "cash_before",
            "cash_after",
            "traded_notional",
            "traded_notional_ratio",
            "half_turnover_ratio",
            "fee",
            "root_residual",
            "cash_residual",
        ),
        sort=COST_EVENTS_KEY,
    )


def _typed_intervals(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return _typed(
        rows,
        INTERVAL_RETURNS_COLUMNS,
        identifiers=("strategy_id",),
        sessions=("entry_month", "entry_session", "exit_session"),
        instants=("entry_at", "exit_at"),
        floats=("cost_rate", "start_nav", "end_nav", "net_return", "rf_return"),
        booleans=("terminal",),
        sort=INTERVAL_RETURNS_KEY,
    )
