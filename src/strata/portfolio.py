"""Score ranking, target weights, and exact self-financing accounting (STR-007/008).

This module implements ``docs/portfolio_accounting.md`` as written. It owns the
responsibilities ``docs/architecture.md`` assigns to ``portfolio.py``: ranking scores
into targets, marking holdings to daily adjusted closes, solving post-cost target
weights, funding every fee from inside the portfolio, and keeping a reconciliable
ledger. It fits no model and computes no performance metric, and no target here is
normalized using a future return.

The two halves are kept apart. Ranking and target construction (STR-008) are pure
table transformations that know nothing of fees, NAV, or the solver; the accounting
engine (STR-007) knows nothing of momentum, benchmarks, or where a weight came from.
There is one accounting solver, and every baseline runs through it.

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

This module reads no holdout outcome and reports no performance figure. The accounting
engine is driven entirely by the boundaries, targets, prices, and cost rate its caller
supplies, and the baseline helpers require an explicit list of entry months: no window
is assumed, so nothing here opens the reserved final holdout by default.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from strata import data, features
from strata.data import DataContractError, Violation

# --- contract constants ---------------------------------------------------

# The protocol's default starting wealth. Results are invariant to positive rescaling.
DEFAULT_INITIAL_CASH = 100_000.0

# Per-dollar fee on actual purchases and sales. 10 bps is the protocol's primary case;
# the others are predefined sensitivity scenarios, never model-selection inputs.
PRIMARY_COST_RATE = 0.0010
COST_SCENARIOS: tuple[float, ...] = (0.0, 0.0005, 0.0010, 0.0025)

# Conservation tolerance from the accounting contract: 1e-12 * max(V_minus, 1).
# Applied at each event's own NAV, never once at the run's largest NAV, so a large
# opening or closing portfolio cannot hide an unacceptable error at a small boundary.
CONSERVATION_TOLERANCE_SCALE = 1e-12

# Target weights are supplied, never normalized here, so a sum that misses 1 by eps
# leaves eps * V_plus of cash behind: the weight tolerance has to be tight enough that
# an accepted sum cannot by itself break cash conservation. A sum off by eps costs
# eps * V against a tolerance of 1e-12 * max(V, 1), so any eps at or below 1e-13 keeps
# a tenfold margin at every NAV, while ordinary float sums -- nine copies of 1/9, three
# of 1/3 -- miss 1 by about 1e-16 and pass with room to spare.
WEIGHT_SUM_TOLERANCE = 1e-13

_EPSILON = sys.float_info.epsilon

# Slack, in ulps of the segment's own magnitude, for deciding whether a solved root
# lies in the segment that produced it.
_SEGMENT_SLACK_ULPS = 8.0

# The accuracy a solve claims, in ulps of the root's own magnitude divided by the
# segment slope: an ulp of uncertainty in the inputs moves the root by 1 / slope ulps.
# Scaled to the root rather than to NAV, because near the cost limit the root can be
# many orders below NAV and a NAV-scaled figure would claim far less than it should.
_ROOT_ACCURACY_ULPS = 64.0

# How far a root may move when re-derived from its own buy/sell pattern, in ulps of the
# root. A root the solver returns is the fixed point of its pattern, so re-deriving it
# reproduces it bit for bit; across every case measured the movement is exactly zero.
# The bound is therefore plain ulps and not the far looser accuracy claim above, which
# would permit more than a dollar at a cost rate of 1 - 1e-12 and so check nothing.
_ROOT_FIXED_POINT_ULPS = 64.0

# How many ulps of the target weights' own magnitude the equation's slope must exceed
# for the root to be determined by the inputs at all.
_CONDITION_ULPS = 8.0

# Halvings available to the fallback bisection: more than enough to exhaust a double's
# mantissa over any bracket.
_BISECTION_STEPS = 200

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

    ``slope`` is how well conditioned the solve was: the smallest slope the equation
    has at or beside the root, which is at least ``1 - c``. It is reported because the
    residual cannot speak for the root's accuracy -- the residual is the slope times
    the root's error, so a small slope makes a small residual cheap -- while
    :attr:`root_accuracy_bound` turns the slope into the accuracy actually claimed.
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
    slope: float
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

    @property
    def root_accuracy_bound(self) -> float:
        """How far the post-cost NAV may be from the exact root, in dollars.

        One ulp of uncertainty in the inputs moves the root by ``1 / slope`` ulps, so
        this is the accuracy double precision can deliver for this solve. At the
        protocol's cost rates the slope is near 1 and the bound is a few parts in
        1e11 of NAV; it widens only as the cost rate approaches 1.
        """
        return _ROOT_ACCURACY_ULPS * _EPSILON * max(abs(self.post_nav), 1.0) / self.slope


def _equation_residual(
    post_nav: float, values: Sequence[float], weights: Sequence[float], pre_nav: float, cost: float
) -> float:
    """``V + c * sum |w_i V - v_i| - V_minus``, the function whose root is sought.

    Summed with :func:`math.fsum`, so the only error is in the terms themselves. Note
    what this residual can and cannot show: its slope in ``V`` is at least ``1 - c``,
    so near the cost limit a materially wrong root still produces a small residual.
    Root accuracy is therefore checked separately, by :func:`_root_disagreement`.
    """
    traded = math.fsum(abs(weight * post_nav - value) for value, weight in zip(values, weights))
    return math.fsum((post_nav, cost * traded, -pre_nav))


def _pattern(values: Sequence[float], weights: Sequence[float], pivot: float) -> tuple[bool, ...]:
    """Which assets are bought rather than sold at ``pivot``: the segment's identity.

    The equation is linear on each set of these answers and bends where one of them
    changes. Comparing patterns is exact -- they are booleans -- which is what makes
    them a sound test of whether a root came from the right piece of the equation.
    """
    return tuple(weight * pivot >= value for value, weight in zip(values, weights))


def _sum_excess(values: Sequence[float], cash: float, pre_nav: float) -> float:
    """By how much the true sum of the holdings exceeds the reported ``pre_nav``.

    ``pre_nav`` is the correctly rounded sum, so it can sit up to half an ulp away
    from the exact total of cash and holdings. This recovers that difference exactly:
    :func:`math.fsum` is exact, and a value of at most half an ulp of ``pre_nav`` is
    representable with room to spare.

    It matters because the ledger reports, and conserves against, ``pre_nav``. A
    numerator built from the holdings alone anchors the equation on the exact total
    instead, and the gap between the two is amplified by ``1 / (1 - c)`` into the
    root: at a cost rate of 0.99999999 half an ulp of a 100 NAV becomes seven tenths
    of a microdollar, with a fee wrong by eight orders of magnitude.
    """
    return math.fsum([cash, *values, -pre_nav])


def _terms_for_pattern(
    values: Sequence[float],
    weights: Sequence[float],
    cash: float,
    cost: float,
    pattern: Sequence[bool],
    sum_excess: float,
) -> tuple[float, float]:
    """The numerator and slope of the linear segment ``pattern`` describes.

    With ``B`` the assets being bought and ``S`` those being sold, the equation
    rearranges without a single subtraction of nearly equal quantities::

        V = [cash + (1 + c) * sum_B v_i + (1 - c) * sum_S v_i - excess]
            / [(1 - c * sum_S w_i) + c * sum_B w_i]

    Both lines accumulate only nonnegative terms, apart from the tiny ``excess`` that
    anchors the numerator on the reported ``pre_nav`` rather than on the exact total of
    the holdings. ``1 - c`` and ``1 - c * W_S`` are exact in binary floating point
    whenever their operands are within a factor of two, which is where the cost limit
    lives, so the quotient carries a relative error of a few ulps however small the
    root is. The arrangement ``(V_minus - c * (sold - bought)) / (1 + c * (W_B - W_S))``
    is algebraically identical but subtracts two values that converge as ``c``
    approaches 1, losing every significant digit of the numerator there while the
    denominator shrinks towards ``1 - c``.

    The two lines are accumulated differently, and deliberately. The numerator's terms
    are taken per asset, because they are all positive and each ``(1 +/- c) * v_i``
    rounds relative to its own size, so the exact sum of them keeps full relative
    accuracy.

    The slope is rearranged instead. Written directly, ``(1 - c * W_S) + c * W_B``
    subtracts two values that both approach 1 as the cost rate does, and the rounding
    already in ``c * W_S`` is then relative to a difference of order ``1 - c``: with a
    buy weight of ``2**-30`` at a cost rate of 0.99999999 that cost four million ulps
    of the root. Substituting ``W_S = W - W_B`` and splitting ``1 - c * W`` gives the
    algebraically identical::

        slope = (1 - c) + c * (1 - W) + 2 * c * W_B

    where ``W`` is the total weight. Every term is now accurate relative to its own
    size. ``1 - c`` is an exact subtraction by Sterbenz's lemma, whose operands are
    within a factor of two of each other at the cost limit. ``1 - W`` is taken as the
    exact sum of 1 and the negated weights: rounding the weights into a total first
    would lose the deviation entirely -- three float thirds total to exactly 1.0 that
    way, although as reals they fall an ulp short -- while the difference itself is
    small and representable, so :func:`math.fsum` returns it exactly. The remaining
    products round once each and ``math.fsum`` adds the three terms exactly.

    The middle term carries the deviation of the stored weights from one rather than
    assuming it away, so the identity holds for any weight vector the contract
    accepts; where that deviation is what drives the slope to zero or below,
    :func:`_usable_slope` still refuses it.

    Returns the two lines unreduced. The division is left to the caller, which must
    first decide with :func:`_usable_slope` whether the slope can be divided by at all.
    The contract's monotonicity argument gives a slope of at least ``1 - c``, but that
    argument assumes the weights sum to exactly 1; a sum an ulp or two above it can
    drive the slope to zero or negative near the cost limit, and dividing by it would
    turn a broken premise into a plausible-looking number.
    """
    numerator = math.fsum(
        [
            cash,
            -sum_excess,
            *(
                (1.0 + cost) * value if buying else (1.0 - cost) * value
                for value, buying in zip(values, pattern)
            ),
        ]
    )
    buy_weight = math.fsum(weight for weight, buying in zip(weights, pattern) if buying)
    weight_deficit = math.fsum([1.0, *(-weight for weight in weights)])
    slope = math.fsum([1.0 - cost, cost * weight_deficit, 2.0 * cost * buy_weight])
    return numerator, slope


def _segment_terms(
    values: Sequence[float],
    weights: Sequence[float],
    cash: float,
    cost: float,
    pivot: float,
    sum_excess: float = 0.0,
) -> tuple[float, float]:
    """The terms of the segment holding at ``pivot``; see :func:`_terms_for_pattern`."""
    return _terms_for_pattern(
        values, weights, cash, cost, _pattern(values, weights, pivot), sum_excess
    )


def _usable_slope(slope: float, total_weight: float) -> bool:
    """Whether a segment's slope can be divided by to give a meaningful root.

    A usable slope is finite and strictly above the noise floor of the weights
    themselves. That rejects three things at once: an exactly zero slope, which would
    raise :class:`ZeroDivisionError`; a negative slope, which contradicts the strictly
    increasing equation the contract relies on and so cannot have produced its root;
    and a slope so small that the root is no longer determined by the inputs.
    """
    return math.isfinite(slope) and slope > _CONDITION_ULPS * _EPSILON * max(total_weight, 1.0)


def _already_at_target(
    values: Sequence[float], weights: Sequence[float], cash: float, pre_nav: float
) -> bool:
    """Whether the portfolio already holds exactly its targets, to the last bit.

    The contract's no-trade case: ``v_i = w_i * V_minus`` for every asset, with no cash
    waiting to be invested. Then ``V_plus = V_minus``, every signed trade is zero, and
    so are the traded notional and the fee, at any cost rate.

    The comparison is exact float equality, deliberately. An approximate test would
    suppress genuine small trades, which the contract requires to be charged for; this
    one recognizes only the state where the arithmetic that follows must give zero.
    Cash must be zero too: cash waiting to be invested is a real purchase.
    """
    return cash == 0.0 and all(weight * pre_nav == value for value, weight in zip(values, weights))


def _bisect_root(
    values: Sequence[float], weights: Sequence[float], pre_nav: float, cost: float
) -> float:
    """Narrowly scoped fallback: halve ``[0, V_minus]`` on the residual's sign.

    Only reached when no segment's closed-form root lies in that segment, which the
    monotonicity argument says cannot happen in exact arithmetic. Deterministic and
    bounded: it halves until the interval can no longer be halved. Its result is
    verified like any other before it is returned to a caller.
    """
    lower, upper = 0.0, pre_nav
    for _ in range(_BISECTION_STEPS):
        midpoint = 0.5 * (lower + upper)
        if not lower < midpoint < upper:
            break
        if _equation_residual(midpoint, values, weights, pre_nav, cost) < 0.0:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def _solve_post_cost_nav(
    values: Sequence[float],
    weights: Sequence[float],
    cash: float,
    pre_nav: float,
    cost: float,
) -> float:
    """Return the root of the post-cost NAV equation on ``[0, V_minus]``.

    The equation is piecewise linear in ``V``, bending only where an asset switches
    between being bought and being sold, at ``V = v_i / w_i``. Every buy/sell pattern
    those breakpoints admit is solved in closed form, and one is accepted only when the
    pattern holding *at its own root* is the pattern that produced it. That fixed point
    is what makes a piece the right piece, and testing it compares booleans, so it
    cannot be satisfied by arithmetic agreeing with itself.

    Comparing the re-derived *value* instead is not enough: both all-buy and all-sell
    patterns return ``V_minus`` whatever the cost rate, so a degenerate branch can
    reproduce its own answer while describing trades that are not the ones at that NAV.
    The patterns at the breakpoints and at the interval's ends are candidates too, not
    only those at segment midpoints: when the root sits on a breakpoint, the pattern
    that holds there belongs to neither neighbouring midpoint.

    A pattern whose slope is not usable is passed over rather than divided by, so no
    root comes from a zero, negative, or unconditioned denominator. The result is
    solved rather than iterated to a tolerance, and deterministic: candidates are
    enumerated in ascending order of the pivot that produced them.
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
    pivots = sorted(
        {
            *points,
            *(0.5 * (lower + upper) for lower, upper in zip(points, points[1:]) if lower < upper),
        }
    )
    total_weight = math.fsum(weights)
    excess = _sum_excess(values, cash, pre_nav)
    slack = _SEGMENT_SLACK_ULPS * _EPSILON * max(abs(pre_nav), 1.0)

    candidates: dict[tuple[bool, ...], float] = {}
    for pivot in pivots:
        pattern = _pattern(values, weights, pivot)
        if pattern in candidates:
            continue
        numerator, slope = _terms_for_pattern(values, weights, cash, cost, pattern, excess)
        if not _usable_slope(slope, total_weight):
            continue
        root = numerator / slope
        if not -slack <= root <= pre_nav + slack:
            continue
        if _pattern(values, weights, root) == pattern:
            return root
        candidates[pattern] = root

    # No pattern is its own fixed point when the root sits on a kink. The branch below
    # the kink then has its zero above it and the branch above has its zero below, so
    # neither reproduces its own pattern, and the true root is the breakpoint between
    # them -- a value no branch can land on, because solving a line cannot return the
    # point where that line stops applying. The branch answers are then an ulp or two
    # apart, which is what identifies the situation: a tight cluster, tested exactly in
    # ulps rather than by a tolerance on the answer. Among that cluster and any
    # breakpoint inside it, the value that satisfies the equation best is the root. A
    # scattered set of answers is not a kink and is left to the fallback.
    roots = sorted(candidates.values())
    if roots:
        reach = _SEGMENT_SLACK_ULPS * _EPSILON * max(abs(roots[0]), abs(roots[-1]), 1.0)
        if roots[-1] - roots[0] <= reach:
            choices = sorted(
                {
                    *roots,
                    *(
                        point
                        for point in breakpoints
                        if roots[0] - reach <= point <= roots[-1] + reach
                    ),
                }
            )
            return min(
                choices,
                key=lambda value: (
                    abs(_equation_residual(value, values, weights, pre_nav, cost)),
                    value,
                ),
            )
    return _bisect_root(values, weights, pre_nav, cost)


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

    # One correctly rounded sum of cash and every holding. Adding cash to an already
    # rounded total of the holdings rounds twice, and the two differ by up to half an
    # ulp -- which 1 / slope then amplifies into the root near the cost limit.
    pre_nav = math.fsum([cash_before, *values])
    if not (pre_nav > 0.0):
        _raise(
            "portfolio",
            "nonpositive_nav",
            f"pre-trade NAV must be positive to rebalance; it is {pre_nav}",
        )

    total_weight = math.fsum(weights)
    settled = _already_at_target(values, weights, cash_before, pre_nav)
    if settled:
        # Nothing to solve. The contract's answer for a portfolio already holding its
        # targets is V_plus = V_minus, and taking it directly makes every trade
        # identically zero. A general quotient would not: the exact root is a ratio of
        # two rounded sums, so it lands an ulp either side of V_minus, and that ulp
        # becomes a few femtodollars of phantom turnover and a fee charged on it. The
        # test is exact equality per asset, so a portfolio one ulp away from its
        # targets is still rebalanced for real.
        post_nav = pre_nav
        conditioning = 1.0
    else:
        post_nav = _solve_post_cost_nav(values, weights, cash_before, pre_nav, cost_rate)

    trades = [weight * post_nav - value for value, weight in zip(values, weights)]
    traded_notional = math.fsum(abs(trade) for trade in trades)
    fee = cost_rate * traded_notional
    post_values = [weight * post_nav for weight in weights]
    cash_after = cash_before - math.fsum(trades) - fee
    root_residual = _equation_residual(post_nav, values, weights, pre_nav, cost_rate)

    if not settled:
        # Accuracy of the value, checked before conservation of the dollars. Near the
        # cost limit the equation's slope falls towards 1 - c, so a root wrong by orders
        # of magnitude still satisfies the equation to well within the conservation
        # tolerance. Neither gate below can be replaced by the residual. Neither is
        # applied to a settled portfolio: those gates vouch for a solved quotient, and
        # a state recognized exactly has none to vouch for.
        excess = _sum_excess(values, cash_before, pre_nav)
        solved_pattern = _pattern(values, weights, post_nav)
        restated_numerator, restated_slope = _terms_for_pattern(
            values, weights, cash_before, cost_rate, solved_pattern, excess
        )

        # Gate one: conditioning. The slope is what amplifies input uncertainty into the
        # root, and the weights are themselves only known to about one ulp. Once the
        # slope falls to that noise floor the root is no longer determined by the inputs
        # at all, whichever value the arithmetic happens to produce. The slopes just
        # either side of the root are checked too: a root sitting on a breakpoint has a
        # kink under it, and there the branch below can be at the noise floor while the
        # branch above is not.
        noise_floor = _CONDITION_ULPS * _EPSILON * max(total_weight, 1.0)
        reach = _SEGMENT_SLACK_ULPS * _EPSILON * max(abs(post_nav), 1.0)
        adjacent = (
            max(post_nav - reach, 0.0),
            post_nav,
            min(post_nav + reach, pre_nav),
        )
        conditioning = min(
            _segment_terms(values, weights, cash_before, cost_rate, pivot, excess)[1]
            for pivot in adjacent
        )
        if not _usable_slope(conditioning, total_weight):
            _raise(
                "portfolio",
                "root_not_representable",
                (
                    f"at cost rate {cost_rate!r} the equation's slope at or beside the root "
                    f"is {conditioning!r}, which is not a slope this equation can be solved "
                    f"through: it is zero, negative, or at or below the {noise_floor!r} "
                    "noise floor of the target weights themselves. The post-cost NAV is "
                    "not determined by these inputs in double precision, so no value is "
                    "returned rather than a misleading one"
                ),
            )

        # Gate two: self-consistency, allowing for that conditioning. The true root is a
        # fixed point -- solving the segment the root itself lies in must return it -- so
        # a root taken from the wrong segment does not come back. The slope sets how far
        # a correct root may legitimately move. Gate one has already established that
        # this slope can be divided by.
        #
        # The allowance is plain ulps of the root, not the accuracy the conditioning
        # permits. That looser figure exceeds a dollar at a cost rate of 1 - 1e-12 and
        # so checks nothing; a root the solver returns is either the fixed point of its
        # pattern, which re-derives bit for bit, or one of a straddling pair an ulp
        # apart. Anything further away came from a branch that does not hold at it.
        restated_root = restated_numerator / restated_slope
        restated_pattern = _pattern(values, weights, restated_root)
        disagreement = abs(restated_root - post_nav)
        accuracy_limit = _ROOT_FIXED_POINT_ULPS * _EPSILON * max(abs(post_nav), 1.0)
        if disagreement > accuracy_limit:
            _raise(
                "portfolio",
                "root_not_representable",
                (
                    f"the post-cost NAV {post_nav!r} does not re-derive from its own "
                    f"buy/sell pattern {solved_pattern}: it moves by {disagreement!r} to a "
                    f"NAV whose pattern is {restated_pattern}, above the {accuracy_limit!r} "
                    f"a root of this size permits. At cost rate "
                    f"{cost_rate!r} on a pre-trade NAV of {pre_nav!r} the root is not "
                    "representable to the accuracy this contract requires, so no value is "
                    "returned rather than a misleading one"
                ),
            )

    limit = tolerance(pre_nav)
    if abs(root_residual) > limit:
        _raise(
            "portfolio",
            "root_residual",
            (
                f"the post-cost NAV solution leaves residual {root_residual!r}, above the "
                f"conservation tolerance {limit!r} at this event's pre-trade NAV {pre_nav!r}"
            ),
        )
    if abs(cash_after) > limit:
        _raise(
            "portfolio",
            "cash_residual",
            (
                f"a rebalance must be self-financing and leave no cash; {cash_after!r} "
                f"remains, above the conservation tolerance {limit!r} at this event's "
                f"pre-trade NAV {pre_nav!r}"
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
        slope=conditioning,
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
    pre_nav = math.fsum([cash_before, *values])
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
        slope=1.0,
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


@dataclass(frozen=True)
class ReportingBoundary:
    """A read-only monthly boundary: it opens a reporting interval and trades nothing.

    A buy-and-hold benchmark trades twice, at entry and at liquidation, but the
    protocol still requires its returns on the same monthly boundaries as a monthly
    strategy. Supplying these alongside the trading boundaries splits
    ``interval_returns`` at each month *without* creating a trade, a fee, or a target:
    the session stays an ordinary mark, and the interval opening there starts at that
    session's marked NAV, which is also the previous interval's end. Entry and terminal
    costs therefore stay in the first and last intervals, no internal fee appears, and
    the reported returns still compound to final cash over initial cash.

    This is a reporting instruction, never a rebalance instruction: a reporting
    boundary carries no weights, and :func:`run_ledger` refuses one that falls on an
    execution boundary.
    """

    entry_month: pd.Timestamp
    session_date: pd.Timestamp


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


def _check_reporting(
    boundaries: Sequence[Boundary],
    reporting: Sequence[ReportingBoundary],
    terminal: pd.Timestamp,
) -> None:
    """Validate read-only reporting boundaries against the trading schedule.

    A reporting boundary may not fall on an execution boundary, outside the run
    window, or twice; its entry month may not be a trading cohort's month or repeat;
    and the merged schedule's entry months must still ascend with their sessions, so
    one cohort's exit is always the next one's entry.
    """
    trading_sessions = {pd.Timestamp(boundary.session_date) for boundary in boundaries}
    trading_months = {pd.Timestamp(boundary.entry_month) for boundary in boundaries}
    first = min(trading_sessions)

    report_sessions = [pd.Timestamp(item.session_date) for item in reporting]
    report_months = [pd.Timestamp(item.entry_month) for item in reporting]

    clashing = sorted({_session_id(s) for s in report_sessions if s in trading_sessions})
    if clashing:
        _raise(
            "portfolio",
            "reporting_boundary_trades",
            (
                "a reporting boundary may not fall on an execution boundary; a monthly "
                "report is not a trade and must not be represented as one"
            ),
            tuple(clashing),
        )

    outside = sorted({_session_id(s) for s in report_sessions if s <= first or s >= terminal})
    if outside:
        _raise(
            "portfolio",
            "reporting_boundary_window",
            (
                "a reporting boundary must fall strictly between the first execution "
                "boundary and the terminal liquidation; nothing is held outside that window"
            ),
            tuple(outside),
        )

    duplicated = sorted({_session_id(s) for s in report_sessions if report_sessions.count(s) > 1})
    if duplicated:
        _raise(
            "portfolio",
            "duplicate_reporting_boundary",
            "a reporting session appears twice; one session opens one reporting interval",
            tuple(duplicated),
        )

    repeated = sorted(
        {
            pd.Timestamp(month).strftime("%Y-%m")
            for month in report_months
            if report_months.count(month) > 1 or month in trading_months
        }
    )
    if repeated:
        _raise(
            "portfolio",
            "duplicate_entry_month",
            "an entry month appears twice across the trading and reporting schedules",
            tuple(repeated),
        )

    merged = sorted(
        [(pd.Timestamp(b.session_date), pd.Timestamp(b.entry_month)) for b in boundaries]
        + list(zip(report_sessions, report_months))
    )
    ordered_months = [month for _, month in merged]
    if ordered_months != sorted(ordered_months):
        _raise(
            "portfolio",
            "entry_month_order",
            "entry months must ascend with their sessions across the merged schedule",
            tuple(pd.Timestamp(month).strftime("%Y-%m") for month in ordered_months),
        )


def _run_sessions(
    calendar: pd.DataFrame,
    boundaries: Sequence[Boundary],
    liquidation_session: pd.Timestamp,
    reporting: Sequence[ReportingBoundary] = (),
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
    off_calendar += [
        _session_id(item.session_date)
        for item in reporting
        if pd.Timestamp(item.session_date) not in known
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
    if reporting:
        _check_reporting(boundaries, reporting, terminal)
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
        one. The dollars paid out also stop earning, so that difference depends on the
        returns which follow each fee and may be either larger or smaller than the
        fees themselves: larger on a rising path, where a fee forgoes gains, smaller on
        a falling one, where it forgoes losses. Neither ordering holds in general.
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
    reporting_boundaries: Sequence[ReportingBoundary] = (),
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

    ``reporting_boundaries`` are optional read-only monthly boundaries, for a strategy
    whose reporting cadence is finer than its trading cadence. Each one splits
    ``interval_returns`` at that session without trading anything: see
    :class:`ReportingBoundary`. Supplying none -- the default -- leaves one interval per
    trading boundary, which is what a monthly strategy wants.

    ``risk_free`` is optional. When a ``daily_rf`` table is supplied, each interval's
    risk-free holding return is compounded over ``entry < session <= exit``; otherwise
    that column is left unavailable, as ``NaN``, rather than assumed to be zero. Such a
    table is expected to have passed STR-003 validation already: see
    :func:`_risk_free_rates` for the little this module checks itself.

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

    sessions = _run_sessions(
        calendar, boundaries, pd.Timestamp(liquidation_session), reporting_boundaries
    )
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
    reports = {pd.Timestamp(item.session_date): item for item in reporting_boundaries}
    values = dict.fromkeys(tickers, 0.0)

    nav_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    cost_rows: list[dict[str, object]] = []
    # (entry_month, entry_session, pre-trade NAV) of each open cohort, in order.
    cohorts: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    marked_navs: dict[pd.Timestamp, float] = {}
    previous: pd.Timestamp | None = None
    # Trades executed so far, which is what makes a boundary an entry rather than a
    # rebalance. A reporting boundary opens a cohort without trading, so the count of
    # open cohorts no longer answers that question.
    executed = 0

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
        marked_nav = math.fsum([cash, *values.values()])
        marked_navs[session] = marked_nav
        _record_holdings(session, PHASE_PRE, values, marked_nav)

        # 2. Apply this session's event, if any.
        solution: RebalanceSolution | None = None
        if session == terminal:
            event_type = EVENT_LIQUIDATION
            solution = solve_liquidation(values, cash=cash, cost_rate=cost)
        elif session in schedule:
            event_type = EVENT_ENTRY if executed == 0 else EVENT_REBALANCE
            boundary = schedule[session]
            weights = {ticker: float(boundary.weights.get(ticker, 0.0)) for ticker in tickers}
            solution = solve_rebalance(
                values, weights, cash=cash, cost_rate=cost, event_type=event_type
            )
        else:
            event_type = EVENT_MARK
            if session in reports:
                # A read-only monthly reporting boundary. The session stays a mark:
                # nothing is bought, sold, or charged, and the targets are untouched.
                # It only opens the next reporting interval at this session's marked
                # NAV, which is exactly the NAV ending the previous interval, so the
                # reported returns still telescope to realized wealth.
                cohorts.append((pd.Timestamp(reports[session].entry_month), session, marked_nav))

        fee = 0.0
        if solution is not None:
            entry_month = (
                pd.Timestamp(schedule[session].entry_month)
                if session in schedule
                else cohorts[-1][0]
            )
            values = {ticker: solution.post_values[ticker] for ticker in tickers}
            # A funded rebalance leaves no cash: the contract's B_plus is exactly 0,
            # verified at this event's own NAV by the solve, whose measured residual is
            # recorded in cost_events.cash_residual. The state continues from the
            # contract's zero so a representation error of a few parts in 1e11 cannot
            # accumulate across boundaries or present itself as borrowed cash. Only
            # liquidation genuinely ends holding cash. The cost ledger records the cash
            # actually carried, so it agrees with the daily table; the measured value
            # stays available as the residual.
            cash = solution.cash_after if event_type == EVENT_LIQUIDATION else 0.0
            fee = solution.fee
            if event_type != EVENT_LIQUIDATION:
                cohorts.append((entry_month, session, solution.pre_nav))
                executed += 1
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
                    "cash_after": cash,
                    "traded_notional": solution.traded_notional,
                    "traded_notional_ratio": solution.traded_notional_ratio,
                    "half_turnover_ratio": solution.half_turnover_ratio,
                    "fee": solution.fee,
                    "root_residual": solution.root_residual,
                    "cash_residual": solution.cash_residual,
                }
            )

        post_risky = math.fsum(values.values())
        post_nav = math.fsum([cash, *values.values()])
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

    A cohort opened by a :class:`ReportingBoundary` is attributed the same way, except
    that its start NAV is simply that session's marked NAV: no trade happened there, so
    there is no fee to place on either side of it.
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

    A table reaching here is expected to have passed STR-003's
    :func:`strata.data.validate_daily_rf` already. This checks only what compounding
    reads -- the two columns, their dtypes, unique sessions, and finite decimal rates
    above -1 -- and :func:`_compound_rf` then requires a rate on every session an
    interval covers. It does **not** certify the complete ``daily_rf`` contract: it
    does not test the maximum plausible decimal rate, the source's missing-value
    sentinels, or coverage outside the run window. It is a guard against misreading a
    table, not a substitute for validating one.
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


def _check_scaled(
    labels: Sequence[object],
    residuals: Sequence[float],
    scales: Sequence[float],
    *,
    rule: str,
    detail: str,
) -> None:
    """Check each residual against the contract's tolerance at *its own* scale.

    ``1e-12 * max(V, 1)`` is a tolerance per event, not per run. Taking one tolerance
    from the largest NAV a run reaches would let an error that is unacceptable at a
    boundary of a few hundred dollars pass because the run opened with a hundred
    thousand. Diagnostics name the failing event, its scale, its residual, and the
    tolerance it had to meet.
    """
    measured = np.abs(np.asarray(residuals, dtype="float64"))
    limits = CONSERVATION_TOLERANCE_SCALE * np.maximum(
        np.abs(np.asarray(scales, dtype="float64")), 1.0
    )
    failing = np.flatnonzero(measured > limits)
    if failing.size:
        _raise(
            "portfolio",
            rule,
            f"{detail}; {failing.size} event(s) exceed the tolerance at their own NAV",
            tuple(
                f"{labels[index]}|scale={float(scales[index]):.10g}"
                f"|residual={float(residuals[index]):+.6e}|tolerance={float(limits[index]):.6e}"
                for index in failing[:8]
            ),
        )


def _check_reconciliation(ledger: Ledger) -> None:
    """Verify the finished ledger against the contract's conservation requirements.

    Every check is made at the scale of the event it concerns, so a large opening or
    closing portfolio cannot conceal an unacceptable error at a small boundary.
    """
    nav = ledger.daily_nav
    sessions = [_session_id(value) for value in nav["session_date"]]

    _check_scaled(
        sessions,
        (nav["marked_nav"] - nav["fee"] - nav["post_event_nav"]).to_numpy(),
        nav["marked_nav"].to_numpy(),
        rule="nav_conservation",
        detail="every session's post-event NAV must be its marked NAV less that session's fee",
    )

    holdings = ledger.holdings
    summed = (
        holdings.loc[holdings["event_phase"] == PHASE_POST].groupby("session_date")["value"].sum()
    )
    indexed = nav.set_index("session_date")
    aligned = summed.reindex(indexed.index)
    _check_scaled(
        sessions,
        (aligned - indexed["risky_value"]).to_numpy(),
        indexed["post_event_nav"].to_numpy(),
        rule="holdings_reconciliation",
        detail="the holdings ledger must sum to each session's risky value",
    )

    events = ledger.cost_events
    boundaries = [_session_id(value) for value in events["boundary"]]
    _check_scaled(
        boundaries,
        events["root_residual"].to_numpy(),
        events["pre_nav"].to_numpy(),
        rule="root_residual",
        detail="each boundary's solver residual must hold at that boundary's pre-trade NAV",
    )
    _check_scaled(
        boundaries,
        events["cash_residual"].to_numpy(),
        events["pre_nav"].to_numpy(),
        rule="cash_residual",
        detail="each boundary's cash residual must hold at that boundary's pre-trade NAV",
    )
    _check_scaled(
        boundaries,
        (events["pre_nav"] - events["fee"] - events["post_nav"]).to_numpy(),
        events["pre_nav"].to_numpy(),
        rule="event_nav_conservation",
        detail="each boundary's post NAV must be its pre-trade NAV less its fee",
    )

    # The cash carried forward is the contract's exact zero at a funded rebalance, and
    # the realized proceeds at liquidation. Either way the cost ledger must agree with
    # the daily table about it; the measured residual lives in cash_residual.
    carried = indexed["cash"].reindex(events["boundary"].to_numpy())
    _check_scaled(
        boundaries,
        (events["cash_after"].to_numpy() - carried.to_numpy()),
        events["pre_nav"].to_numpy(),
        rule="cash_after_disagreement",
        detail="each boundary's recorded cash_after must equal the cash the ledger carried",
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


# --- baseline strategy targets (STR-008) ----------------------------------
#
# Everything below turns scores and entry months into *target tables* and *calendar
# boundaries*. It is deliberately free of fees, NAV, and the solver: a target is a
# fraction of post-cost NAV, and what that NAV turns out to be is the accounting
# engine's business alone. Nothing here reads a realized return, a label, or a price.

STRATEGY_MOMENTUM = "momentum_top3"
STRATEGY_EQUAL_WEIGHT = "equal_weight_nine"
STRATEGY_SPY = "spy_buy_and_hold"
BASELINE_STRATEGY_IDS: tuple[str, ...] = (STRATEGY_MOMENTUM, STRATEGY_EQUAL_WEIGHT, STRATEGY_SPY)

# The protocol's momentum signal, ranked directly as STR-005 computed it. Named as a
# constant so there is exactly one momentum window in the implementation: no
# alternative lookback, no transformation, and no fitted model.
MOMENTUM_SCORE_COLUMN = "mom_12_skip1"

# A ranking portfolio holds the highest three of the nine candidates, equally.
TOP_K = 3
TOP_K_WEIGHT = 1.0 / TOP_K

# The equal-weight benchmark holds all nine candidates, equally.
EQUAL_WEIGHT_COUNT = len(data.UNIVERSE)
EQUAL_WEIGHT = 1.0 / EQUAL_WEIGHT_COUNT

SCORES_KEY: tuple[str, ...] = ("entry_month", "ticker")
SCORES_COLUMNS: tuple[str, ...] = (*SCORES_KEY, "score")

RANKING_KEY: tuple[str, ...] = ("strategy_id", "entry_month", "ticker")
RANKING_COLUMNS: tuple[str, ...] = (*RANKING_KEY, "score", "rank", "selected")

# The data dictionary's key. Rows are sorted chronologically, then by ticker, because
# that is the order a reader audits them in; the key itself is unaffected.
TARGETS_KEY: tuple[str, ...] = ("strategy_id", "ticker", "entry_month")
TARGETS_COLUMNS: tuple[str, ...] = ("strategy_id", "entry_month", "ticker", "weight")
TARGETS_SORT: tuple[str, ...] = ("strategy_id", "entry_month", "ticker")

# Timestamps a decision must carry, and which must equal the pinned calendar's own
# derivation of them for that entry month.
DECISION_TIMESTAMP_COLUMNS: tuple[str, ...] = ("feature_asof", "entry_session", "execution_at")

# The approved selection size of each reserved strategy identifier. The protocol fixes
# momentum at exactly three equally weighted holdings, so a portfolio of a different
# size is not that strategy under another setting -- it is a different strategy, and it
# may not be published under the approved name. Ranking a different count is legitimate
# through the generic :func:`rank_cross_section` under an identifier of its own.
APPROVED_SELECTION_SIZE: Mapping[str, int] = {STRATEGY_MOMENTUM: TOP_K}


def _month_id(month: object) -> str:
    return pd.Timestamp(month).strftime("%Y-%m")


def entry_month_sequence(entry_months: Sequence[object]) -> tuple[pd.Timestamp, ...]:
    """Validate an explicit run window: ascending, unique, consecutive month labels.

    A continuous portfolio has no skipped month, so a gap is an error rather than a
    silently shortened evaluation window. There is no default: the caller states the
    months, which is why no helper here can open the reserved holdout by itself.
    """
    months = tuple(features.month_label(value) for value in entry_months)
    if not months:
        _raise("targets", "no_entry_months", "at least one entry month is required")
    repeated = sorted({_month_id(month) for month in months if months.count(month) > 1})
    if repeated:
        _raise(
            "targets",
            "duplicate_entry_month",
            "an entry month appears twice; one cohort opens once",
            tuple(repeated),
        )
    if list(months) != sorted(months):
        _raise(
            "targets",
            "entry_month_order",
            "entry months must be supplied in ascending order",
            tuple(_month_id(month) for month in months),
        )
    expected = features.entry_month_range(months[0], months[-1])
    if months != expected:
        missing = tuple(_month_id(month) for month in expected if month not in set(months))
        _raise(
            "targets",
            "entry_month_gap",
            (
                "the entry months must be consecutive; a continuous portfolio holds "
                "through every month of its window and is never reset between them"
            ),
            missing[:8],
        )
    return months


def _require_columns(frame: pd.DataFrame, table: str, required: Sequence[str]) -> None:
    missing = tuple(name for name in required if name not in frame.columns)
    if missing:
        _raise(table, "required_columns", f"the {table} table is missing required columns", missing)


def _check_cohorts(frame: pd.DataFrame, table: str) -> None:
    """Require every decision month to carry exactly the nine approved candidates.

    The universe is the protocol's exact list, so a substituted, unknown, missing, or
    duplicated ticker is an error, and SPY -- the market benchmark -- can never enter a
    ranking cohort. An incomplete month is rejected rather than ranked short.
    """
    approved = set(data.UNIVERSE)
    benchmark = sorted(
        {
            _month_id(month)
            for month, ticker in zip(frame["entry_month"], frame["ticker"])
            if ticker == data.BENCHMARK
        }
    )
    if benchmark:
        _raise(
            table,
            "benchmark_is_not_a_candidate",
            (
                f"{data.BENCHMARK} is the market benchmark, never a tenth ranking "
                "candidate; it has no features, no score, and no place in a cohort"
            ),
            tuple(benchmark),
        )

    offenders: list[str] = []
    for month, group in frame.groupby("entry_month", sort=True):
        tickers = list(group["ticker"])
        if len(tickers) != len(set(tickers)):
            offenders.append(f"{_month_id(month)}|duplicate")
        elif set(tickers) != approved:
            unknown = sorted(set(tickers) - approved)
            absent = sorted(approved - set(tickers))
            detail = "unknown=" + ",".join(unknown) if unknown else "missing=" + ",".join(absent)
            offenders.append(f"{_month_id(month)}|{detail}")
    if offenders:
        _raise(
            table,
            "incomplete_cohort",
            (
                "each decision month must carry exactly the nine approved ETFs once; a "
                "month is ranked whole or not at all"
            ),
            tuple(offenders[:8]),
        )


def _check_finite_scores(frame: pd.DataFrame, table: str, column: str) -> None:
    values = frame[column].to_numpy(dtype="float64")
    invalid = ~np.isfinite(values)
    if invalid.any():
        offenders = frame.loc[invalid, ["entry_month", "ticker"]]
        _raise(
            table,
            f"nonfinite_{column}",
            (
                f"{column} must be finite for every candidate; a NaN or infinity is an "
                "error, never imputed and never ranked"
            ),
            tuple(
                f"{_month_id(row.entry_month)}|{row.ticker}"
                for row in offenders.itertuples(index=False)
            ),
        )


def _selection_flags(frame: pd.DataFrame, table: str) -> np.ndarray:
    """Return ``selected`` as genuine booleans, refusing any value that is not one.

    A selection flag decides whether real money is allocated to a name, so the column
    is read exactly once -- here -- and the validated array it returns is what both the
    count and the weights then use. Reading the column twice is how an invalid flag
    escaped before: pandas skips a missing value when summing, so a tampered cohort
    still counted three selections and passed the reserved-size check, while
    ``bool(float("nan"))`` is ``True``, so a fourth name was funded and the month's
    weights summed to 4/3.

    Only a genuine boolean scalar is accepted: a Python ``bool``, a NumPy ``np.bool_``,
    or a non-null value of pandas' nullable boolean dtype. A missing value, a number,
    or a string is refused rather than coerced -- ``1``, ``"False"`` and ``nan`` all
    have a truth value, and a truth value is not a decision.
    """
    values = list(frame["selected"])
    invalid = [
        index for index, value in enumerate(values) if not isinstance(value, bool | np.bool_)
    ]
    if invalid:
        offenders = frame.iloc[invalid]
        _raise(
            table,
            "invalid_selection_flag",
            (
                "every 'selected' value must be a genuine boolean; a missing value, a "
                "number, or a string is refused rather than coerced, because having a "
                "truth value is not the same as stating a decision"
            ),
            tuple(
                f"{row.strategy_id}|{_month_id(row.entry_month)}|{row.ticker}"
                f"|{type(row.selected).__name__}={row.selected!r}"
                for row in offenders.head(8).itertuples(index=False)
            ),
        )
    return np.asarray([bool(value) for value in values], dtype=bool)


def _check_reserved_selection(strategy_id: str, selected: int) -> None:
    """Refuse an off-contract portfolio size published under a reserved identifier."""
    approved = APPROVED_SELECTION_SIZE.get(strategy_id)
    if approved is not None and selected != approved:
        _raise(
            "ranking",
            "reserved_strategy_selection_size",
            (
                f"'{strategy_id}' is a reserved strategy identifier whose approved "
                f"selection size is {approved}; a portfolio of {selected} holdings is a "
                "different strategy and must not be published under that name"
            ),
            (strategy_id,),
        )


def validate_signal_timing(feature_table: pd.DataFrame, *, calendar: pd.DataFrame) -> None:
    """Require each decision's recorded timestamps to be the calendar's own.

    The approved cutoff is 18:00 America/New_York on the last exchange session of the
    preceding month, and execution is the first session close of the entry month.
    Those instants come from the pinned calendar through
    :func:`strata.features.decision_timing`, never from whichever price rows exist, so
    a table whose ``feature_asof`` or ``execution_at`` disagrees with the calendar is
    refused: it would mean ranking on information unavailable at the cutoff, or
    executing at a session the exchange did not hold.
    """
    _require_columns(feature_table, "targets", ("entry_month", *DECISION_TIMESTAMP_COLUMNS))
    offenders: list[str] = []
    for month, group in feature_table.groupby("entry_month", sort=True):
        timing = features.decision_timing(calendar, month)
        for column, expected in (
            ("feature_asof", timing.feature_asof),
            ("entry_session", timing.entry_session),
            ("execution_at", timing.execution_at),
        ):
            actual = pd.unique(group[column])
            if len(actual) != 1 or pd.Timestamp(actual[0]) != pd.Timestamp(expected):
                offenders.append(f"{_month_id(month)}|{column}")
    if offenders:
        _raise(
            "targets",
            "signal_cutoff_mismatch",
            (
                "every decision's cutoff, entry session, and execution instant must equal "
                "the pinned calendar's own derivation for that entry month"
            ),
            tuple(offenders[:8]),
        )


def momentum_scores(
    feature_table: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    entry_months: Sequence[object] | None = None,
) -> pd.DataFrame:
    """Read STR-005's ``mom_12_skip1`` column as a validated ranking score table.

    This is the one validated path into the momentum strategy: both
    :func:`momentum_targets` and :func:`momentum_plan` go through it, so their rules
    cannot diverge. ``calendar`` is required, and there is no weaker timing check to
    fall back on in its absence: each decision's cutoff must be the pinned calendar's
    own 18:00 America/New_York instant on the last exchange session of the preceding
    month, and its execution the actual close of the first session of the entry month,
    early closes and holidays included.

    ``entry_months`` names the cohorts a run requests. They are selected **first** and
    validated afterwards, so a defect in a month the run does not use can neither fail
    it nor change its result; a requested month absent from the table is a separate,
    explicit error, so nothing is silently skipped. ``None`` requests every month the
    table carries, and each is then validated just as strictly.

    The score *is* the feature, recomputed by nothing here. The frame is rejected if it
    carries any future-dependent column -- a label, a forward return, or an exit
    timestamp -- so a ranking decision cannot depend on information the cutoff had not
    produced; if any requested month is incomplete, holds an unknown or duplicated
    ticker, includes the benchmark, or carries a nonfinite score; or if a month's
    signal does not precede its own execution.
    """
    columns = ["ticker", "entry_month", MOMENTUM_SCORE_COLUMN, *DECISION_TIMESTAMP_COLUMNS]
    _require_columns(feature_table, "targets", columns)
    features.assert_no_future_columns(feature_table, context="momentum ranking scores")

    frame = feature_table[columns].copy()
    frame["entry_month"] = [features.month_label(value) for value in frame["entry_month"]]
    frame["ticker"] = frame["ticker"].astype(object)

    if entry_months is not None:
        requested = entry_month_sequence(entry_months)
        absent = tuple(
            _month_id(month) for month in requested if month not in set(frame["entry_month"])
        )
        if absent:
            _raise(
                "targets",
                "missing_entry_month",
                "the features table has no cohort for an entry month the run requires",
                absent[:8],
            )
        chosen = set(requested)
        frame = frame.loc[[month in chosen for month in frame["entry_month"]]]

    _check_cohorts(frame, "targets")
    _check_finite_scores(frame, "targets", MOMENTUM_SCORE_COLUMN)

    late = sorted(
        {
            _month_id(month)
            for month, group in frame.groupby("entry_month", sort=True)
            if not (
                pd.Timestamp(group["feature_asof"].max())
                < pd.Timestamp(group["execution_at"].min())
            )
        }
    )
    if late:
        _raise(
            "targets",
            "signal_after_execution",
            (
                "a month's feature cutoff must precede its execution close; a score known "
                "only at or after the trade cannot decide that trade"
            ),
            tuple(late),
        )
    validate_signal_timing(frame, calendar=calendar)

    scores = frame.rename(columns={MOMENTUM_SCORE_COLUMN: "score"})
    return _typed_scores(scores.to_dict("records"))


def rank_cross_section(
    scores: pd.DataFrame, *, strategy_id: str, top_k: int = TOP_K
) -> pd.DataFrame:
    """Rank each month's nine candidates and mark the highest ``top_k``.

    Descending score, with exact ties broken by **ascending ticker**. The sort key is
    ``(-score, ticker)`` and nothing else, and a ticker appears once per month, so the
    key is unique: the input's row order cannot change the ranking or the selection.

    This is the shared ranking rule the protocol gives momentum and, later, Ridge --
    the same top-three allocation applied to whichever score table is supplied. It
    knows nothing of fees, NAV, or holdings.

    ``top_k`` stays configurable here for a future legitimate use, but a reserved
    strategy identifier pins it: see :data:`APPROVED_SELECTION_SIZE`.
    """
    _require_columns(scores, "ranking", SCORES_COLUMNS)
    if not str(strategy_id).strip():
        _raise("ranking", "missing_strategy_id", "a non-empty strategy_id is required")
    if not 1 <= int(top_k) <= len(data.UNIVERSE):
        _raise(
            "ranking",
            "top_k_range",
            f"top_k must be between 1 and {len(data.UNIVERSE)}; it is {top_k!r}",
        )
    _check_reserved_selection(str(strategy_id), int(top_k))

    frame = scores[list(SCORES_COLUMNS)].copy()
    frame["entry_month"] = [features.month_label(value) for value in frame["entry_month"]]
    frame["ticker"] = frame["ticker"].astype(object)
    _check_cohorts(frame, "ranking")
    _check_finite_scores(frame, "ranking", "score")

    ordered = frame.sort_values(
        ["entry_month", "score", "ticker"], ascending=[True, False, True], kind="mergesort"
    )
    ordered["rank"] = ordered.groupby("entry_month", sort=True).cumcount() + 1
    ordered["selected"] = ordered["rank"] <= int(top_k)
    ordered["strategy_id"] = str(strategy_id)
    return _typed_ranking(ordered.to_dict("records"))


def targets_from_ranking(ranking: pd.DataFrame) -> pd.DataFrame:
    """Turn a ranking into target weights: ``1/k`` to each selected ETF, zero elsewhere.

    Every candidate keeps a row, including the ones holding nothing, so a reader can
    see what was *not* bought as well as what was. The weights of a month sum to one
    within :data:`WEIGHT_SUM_TOLERANCE`; they are never normalized to make that true.

    This is the only route from a ranking to publishable weights, so it is also where a
    reserved strategy identifier's approved selection size is enforced a second time:
    a hand-edited ``selected`` column cannot publish a differently sized portfolio
    under an approved name either. Each flag must be a genuine boolean, validated once
    by :func:`_selection_flags`, and the count and the allocation both read that one
    validated array -- so they cannot interpret the same input differently.
    """
    _require_columns(ranking, "targets", (*RANKING_KEY, "selected"))
    frame = ranking[[*RANKING_KEY, "selected"]].copy()
    frame["entry_month"] = [features.month_label(value) for value in frame["entry_month"]]
    frame["ticker"] = frame["ticker"].astype(object)
    frame["strategy_id"] = frame["strategy_id"].astype(object)
    _check_cohorts(frame, "targets")

    flags = _selection_flags(frame, "targets")
    frame["selected"] = flags
    counts = frame.groupby(["strategy_id", "entry_month"], sort=True)["selected"].sum()
    sizes = sorted({int(count) for count in counts})
    if len(sizes) != 1 or sizes[0] < 1:
        _raise(
            "targets",
            "selection_size",
            (
                "every month must select the same positive number of holdings; a month "
                f"holding a different count is an error. Counts seen: {sizes}"
            ),
        )
    for name in sorted({str(value) for value in frame["strategy_id"]}):
        _check_reserved_selection(name, sizes[0])
    frame["weight"] = np.where(flags, 1.0 / sizes[0], 0.0)
    return _typed_targets(frame.to_dict("records"))


def momentum_targets(
    feature_table: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    entry_months: Sequence[object] | None = None,
) -> pd.DataFrame:
    """``mom_12_skip1`` scores, ranked, as the approved momentum target table.

    Always the approved strategy: nine candidates ranked, exactly three held at one
    third each, exact ties by ascending ticker, published as ``momentum_top3``. There
    is deliberately no selection-size argument -- a differently sized portfolio is a
    different strategy and may not carry that identifier.

    Validation is :func:`momentum_scores`', including the pinned-calendar cutoff, so
    this and :func:`momentum_plan` cannot diverge.
    """
    ranking = rank_cross_section(
        momentum_scores(feature_table, calendar=calendar, entry_months=entry_months),
        strategy_id=STRATEGY_MOMENTUM,
        top_k=TOP_K,
    )
    return targets_from_ranking(ranking)


def equal_weight_targets(entry_months: Sequence[object]) -> pd.DataFrame:
    """``1/9`` in each of the nine ETFs, restated for every entry month.

    The numbers repeat, but each month's row is still a rebalance instruction: the
    accounting engine compares them against the *drifted* holdings, so unequal returns
    between boundaries produce real trades even though the targets did not move. There
    is no tactical cash, no volatility scaling, no leverage, and no substitution.
    """
    months = entry_month_sequence(entry_months)
    rows = [
        {
            "strategy_id": STRATEGY_EQUAL_WEIGHT,
            "entry_month": month,
            "ticker": ticker,
            "weight": EQUAL_WEIGHT,
        }
        for month in months
        for ticker in data.UNIVERSE
    ]
    return _typed_targets(rows)


def spy_targets(entry_months: Sequence[object]) -> pd.DataFrame:
    """One row: all of the portfolio in SPY, at the first entry month, once.

    SPY is the market benchmark, so this table deliberately has no monthly rows. A
    repeated monthly SPY target would read as a rebalance instruction, and buy-and-hold
    has exactly two trades: this purchase and the terminal sale. Its monthly *reporting*
    boundaries are a separate, read-only schedule -- see
    :func:`monthly_reporting_boundaries`.
    """
    months = entry_month_sequence(entry_months)
    return _typed_targets(
        [
            {
                "strategy_id": STRATEGY_SPY,
                "entry_month": months[0],
                "ticker": data.BENCHMARK,
                "weight": 1.0,
            }
        ]
    )


# --- calendar-aligned schedules -------------------------------------------


def execution_boundaries(targets: pd.DataFrame, *, calendar: pd.DataFrame) -> list[Boundary]:
    """Turn a targets table into execution boundaries at first-session closes.

    Each month executes at the first exchange session of that month, derived from the
    pinned calendar, so holidays and early closes are respected and no boundary is
    inferred from whichever vendor price rows happen to exist. Each month's weights are
    validated, never normalized.
    """
    _require_columns(targets, "targets", TARGETS_COLUMNS)
    built: list[Boundary] = []
    for month, group in targets.groupby("entry_month", sort=True):
        label = features.month_label(month)
        weights = {str(row.ticker): float(row.weight) for row in group.itertuples(index=False)}
        if len(weights) != len(group):
            _raise(
                "targets",
                "duplicate_key",
                "key (strategy_id, ticker, entry_month) is duplicated in the targets table",
                (_month_id(label),),
            )
        _check_weight_sum(list(weights.values()))
        built.append(
            Boundary(
                entry_month=label,
                session_date=features.decision_timing(calendar, label).entry_session,
                weights=weights,
            )
        )
    return built


def monthly_reporting_boundaries(
    entry_months: Sequence[object], *, calendar: pd.DataFrame
) -> list[ReportingBoundary]:
    """Read-only monthly boundaries at the same first-session closes, trading nothing.

    This is how a buy-and-hold benchmark reports monthly returns without monthly
    purchases, sales, or fees. Pass the run's entry months *after* the one that was
    actually traded; an empty sequence yields no reporting boundaries.
    """
    months = tuple(entry_months)
    if not months:
        return []
    return [
        ReportingBoundary(
            entry_month=month,
            session_date=features.decision_timing(calendar, month).entry_session,
        )
        for month in entry_month_sequence(months)
    ]


def terminal_liquidation_session(
    entry_months: Sequence[object], *, calendar: pd.DataFrame
) -> pd.Timestamp:
    """The first exchange-session close of the month after the last entry month.

    The last cohort is held to its own exit and liquidated there; no cohort is opened
    at that session.
    """
    months = entry_month_sequence(entry_months)
    return features.decision_timing(calendar, months[-1]).exit_session


# --- baseline plans and execution -----------------------------------------


@dataclass(frozen=True)
class BaselinePlan:
    """Everything one baseline needs to run, with nothing about costs in it yet.

    A plan is the auditable statement of *what* a strategy intends: its targets, the
    calendar sessions those targets execute on, any read-only reporting boundaries, and
    the terminal exit. The cost rate is supplied per run, because each scenario funds
    its own trades and so holds slightly different amounts.
    """

    strategy_id: str
    entry_months: tuple[pd.Timestamp, ...]
    tickers: tuple[str, ...]
    targets: pd.DataFrame
    boundaries: tuple[Boundary, ...]
    reporting: tuple[ReportingBoundary, ...]
    liquidation_session: pd.Timestamp
    ranking: pd.DataFrame | None = None

    @property
    def trade_sessions(self) -> tuple[pd.Timestamp, ...]:
        """Every session this plan trades on, the terminal liquidation included."""
        return (*(b.session_date for b in self.boundaries), self.liquidation_session)


def momentum_plan(
    feature_table: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    entry_months: Sequence[object],
) -> BaselinePlan:
    """Plan the approved momentum top-three over an explicit list of entry months.

    The features table must carry the calendar's own cutoff, entry session, and
    execution instant for each requested month, and must not carry a label or any other
    future-dependent column. Only the requested cohorts are read and validated: a month
    the run does not use cannot fail it or change its targets, while a requested month
    missing from the table is an explicit error. There is no selection-size argument,
    for the reason given in :func:`momentum_targets`.
    """
    months = entry_month_sequence(entry_months)
    scores = momentum_scores(feature_table, calendar=calendar, entry_months=months)
    ranking = rank_cross_section(scores, strategy_id=STRATEGY_MOMENTUM, top_k=TOP_K)
    targets = targets_from_ranking(ranking)
    return BaselinePlan(
        strategy_id=STRATEGY_MOMENTUM,
        entry_months=months,
        tickers=data.UNIVERSE,
        targets=targets,
        boundaries=tuple(execution_boundaries(targets, calendar=calendar)),
        reporting=(),
        liquidation_session=terminal_liquidation_session(months, calendar=calendar),
        ranking=ranking,
    )


def equal_weight_plan(*, calendar: pd.DataFrame, entry_months: Sequence[object]) -> BaselinePlan:
    """Plan the fixed equal-weight benchmark over an explicit list of entry months."""
    months = entry_month_sequence(entry_months)
    targets = equal_weight_targets(months)
    return BaselinePlan(
        strategy_id=STRATEGY_EQUAL_WEIGHT,
        entry_months=months,
        tickers=data.UNIVERSE,
        targets=targets,
        boundaries=tuple(execution_boundaries(targets, calendar=calendar)),
        reporting=(),
        liquidation_session=terminal_liquidation_session(months, calendar=calendar),
    )


def spy_plan(*, calendar: pd.DataFrame, entry_months: Sequence[object]) -> BaselinePlan:
    """Plan SPY buy-and-hold: one purchase, monthly reporting, one terminal sale.

    The first entry month is the only trading boundary; every later month becomes a
    read-only :class:`ReportingBoundary`, so the ledger's intervals line up with the
    monthly strategies while the trade ledger holds exactly two events.
    """
    months = entry_month_sequence(entry_months)
    targets = spy_targets(months)
    return BaselinePlan(
        strategy_id=STRATEGY_SPY,
        entry_months=months,
        tickers=(data.BENCHMARK,),
        targets=targets,
        boundaries=tuple(execution_boundaries(targets, calendar=calendar)),
        reporting=tuple(monthly_reporting_boundaries(months[1:], calendar=calendar)),
        liquidation_session=terminal_liquidation_session(months, calendar=calendar),
    )


def run_baseline(
    plan: BaselinePlan,
    prices: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    cost_rate: float,
    initial_cash: float = DEFAULT_INITIAL_CASH,
    risk_free: pd.DataFrame | None = None,
) -> Ledger:
    """Run one plan at one cost rate through the shared accounting engine.

    This adds no accounting of its own: it selects the plan's own tickers from the
    price table and hands the boundaries to :func:`run_ledger`, which solves every
    trade, funds every fee from inside the portfolio, and reconciles the result.
    """
    _require_columns(prices, "daily_prices", ("ticker",))
    priced = set(prices["ticker"])
    absent = tuple(ticker for ticker in plan.tickers if ticker not in priced)
    if absent:
        _raise(
            "daily_prices",
            "missing_ticker",
            f"the price table does not price every ticker {plan.strategy_id} holds",
            absent,
        )
    window = prices.loc[[ticker in set(plan.tickers) for ticker in prices["ticker"]]]
    return run_ledger(
        window,
        calendar=calendar,
        boundaries=list(plan.boundaries),
        reporting_boundaries=list(plan.reporting),
        liquidation_session=plan.liquidation_session,
        cost_rate=cost_rate,
        initial_cash=initial_cash,
        strategy_id=plan.strategy_id,
        risk_free=risk_free,
    )


def run_cost_scenarios(
    plan: BaselinePlan,
    prices: pd.DataFrame,
    *,
    calendar: pd.DataFrame,
    cost_rates: Sequence[float] = COST_SCENARIOS,
    initial_cash: float = DEFAULT_INITIAL_CASH,
    risk_free: pd.DataFrame | None = None,
) -> dict[float, Ledger]:
    """Run one plan independently at each cost rate, keyed by rate.

    Each scenario is a separate self-financing ledger over the same targets and the
    same boundaries, because a fee changes what the portfolio can afford to hold: the
    0 bps run is not the 10 bps run plus a constant, and a net result is never the
    gross curve minus a drag.
    """
    rates = [float(rate) for rate in cost_rates]
    if not rates:
        _raise("portfolio", "no_cost_scenarios", "at least one cost rate is required")
    repeated = sorted({f"{rate:.10g}" for rate in rates if rates.count(rate) > 1})
    if repeated:
        _raise(
            "portfolio",
            "duplicate_cost_rate",
            "a cost rate appears twice; each scenario keeps its own ledger",
            tuple(repeated),
        )
    return {
        rate: run_baseline(
            plan,
            prices,
            calendar=calendar,
            cost_rate=rate,
            initial_cash=initial_cash,
            risk_free=risk_free,
        )
        for rate in rates
    }


def aligned_interval_returns(ledgers: Sequence[Ledger]) -> pd.DataFrame:
    """Stack several ledgers' interval returns after checking they share boundaries.

    Comparability is a property to verify, not to assume: every ledger must report the
    same entry months on the same entry and exit sessions and instants, which is what
    makes SPY's read-only monthly intervals line up with a monthly strategy's traded
    ones. No metric is computed here -- Sharpe, information ratio, and the rest are
    STR-012's.
    """
    if not ledgers:
        _raise("interval_returns", "no_ledgers", "at least one ledger is required")
    shape = ("entry_month", "entry_session", "exit_session", "entry_at", "exit_at")
    first = ledgers[0].interval_returns
    reference = first[list(shape)].reset_index(drop=True)
    for ledger in ledgers[1:]:
        candidate = ledger.interval_returns[list(shape)].reset_index(drop=True)
        if not candidate.equals(reference):
            _raise(
                "interval_returns",
                "interval_misalignment",
                (
                    "every strategy must report the same monthly boundaries to be "
                    f"comparable; {ledger.strategy_id} at {ledger.cost_rate:.10g} does not "
                    f"match {ledgers[0].strategy_id} at {ledgers[0].cost_rate:.10g}"
                ),
            )
    stacked = pd.concat([ledger.interval_returns for ledger in ledgers], ignore_index=True)
    return stacked.sort_values(
        ["entry_month", "strategy_id", "cost_rate"], kind="stable"
    ).reset_index(drop=True)


# --- typed target tables --------------------------------------------------


def _typed_scores(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return _typed(
        rows,
        SCORES_COLUMNS,
        identifiers=("ticker",),
        sessions=("entry_month",),
        floats=("score",),
        sort=("entry_month", "ticker"),
    )


def _typed_ranking(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    frame = _typed(
        rows,
        RANKING_COLUMNS,
        identifiers=("strategy_id", "ticker"),
        sessions=("entry_month",),
        floats=("score",),
        booleans=("selected",),
        sort=("strategy_id", "entry_month", "rank"),
    )
    frame["rank"] = frame["rank"].astype("int64")
    return frame


def _typed_targets(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return _typed(
        rows,
        TARGETS_COLUMNS,
        identifiers=("strategy_id", "ticker"),
        sessions=("entry_month",),
        floats=("weight",),
        sort=TARGETS_SORT,
    )
