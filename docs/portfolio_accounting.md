# Exact self-financing portfolio accounting

This contract is mandatory for STR-007, STR-008, STR-011, and STR-012. Codex owns the contract; Claude implements it after ticket approval. All examples below are synthetic, independently checkable future test requirements, not backtest results.

## State, units, and return assumptions

Use a default initial cash NAV of USD 100,000; results must be invariant to positive rescaling. At an execution boundary, define pre-trade asset values v_i >= 0, cash B >= 0, and V_minus = B + sum(v_i). These already reflect every return through that session's close. The pre-trade risky weights are v_i / V_minus, not last month's target weights.

Asset values represent fractional units of adjusted-close total-return proxies. Between trades, v_i(next) = v_i(previous) * A_i(next) / A_i(previous), where A is adjusted close. Distributions are assumed reinvested within the held ETF via that proxy; do not also credit dividend cash. These units are an accounting device, not literal executable adjusted-price shares. Raw-close/action inspection tests the proxy's integrity.

The model supplies target risky weights w_i >= 0 summing to 1. MVP ranking portfolios use three weights of 1/3; equal-weight uses nine weights of 1/9. Internal holdings remain fractional, with no rounding to shares or cents. Cash earns no interest because it exists only instantaneously at entry, fees, or terminal liquidation; there is no tactical cash allocation. RF is a performance comparator, not cash income credited to this ledger.

## Exact rebalance equation

Let c be the per-dollar purchase/sale fee, c=0.001 for 10 bps, with 0 <= c < 1. Targets are fractions of POST-COST NAV V_plus. Signed dollar trade x_i = w_i * V_plus - v_i. Actual traded notional D = sum(abs(x_i)); fee K = c * D.

Solve the scalar equation:

```text
V_plus + c * sum_i(abs(w_i * V_plus - v_i)) = V_minus
```

Then set v_i_plus = w_i * V_plus and B_plus = B - sum(x_i) - K = 0, within numerical tolerance. No external cash injection, borrowing, or fee funding outside the portfolio is permitted. In particular, buying V_minus dollars of targets and deducting fees afterward is invalid.

The root is unique on [0, V_minus] for nonnegative holdings/weights and c<1: the left side is continuous, strictly increasing with slope at least 1-c, and brackets V_minus. Claude may implement a deterministic piecewise or bracketed solver; no optimizer framework is required. Verify the root residual, cash balance, and nonnegative holdings at every boundary. Suggested acceptance tolerance is 1e-12 times max(V_minus, 1) for NAV/cash conservation, with worked USD examples agreeing to 1e-6; do not round intermediate trades to printed precision.

Record actual D / V_minus as traded-notional ratio. If reporting half-turnover, label it explicitly as 0.5 * D / V_minus, including the distinction at entry/liquidation. Do not call both measures simply turnover.

## Daily drift and event order

1. Mark every existing risky holding to that day's adjusted close; retain cash. The execution day's return belongs to the old holdings.
2. On an internal rebalance boundary, record pre-trade NAV/values, solve for V_plus, debit fees, and set target holdings. New holdings earn returns only after that close.
3. On other days, only mark holdings; no target-weight resets and no fees.
4. On the last exit boundary, mark holdings and liquidate them; do not enter the next month's strategy.

The ledger preserves pre-trade and post-trade events at the same timestamp with explicit ordering. Daily-event drawdown sees both values, so an execution fee cannot disappear from the path. At minimum the daily table stores marked pre-trade NAV, post-event NAV, cash, and event type; holding/trade tables store the detail needed to reconcile them.

## Initial entry and terminal liquidation

Initial entry starts with B=V0, all v_i=0. The rebalance equation reduces to V_plus=V0/(1+c); purchases total V_plus and K=c*V_plus. Even initial fees must be funded by cash within V0.

Terminal liquidation is a separate sell-to-cash event, not a fully invested target solve. Sell each v_i: x_i=-v_i, D=sum(v_i), K=c*D, B_plus=B+(1-c)*sum(v_i), all risky holdings zero. Do not charge a second fee on transferring resulting cash. No new portfolio is opened at the terminal boundary.

With zero fees, entry and liquidation preserve NAV exactly. With no price changes and positive fees, a round trip reduces initial wealth by (1-c)/(1+c), not by an independently funded flat fee.

## Interval returns and attribution

Let b_m be the entry execution close of cohort m and b_(m+1) its exit close. Let E_m be NAV immediately BEFORE that cohort's entry/rebalance. Let F_(m+1) be NAV at its exit BEFORE the next entry's fee, or AFTER liquidation for the final cohort. Define r_m=F_(m+1)/E_m-1.

Each interval thus includes its own entry fee and holding returns; the last also includes terminal liquidation. Internal boundary costs belong to the new cohort. Store pre/post events to avoid charging a fee in both neighboring intervals. Compounding all intervals must equal final_cash / initial_cash. RF compounds dates entry < date <= exit, independently of the instantaneous fee events. An initial cash anchor precedes the first trade for drawdown and wealth calculations.

For a single interval with start NAV E, entry cost K, and gross weighted holding return R, exit pre-trade NAV is (E-K)*(1+R). If terminal, multiply the risky exit value by (1-c). Do not approximate this by E*(1+R)-a fee on hypothetical pre-cost trades.

Gross (c=0) and each net scenario run their own self-financing ledger with the same target dates/scores. Since costs change funded holdings, cost dollars are not a constant subtraction from a gross equity curve. Report both total dollars paid and actual terminal wealth; do not claim their difference is exactly total fees because foregone returns also matter.

## Benchmark treatment

- Momentum and Ridge: identical top-three allocation, execution schedule, and cost rate.
- Equal-weight nine ETFs: initial entry, monthly reset to 1/9 using drifted values, final liquidation, same rate.
- SPY: initial fully funded purchase, daily marking, no monthly trades, final liquidation, same rate. Monthly metric boundaries are still identical to the strategies.
- All begin independently with the same cash at the same first entry close and finish in cash at the same last exit close.
- Development is one continuous 2010-2017 entry-cohort evaluation. Do not reset at two-year reporting blocks. Holdout starts independently in January 2018; do not inherit development holdings.
- Fund fees reflected in returns are not charged again. Taxes, whole-share constraints, capacity, financing, and separate dividend cash are excluded explicitly.

## Worked numerical fixtures

All monetary values are USD. Values printed to six decimals are illustrative; assert against unrounded analytic expectations.

### A. Initial entry

V0=100,000 in cash, c=0.001, three targets of 1/3:

```text
Invested NAV = 100000 / 1.001              = 99,900.099900
Each holding = invested NAV / 3           = 33,300.033300
Actual purchases                          = 99,900.099900
Entry fee                                 =     99.900100
Remaining cash                            =      0
Purchases + fee                           = 100,000
```

Future test: entry cash conservation, exact target weights, no negative cash, and scale invariance.

### B. Drift with unchanged target weights

Start from three equal holdings of 33,333.333333 in a post-trade NAV of 100,000. Returns of +20%, +5%, and -25% produce pre-trade values (40,000, 35,000, 25,000), NAV 100,000 and drifted weights (0.40, 0.35, 0.25). Rebalance to equal thirds at c=0.001.

For this sign pattern, K=0.001*(50000-(100000-K)/3), yielding:

```text
Fee                                       =     16.672224
Post-cost NAV                             = 99,983.327776
Each target value                         = 33,327.775925
Trade A (sale)                            = -6,672.224075
Trade B (sale)                            = -1,672.224075
Trade C (purchase)                        = +8,327.775925
Actual traded notional                    = 16,672.224075
Net sale proceeds fund the fee            =     16.672224
```

Future test: unchanged targets do not imply zero trades; compare to drifted holdings, verify fee equation and root residual. Also test a genuinely unchanged value vector already at targets, which requires zero trades and zero fees.

### C. Complete replacement

From V_minus=100,000, no cash, completely sell one top-three set and buy three different ETFs, c=0.001:

```text
V_plus = 100000*(1-0.001)/(1+0.001)         = 99,800.199800
Sales                                     = 100,000
Purchases                                 = 99,800.199800
Traded notional                           = 199,800.199800
Fee                                       =     199.800200
```

Future test: both legs pay fees, purchases are reduced to fund costs, and no extra cash is added. The cost is approximately 20 bps, not exactly 200 dollars.

### D. Final liquidation and flat-price round trip

Liquidating marked risky assets worth 100,000 at c=0.001 costs exactly 100 and leaves 99,900 cash. There is no subsequent entry.

Combining fixture A with flat prices until final liquidation instead yields final cash = 100000*(0.999/1.001) = 99,800.199800. Net round-trip return = -0.001998001998. Initial fee is 99.900100 and final fee is 99.900100. This also applies to flat SPY buy-and-hold with the same boundaries.

Future test: distinguish liquidation of a 100,000 marked portfolio from liquidation of fixture A's already cost-reduced holdings. Do not double-count entry or exit fees.

### E. Boundary return attribution

From fixture A, suppose all three assets gain 10% to the terminal exit:

```text
Exit before liquidation = (100000/1.001)*1.10
Final cash              = (100000/1.001)*1.10*0.999
Net interval return     = 1.10*(0.999/1.001)-1
                        = 0.097802197802
```

Future tests: new holdings do not receive the execution day's pre-trade return; multiple intervals telescope to terminal wealth; internal fees appear exactly once; terminal costs appear in the last cohort; pre-entry cash anchor and fee events appear in maximum drawdown. Verify equivalent baseline behavior when all ETF return paths are identical.

Additional STR-007 tests must reject negative/nonfinite weights, invalid sums, nonpositive prices, c outside [0,1), missing mark dates, and nonpositive NAV. Verify zero-cost cases, partial overlap, nonuniform target support in synthetic engine fixtures, and solver behavior at an exact no-trade root.
