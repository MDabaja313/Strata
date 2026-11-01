# Data contracts v0.1

These are design contracts; STR-003 implements validation. Prices, holdings, and weights use float64 internally. Dates are exchange-local session dates; event timestamps are timezone-aware and serialized in UTC with America/New_York semantics documented. Monetary values are USD; returns and fee rates are decimals, never percentages. Keys are explicit and unique.

| Table | Key | Required content / invariants |
|---|---|---|
| calendar | session_date | XNYS open/close timestamps; pinned calendar version; unique ordered sessions, including early closes |
| daily_prices | ticker, session_date | raw_close, adjusted_close >0 and finite; distribution and split fields with provider conventions preserved; snapshot_id; no invented rows |
| daily_rf | session_date | rf_return decimal, finite and >-1; source/snapshot ID; reject source sentinels and missing required dates |
| observations | ticker, entry_month | signal_month, feature_asof, execution_at, label_end, label_available_at; six named feature values; raw forward return and relative-return label stored separately from prediction inputs |
| predictions | model_id, ticker, entry_month | score, feature_asof, training_cutoff, latest_training_label_available_at, selected alpha/settings, experiment_id; exactly nine finite scores per evaluated month |
| targets | strategy_id, ticker, entry_month | weight >=0; nine explicit candidate rows, including zero weights; sum=1 for invested portfolios; tie order documented |
| daily_nav | strategy_id, cost_rate, session_date | marked pre-trade NAV, post-event NAV, cash, event type; anchor/pre/post event ordering retained |
| holdings | strategy_id, cost_rate, session_date, event_phase, ticker | adjusted-return proxy units/value; nonnegative; reconcile to cash and NAV |
| trades | strategy_id, cost_rate, boundary, ticker | pre_value, target_weight, signed_trade, post_value; include every risky holding/target, not only new buys |
| cost_events | strategy_id, cost_rate, boundary | entry/rebalance/liquidation, pre/post NAV, cash, actual traded notional, fee, solver residual; reconcile to trades |
| interval_returns | strategy_id, cost_rate, entry_month | entry/exit timestamps, start pre-entry NAV, ending pre-next-entry NAV or terminal cash, net return, RF holding return; terminal flag |
| metrics | experiment_id, strategy_id, cost_rate, window, metric | value or null, units, sample count, definition version, unavailable reason; no infinity |

The observations table is a conceptual joined view for auditing, not permission to pass future label columns to a model. Feature and label storage/access must be separable. Label construction requires a complete nine-asset cohort; no changed cross-sectional mean from silent dropped rows.

Prediction timestamps precede execution. For every training row, label_available_at < prediction feature_asof. Each training month is complete and cannot be split across train/evaluation. Verify timestamps as instants, not lexicographic strings or host-local naive datetimes.

SPY can use the common score/target structures under a separate strategy ID but is not a tenth ranking candidate. Its monthly target is not a rebalance instruction; only the initial purchase and terminal sale generate trades. Equal-weight monthly targets are rebalance instructions even when target numbers repeat.

## Snapshot manifest

Required fields: schema version, snapshot ID, sources/URLs or endpoint identifiers, tickers, requested date range, actual coverage, retrieval UTC time, provider/library versions, adjustment/actions/repair options, original-file and normalized-table hashes, calendar version/hash, and validation summary. Never overwrite a snapshot in place. Exclude secrets and cookies.

## Experiment and freeze manifests

Required experiment fields: ID, ticket, development/final/exploratory purpose, registration time, status, code revision and dirty-state hash, protocol/configuration/lock/input hashes, interpreter/platform, seed, candidate settings, selected alpha if applicable, windows, cost scenarios, output paths/hashes, failures/deviations, and final completion time. Retain failed and interrupted experiments.

Freeze manifest additionally references owner approval, Codex audit, clean reviewed code revision, development candidate evidence, exact selected alpha, report specification, optional analyses included/excluded, and holdout-access declaration. No final mode without a matching freeze. These are local artifacts; no cloud registry is required.
