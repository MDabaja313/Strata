"""Network-dependent acquisition checks (STR-004).

These are explicit integration activity, not unit tests: every test is marked
``network`` and the default ``pytest`` run excludes them. Run them deliberately:

    uv run --locked pytest -m network -v

They verify that the live providers still satisfy the acquisition contracts and
that a real snapshot freezes, verifies, and reopens. They assert data integrity
only. No prediction, portfolio return, factor performance, or selection metric is
computed here, so acquiring input coverage that includes reserved holdout dates
does not expose holdout performance.
"""

from __future__ import annotations

import pandas as pd
import pytest

from strata import data

pytestmark = pytest.mark.network

# A short, recent window keeps the integration check quick. The full research
# acquisition is run through `python -m strata acquire`, not from the test suite.
WINDOW_START = pd.Timestamp("2024-01-02")
WINDOW_END = pd.Timestamp("2024-03-28")


@pytest.fixture(scope="module")
def live_request() -> data.AcquisitionRequest:
    return data.AcquisitionRequest(
        tickers=data.EXPECTED_PRICE_TICKERS,
        start=WINDOW_START,
        end=WINDOW_END,
    )


@pytest.fixture(scope="module")
def live_prices(live_request) -> data.RawPriceDownload:
    return data.download_prices(live_request)


@pytest.fixture(scope="module")
def live_risk_free() -> data.RawRiskFreeDownload:
    return data.download_risk_free()


def test_provider_returns_the_expected_schema(live_prices, live_request):
    """Normalization fails visibly if the provider's schema has changed."""
    table = data.normalize_prices(live_prices, snapshot_id="integration")
    assert list(table.columns) == list(data.DAILY_PRICES_COLUMNS)
    assert set(table["ticker"]) == set(live_request.tickers)


def test_live_prices_satisfy_the_contract(live_prices, live_request):
    calendar = data.build_session_calendar(
        WINDOW_START - pd.Timedelta("10D"), WINDOW_END + pd.Timedelta("10D")
    )
    table = data.drop_provider_absent_sessions(
        data.normalize_prices(live_prices, snapshot_id="integration")
    )
    result = data.validate_daily_prices(
        table,
        calendar=calendar,
        window=live_request.coverage,
        expected_tickers=live_request.tickers,
    )
    # Every ETF traded throughout this window, so coverage must be complete.
    assert result.warmup_gaps.empty
    expected_sessions = len(data.expected_sessions(calendar, live_request.coverage))
    for ticker in live_request.tickers:
        assert (table["ticker"] == ticker).sum() == expected_sessions, ticker


def test_live_risk_free_converts_to_a_plausible_decimal_range(live_risk_free):
    parse = data.normalize_risk_free(live_risk_free, snapshot_id="integration")
    recent = parse.table[parse.table["session_date"] >= WINDOW_START]

    assert not recent.empty
    # Independent sanity bound: a daily T-bill return is positive and far below the
    # declared decimal-unit ceiling. A percent-unit file would breach this.
    assert recent["rf_return"].max() <= data.RF_MAX_DAILY_DECIMAL
    assert recent["rf_return"].min() >= 0.0
    assert recent["rf_return"].max() < 0.001


def test_live_risk_free_satisfies_the_contract(live_risk_free, live_request):
    calendar = data.build_session_calendar(
        WINDOW_START - pd.Timedelta("10D"), WINDOW_END + pd.Timedelta("10D")
    )
    parse = data.normalize_risk_free(live_risk_free, snapshot_id="integration")
    table = data.restrict_sessions(parse.table, live_request.coverage)
    data.validate_daily_rf(table, calendar=calendar, window=live_request.coverage)


def test_real_acquisition_freezes_verifies_and_reopens(tmp_path, live_request):
    snapshot = data.acquire_snapshot(tmp_path, live_request)

    assert snapshot.status == data.OUTCOME_ACCEPTED, snapshot.manifest["validation"]
    assert snapshot.failure is None
    # A real acquisition must produce a content-bound (format 2) identity.
    data.verify_snapshot(snapshot.path, require_content_binding=True)
    assert data.snapshot_format(snapshot.manifest) == data.SNAPSHOT_FORMAT_VERSION
    reopened = data.open_snapshot(snapshot.path, require_content_binding=True)
    pd.testing.assert_frame_equal(reopened.prices, snapshot.prices)
    assert reopened.manifest["sources"]["prices"]["library"] == "yfinance"
    assert reopened.manifest["sources"]["prices"]["library_version"] != "injected"
