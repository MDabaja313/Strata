"""STR-004 acquisition and normalization tests.

Every test here is offline: the provider transport is injected, so no test reaches
yfinance or the Kenneth French data library. Expected values are stated
independently — the risk-free decimals are computed by hand from the committed
published percentages, not by re-running the conversion.
"""

from __future__ import annotations

import io
import zipfile

import pandas as pd
import pytest

from strata import data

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

# Hand-converted from tests/fixtures/ff_daily_factors_sample.csv: published percent
# divided by 100. 0.001% -> 0.00001 and 0.000% -> exactly 0.0.
EXPECTED_RF_DECIMALS = {
    "2009-12-22": 0.00001,
    "2009-12-23": 0.00001,
    "2009-12-24": 0.00001,
    "2009-12-28": 0.00001,
    "2009-12-29": 0.00001,
    "2009-12-30": 0.00001,
    "2009-12-31": 0.0,
    "2010-01-04": 0.00001,
    "2010-01-05": 0.00001,
}


# --- request contract -----------------------------------------------------


def test_request_exposes_the_declared_coverage_window():
    request = data.AcquisitionRequest(
        tickers=("XLB", "XLE"),
        start=pd.Timestamp("2009-12-22"),
        end=pd.Timestamp("2010-01-05"),
        warmup_end=pd.Timestamp("2009-12-23"),
    )
    window = request.coverage
    assert window.required_start == pd.Timestamp("2009-12-22")
    assert window.required_end == pd.Timestamp("2010-01-05")
    assert window.warmup_end == pd.Timestamp("2009-12-23")


def test_request_deduplicates_tickers_preserving_order():
    request = data.AcquisitionRequest(
        tickers=("XLB", "XLE", "XLB"),
        start=pd.Timestamp("2009-12-22"),
        end=pd.Timestamp("2010-01-05"),
    )
    assert request.tickers == ("XLB", "XLE")


def test_inverted_request_window_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        data.AcquisitionRequest(
            tickers=("XLB",),
            start=pd.Timestamp("2010-01-05"),
            end=pd.Timestamp("2009-12-22"),
        )
    assert excinfo.value.rules == {"acquisition_request.window_order"}


def test_request_without_tickers_is_rejected():
    with pytest.raises(data.DataContractError) as excinfo:
        data.AcquisitionRequest(
            tickers=(),
            start=pd.Timestamp("2009-12-22"),
            end=pd.Timestamp("2010-01-05"),
        )
    assert excinfo.value.rules == {"acquisition_request.tickers_declared"}


# --- provider option discipline -------------------------------------------


def test_adjustment_actions_and_repair_options_are_explicit():
    options = data.YFINANCE_DOWNLOAD_OPTIONS
    assert options["auto_adjust"] is False
    assert options["back_adjust"] is False
    assert options["actions"] is True
    assert options["repair"] is False
    assert options["keepna"] is False
    assert options["prepost"] is False
    assert options["rounding"] is False
    assert options["interval"] == "1d"


def test_download_passes_the_explicit_options_and_an_exclusive_end(
    provider_frame, acquisition_request
):
    captured: dict[str, object] = {}

    def fake_download(tickers, **kwargs):
        captured["tickers"] = tickers
        captured.update(kwargs)
        return provider_frame()

    result = data.download_prices(acquisition_request, downloader=fake_download)

    assert captured["tickers"] == list(data.EXPECTED_PRICE_TICKERS)
    assert captured["start"] == "2009-12-22"
    # yfinance treats end as exclusive, so the last requested session must be inside.
    assert captured["end"] == "2010-01-06"
    for key, value in data.YFINANCE_DOWNLOAD_OPTIONS.items():
        assert captured[key] == value, key
    assert result.library == "yfinance"
    assert result.retrieved_at.tz is not None


def test_empty_provider_response_is_rejected(acquisition_request):
    with pytest.raises(data.DataContractError) as excinfo:
        data.download_prices(acquisition_request, downloader=lambda *a, **k: pd.DataFrame())
    assert excinfo.value.rules == {"provider_prices.empty_response"}


# --- price normalization --------------------------------------------------


def test_normalized_prices_satisfy_the_contract(price_download, calendar):
    table = data.normalize_prices(price_download, snapshot_id="snap-1")

    assert list(table.columns) == list(data.DAILY_PRICES_COLUMNS)
    assert len(table) == 10 * len(FIXTURE_SESSIONS)
    result = data.validate_daily_prices(
        table, calendar=calendar, window=price_download.request.coverage
    )
    assert result.snapshot_id == "snap-1"
    assert result.warmup_gaps.empty


def test_normalization_maps_provider_fields_to_contract_columns(price_download):
    table = data.normalize_prices(price_download, snapshot_id="snap-1")
    row = table[
        (table["ticker"] == "XLB") & (table["session_date"] == pd.Timestamp("2009-12-22"))
    ].iloc[0]
    # k = 0: adjusted = 30.0, raw = round(30.0 * 1.05, 4) = 31.5
    assert row["adjusted_close"] == 30.0
    assert row["raw_close"] == 31.5


def test_provider_corporate_action_conventions_are_preserved(price_download):
    """The data dictionary requires provider conventions preserved: 0.0 means none."""
    table = data.normalize_prices(price_download, snapshot_id="snap-1")
    split = table[
        (table["ticker"] == "XLE") & (table["session_date"] == pd.Timestamp("2010-01-04"))
    ].iloc[0]
    dividend = table[
        (table["ticker"] == "XLB") & (table["session_date"] == pd.Timestamp("2009-12-23"))
    ].iloc[0]
    assert split["split_ratio"] == 2.0
    assert dividend["dividend"] == 0.42
    # No rescaling to a 1.0-means-no-split convention.
    assert (table["split_ratio"] == 0.0).sum() == len(table) - 1
    assert (table["dividend"] == 0.0).sum() == len(table) - 1


def test_missing_provider_field_fails_visibly(price_download):
    trimmed = price_download.frame.drop(columns=[("XLF", "Adj Close")])
    download = data.RawPriceDownload(
        frame=trimmed,
        request=price_download.request,
        options=price_download.options,
        library=price_download.library,
        library_version=price_download.library_version,
        retrieved_at=price_download.retrieved_at,
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.normalize_prices(download, snapshot_id="snap-1")
    assert excinfo.value.rules == {"provider_prices.unexpected_schema"}
    assert excinfo.value.violations[0].keys == ("XLF|Adj Close",)


def test_flat_provider_schema_fails_visibly(price_download):
    flat = price_download.frame.copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]
    download = data.RawPriceDownload(
        frame=flat,
        request=price_download.request,
        options=price_download.options,
        library=price_download.library,
        library_version=price_download.library_version,
        retrieved_at=price_download.retrieved_at,
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.normalize_prices(download, snapshot_id="snap-1")
    assert excinfo.value.rules == {"provider_prices.unexpected_schema"}


def test_provider_padded_rows_are_removed_not_imputed(
    provider_frame, acquisition_request, calendar
):
    """A ticker that had not listed is padded with NaN; padding is not an observation."""
    padded = provider_frame(absent=[("XLE", "2009-12-22"), ("XLE", "2009-12-23")])
    download = data.RawPriceDownload(
        frame=padded,
        request=acquisition_request,
        options=dict(data.YFINANCE_DOWNLOAD_OPTIONS),
        library="yfinance",
        library_version="mock",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )
    table = data.drop_provider_absent_sessions(
        data.normalize_prices(download, snapshot_id="snap-1")
    )

    assert len(table) == 10 * len(FIXTURE_SESSIONS) - 2
    # Both padded sessions fall in the declared warm-up window, so they are reported.
    result = data.validate_daily_prices(
        table, calendar=calendar, window=acquisition_request.coverage
    )
    gaps = [
        (ticker, session.strftime("%Y-%m-%d"))
        for ticker, session in result.warmup_gaps.itertuples(index=False, name=None)
    ]
    assert gaps == [("XLE", "2009-12-22"), ("XLE", "2009-12-23")]


def test_partial_provider_rows_are_kept_and_then_rejected(
    provider_frame, acquisition_request, calendar
):
    """A row with some fields present is a real but invalid observation."""
    frame = provider_frame()
    frame.loc[pd.Timestamp("2009-12-29"), ("XLK", "Adj Close")] = float("nan")
    download = data.RawPriceDownload(
        frame=frame,
        request=acquisition_request,
        options=dict(data.YFINANCE_DOWNLOAD_OPTIONS),
        library="yfinance",
        library_version="mock",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )
    table = data.drop_provider_absent_sessions(
        data.normalize_prices(download, snapshot_id="snap-1")
    )

    assert len(table) == 10 * len(FIXTURE_SESSIONS)
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_daily_prices(table, calendar=calendar, window=acquisition_request.coverage)
    assert excinfo.value.rules == {"daily_prices.price_finite"}
    assert excinfo.value.violations[0].keys == ("XLK|2009-12-29",)


# --- risk-free normalization ---------------------------------------------


def test_published_percentages_convert_to_decimal_returns(rf_download):
    parse = data.normalize_risk_free(rf_download, snapshot_id="snap-1")
    observed = {
        row.session_date.strftime("%Y-%m-%d"): row.rf_return
        for row in parse.table.itertuples(index=False)
    }
    for session, expected in EXPECTED_RF_DECIMALS.items():
        assert observed[session] == pytest.approx(expected, abs=1e-12), session


def test_a_published_zero_converts_to_exactly_zero(rf_download):
    parse = data.normalize_risk_free(rf_download, snapshot_id="snap-1")
    zero = parse.table.loc[parse.table["session_date"] == pd.Timestamp("2009-12-31"), "rf_return"]
    assert zero.tolist() == [0.0]


def test_the_1998_percentage_converts_independently(rf_download):
    """0.019% published -> 0.00019 decimal, computed by hand."""
    parse = data.normalize_risk_free(rf_download, snapshot_id="snap-1")
    value = parse.table.loc[parse.table["session_date"] == pd.Timestamp("1998-12-22"), "rf_return"]
    assert value.tolist() == pytest.approx([0.00019], abs=1e-15)


def test_the_daily_block_ends_before_the_copyright_notice(rf_download):
    parse = data.normalize_risk_free(rf_download, snapshot_id="snap-1")
    assert parse.source_rows == 12
    assert len(parse.table) == 12
    assert parse.table["session_date"].max() == pd.Timestamp("2010-01-06")


def test_normalized_risk_free_satisfies_the_contract(rf_download, calendar):
    request = data.AcquisitionRequest(
        tickers=("SPY",),
        start=pd.Timestamp(FIXTURE_SESSIONS[0]),
        end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
    )
    parse = data.normalize_risk_free(rf_download, snapshot_id="snap-1")
    table = data.restrict_sessions(parse.table, request.coverage)

    assert len(table) == len(FIXTURE_SESSIONS)
    result = data.validate_daily_rf(table, calendar=calendar, window=request.coverage)
    assert result.snapshot_id == "snap-1"


def test_restriction_narrows_the_window_without_altering_it(rf_download):
    request = data.AcquisitionRequest(
        tickers=("SPY",),
        start=pd.Timestamp(FIXTURE_SESSIONS[0]),
        end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
    )
    parse = data.normalize_risk_free(rf_download, snapshot_id="snap-1")
    table = data.restrict_sessions(parse.table, request.coverage)

    sessions = [d.strftime("%Y-%m-%d") for d in table["session_date"]]
    assert sessions == list(FIXTURE_SESSIONS)
    # The dropped rows are the published history outside the requested range only.
    dropped = set(parse.table["session_date"]) - set(table["session_date"])
    assert {d.strftime("%Y-%m-%d") for d in dropped} == {
        "1998-12-22",
        "2009-12-21",
        "2010-01-06",
    }


def test_source_sentinels_survive_conversion_and_are_rejected(french_archive, calendar):
    download = data.RawRiskFreeDownload(
        content=french_archive("ff_daily_factors_sentinel.csv"),
        url=data.RF_SOURCE_URL,
        member_name="F-F_Research_Data_Factors_daily.CSV",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:05", tz="UTC"),
    )
    parse = data.normalize_risk_free(download, snapshot_id="snap-1")

    # The sentinel is recorded as evidence, and -99.99 / 100 = -0.9999 is retained,
    # never dropped and never replaced with a zero rate.
    assert parse.source_sentinels == ("2009-12-29",)
    value = parse.table.loc[parse.table["session_date"] == pd.Timestamp("2009-12-29"), "rf_return"]
    assert value.tolist() == pytest.approx([-0.9999], abs=1e-12)

    request = data.AcquisitionRequest(
        tickers=("SPY",),
        start=pd.Timestamp(FIXTURE_SESSIONS[0]),
        end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.validate_daily_rf(
            data.restrict_sessions(parse.table, request.coverage),
            calendar=calendar,
            window=request.coverage,
        )
    assert excinfo.value.rules == {"daily_rf.rf_missing_sentinel"}
    assert excinfo.value.violations[0].keys == ("2009-12-29",)


def test_archive_without_an_rf_column_fails_visibly(french_archive):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "F-F_Research_Data_Factors_daily.CSV",
            "preamble\n\n,Mkt-RF,SMB,HML\n20091222,  0.52, -0.11,  0.07\n",
        )
    download = data.RawRiskFreeDownload(
        content=buffer.getvalue(),
        url=data.RF_SOURCE_URL,
        member_name="F-F_Research_Data_Factors_daily.CSV",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:05", tz="UTC"),
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.normalize_risk_free(download, snapshot_id="snap-1")
    assert excinfo.value.rules == {"provider_rf.unexpected_schema"}


def test_download_preserves_a_malformed_payload_without_parsing_it():
    """The fetch never inspects the bytes, so malformed evidence survives."""
    download = data.download_risk_free(opener=lambda url: b"not a zip archive")
    assert download.content == b"not a zip archive"
    assert download.member_name is None
    assert download.retrieved_at.tz is not None


def test_unreadable_archive_fails_visibly_when_probed():
    with pytest.raises(data.DataContractError) as excinfo:
        data.risk_free_member_name(b"not a zip archive")
    assert excinfo.value.rules == {"provider_rf.unreadable_archive"}


def test_archive_with_several_csv_members_fails_visibly_when_probed(french_archive):
    content = french_archive(extra_members={"unexpected_second_file.CSV": "x\n"})
    with pytest.raises(data.DataContractError) as excinfo:
        data.risk_free_member_name(content)
    assert excinfo.value.rules == {"provider_rf.unexpected_archive"}


def test_risk_free_download_records_its_source(french_archive):
    content = french_archive()
    download = data.download_risk_free(opener=lambda url: content)
    assert download.url == data.RF_SOURCE_URL
    assert download.content == content  # original bytes preserved verbatim
    assert download.retrieved_at.tz is not None
    # The member name is resolved lazily, when the archive is actually parsed.
    assert data.risk_free_member_name(download.content) == ("F-F_Research_Data_Factors_daily.CSV")


# --- corporate-action inspection -----------------------------------------


def test_inspection_flags_the_split_and_the_distribution(price_download):
    table = data.normalize_prices(price_download, snapshot_id="snap-1")
    report = data.inspect_corporate_actions(table)

    flagged = {
        (row.ticker, row.session_date.strftime("%Y-%m-%d")): row.reasons
        for row in report.itertuples(index=False)
    }
    assert ("XLE", "2010-01-04") in flagged
    assert "split" in flagged[("XLE", "2010-01-04")]
    assert ("XLB", "2009-12-23") in flagged
    assert "large_distribution" in flagged[("XLB", "2009-12-23")]


def test_inspection_reports_without_repairing(price_download):
    table = data.normalize_prices(price_download, snapshot_id="snap-1")
    before = table.copy(deep=True)
    data.inspect_corporate_actions(table)
    pd.testing.assert_frame_equal(table, before)


def test_inspection_of_clean_data_is_empty(provider_frame, acquisition_request):
    frame = provider_frame(tickers=["SPY"])
    download = data.RawPriceDownload(
        frame=frame,
        request=data.AcquisitionRequest(
            tickers=("SPY",),
            start=pd.Timestamp(FIXTURE_SESSIONS[0]),
            end=pd.Timestamp(FIXTURE_SESSIONS[-1]),
        ),
        options=dict(data.YFINANCE_DOWNLOAD_OPTIONS),
        library="yfinance",
        library_version="mock",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )
    table = data.normalize_prices(download, snapshot_id="snap-1")
    report = data.inspect_corporate_actions(table)
    assert report.empty
    assert list(report.columns)[:2] == ["ticker", "session_date"]
