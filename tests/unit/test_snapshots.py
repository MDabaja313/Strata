"""STR-004 snapshot storage, manifest, and integrity tests.

All offline: snapshots are written from mocked provider payloads into a temporary
directory. Expected manifest fields are listed independently from the data
dictionary's snapshot-manifest requirements rather than read back from the writer.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from strata import data

# Stated independently from docs/data_dictionary.md "Snapshot manifest".
REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "snapshot_id",
    "snapshot_format",
    "outcome",
    "identity",
    "sources",
    "calendar",
    "coverage",
    "validation",
    "files",
    "manifest_digest",
)


def _write(tmp_path, price_download, rf_download, calendar, **kwargs):
    normalized = data.drop_provider_absent_sessions(
        data.normalize_prices(price_download, snapshot_id="pending")
    )
    parse = data.normalize_risk_free(rf_download, snapshot_id="pending")
    rates = data.restrict_sessions(parse.table, price_download.request.coverage)
    return data.write_snapshot(
        tmp_path,
        request=price_download.request,
        prices_download=price_download,
        rf_download=rf_download,
        calendar=calendar,
        normalized_prices=normalized,
        normalized_risk_free=rates,
        **kwargs,
    )


# --- writing --------------------------------------------------------------


def test_snapshot_writes_raw_normalized_and_manifest_files(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)

    assert snapshot.path.parent == tmp_path
    assert snapshot.path.name == snapshot.snapshot_id
    for name in data._SNAPSHOT_FILES:
        assert (snapshot.path / name).is_file(), name
    assert (snapshot.path / data.MANIFEST_PATH).is_file()
    assert snapshot.status == "accepted"


def test_original_risk_free_payload_is_preserved_byte_for_byte(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    stored = (snapshot.path / data.RAW_RISK_FREE_PATH).read_bytes()
    assert stored == rf_download.content


def test_exact_provider_table_is_preserved(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    raw = pd.read_parquet(snapshot.path / data.RAW_PRICES_PATH, engine="pyarrow")

    # Every provider (ticker, field) column survives, flattened for Parquet only.
    assert "XLB|Adj Close" in raw.columns
    assert "XLE|Stock Splits" in raw.columns
    assert "XLB|Volume" in raw.columns
    assert len(raw) == len(price_download.frame)
    assert raw["XLB|Adj Close"].tolist() == price_download.frame[("XLB", "Adj Close")].tolist()


def test_manifest_records_every_required_field(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    manifest = json.loads((snapshot.path / data.MANIFEST_PATH).read_text(encoding="utf-8"))

    for key in REQUIRED_MANIFEST_KEYS:
        assert key in manifest, key

    prices = manifest["sources"]["prices"]
    assert prices["library"] == "yfinance"
    assert prices["library_version"] == "0.2.66-mock"
    assert prices["options"]["auto_adjust"] == "False"
    assert prices["options"]["actions"] == "True"
    assert prices["options"]["repair"] == "False"
    assert prices["tickers"] == list(data.EXPECTED_PRICE_TICKERS)
    assert prices["retrieved_at"].startswith("2026-11-30T12:00:00")

    rf = manifest["sources"]["risk_free"]
    assert rf["url"] == data.RF_SOURCE_URL
    assert rf["column"] == "RF"
    assert rf["percent_to_decimal"] == 0.01

    assert manifest["calendar"]["name"] == "XNYS"
    assert manifest["calendar"]["library_version"] == data.PINNED_CALENDAR_VERSION
    assert manifest["coverage"]["requested"]["start"] == "2009-12-22"
    assert manifest["coverage"]["requested"]["end"] == "2010-01-05"
    assert manifest["validation"]["status"] == "accepted"
    assert set(manifest["files"]) == set(data._SNAPSHOT_FILES)
    for record in manifest["files"].values():
        assert len(record["sha256"]) == 64
        assert record["bytes"] > 0


def test_manifest_excludes_credentials(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    text = (snapshot.path / data.MANIFEST_PATH).read_text(encoding="utf-8").lower()
    for secret in ("cookie", "token", "password", "api_key", "authorization"):
        assert secret not in text


def test_coverage_report_states_observed_sessions_per_ticker(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    prices = snapshot.manifest["coverage"]["prices"]

    assert prices["XLB"]["sessions"] == 9
    assert prices["XLB"]["first_session"] == "2009-12-22"
    assert prices["XLB"]["last_session"] == "2010-01-05"
    assert snapshot.manifest["coverage"]["risk_free"]["sessions"] == 9


# --- immutability and vintages -------------------------------------------


def test_an_existing_snapshot_is_never_overwritten(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    with pytest.raises(data.DataContractError) as excinfo:
        _write(tmp_path, price_download, rf_download, calendar)
    assert excinfo.value.rules == {"snapshot.never_overwrite"}
    # The original snapshot is untouched.
    assert data.verify_snapshot(snapshot.path)["snapshot_id"] == snapshot.snapshot_id


def test_a_repeat_acquisition_records_a_distinct_vintage(
    tmp_path, price_download, rf_download, calendar
):
    first = _write(tmp_path, price_download, rf_download, calendar)

    later = data.RawPriceDownload(
        frame=price_download.frame,
        request=price_download.request,
        options=price_download.options,
        library=price_download.library,
        library_version=price_download.library_version,
        retrieved_at=pd.Timestamp("2026-11-30 18:30:00", tz="UTC"),
    )
    second = _write(tmp_path, later, rf_download, calendar)

    assert first.snapshot_id != second.snapshot_id
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [first.snapshot_id, second.snapshot_id]
    )
    # Both vintages remain readable and intact.
    assert data.open_snapshot(first.path).status == "accepted"
    assert data.open_snapshot(second.path).status == "accepted"


def test_snapshot_id_states_its_format_instant_and_content_digest(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    stamp, marker, digest = snapshot.snapshot_id.split("-")
    assert stamp == "20261130T120000Z"
    assert marker == "v2"
    assert len(digest) == data.SNAPSHOT_ID_DIGEST_CHARS
    assert snapshot.manifest["snapshot_format"] == data.SNAPSHOT_FORMAT_VERSION
    # The identity suffix is a prefix of the recorded identity digest, which in turn
    # is derived from the content digest.
    assert snapshot.manifest["identity"]["identity_digest"].startswith(digest)


# --- reopening offline ---------------------------------------------------


def test_snapshot_reopens_offline_with_identical_tables(
    tmp_path, price_download, rf_download, calendar
):
    written = _write(tmp_path, price_download, rf_download, calendar)
    reopened = data.open_snapshot(written.path)

    pd.testing.assert_frame_equal(reopened.prices, written.prices)
    pd.testing.assert_frame_equal(reopened.risk_free, written.risk_free)
    pd.testing.assert_frame_equal(reopened.calendar, written.calendar)
    assert reopened.snapshot_id == written.snapshot_id


def test_reopened_tables_still_satisfy_the_contracts(
    tmp_path, price_download, rf_download, calendar
):
    written = _write(tmp_path, price_download, rf_download, calendar)
    reopened = data.open_snapshot(written.path)
    window = price_download.request.coverage

    prices = data.validate_daily_prices(
        reopened.prices,
        calendar=reopened.calendar,
        window=window,
        expected_tickers=price_download.request.tickers,
    )
    rates = data.validate_daily_rf(reopened.risk_free, calendar=reopened.calendar, window=window)
    assert prices.snapshot_id == written.snapshot_id
    assert rates.snapshot_id == written.snapshot_id


def test_reopened_snapshot_preserves_contract_dtypes(
    tmp_path, price_download, rf_download, calendar
):
    written = _write(tmp_path, price_download, rf_download, calendar)
    reopened = data.open_snapshot(written.path)

    assert reopened.prices["session_date"].dtype == data.SESSION_DATE_DTYPE
    assert reopened.prices["raw_close"].dtype == "float64"
    assert reopened.calendar["session_date"].dtype == data.SESSION_DATE_DTYPE
    assert str(reopened.calendar["market_close"].dtype.tz) == "UTC"


# --- tampering ------------------------------------------------------------


def test_tampering_with_a_normalized_table_is_detected(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    target = snapshot.path / data.NORMALIZED_PRICES_PATH
    table = pd.read_parquet(target, engine="pyarrow")
    table.loc[0, "adjusted_close"] = 999.0
    table.to_parquet(target, engine="pyarrow", index=False, compression="snappy")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.hash_mismatch" in excinfo.value.rules
    assert "normalized/daily_prices.parquet" in str(excinfo.value)


def test_tampering_with_the_raw_payload_is_detected(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    (snapshot.path / data.RAW_RISK_FREE_PATH).write_bytes(b"replaced")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.hash_mismatch" in excinfo.value.rules


def test_editing_the_manifest_body_is_detected(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    path = snapshot.path / data.MANIFEST_PATH
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["validation"]["status"] = "accepted-by-hand"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.manifest_digest_mismatch" in excinfo.value.rules


def test_renaming_a_snapshot_directory_is_detected(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    renamed = tmp_path / "20261130T120000Z-deadbeefcafe"
    snapshot.path.rename(renamed)

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(renamed)
    assert "snapshot.snapshot_id_mismatch" in excinfo.value.rules


def test_a_removed_file_is_detected(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    (snapshot.path / data.NORMALIZED_RISK_FREE_PATH).unlink()

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert excinfo.value.rules == {"snapshot.missing_file"}


def test_a_missing_manifest_is_detected(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    (snapshot.path / data.MANIFEST_PATH).unlink()

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert excinfo.value.rules == {"snapshot.missing_manifest"}


# --- rejected snapshots are preserved ------------------------------------


def test_a_snapshot_failing_validation_is_written_and_recorded_as_rejected(
    tmp_path, provider_frame, rf_download, calendar, acquisition_request
):
    """Failures are preserved as evidence rather than discarded."""
    frame = provider_frame()
    frame.loc[pd.Timestamp("2009-12-29"), ("XLK", "Close")] = -1.0
    download = data.RawPriceDownload(
        frame=frame,
        request=acquisition_request,
        options=dict(data.YFINANCE_DOWNLOAD_OPTIONS),
        library="yfinance",
        library_version="0.2.66-mock",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )
    snapshot = _write(tmp_path, download, rf_download, calendar)

    assert snapshot.status == "rejected"
    violations = snapshot.manifest["validation"]["violations"]
    assert any("price_positive" in text for text in violations)
    assert any("XLK|2009-12-29" in text for text in violations)
    # The rejected inputs are still on disk and still verify.
    assert data.verify_snapshot(snapshot.path)["validation"]["status"] == "rejected"
    assert data.open_snapshot(snapshot.path).status == "rejected"


def test_declared_warmup_gaps_are_recorded_in_the_manifest(
    tmp_path, provider_frame, rf_download, calendar, acquisition_request
):
    frame = provider_frame(absent=[("XLE", "2009-12-22")])
    download = data.RawPriceDownload(
        frame=frame,
        request=acquisition_request,
        options=dict(data.YFINANCE_DOWNLOAD_OPTIONS),
        library="yfinance",
        library_version="0.2.66-mock",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )
    snapshot = _write(tmp_path, download, rf_download, calendar)

    assert snapshot.status == "accepted"
    gaps = snapshot.manifest["validation"]["declared_warmup_gaps"]
    assert gaps["prices"] == ["XLE|2009-12-22"]


# --- hashing --------------------------------------------------------------


def test_hash_helpers_are_sha256(tmp_path):
    # Independently known digest of the empty byte string.
    empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert data.sha256_bytes(b"") == empty
    target = tmp_path / "probe.bin"
    target.write_bytes(b"")
    assert data.sha256_file(target) == empty
    assert data.sha256_bytes(b"abc").startswith("ba7816bf8f01cfea")
