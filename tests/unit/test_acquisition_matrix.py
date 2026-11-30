"""STR-004 acquisition outcome matrix (Codex second-review findings P2-1 to P2-4).

An explicit matrix over every acquisition outcome, asserting each failure occurs for
its intended reason rather than through an incidental exception. All offline.

| # | Case                                          | Covered by                   |
|---|-----------------------------------------------|------------------------------|
| 1 | successful fully validated acquisition        | `test_case_01_*`             |
| 2 | rejected price-schema input                   | `test_case_02_*`             |
| 3 | rejected malformed RF numeric input           | `test_case_03_*`             |
| 4 | rejected invalid encoding                     | `test_case_04_*`             |
| 5 | rejected transport timeout without payload    | `test_case_05_*`             |
| 6 | rejected empty provider response              | `test_case_06_*`             |
| 7 | raw-only input presented as accepted          | `test_case_07_*`             |
| 8 | partial normalized data presented as accepted | `test_case_08_*`             |
| 9 | tampered embedded snapshot IDs                | `test_case_09_*`             |
|10 | identity/checksum manipulation (regression)   | `test_snapshot_identity.py`  |
"""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from strata import data

MEMBER = "F-F_Research_Data_Factors_daily.CSV"


def _acquire(root, request, frame, archive_bytes):
    return data.acquire_snapshot(
        root,
        request,
        downloader=lambda tickers, **kwargs: frame,
        opener=lambda url: archive_bytes,
    )


def _zip_member(payload: bytes | str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(MEMBER, payload)
    return buffer.getvalue()


def _rewrite_manifest(path, mutate) -> None:
    """Apply ``mutate`` to a stored manifest and re-seal its digest."""
    manifest_path = path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(manifest)
    manifest["manifest_digest"] = data.manifest_digest(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


# --- 1. successful fully validated acquisition ---------------------------


def test_case_01_accepted_acquisition_is_complete_and_validated(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())

    assert snapshot.status == data.OUTCOME_ACCEPTED
    assert snapshot.failure is None
    assert snapshot.manifest["validation"]["status"] == data.OUTCOME_ACCEPTED
    assert set(snapshot.manifest["files"]) == set(data._SNAPSHOT_FILES)
    assert snapshot.prices is not None and len(snapshot.prices) == 90
    assert snapshot.risk_free is not None and len(snapshot.risk_free) == 9
    assert snapshot.calendar is not None

    data.verify_snapshot(snapshot.path, require_content_binding=True)
    reopened = data.open_snapshot(snapshot.path)
    assert reopened.status == data.OUTCOME_ACCEPTED
    pd.testing.assert_frame_equal(reopened.prices, snapshot.prices)


# --- 2. rejected price-schema input --------------------------------------


def test_case_02_price_schema_failure_is_rejected_with_evidence(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_SOURCE_SCHEMA
    assert snapshot.failure["rules"] == ["provider_prices.unexpected_schema"]
    assert snapshot.failure["keys"] == ["XLF|Adj Close"]
    assert (snapshot.path / data.RAW_PRICES_PATH).is_file()
    assert (snapshot.path / data.RAW_RISK_FREE_PATH).is_file()
    assert snapshot.prices is None
    data.verify_snapshot(snapshot.path)


# --- 3. rejected malformed RF numeric input ------------------------------


def test_case_03_nonnumeric_rf_value_is_rejected_with_evidence(
    tmp_path, provider_frame, acquisition_request
):
    """P2-1: this raised a bare ValueError at 4821a28 and discarded the payloads."""
    malformed = _zip_member(
        "preamble\n\n,Mkt-RF,SMB,HML,RF\n"
        "20091222,  0.52, -0.11,  0.07, 0.001\n"
        "20091223,  0.23,  0.05, -0.02, n/a\n"
    )
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), malformed)

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_SOURCE_SCHEMA
    assert snapshot.failure["category"] == "DataContractError"
    assert snapshot.failure["rules"] == ["provider_rf.nonnumeric_value"]
    assert snapshot.failure["keys"] == ["20091223"]
    # Original payload preserved verbatim, nothing coerced or dropped.
    assert (snapshot.path / data.RAW_RISK_FREE_PATH).read_bytes() == malformed
    assert snapshot.risk_free is None
    data.verify_snapshot(snapshot.path)


def test_case_03b_nonnumeric_rf_value_raises_a_named_rule_directly():
    download = data.RawRiskFreeDownload(
        content=_zip_member(",Mkt-RF,SMB,HML,RF\n20091222,  0.52, -0.11,  0.07, oops\n"),
        url=data.RF_SOURCE_URL,
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.normalize_risk_free(download, snapshot_id="probe")
    assert excinfo.value.rules == {"provider_rf.nonnumeric_value"}
    assert "'oops'" in str(excinfo.value)


# --- 4. rejected invalid encoding ----------------------------------------


def test_case_04_invalid_encoding_is_rejected_with_evidence(
    tmp_path, provider_frame, acquisition_request
):
    """P2-1: a UnicodeDecodeError also discarded the payloads at 4821a28."""
    undecodable = _zip_member(b",Mkt-RF,SMB,HML,RF\n20091222, 0.5, 0.1, 0.0, \xff\xfe\n")
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), undecodable)

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_SOURCE_SCHEMA
    assert snapshot.failure["rules"] == ["provider_rf.unreadable_encoding"]
    assert (snapshot.path / data.RAW_RISK_FREE_PATH).read_bytes() == undecodable
    assert snapshot.risk_free is None
    data.verify_snapshot(snapshot.path)


def test_case_04b_invalid_encoding_is_never_decoded_with_replacements():
    download = data.RawRiskFreeDownload(
        content=_zip_member(b",Mkt-RF,SMB,HML,RF\n20091222, 0.5, 0.1, 0.0, \xff\xfe\n"),
        url=data.RF_SOURCE_URL,
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.normalize_risk_free(download, snapshot_id="probe")
    assert excinfo.value.rules == {"provider_rf.unreadable_encoding"}


# --- 5. rejected transport timeout without payload -----------------------


def test_case_05_transport_timeout_produces_a_manifest_only_attempt(tmp_path, acquisition_request):
    """P2-2: this manifest-only attempt could not be verified at 4821a28."""

    def exploding(tickers, **kwargs):
        raise TimeoutError("provider did not respond")

    snapshot = data.acquire_snapshot(
        tmp_path, acquisition_request, downloader=exploding, opener=lambda url: b""
    )

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_ACQUISITION
    assert snapshot.failure["category"] == "TimeoutError"
    assert "did not respond" in snapshot.failure["message"]
    assert snapshot.manifest["files"] == {}

    # Identity, integrity, provenance, and failure record all verify.
    manifest = data.verify_snapshot(snapshot.path)
    assert manifest["snapshot_id"] == snapshot.snapshot_id
    assert manifest["coverage"]["requested"]["tickers"] == list(acquisition_request.tickers)
    assert manifest["calendar"]["name"] == "XNYS"

    reopened = data.open_snapshot(snapshot.path)
    assert reopened.status == data.OUTCOME_REJECTED
    assert reopened.prices is None
    assert reopened.risk_free is None
    assert reopened.calendar is None
    assert reopened.failure["category"] == "TimeoutError"


def test_case_05b_a_manifest_only_attempt_still_detects_manifest_edits(
    tmp_path, acquisition_request
):
    def exploding(tickers, **kwargs):
        raise TimeoutError("provider did not respond")

    snapshot = data.acquire_snapshot(
        tmp_path, acquisition_request, downloader=exploding, opener=lambda url: b""
    )
    manifest_path = snapshot.path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["failure"]["message"] = "nothing went wrong"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.manifest_digest_mismatch" in excinfo.value.rules


# --- 6. rejected empty provider response ---------------------------------


def test_case_06_empty_provider_response_produces_a_verifiable_attempt(
    tmp_path, french_archive, acquisition_request
):
    snapshot = _acquire(tmp_path, acquisition_request, pd.DataFrame(), french_archive())

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_ACQUISITION
    assert snapshot.failure["rules"] == ["provider_prices.empty_response"]
    assert snapshot.manifest["files"] == {}
    assert snapshot.manifest["sources"]["prices"] is None

    data.verify_snapshot(snapshot.path)
    assert data.open_snapshot(snapshot.path).status == data.OUTCOME_REJECTED


def test_case_06b_an_accepted_manifest_may_never_be_file_less(
    tmp_path, french_archive, acquisition_request
):
    """The manifest-only allowance is strictly limited to rejected attempts."""
    snapshot = _acquire(tmp_path, acquisition_request, pd.DataFrame(), french_archive())
    _rewrite_manifest(snapshot.path, lambda m: m.update(outcome=data.OUTCOME_ACCEPTED))

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.missing_file_record" in excinfo.value.rules


# --- 7. raw-only input presented as accepted -----------------------------


def test_case_07_raw_only_inputs_cannot_be_written_as_accepted(
    tmp_path, price_download, rf_download, acquisition_request
):
    """P2-3: write_snapshot marked this accepted at 4821a28."""
    with pytest.raises(data.DataContractError) as excinfo:
        data.write_snapshot(
            tmp_path,
            request=acquisition_request,
            prices_download=price_download,
            rf_download=rf_download,
        )
    assert excinfo.value.rules == {"snapshot.incomplete_accepted"}
    assert set(excinfo.value.violations[0].keys) == {
        "normalized_prices",
        "normalized_risk_free",
        "calendar",
    }
    # Nothing was published, and no staging directory was left behind.
    assert list(tmp_path.iterdir()) == []


def test_case_07b_a_raw_only_attempt_relabelled_accepted_is_rejected_on_reopening(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())
    assert snapshot.status == data.OUTCOME_REJECTED

    # Re-seal the manifest as if the attempt had succeeded.
    def relabel(manifest):
        manifest["outcome"] = data.OUTCOME_ACCEPTED
        manifest["failure"] = None
        manifest["validation"]["status"] = data.OUTCOME_ACCEPTED

    _rewrite_manifest(snapshot.path, relabel)

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.incomplete_accepted" in excinfo.value.rules
    with pytest.raises(data.DataContractError):
        data.open_snapshot(snapshot.path)


def test_case_07c_accepted_cannot_claim_not_evaluated_validation(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())
    _rewrite_manifest(
        snapshot.path,
        lambda m: m.update(outcome=data.OUTCOME_ACCEPTED, failure=None),
    )

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.incomplete_accepted" in excinfo.value.rules
    assert data.VALIDATION_NOT_EVALUATED in str(excinfo.value)


# --- 8. partial normalized data presented as accepted --------------------


def test_case_08_partial_normalized_data_cannot_be_written_as_accepted(
    tmp_path, price_download, rf_download, calendar, acquisition_request
):
    normalized = data.drop_provider_absent_sessions(
        data.normalize_prices(price_download, snapshot_id="pending")
    )
    with pytest.raises(data.DataContractError) as excinfo:
        data.write_snapshot(
            tmp_path,
            request=acquisition_request,
            prices_download=price_download,
            rf_download=rf_download,
            calendar=calendar,
            normalized_prices=normalized,
        )
    assert excinfo.value.rules == {"snapshot.incomplete_accepted"}
    assert excinfo.value.violations[0].keys == ("normalized_risk_free",)
    assert list(tmp_path.iterdir()) == []


def test_case_08b_an_accepted_snapshot_missing_a_dataset_is_rejected_on_reopening(
    tmp_path, price_download, rf_download, calendar
):
    normalized = data.drop_provider_absent_sessions(
        data.normalize_prices(price_download, snapshot_id="pending")
    )
    parse = data.normalize_risk_free(rf_download, snapshot_id="pending")
    rates = data.restrict_sessions(parse.table, price_download.request.coverage)
    snapshot = data.write_snapshot(
        tmp_path,
        request=price_download.request,
        prices_download=price_download,
        rf_download=rf_download,
        calendar=calendar,
        normalized_prices=normalized,
        normalized_risk_free=rates,
    )

    # Remove a dataset and its record, re-sealing the manifest.
    (snapshot.path / data.NORMALIZED_RISK_FREE_PATH).unlink()
    _rewrite_manifest(snapshot.path, lambda m: m["files"].pop(data.NORMALIZED_RISK_FREE_PATH))

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.incomplete_accepted" in excinfo.value.rules
    assert data.NORMALIZED_RISK_FREE_PATH in str(excinfo.value)


def test_case_08c_a_declared_failure_still_permits_incomplete_inputs(
    tmp_path, price_download, rf_download, acquisition_request
):
    """Rejected attempts may legitimately be incomplete when the failure is explicit."""
    snapshot = data.write_snapshot(
        tmp_path,
        request=acquisition_request,
        prices_download=price_download,
        rf_download=rf_download,
        failure={
            "stage": data.STAGE_SOURCE_SCHEMA,
            "category": "DataContractError",
            "message": "declared for test",
            "rules": ["provider_rf.unexpected_schema"],
            "keys": [],
        },
    )
    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.prices is None
    data.verify_snapshot(snapshot.path)


# --- 9. tampered embedded snapshot IDs -----------------------------------


def _retag_embedded_id(path, name, value):
    target = path / name
    table = pd.read_parquet(target, engine="pyarrow")
    table["snapshot_id"] = pd.Series([value] * len(table), dtype=object)
    table.to_parquet(target, engine="pyarrow", index=False, compression="snappy")
    return target


def test_case_09_altering_an_embedded_id_is_detected(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())
    _retag_embedded_id(snapshot.path, data.NORMALIZED_PRICES_PATH, "forged-id")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.hash_mismatch" in excinfo.value.rules


def test_case_09b_altering_an_embedded_id_and_its_checksum_is_detected(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())
    target = _retag_embedded_id(snapshot.path, data.NORMALIZED_PRICES_PATH, "forged-id")

    manifest_path = snapshot.path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][data.NORMALIZED_PRICES_PATH] = {
        "sha256": data.sha256_file(target),
        "bytes": target.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.manifest_digest_mismatch" in excinfo.value.rules


def test_case_09c_altering_an_embedded_id_and_resealing_the_manifest_is_detected(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """P2-4: content digests exclude snapshot_id, so this passed at 4821a28."""
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())
    target = _retag_embedded_id(snapshot.path, data.NORMALIZED_PRICES_PATH, "forged-id")
    _rewrite_manifest(
        snapshot.path,
        lambda m: m["files"].update(
            {
                data.NORMALIZED_PRICES_PATH: {
                    "sha256": data.sha256_file(target),
                    "bytes": target.stat().st_size,
                }
            }
        ),
    )

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.embedded_snapshot_id_mismatch" in excinfo.value.rules
    assert "forged-id" in str(excinfo.value)
    with pytest.raises(data.DataContractError):
        data.open_snapshot(snapshot.path)


def test_case_09d_a_mixed_embedded_id_is_detected(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """Re-tagging only some rows must fail too, not just a wholesale replacement."""
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())
    target = snapshot.path / data.NORMALIZED_RISK_FREE_PATH
    table = pd.read_parquet(target, engine="pyarrow")
    ids = table["snapshot_id"].tolist()
    ids[0] = "forged-id"
    table["snapshot_id"] = pd.Series(ids, dtype=object)
    table.to_parquet(target, engine="pyarrow", index=False, compression="snappy")
    _rewrite_manifest(
        snapshot.path,
        lambda m: m["files"].update(
            {
                data.NORMALIZED_RISK_FREE_PATH: {
                    "sha256": data.sha256_file(target),
                    "bytes": target.stat().st_size,
                }
            }
        ),
    )

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.embedded_snapshot_id_mismatch" in excinfo.value.rules


def test_case_09e_correct_embedded_ids_reopen_successfully(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())

    assert set(snapshot.prices["snapshot_id"].unique()) == {snapshot.snapshot_id}
    assert set(snapshot.risk_free["snapshot_id"].unique()) == {snapshot.snapshot_id}
    reopened = data.open_snapshot(snapshot.path, require_content_binding=True)
    assert set(reopened.prices["snapshot_id"].unique()) == {snapshot.snapshot_id}
    assert set(reopened.risk_free["snapshot_id"].unique()) == {snapshot.snapshot_id}


def test_case_09f_embedded_id_checking_did_not_reintroduce_a_collision(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """The non-circular hashing design is preserved: contents still drive identity."""
    altered = provider_frame()
    altered.loc[pd.Timestamp("2009-12-30"), ("XLP", "Adj Close")] = 77.25

    first = _acquire(tmp_path / "a", acquisition_request, provider_frame(), french_archive())
    second = _acquire(tmp_path / "b", acquisition_request, altered, french_archive())

    assert first.snapshot_id != second.snapshot_id
    assert data.NORMALIZED_PRICES_PATH not in first.manifest["identity"]["content_digests"]
    assert "normalized_prices" in first.manifest["identity"]["content_digests"]


# --- interruption signals -------------------------------------------------


def test_keyboard_interrupt_is_not_recorded_as_a_provider_failure(tmp_path, acquisition_request):
    """P2-1: interruption must propagate, never be swallowed into a manifest."""

    def interrupted(tickers, **kwargs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        data.acquire_snapshot(
            tmp_path, acquisition_request, downloader=interrupted, opener=lambda url: b""
        )
    assert list(tmp_path.iterdir()) == []


def test_system_exit_is_not_recorded_as_a_provider_failure(tmp_path, acquisition_request):
    def exiting(tickers, **kwargs):
        raise SystemExit(2)

    with pytest.raises(SystemExit):
        data.acquire_snapshot(
            tmp_path, acquisition_request, downloader=exiting, opener=lambda url: b""
        )
    assert list(tmp_path.iterdir()) == []


def test_interruption_during_normalization_also_propagates(
    tmp_path, provider_frame, french_archive, acquisition_request, monkeypatch
):
    def interrupting(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(data, "normalize_prices", interrupting)
    with pytest.raises(KeyboardInterrupt):
        _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())
    assert list(tmp_path.iterdir()) == []
