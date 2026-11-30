"""Regression tests for Codex's STR-004 finding 1: snapshot identity and manifest integrity.

Each test here fails against the reviewed commit `d5e88d9`, where the snapshot ID was
derived before file hashes existed and the manifest digest excluded the file records.
All offline; provider payloads are mocked.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from strata import data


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


def _reframe(download: data.RawPriceDownload, frame: pd.DataFrame) -> data.RawPriceDownload:
    return data.RawPriceDownload(
        frame=frame,
        request=download.request,
        options=download.options,
        library=download.library,
        library_version=download.library_version,
        retrieved_at=download.retrieved_at,
    )


# --- identity binds payload contents -------------------------------------


def test_different_raw_payloads_produce_different_identities(
    tmp_path, price_download, rf_download, calendar
):
    first = _write(tmp_path / "a", price_download, rf_download, calendar)

    altered = price_download.frame.copy()
    # Change a field the contract tables never read, so only the RAW payload differs.
    altered.loc[pd.Timestamp("2009-12-29"), ("XLK", "Volume")] = 42.0
    second = _write(tmp_path / "b", _reframe(price_download, altered), rf_download, calendar)

    assert first.snapshot_id != second.snapshot_id
    assert (
        first.manifest["identity"]["content_digests"]["raw_prices"]
        != second.manifest["identity"]["content_digests"]["raw_prices"]
    )


def test_different_risk_free_payloads_produce_different_identities(
    tmp_path, price_download, rf_download, french_archive, calendar
):
    first = _write(tmp_path / "a", price_download, rf_download, calendar)
    other = data.RawRiskFreeDownload(
        content=french_archive("ff_daily_factors_sentinel.csv"),
        url=rf_download.url,
        retrieved_at=rf_download.retrieved_at,
    )
    second = _write(tmp_path / "b", price_download, other, calendar)

    assert first.snapshot_id != second.snapshot_id


def test_different_normalized_payloads_produce_different_identities(
    tmp_path, price_download, rf_download, calendar
):
    first = _write(tmp_path / "a", price_download, rf_download, calendar)

    altered = price_download.frame.copy()
    altered.loc[pd.Timestamp("2009-12-29"), ("XLK", "Adj Close")] = 99.5
    second = _write(tmp_path / "b", _reframe(price_download, altered), rf_download, calendar)

    assert first.snapshot_id != second.snapshot_id
    assert (
        first.manifest["identity"]["content_digests"]["normalized_prices"]
        != second.manifest["identity"]["content_digests"]["normalized_prices"]
    )


def test_same_retrieval_metadata_with_different_contents_stays_distinguishable(
    tmp_path, price_download, rf_download, calendar
):
    """The reviewed scheme gave these two identical IDs."""
    altered = price_download.frame.copy()
    altered.loc[pd.Timestamp("2009-12-30"), ("XLP", "Adj Close")] = 77.25
    other = _reframe(price_download, altered)

    assert other.retrieved_at == price_download.retrieved_at
    assert other.options == price_download.options
    assert other.library_version == price_download.library_version

    first = _write(tmp_path / "a", price_download, rf_download, calendar)
    second = _write(tmp_path / "b", other, rf_download, calendar)

    # Same timestamp prefix, different identity suffix.
    assert first.snapshot_id.split("-")[0] == second.snapshot_id.split("-")[0]
    assert first.snapshot_id != second.snapshot_id


def test_identical_content_and_metadata_is_refused_rather_than_duplicated(
    tmp_path, price_download, rf_download, calendar
):
    first = _write(tmp_path, price_download, rf_download, calendar)
    with pytest.raises(data.DataContractError) as excinfo:
        _write(tmp_path, price_download, rf_download, calendar)
    assert excinfo.value.rules == {"snapshot.never_overwrite"}
    # The first vintage is untouched.
    assert data.verify_snapshot(first.path)["snapshot_id"] == first.snapshot_id


# --- tamper detection -----------------------------------------------------


def test_modifying_a_payload_without_updating_checksums_is_detected(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    target = snapshot.path / data.NORMALIZED_PRICES_PATH
    table = pd.read_parquet(target, engine="pyarrow")
    table.loc[0, "adjusted_close"] = 1234.5
    table.to_parquet(target, engine="pyarrow", index=False, compression="snappy")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.hash_mismatch" in excinfo.value.rules


def test_modifying_a_payload_and_its_checksum_still_invalidates_the_identity(
    tmp_path, price_download, rf_download, calendar
):
    """Codex's exact scenario: update the checksum record and the snapshot still fails."""
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    target = snapshot.path / data.NORMALIZED_PRICES_PATH
    table = pd.read_parquet(target, engine="pyarrow")
    table.loc[0, "adjusted_close"] = 1234.5
    table.to_parquet(target, engine="pyarrow", index=False, compression="snappy")

    manifest_path = snapshot.path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][data.NORMALIZED_PRICES_PATH] = {
        "sha256": data.sha256_file(target),
        "bytes": target.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    # The stale manifest digest catches the edited checksum record.
    assert "snapshot.manifest_digest_mismatch" in excinfo.value.rules


def test_rewriting_the_manifest_digest_too_still_invalidates_the_identity(
    tmp_path, price_download, rf_download, calendar
):
    """Even a fully self-consistent manifest cannot re-bind modified contents."""
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    target = snapshot.path / data.NORMALIZED_PRICES_PATH
    table = pd.read_parquet(target, engine="pyarrow")
    table.loc[0, "adjusted_close"] = 1234.5
    table.to_parquet(target, engine="pyarrow", index=False, compression="snappy")

    manifest_path = snapshot.path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][data.NORMALIZED_PRICES_PATH] = {
        "sha256": data.sha256_file(target),
        "bytes": target.stat().st_size,
    }
    manifest["manifest_digest"] = data.manifest_digest(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    # The stored payload no longer matches its recorded content digest, and the
    # identity in the directory name is no longer derivable from the contents.
    assert "snapshot.content_digest_mismatch" in excinfo.value.rules


def test_manipulating_a_recorded_checksum_invalidates_manifest_verification(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    manifest_path = snapshot.path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][data.RAW_RISK_FREE_PATH]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.manifest_digest_mismatch" in excinfo.value.rules


def test_manipulating_a_recorded_size_invalidates_manifest_verification(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    manifest_path = snapshot.path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][data.RAW_RISK_FREE_PATH]["bytes"] = 1
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.manifest_digest_mismatch" in excinfo.value.rules


def test_a_truncated_payload_is_detected_by_size_as_well_as_hash(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    (snapshot.path / data.RAW_RISK_FREE_PATH).write_bytes(b"")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert {"snapshot.hash_mismatch", "snapshot.size_mismatch"} <= excinfo.value.rules


def test_identity_is_derivable_from_the_stored_manifest(
    tmp_path, price_download, rf_download, calendar
):
    """Verification recomputes the identity rather than trusting the stored string."""
    snapshot = _write(tmp_path, price_download, rf_download, calendar)
    manifest = data.verify_snapshot(snapshot.path)
    identity = manifest["identity"]

    assert identity["content_digest"] == data._canonical_digest(dict(identity["content_digests"]))
    rebuilt, rebuilt_identity, rebuilt_content = data.build_snapshot_identity(
        retrieved_at=pd.Timestamp(identity["retrieved_at"]),
        provenance=data._provenance_from_manifest(manifest),
        content_digests=identity["content_digests"],
    )
    assert rebuilt == snapshot.snapshot_id
    assert rebuilt_identity == identity["identity_digest"]
    assert rebuilt_content == identity["content_digest"]


def test_staging_directories_are_not_left_behind(tmp_path, price_download, rf_download, calendar):
    _write(tmp_path, price_download, rf_download, calendar)
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".staging-")]
    assert leftovers == []


# --- legacy format 1 ------------------------------------------------------


def _legacy_snapshot(root, snapshot):
    """Rewrite an accepted snapshot in the format 1 layout, as d5e88d9 wrote it."""
    manifest = json.loads((snapshot.path / data.MANIFEST_PATH).read_text(encoding="utf-8"))
    body = {
        key: value
        for key, value in manifest.items()
        if key
        not in {
            "snapshot_id",
            "manifest_digest",
            "files",
            "snapshot_format",
            "identity",
            "outcome",
            "failure",
        }
    }
    legacy_id = "20261130T120000Z-f28cef0a3b56"
    target = root / legacy_id
    target.mkdir(parents=True)
    for name in manifest["files"]:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((snapshot.path / name).read_bytes())
    legacy = dict(body)
    legacy["snapshot_id"] = legacy_id
    legacy["manifest_digest"] = data._canonical_digest(body)
    legacy["files"] = {
        name: {
            "sha256": data.sha256_file(target / name),
            "bytes": (target / name).stat().st_size,
        }
        for name in manifest["files"]
    }
    (target / data.MANIFEST_PATH).write_text(
        json.dumps(legacy, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def test_a_legacy_snapshot_remains_identifiable_and_verifiable(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path / "new", price_download, rf_download, calendar)
    legacy = _legacy_snapshot(tmp_path / "legacy", snapshot)

    manifest = data.verify_snapshot(legacy)
    assert data.snapshot_format(manifest) == 1
    assert manifest["snapshot_id"] == "20261130T120000Z-f28cef0a3b56"
    # It reopens, and its status comes from the legacy validation block.
    reopened = data.open_snapshot(legacy, revalidate=False)
    assert reopened.status == "accepted"


def test_a_legacy_snapshot_is_still_hash_checked(tmp_path, price_download, rf_download, calendar):
    snapshot = _write(tmp_path / "new", price_download, rf_download, calendar)
    legacy = _legacy_snapshot(tmp_path / "legacy", snapshot)
    (legacy / data.RAW_RISK_FREE_PATH).write_bytes(b"tampered")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(legacy)
    assert "snapshot.hash_mismatch" in excinfo.value.rules


def test_a_legacy_snapshot_can_be_rejected_when_content_binding_is_required(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path / "new", price_download, rf_download, calendar)
    legacy = _legacy_snapshot(tmp_path / "legacy", snapshot)

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(legacy, require_content_binding=True)
    assert excinfo.value.rules == {"snapshot.legacy_format"}


def test_verification_never_rewrites_a_legacy_snapshot(
    tmp_path, price_download, rf_download, calendar
):
    snapshot = _write(tmp_path / "new", price_download, rf_download, calendar)
    legacy = _legacy_snapshot(tmp_path / "legacy", snapshot)
    before = {
        path.relative_to(legacy).as_posix(): path.read_bytes()
        for path in sorted(legacy.rglob("*"))
        if path.is_file()
    }

    data.verify_snapshot(legacy)

    after = {
        path.relative_to(legacy).as_posix(): path.read_bytes()
        for path in sorted(legacy.rglob("*"))
        if path.is_file()
    }
    assert after == before
