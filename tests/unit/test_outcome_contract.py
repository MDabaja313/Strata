"""Regression tests for Codex's remaining P2-3 blocker: the format 2 outcome contract.

At `08ff94c`, `_check_outcome_completeness` returned early for a missing outcome and
`Snapshot.status` fell back to `validation.status` for every format. Removing
`outcome` and `failure`, setting `validation.status` to accepted, and re-sealing the
manifest digest therefore produced a raw-only snapshot that verified and reported
itself accepted with no normalized data.

Every malformed manifest here is constructed independently and re-sealed, so each
failure is attributable to the outcome contract rather than an incidental checksum
error.
"""

from __future__ import annotations

import json

import pytest

from strata import data


def _acquire(root, request, frame, archive_bytes):
    return data.acquire_snapshot(
        root,
        request,
        downloader=lambda tickers, **kwargs: frame,
        opener=lambda url: archive_bytes,
    )


def _reseal(path, mutate) -> dict:
    """Apply ``mutate`` to a stored manifest and recompute its digest.

    Re-sealing is what makes these tests meaningful: every integrity layer except
    the outcome contract is left intact and self-consistent.
    """
    manifest_path = path / data.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(manifest)
    manifest["manifest_digest"] = data.manifest_digest(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


@pytest.fixture
def accepted(tmp_path, provider_frame, french_archive, acquisition_request):
    return _acquire(tmp_path / "accepted", acquisition_request, provider_frame(), french_archive())


@pytest.fixture
def rejected(tmp_path, provider_frame, french_archive, acquisition_request):
    """A raw-only rejected attempt: no normalized prices or RF were produced."""
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    return _acquire(tmp_path / "rejected", acquisition_request, broken, french_archive())


# --- valid format 2 manifests --------------------------------------------


def test_a_valid_accepted_snapshot_reopens(accepted):
    assert accepted.status == data.OUTCOME_ACCEPTED
    manifest = data.verify_snapshot(accepted.path, require_content_binding=True)
    assert manifest["outcome"] == data.OUTCOME_ACCEPTED

    reopened = data.open_snapshot(accepted.path)
    assert reopened.status == data.OUTCOME_ACCEPTED
    assert reopened.failure is None
    assert reopened.prices is not None
    assert reopened.risk_free is not None
    assert reopened.calendar is not None


def test_a_valid_rejected_snapshot_reopens(rejected):
    assert rejected.status == data.OUTCOME_REJECTED
    manifest = data.verify_snapshot(rejected.path)
    assert manifest["outcome"] == data.OUTCOME_REJECTED

    reopened = data.open_snapshot(rejected.path)
    assert reopened.status == data.OUTCOME_REJECTED
    assert reopened.failure["stage"] == data.STAGE_SOURCE_SCHEMA
    assert reopened.prices is None


def test_a_valid_manifest_only_rejected_attempt_still_reopens(tmp_path, acquisition_request):
    """The manifest-only allowance from P2-2 must survive the stricter contract."""

    def exploding(tickers, **kwargs):
        raise TimeoutError("provider did not respond")

    snapshot = data.acquire_snapshot(
        tmp_path, acquisition_request, downloader=exploding, opener=lambda url: b""
    )

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.manifest["files"] == {}
    assert data.verify_snapshot(snapshot.path)["outcome"] == data.OUTCOME_REJECTED
    assert data.open_snapshot(snapshot.path).status == data.OUTCOME_REJECTED


# --- malformed outcome declarations --------------------------------------


def test_a_missing_outcome_is_rejected(accepted):
    _reseal(accepted.path, lambda m: m.pop("outcome"))

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(accepted.path)
    assert excinfo.value.rules == {"snapshot.missing_outcome"}


def test_a_null_outcome_is_rejected(accepted):
    _reseal(accepted.path, lambda m: m.update(outcome=None))

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(accepted.path)
    assert excinfo.value.rules == {"snapshot.missing_outcome"}


@pytest.mark.parametrize(
    "value",
    ["", "   ", "ACCEPTED", "Accepted", "pending", "not_evaluated", "ok", 1, True, [], {}],
)
def test_an_empty_or_unrecognized_outcome_is_rejected(accepted, value):
    _reseal(accepted.path, lambda m: m.update(outcome=value))

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(accepted.path)
    assert excinfo.value.rules == {"snapshot.invalid_outcome"}


def test_a_malformed_outcome_is_rejected_on_reopening_too(accepted):
    _reseal(accepted.path, lambda m: m.update(outcome="pending"))

    with pytest.raises(data.DataContractError) as excinfo:
        data.open_snapshot(accepted.path)
    assert excinfo.value.rules == {"snapshot.invalid_outcome"}


def test_a_malformed_outcome_fails_on_the_contract_not_on_checksums(rejected):
    """The digest is re-sealed, so nothing else can be the cause."""
    _reseal(rejected.path, lambda m: m.pop("outcome"))

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(rejected.path)
    assert excinfo.value.rules == {"snapshot.missing_outcome"}
    assert "manifest_digest_mismatch" not in str(excinfo.value)
    assert "hash_mismatch" not in str(excinfo.value)


# --- the exact bypass Codex reported -------------------------------------


def test_a_raw_only_rejected_attempt_cannot_become_accepted(rejected):
    """Remove outcome and failure, claim validation passed, re-seal the digest."""
    assert data.NORMALIZED_PRICES_PATH not in rejected.manifest["files"]
    assert data.NORMALIZED_RISK_FREE_PATH not in rejected.manifest["files"]

    def forge(manifest):
        del manifest["outcome"]
        del manifest["failure"]
        manifest["validation"]["status"] = data.OUTCOME_ACCEPTED

    _reseal(rejected.path, forge)

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(rejected.path)
    assert excinfo.value.rules == {"snapshot.missing_outcome"}

    with pytest.raises(data.DataContractError) as excinfo:
        data.open_snapshot(rejected.path)
    assert excinfo.value.rules == {"snapshot.missing_outcome"}


def test_relabelling_the_outcome_accepted_still_fails_completeness(rejected):
    """Declaring the outcome honestly does not help either: completeness still bites."""

    def forge(manifest):
        manifest["outcome"] = data.OUTCOME_ACCEPTED
        manifest["failure"] = None
        manifest["validation"]["status"] = data.OUTCOME_ACCEPTED

    _reseal(rejected.path, forge)

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(rejected.path)
    assert "snapshot.incomplete_accepted" in excinfo.value.rules


def test_status_never_falls_back_to_validation_for_format_2(rejected):
    """Format 2 reads `outcome`; `validation.status` cannot speak for it."""
    _reseal(rejected.path, lambda m: m["validation"].update(status=data.OUTCOME_ACCEPTED))

    manifest = json.loads((rejected.path / data.MANIFEST_PATH).read_text(encoding="utf-8"))
    assert manifest["validation"]["status"] == data.OUTCOME_ACCEPTED
    assert manifest["outcome"] == data.OUTCOME_REJECTED

    # A reopened format 2 snapshot reports its declared outcome, not the validation
    # block, so a rewritten validation status cannot make it look accepted.
    assert data.open_snapshot(rejected.path).status == data.OUTCOME_REJECTED
    snapshot = data.Snapshot(
        path=rejected.path, manifest=manifest, prices=None, risk_free=None, calendar=None
    )
    assert snapshot.status == data.OUTCOME_REJECTED


def test_format_1_status_still_reads_validation(tmp_path, accepted):
    """The fallback is retained exactly where it belongs: format 1 only."""
    legacy = _legacy_snapshot(tmp_path / "legacy", accepted)
    manifest = json.loads((legacy / data.MANIFEST_PATH).read_text(encoding="utf-8"))
    snapshot = data.Snapshot(
        path=legacy, manifest=manifest, prices=None, risk_free=None, calendar=None
    )
    assert "outcome" not in manifest
    assert snapshot.status == manifest["validation"]["status"]


# --- format 1 backward compatibility -------------------------------------


def _legacy_snapshot(root, snapshot):
    """Rewrite a snapshot in the format 1 layout, which has no `outcome` field."""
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


def test_a_legacy_snapshot_without_an_outcome_still_verifies(tmp_path, accepted):
    """Format 1 predates `outcome`; the stricter contract must not break it."""
    legacy = _legacy_snapshot(tmp_path / "legacy", accepted)
    manifest = data.verify_snapshot(legacy)

    assert data.snapshot_format(manifest) == 1
    assert "outcome" not in manifest
    # Format 1 is the one place the validation.status fallback still applies.
    assert data.open_snapshot(legacy, revalidate=False).status == data.OUTCOME_ACCEPTED


def test_a_legacy_snapshot_is_still_hash_checked(tmp_path, accepted):
    legacy = _legacy_snapshot(tmp_path / "legacy", accepted)
    (legacy / data.RAW_RISK_FREE_PATH).write_bytes(b"tampered")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(legacy)
    assert "snapshot.hash_mismatch" in excinfo.value.rules


def test_a_legacy_snapshot_is_not_subject_to_the_format_2_outcome_contract(tmp_path, accepted):
    legacy = _legacy_snapshot(tmp_path / "legacy", accepted)
    manifest = data.verify_snapshot(legacy)
    assert "snapshot.missing_outcome" not in str(manifest)
    # And it is still rejectable when content binding is demanded.
    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(legacy, require_content_binding=True)
    assert excinfo.value.rules == {"snapshot.legacy_format"}


def test_the_writer_always_declares_an_outcome(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """Both writer paths emit an explicit outcome, so format 2 is never ambiguous."""
    ok = _acquire(tmp_path / "ok", acquisition_request, provider_frame(), french_archive())
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    bad = _acquire(tmp_path / "bad", acquisition_request, broken, french_archive())

    for snapshot, expected in ((ok, data.OUTCOME_ACCEPTED), (bad, data.OUTCOME_REJECTED)):
        manifest = json.loads((snapshot.path / data.MANIFEST_PATH).read_text(encoding="utf-8"))
        assert manifest["outcome"] == expected
        assert manifest["snapshot_format"] == data.SNAPSHOT_FORMAT_VERSION
        assert data.verify_snapshot(snapshot.path)["outcome"] == expected
