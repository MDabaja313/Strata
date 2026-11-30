"""Regression tests for Codex's STR-004 finding 2: rejected acquisition evidence.

Each test here fails against the reviewed commit `d5e88d9`, where normalization ran
before anything was preserved, so a provider schema failure raised and discarded the
downloaded response. All offline; the provider transport is injected.
"""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from strata import data


def _acquire(root, request, frame, archive_bytes):
    return data.acquire_snapshot(
        root,
        request,
        downloader=lambda tickers, **kwargs: frame,
        opener=lambda url: archive_bytes,
    )


# --- schema failures preserve evidence -----------------------------------


def test_missing_xlf_adj_close_produces_a_rejected_record_with_evidence(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """Codex's exact reproduction: the attempt is frozen, not discarded."""
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])

    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())

    assert snapshot.status == data.OUTCOME_REJECTED
    failure = snapshot.failure
    assert failure is not None
    assert failure["stage"] == data.STAGE_SOURCE_SCHEMA
    assert failure["category"] == "DataContractError"
    assert failure["rules"] == ["provider_prices.unexpected_schema"]
    assert failure["keys"] == ["XLF|Adj Close"]

    # The provider response and the source bytes were preserved before parsing.
    assert (snapshot.path / data.RAW_PRICES_PATH).is_file()
    assert (snapshot.path / data.RAW_RISK_FREE_PATH).is_file()
    assert (snapshot.path / data.RAW_RISK_FREE_PATH).read_bytes() == french_archive()
    raw = pd.read_parquet(snapshot.path / data.RAW_PRICES_PATH, engine="pyarrow")
    assert "XLB|Adj Close" in raw.columns
    assert "XLF|Close" in raw.columns
    assert "XLF|Adj Close" not in raw.columns  # the defect itself is preserved


def test_no_normalized_table_is_fabricated_for_a_schema_failure(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])

    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())

    assert snapshot.prices is None
    assert snapshot.risk_free is None
    assert not (snapshot.path / data.NORMALIZED_PRICES_PATH).exists()
    assert not (snapshot.path / data.NORMALIZED_RISK_FREE_PATH).exists()
    assert data.NORMALIZED_PRICES_PATH not in snapshot.manifest["files"]
    assert snapshot.manifest["validation"]["status"] == data.VALIDATION_NOT_EVALUATED
    assert snapshot.manifest["coverage"]["prices"] is None


def test_malformed_risk_free_input_produces_a_rejected_record_with_raw_evidence(
    tmp_path, provider_frame, acquisition_request
):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "F-F_Research_Data_Factors_daily.CSV",
            "preamble\n\n,Mkt-RF,SMB,HML\n20091222,  0.52, -0.11,  0.07\n",
        )
    malformed = buffer.getvalue()

    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), malformed)

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_SOURCE_SCHEMA
    assert snapshot.failure["rules"] == ["provider_rf.unexpected_schema"]
    # The malformed archive is preserved verbatim for inspection.
    assert (snapshot.path / data.RAW_RISK_FREE_PATH).read_bytes() == malformed
    assert snapshot.risk_free is None


def test_an_unreadable_risk_free_archive_still_preserves_its_bytes(
    tmp_path, provider_frame, acquisition_request
):
    """The fetch no longer probes the archive, so even non-zip bytes survive."""
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), b"not a zip at all")

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["rules"] == ["provider_rf.unreadable_archive"]
    assert (snapshot.path / data.RAW_RISK_FREE_PATH).read_bytes() == b"not a zip at all"


def test_a_flat_provider_schema_produces_a_rejected_record(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    flat = provider_frame().copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]

    snapshot = _acquire(tmp_path, acquisition_request, flat, french_archive())

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["rules"] == ["provider_prices.unexpected_schema"]
    assert (snapshot.path / data.RAW_PRICES_PATH).is_file()


# --- acquisition failures ------------------------------------------------


def test_an_empty_provider_response_is_recorded_as_an_acquisition_failure(
    tmp_path, french_archive, acquisition_request
):
    snapshot = _acquire(tmp_path, acquisition_request, pd.DataFrame(), french_archive())

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_ACQUISITION
    assert snapshot.failure["rules"] == ["provider_prices.empty_response"]
    # Nothing was downloadable, so no raw payload is claimed.
    assert snapshot.manifest["files"] == {}
    assert snapshot.manifest["sources"]["prices"] is None


def test_a_transport_error_is_recorded_as_an_acquisition_failure(tmp_path, acquisition_request):
    def exploding(tickers, **kwargs):
        raise TimeoutError("provider did not respond")

    snapshot = data.acquire_snapshot(
        tmp_path,
        acquisition_request,
        downloader=exploding,
        opener=lambda url: b"",
    )

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_ACQUISITION
    assert snapshot.failure["category"] == "TimeoutError"
    assert "did not respond" in snapshot.failure["message"]
    # The request parameters are still recorded even with no response at all.
    requested = snapshot.manifest["coverage"]["requested"]
    assert requested["tickers"] == list(acquisition_request.tickers)
    assert requested["start"] == "2009-12-22"


# --- stage distinction ----------------------------------------------------


def test_normalized_validation_failure_is_a_distinct_stage(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """Normalization succeeded; the contract rejected the result. Different stage."""
    frame = provider_frame()
    frame.loc[pd.Timestamp("2009-12-29"), ("XLK", "Close")] = -1.0

    snapshot = _acquire(tmp_path, acquisition_request, frame, french_archive())

    assert snapshot.status == data.OUTCOME_REJECTED
    assert snapshot.failure["stage"] == data.STAGE_NORMALIZED_VALIDATION
    assert any("price_positive" in text for text in snapshot.failure["violations"])
    # Here the normalized tables DO exist, because normalization succeeded.
    assert snapshot.prices is not None
    assert (snapshot.path / data.NORMALIZED_PRICES_PATH).is_file()
    assert snapshot.manifest["validation"]["status"] == data.OUTCOME_REJECTED


def test_the_three_failure_stages_are_distinct_values():
    stages = {
        data.STAGE_ACQUISITION,
        data.STAGE_SOURCE_SCHEMA,
        data.STAGE_NORMALIZED_VALIDATION,
    }
    assert len(stages) == 3


# --- rejected attempts are inspectable offline ---------------------------


def test_a_rejected_attempt_verifies_and_reopens_offline(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())

    manifest = data.verify_snapshot(snapshot.path)
    assert manifest["snapshot_id"] == snapshot.snapshot_id
    assert data.snapshot_format(manifest) == data.SNAPSHOT_FORMAT_VERSION

    reopened = data.open_snapshot(snapshot.path)
    assert reopened.status == data.OUTCOME_REJECTED
    assert reopened.failure["keys"] == ["XLF|Adj Close"]
    assert reopened.prices is None


def test_a_rejected_attempt_detects_tampering_with_its_evidence(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())

    (snapshot.path / data.RAW_RISK_FREE_PATH).write_bytes(b"replaced evidence")

    with pytest.raises(data.DataContractError) as excinfo:
        data.verify_snapshot(snapshot.path)
    assert "snapshot.hash_mismatch" in excinfo.value.rules


def test_a_rejected_attempt_has_a_content_bound_identity(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """Two different broken responses must not collide."""
    first_frame = provider_frame().drop(columns=[("XLF", "Adj Close")])
    second_frame = provider_frame().drop(columns=[("XLB", "Adj Close")])

    first = _acquire(tmp_path / "a", acquisition_request, first_frame, french_archive())
    second = _acquire(tmp_path / "b", acquisition_request, second_frame, french_archive())

    assert first.snapshot_id != second.snapshot_id
    assert first.failure["keys"] == ["XLF|Adj Close"]
    assert second.failure["keys"] == ["XLB|Adj Close"]


# --- accepted attempts, and coexistence ----------------------------------


def test_accepted_acquisitions_continue_to_work(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())

    assert snapshot.status == data.OUTCOME_ACCEPTED
    assert snapshot.failure is None
    assert snapshot.manifest["validation"]["status"] == data.OUTCOME_ACCEPTED
    assert set(snapshot.manifest["files"]) == set(data._SNAPSHOT_FILES)
    assert len(snapshot.prices) == 90
    assert len(snapshot.risk_free) == 9
    data.verify_snapshot(snapshot.path)


def test_rejected_and_accepted_attempts_are_distinguishable(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    accepted = _acquire(tmp_path / "ok", acquisition_request, provider_frame(), french_archive())
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    rejected = _acquire(tmp_path / "bad", acquisition_request, broken, french_archive())

    assert accepted.status == data.OUTCOME_ACCEPTED
    assert rejected.status == data.OUTCOME_REJECTED
    assert accepted.manifest["failure"] is None
    assert rejected.manifest["failure"] is not None
    assert accepted.snapshot_id != rejected.snapshot_id


def test_a_rejected_attempt_never_overwrites_an_existing_vintage(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    accepted = _acquire(tmp_path, acquisition_request, provider_frame(), french_archive())
    accepted_files = {
        path.relative_to(accepted.path).as_posix(): path.read_bytes()
        for path in sorted(accepted.path.rglob("*"))
        if path.is_file()
    }

    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    rejected = _acquire(tmp_path, acquisition_request, broken, french_archive())

    assert rejected.path != accepted.path
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [accepted.snapshot_id, rejected.snapshot_id]
    )
    after = {
        path.relative_to(accepted.path).as_posix(): path.read_bytes()
        for path in sorted(accepted.path.rglob("*"))
        if path.is_file()
    }
    assert after == accepted_files
    data.verify_snapshot(accepted.path)
    data.verify_snapshot(rejected.path)


def test_a_rejected_attempt_records_request_options_and_provenance(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    snapshot = _acquire(tmp_path, acquisition_request, broken, french_archive())
    manifest = json.loads((snapshot.path / data.MANIFEST_PATH).read_text(encoding="utf-8"))

    prices = manifest["sources"]["prices"]
    assert prices["options"]["auto_adjust"] == "False"
    assert prices["options"]["actions"] == "True"
    assert prices["options"]["repair"] == "False"
    assert prices["tickers"] == list(acquisition_request.tickers)
    assert prices["retrieved_at"].endswith("+00:00")

    rf = manifest["sources"]["risk_free"]
    assert rf["url"] == data.RF_SOURCE_URL
    assert rf["retrieved_at"].endswith("+00:00")

    assert manifest["coverage"]["requested"]["end"] == "2010-01-05"
    assert manifest["calendar"]["name"] == "XNYS"
    assert manifest["calendar"]["library_version"] == data.PINNED_CALENDAR_VERSION
