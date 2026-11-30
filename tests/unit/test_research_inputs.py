"""STR-005 research-input gate tests.

Feature computation reads frozen snapshots and nothing else. The gate requires an
accepted, content-bound format 2 snapshot, so a rejected attempt and a legacy
format 1 vintage are both refused rather than silently loaded for research. All
offline: snapshots are built from the STR-004 provider mocks.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from strata import data, features


def _accept(root, request, frame, archive):
    return data.acquire_snapshot(
        root,
        request,
        downloader=lambda tickers, **kwargs: frame,
        opener=lambda url: archive,
    )


def test_an_accepted_format_2_snapshot_loads(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _accept(tmp_path, acquisition_request, provider_frame(), french_archive())
    assert snapshot.status == data.OUTCOME_ACCEPTED

    prices, calendar = features.load_research_inputs(snapshot.path)

    data.validate_price_schema(prices)
    data.validate_session_calendar(calendar)
    assert set(prices["snapshot_id"].unique()) == {snapshot.snapshot_id}


def test_a_rejected_snapshot_is_refused(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    broken = provider_frame().drop(columns=[("XLF", "Adj Close")])
    snapshot = _accept(tmp_path, acquisition_request, broken, french_archive())
    assert snapshot.status == data.OUTCOME_REJECTED

    with pytest.raises(data.DataContractError) as excinfo:
        features.load_research_inputs(snapshot.path)
    assert excinfo.value.rules == {"snapshot.not_accepted"}


def test_a_legacy_format_1_snapshot_is_never_silently_loaded(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    """Format 1 identities do not bind payload contents, so research refuses them."""
    snapshot = _accept(tmp_path / "new", acquisition_request, provider_frame(), french_archive())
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
    legacy = tmp_path / "legacy" / legacy_id
    legacy.mkdir(parents=True)
    for name in manifest["files"]:
        destination = legacy / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((snapshot.path / name).read_bytes())
    stored = dict(body)
    stored["snapshot_id"] = legacy_id
    stored["manifest_digest"] = data._canonical_digest(body)
    stored["files"] = {
        name: {
            "sha256": data.sha256_file(legacy / name),
            "bytes": (legacy / name).stat().st_size,
        }
        for name in manifest["files"]
    }
    (legacy / data.MANIFEST_PATH).write_text(
        json.dumps(stored, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # It still verifies as a legacy vintage, so this is a research gate, not corruption.
    assert data.snapshot_format(data.verify_snapshot(legacy)) == 1

    with pytest.raises(data.DataContractError) as excinfo:
        features.load_research_inputs(legacy)
    assert excinfo.value.rules == {"snapshot.legacy_format"}


def test_loading_detects_a_tampered_snapshot(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _accept(tmp_path, acquisition_request, provider_frame(), french_archive())
    target = snapshot.path / data.NORMALIZED_PRICES_PATH
    table = pd.read_parquet(target, engine="pyarrow")
    table.loc[0, "adjusted_close"] = 1234.5
    table.to_parquet(target, engine="pyarrow", index=False, compression="snappy")

    with pytest.raises(data.DataContractError) as excinfo:
        features.load_research_inputs(snapshot.path)
    assert "snapshot.hash_mismatch" in excinfo.value.rules


def test_loading_does_not_modify_the_snapshot(
    tmp_path, provider_frame, french_archive, acquisition_request
):
    snapshot = _accept(tmp_path, acquisition_request, provider_frame(), french_archive())
    before = {
        path.relative_to(snapshot.path).as_posix(): path.read_bytes()
        for path in sorted(snapshot.path.rglob("*"))
        if path.is_file()
    }

    features.load_research_inputs(snapshot.path)

    after = {
        path.relative_to(snapshot.path).as_posix(): path.read_bytes()
        for path in sorted(snapshot.path.rglob("*"))
        if path.is_file()
    }
    assert after == before


def test_computation_never_acquires_as_a_side_effect(
    tmp_path, provider_frame, french_archive, acquisition_request, monkeypatch, feature_calendar
):
    """Reading inputs and computing features must not touch an acquisition entry point."""
    snapshot = _accept(tmp_path, acquisition_request, provider_frame(), french_archive())

    def forbidden(*args, **kwargs):
        raise AssertionError("feature computation attempted an acquisition")

    monkeypatch.setattr(data, "download_prices", forbidden)
    monkeypatch.setattr(data, "download_risk_free", forbidden)
    monkeypatch.setattr(data, "acquire_snapshot", forbidden)

    prices, calendar = features.load_research_inputs(snapshot.path)
    assert len(prices) > 0
    assert len(calendar) > 0

    # And the full feature path over a synthetic table is equally acquisition-free.
    from conftest import monthly_ladder_close, synthetic_prices

    synthetic = synthetic_prices(feature_calendar, tickers=["XLB"], close_fn=monthly_ladder_close())
    frame = features.build_features(
        synthetic,
        calendar=feature_calendar,
        entry_months=["2010-01-01"],
        tickers=["XLB"],
    )
    assert frame["signal_session"].iloc[0] == pd.Timestamp("2009-12-31")
