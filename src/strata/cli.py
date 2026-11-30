"""Explicit command-line operations for Strata (STR-004).

Acquisition and computation are separate commands, and no command performs
network access on import. ``acquire`` is the only command that reaches a
provider; ``verify`` and ``inspect-actions`` read local snapshots offline.

Research commands (features, models, portfolios, metrics, final evaluation) are
not implemented and are added in their own tickets.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from strata import data

DEFAULT_SNAPSHOT_ROOT = Path("data/snapshots")
# The protocol starts price requests in December 1998 and ends the final holding
# interval at the first exchange session of January 2026.
DEFAULT_START = "1998-12-01"
DEFAULT_END = "2026-01-31"
# The nine sector ETFs listed in December 1998, so sessions at or before this
# boundary are a declared warm-up window where absences are reported, not errors.
DEFAULT_WARMUP_END = "1998-12-31"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strata",
        description="Explicit Strata data operations. No research computation here.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    acquire = subparsers.add_parser(
        "acquire",
        help="Download provider inputs and freeze one immutable snapshot vintage.",
        description=(
            "Performs network acquisition from yfinance and the Kenneth French data "
            "library, normalizes to the data contracts, validates, and writes an "
            "immutable snapshot. Never overwrites an existing snapshot."
        ),
    )
    acquire.add_argument("--root", type=Path, default=DEFAULT_SNAPSHOT_ROOT)
    acquire.add_argument("--start", default=DEFAULT_START)
    acquire.add_argument("--end", default=DEFAULT_END)
    acquire.add_argument("--warmup-end", default=DEFAULT_WARMUP_END)
    acquire.add_argument(
        "--tickers",
        nargs="+",
        default=list(data.EXPECTED_PRICE_TICKERS),
        help="Defaults to the nine-ETF universe plus the SPY benchmark.",
    )

    verify = subparsers.add_parser(
        "verify",
        help="Verify a local snapshot's manifest digest and file hashes offline.",
    )
    verify.add_argument("snapshot", type=Path)
    verify.add_argument(
        "--no-revalidate",
        action="store_true",
        help="Check integrity only, without re-running contract validation.",
    )
    verify.add_argument(
        "--require-content-binding",
        action="store_true",
        help="Reject legacy format 1 snapshots, whose identity does not bind contents.",
    )

    inspect = subparsers.add_parser(
        "inspect-actions",
        help="Report unusual distributions, splits, and raw/adjusted divergences.",
    )
    inspect.add_argument("snapshot", type=Path)
    inspect.add_argument("--ticker", default=None)
    inspect.add_argument("--start", default=None)
    inspect.add_argument("--end", default=None)
    inspect.add_argument("--limit", type=int, default=40)

    return parser


def _run_acquire(args: argparse.Namespace) -> int:
    request = data.AcquisitionRequest(
        tickers=tuple(args.tickers),
        start=pd.Timestamp(args.start),
        end=pd.Timestamp(args.end),
        warmup_end=pd.Timestamp(args.warmup_end) if args.warmup_end else None,
    )
    print(
        f"Acquiring {len(request.tickers)} tickers "
        f"[{args.start} .. {args.end}] into {args.root}",
        flush=True,
    )
    snapshot = data.acquire_snapshot(args.root, request)
    print(f"snapshot_id: {snapshot.snapshot_id}")
    print(f"path: {snapshot.path}")
    print(f"outcome: {snapshot.status}")
    coverage = snapshot.manifest["coverage"]
    for ticker, record in (coverage["prices"] or {}).items():
        print(
            f"  {ticker:<5} sessions={record['sessions']:<6} "
            f"first={record['first_session']} last={record['last_session']}"
        )
    rf = coverage["risk_free"]
    if rf is not None:
        print(
            f"  {'RF':<5} sessions={rf['sessions']:<6} "
            f"first={rf['first_session']} last={rf['last_session']}"
        )
    if snapshot.status != data.OUTCOME_ACCEPTED:
        failure = snapshot.failure or {}
        print(f"  REJECTED at stage: {failure.get('stage')} ({failure.get('category')})")
        if failure.get("rules"):
            print(f"  violated rules: {', '.join(failure['rules'])}")
        if failure.get("keys"):
            print(f"  offending keys: {', '.join(failure['keys'][:10])}")
        for violation in failure.get("violations", []):
            print(f"  {violation}")
        if not failure.get("violations"):
            print(f"  {failure.get('message')}")
        print(f"  evidence preserved in: {snapshot.path}")
        return 1
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    snapshot = data.open_snapshot(
        args.snapshot,
        revalidate=not args.no_revalidate,
        require_content_binding=args.require_content_binding,
    )
    version = data.snapshot_format(snapshot.manifest)
    print(f"snapshot_id: {snapshot.snapshot_id}")
    print(f"identity format: {version}")
    print(f"outcome: {snapshot.status}")
    print(f"price rows: {'-' if snapshot.prices is None else len(snapshot.prices)}")
    print(f"risk-free rows: {'-' if snapshot.risk_free is None else len(snapshot.risk_free)}")
    if version >= data.SNAPSHOT_FORMAT_VERSION:
        print(
            "integrity: manifest digest, file hashes and sizes, and content-bound identity verified"
        )
    else:
        print("integrity: recorded file hashes and legacy body digest verified")
        print(
            "warning: format 1 identity does not bind payload contents; re-acquire for "
            "a content-bound snapshot"
        )
    if snapshot.failure is not None:
        print(f"failure stage: {snapshot.failure.get('stage')}")
    return 0


def _run_inspect_actions(args: argparse.Namespace) -> int:
    snapshot = data.open_snapshot(args.snapshot, revalidate=False)
    if snapshot.prices is None:
        print("this attempt stored no normalized price table; nothing to inspect")
        return 1
    report = data.inspect_corporate_actions(snapshot.prices)
    if args.ticker:
        report = report[report["ticker"] == args.ticker]
    if args.start:
        report = report[report["session_date"] >= pd.Timestamp(args.start)]
    if args.end:
        report = report[report["session_date"] <= pd.Timestamp(args.end)]
    print(f"{len(report)} flagged corporate-action session(s)")
    if not report.empty:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(report.head(args.limit).to_string(index=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one explicit Strata command."""
    args = _build_parser().parse_args(argv)
    handlers = {
        "acquire": _run_acquire,
        "verify": _run_verify,
        "inspect-actions": _run_inspect_actions,
    }
    try:
        return handlers[args.command](args)
    except data.DataContractError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
