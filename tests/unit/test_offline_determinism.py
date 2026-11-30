"""Evidence that STR-003 validation is offline and deterministic.

The validation path is exercised in an isolated subprocess whose audit hook
rejects every socket operation, so any provider call or calendar download would
fail the test rather than pass silently. A second run compares SHA-256 digests of
the produced tables to show the results do not vary between processes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

_SCRIPT = """
import hashlib
import sys

_BLOCKED = (
    "socket.__new__",
    "socket.connect",
    "socket.connect_ex",
    "socket.bind",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyname_ex",
    "socket.gethostbyaddr",
    "socket.getnameinfo",
    "socket.sendmsg",
    "socket.sendto",
    "urllib.Request",
)


def _audit(event, args):
    if event in _BLOCKED:
        raise PermissionError("blocked network activity: " + event)


sys.addaudithook(_audit)

import pandas as pd

from strata import data

fixtures = sys.argv[1]
calendar = data.build_session_calendar("2009-11-20", "2010-02-05")
window = data.CoverageWindow(
    required_start=pd.Timestamp("2009-12-22"),
    required_end=pd.Timestamp("2010-01-05"),
    warmup_end=pd.Timestamp("2009-12-23"),
)


def _load(name, spec):
    raw = pd.read_csv(fixtures + "/" + name, dtype=str, keep_default_na=False)
    typed = {}
    for column, kind in spec.items():
        values = raw[column]
        if kind == data.SESSION_DATE:
            typed[column] = pd.to_datetime(values, format="%Y-%m-%d")
        elif kind == data.FLOAT64:
            typed[column] = pd.to_numeric(values.replace("", None)).astype("float64")
        else:
            typed[column] = values.astype(object)
    return pd.DataFrame(typed)


prices = data.validate_daily_prices(
    _load("daily_prices_valid.csv", dict(data.DAILY_PRICES_COLUMNS)),
    calendar=calendar,
    window=window,
)
rates = data.validate_daily_rf(
    _load("daily_rf_valid.csv", dict(data.DAILY_RF_COLUMNS)),
    calendar=calendar,
    window=window,
)

# A rejected table must also fail offline, with the same rules every time.
try:
    data.validate_daily_prices(
        _load("daily_prices_duplicate_key.csv", dict(data.DAILY_PRICES_COLUMNS)),
        calendar=calendar,
        window=window,
    )
except data.DataContractError as error:
    rejected = ",".join(sorted(error.rules))
else:  # pragma: no cover - the fixture is invalid by construction
    raise AssertionError("duplicate fixture was accepted")


def _digest(frame):
    return hashlib.sha256(
        frame.to_csv(index=False, lineterminator="\\n").encode("utf-8")
    ).hexdigest()


print("OFFLINE_OK")
print(_digest(calendar))
print(_digest(prices.table))
print(_digest(rates.table))
print(prices.snapshot_id, rates.snapshot_id)
print(rejected)
"""


def _run() -> list[str]:
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _SCRIPT, str(FIXTURES)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0] == "OFFLINE_OK", result.stdout
    return lines


def test_validation_runs_with_all_network_access_blocked():
    lines = _run()
    assert lines[4] == "synthetic-str003-prices synthetic-str003-rf"
    assert lines[5] == "daily_prices.unique_key"


def test_validation_results_are_identical_across_processes():
    assert _run()[1:4] == _run()[1:4]
