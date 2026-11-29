"""Shared offline fixture loading for the STR-003 data contract tests.

Loaders apply the declared contract dtypes and nothing else. They never fill,
drop, deduplicate, or reorder rows, so an invalid committed fixture reaches
validation exactly as committed.
"""

from __future__ import annotations

import csv
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from strata import data

FIXTURES = Path(__file__).parent / "fixtures"

# The pinned calendar range the fixtures are validated against.
CALENDAR_START = "2009-11-20"
CALENDAR_END = "2010-02-05"


def _read_table(name: str, dtypes: dict[str, str]) -> pd.DataFrame:
    raw = pd.read_csv(FIXTURES / name, dtype=str, keep_default_na=False)
    typed: dict[str, pd.Series] = {}
    for column, kind in dtypes.items():
        values = raw[column]
        if kind == data.SESSION_DATE:
            typed[column] = pd.to_datetime(values, format="%Y-%m-%d")
        elif kind == data.FLOAT64:
            typed[column] = pd.to_numeric(values.replace("", None), errors="raise").astype(
                "float64"
            )
        else:
            typed[column] = values.astype(object)
    return pd.DataFrame(typed)


@pytest.fixture(scope="session")
def calendar() -> pd.DataFrame:
    """The pinned XNYS calendar covering the fixture window."""
    return data.build_session_calendar(CALENDAR_START, CALENDAR_END)


@pytest.fixture
def price_fixture() -> Callable[[str], pd.DataFrame]:
    """Load a committed ``daily_prices`` fixture with contract dtypes applied."""

    def load(name: str) -> pd.DataFrame:
        return _read_table(name, dict(data.DAILY_PRICES_COLUMNS))

    return load


@pytest.fixture
def rf_fixture() -> Callable[[str], pd.DataFrame]:
    """Load a committed ``daily_rf`` fixture with contract dtypes applied."""

    def load(name: str) -> pd.DataFrame:
        return _read_table(name, dict(data.DAILY_RF_COLUMNS))

    return load


@pytest.fixture
def expected_session_rows() -> list[tuple[str, str]]:
    """Hand-stated (session date, exchange-local close time) expectations."""
    path = FIXTURES / "xnys_expected_sessions.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return [(row["session_date"], row["close_time_local"]) for row in csv.DictReader(handle)]


@pytest.fixture
def expected_holidays() -> list[str]:
    """Hand-stated XNYS holiday dates for the calendar fixture window."""
    path = FIXTURES / "xnys_expected_holidays.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return [row["holiday_date"] for row in csv.DictReader(handle)]
