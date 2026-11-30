"""Shared offline fixture loading for the STR-003 data contract tests.

Loaders apply the declared contract dtypes and nothing else. They never fill,
drop, deduplicate, or reorder rows, so an invalid committed fixture reaches
validation exactly as committed.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Callable, Mapping, Sequence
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


# ---------------------------------------------------------------------------
# STR-004 mocked provider helpers
# ---------------------------------------------------------------------------

# The provider mock reuses the STR-003 fixture arithmetic so expectations stay
# hand-checkable: adjusted_close = base + 0.25 * k, raw_close = round(adjusted *
# 1.05, 4), with one XLB distribution and one XLE split. See tests/fixtures/README.md.
PROVIDER_SESSIONS: tuple[str, ...] = (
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
PROVIDER_BASES: dict[str, float] = {
    "XLB": 30.0,
    "XLE": 55.0,
    "XLF": 14.0,
    "XLI": 27.0,
    "XLK": 21.0,
    "XLP": 25.0,
    "XLU": 31.0,
    "XLV": 29.0,
    "XLY": 28.0,
    "SPY": 111.0,
}
PROVIDER_DIVIDENDS: dict[tuple[str, str], float] = {("XLB", "2009-12-23"): 0.42}
PROVIDER_SPLITS: dict[tuple[str, str], float] = {("XLE", "2010-01-04"): 2.0}
# Fields yfinance returns with auto_adjust=False and actions=True.
PROVIDER_FIELDS: tuple[str, ...] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Dividends",
    "Stock Splits",
)


def build_provider_frame(
    tickers: Sequence[str] | None = None,
    sessions: Sequence[str] | None = None,
    *,
    absent: Sequence[tuple[str, str]] = (),
) -> pd.DataFrame:
    """Build a yfinance-shaped frame: (ticker, field) columns over a session index.

    ``absent`` marks ticker/session pairs the provider padded with NaN across every
    field, which is how yfinance represents a ticker that had not yet listed.
    """
    tickers = list(PROVIDER_BASES) if tickers is None else list(tickers)
    sessions = list(PROVIDER_SESSIONS) if sessions is None else list(sessions)
    index = pd.DatetimeIndex(pd.to_datetime(pd.Series(sessions), format="%Y-%m-%d"))
    blocked = {(ticker, session) for ticker, session in absent}
    columns: dict[tuple[str, str], list[float]] = {}
    for ticker in tickers:
        values: dict[str, list[float]] = {field: [] for field in PROVIDER_FIELDS}
        for position, session in enumerate(sessions):
            if (ticker, session) in blocked:
                for field in PROVIDER_FIELDS:
                    values[field].append(float("nan"))
                continue
            adjusted = PROVIDER_BASES[ticker] + 0.25 * position
            raw = round(adjusted * 1.05, 4)
            values["Open"].append(round(raw - 0.1, 4))
            values["High"].append(round(raw + 0.2, 4))
            values["Low"].append(round(raw - 0.2, 4))
            values["Close"].append(raw)
            values["Adj Close"].append(adjusted)
            values["Volume"].append(1_000_000.0 + position)
            values["Dividends"].append(PROVIDER_DIVIDENDS.get((ticker, session), 0.0))
            values["Stock Splits"].append(PROVIDER_SPLITS.get((ticker, session), 0.0))
        for field in PROVIDER_FIELDS:
            columns[(ticker, field)] = values[field]
    frame = pd.DataFrame(columns, index=index)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def build_french_archive(
    fixture_name: str = "ff_daily_factors_sample.csv",
    *,
    member_name: str = "F-F_Research_Data_Factors_daily.CSV",
    extra_members: Mapping[str, str] | None = None,
) -> bytes:
    """Zip a committed French-format CSV fixture into provider archive bytes."""
    text = (FIXTURES / fixture_name).read_text(encoding="utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member_name, text)
        for name, content in (extra_members or {}).items():
            archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def provider_frame() -> Callable[..., pd.DataFrame]:
    return build_provider_frame


@pytest.fixture
def french_archive() -> Callable[..., bytes]:
    return build_french_archive


@pytest.fixture
def acquisition_request() -> data.AcquisitionRequest:
    """The mocked-provider request matching the shared fixture window."""
    return data.AcquisitionRequest(
        tickers=data.EXPECTED_PRICE_TICKERS,
        start=pd.Timestamp(PROVIDER_SESSIONS[0]),
        end=pd.Timestamp(PROVIDER_SESSIONS[-1]),
        warmup_end=pd.Timestamp(PROVIDER_SESSIONS[1]),
    )


@pytest.fixture
def price_download(provider_frame, acquisition_request) -> data.RawPriceDownload:
    return data.RawPriceDownload(
        frame=provider_frame(),
        request=acquisition_request,
        options=dict(data.YFINANCE_DOWNLOAD_OPTIONS),
        library="yfinance",
        library_version="0.2.66-mock",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:00", tz="UTC"),
    )


@pytest.fixture
def rf_download(french_archive) -> data.RawRiskFreeDownload:
    return data.RawRiskFreeDownload(
        content=french_archive(),
        url=data.RF_SOURCE_URL,
        member_name="F-F_Research_Data_Factors_daily.CSV",
        retrieved_at=pd.Timestamp("2026-11-30 12:00:05", tz="UTC"),
    )
