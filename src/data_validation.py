"""Read-only checks for daily market data used in option pricing."""

import exchange_calendars as xcals
import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

from src.config import ExperimentConfig

PRICE_COLUMNS = ("Close", "Adj Close")
REQUIRED_STOCK_COLUMNS = (*PRICE_COLUMNS, "Dividends", "Stock Splits")


def validate_stock_schema(prices: pd.DataFrame) -> None:
    """Require unique column names and real numeric fields for the study."""

    duplicates = prices.columns[prices.columns.duplicated()].unique()
    if len(duplicates):
        raise ValueError(f"Duplicate stock columns: {duplicates.tolist()}")

    for column in REQUIRED_STOCK_COLUMNS:
        if column not in prices.columns:
            raise ValueError(f"Missing required stock column: {column}")

        dtype = prices[column].dtype
        if not (is_integer_dtype(dtype) or is_float_dtype(dtype)):
            raise ValueError(f"{column} must contain real numbers, got {dtype}")


def validate_daily_index(index: pd.Index) -> None:
    """Require one observation per local date, ordered from oldest to newest."""

    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Daily observations require a DatetimeIndex")
    if index.empty:
        raise ValueError("Daily index is empty")
    if index.hasnans:
        raise ValueError("Daily index contains NaT")

    # Keep the provider's local calendar day when removing the timezone.
    days = index.tz_localize(None).normalize()
    repeated = days[days.duplicated()]
    if len(repeated):
        raise ValueError(f"Duplicate observation date: {repeated[0].date()}")
    if not days.is_monotonic_increasing:
        raise ValueError("Daily observations must be in chronological order")


def validate_stock_prices(prices: pd.DataFrame) -> None:
    """Check closing prices after schema and daily index validation."""

    for column in PRICE_COLUMNS:
        values = prices[column].to_numpy(dtype=float, na_value=np.nan)
        invalid = np.flatnonzero(~np.isfinite(values) | (values <= 0))
        if not invalid.size:
            continue

        position = invalid[0]
        day = prices.index[position].date()
        value = values[position]
        if np.isnan(value):
            raise ValueError(f"{column} on {day} is missing")
        if not np.isfinite(value):
            raise ValueError(f"{column} on {day} must be finite, got {value}")
        raise ValueError(f"{column} on {day} must be positive, got {value}")


def _date_labels(index: pd.DatetimeIndex) -> tuple[str, ...]:
    """Format diagnostic dates without shifting the local calendar day."""
    return tuple(index.strftime("%Y-%m-%d"))


def validate_corporate_actions(prices: pd.DataFrame) -> dict[str, tuple[str, ...] | int]:
    """Inspect Yahoo action fields after the stock schema, index and price checks."""

    for column in ("Dividends", "Stock Splits"):
        values = prices[column].to_numpy(dtype=float, na_value=np.nan)
        invalid = np.flatnonzero(~np.isfinite(values) | (values < 0))
        if invalid.size:
            day = prices.index[invalid[0]].date()
            raise ValueError(f"{column} on {day} must be finite and nonnegative")

    # Yahoo Close already accounts for splits. Never apply the ratio again.
    # Count rows with differing closes separately from the number of events.
    return {
        "dividend_dates": _date_labels(prices.index[prices["Dividends"] > 0]),
        "split_dates": _date_labels(prices.index[prices["Stock Splits"] > 0]),
        "adjusted_price_differences": int((prices["Close"] != prices["Adj Close"]).sum()),
    }


def validate_trading_calendar(
    index: pd.Index,
    start_date: str,
    end_date_exclusive: str,
    *,
    calendar_name: str = "XNYS",
) -> dict[str, tuple[str, ...]]:
    """Report differences from exchange sessions over the entire requested window."""

    validate_daily_index(index)
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date_exclusive)
    if start >= end:
        raise ValueError("start_date must precede end_date_exclusive")

    # Include surrounding sessions even when a boundary falls on a holiday.
    margin = pd.Timedelta(days=7)
    calendar = xcals.get_calendar(calendar_name, start=start - margin, end=end + margin)
    sessions = calendar.sessions
    expected = sessions[(sessions >= start) & (sessions < end)]
    observed = index.tz_localize(None).normalize()

    return {
        "missing_sessions": _date_labels(expected.difference(observed)),
        "unexpected_dates": _date_labels(observed.difference(expected)),
    }


def validate_risk_free_rates(
    rates: pd.DataFrame, rate_series: str
) -> dict[str, int | tuple[str, ...]]:
    """Check one FRED yield series in percent, preserving missing observations."""

    validate_daily_index(rates.index)
    if list(rates.columns).count(rate_series) != 1:
        raise ValueError(f"Expected exactly one column named {rate_series}")

    quotes = rates[rate_series]
    if not (is_integer_dtype(quotes.dtype) or is_float_dtype(quotes.dtype)):
        raise ValueError(f"{rate_series} must contain real numbers, got {quotes.dtype}")

    values = quotes.to_numpy(dtype=float, na_value=np.nan)
    infinite = np.flatnonzero(np.isinf(values))
    if infinite.size:
        day = rates.index[infinite[0]].date()
        raise ValueError(f"{rate_series} on {day} must be finite")

    # A zero or negative quote still counts as an observation. Never fill gaps.
    missing = quotes.isna()
    if missing.all():
        raise ValueError(f"{rate_series} has no reported yields")

    return {
        "observed_count": int(quotes.count()),
        "missing_dates": _date_labels(rates.index[missing]),
    }


def select_as_of(frame: pd.DataFrame, valuation_date: str) -> pd.DataFrame:
    """Keep daily rows dated on or before the valuation date."""

    if frame.index.tz is not None:
        raise ValueError("Dates must be timezone-free, as returned by load_snapshot")

    return frame.loc[frame.index <= pd.Timestamp(valuation_date)]


def latest_observation(
    frame: pd.DataFrame, column: str, valuation_date: str
) -> tuple[pd.Timestamp, float]:
    """Return the date and value of the last reported observation by valuation."""

    reported = select_as_of(frame, valuation_date)[column].dropna()
    if reported.empty:
        raise ValueError(f"{column} has no reported value on or before {valuation_date}")

    return reported.index[-1], reported.iloc[-1]


def _summarize_known_rows(
    original: pd.DataFrame, known: pd.DataFrame, column: str, valuation_date: str
) -> dict:
    """Describe the rows used, the number excluded and the latest reported value."""

    dates = _date_labels(known.index)
    day, value = latest_observation(known, column, valuation_date)

    return {
        "row_count": len(known),
        "rows_after_valuation": len(original) - len(known),
        "first_date": dates[0],
        "last_date": dates[-1],
        "latest": {"date": day.strftime("%Y-%m-%d"), "value": float(value)},
    }


def build_validation_report(
    prices: pd.DataFrame, rates: pd.DataFrame, config: ExperimentConfig
) -> dict:
    """Check the data known at valuation and summarize it.

    Invalid values raise ValueError. Missing or unexpected sessions set passed to False.
    Missing yields are only recorded because FRED leaves market holidays blank.
    """

    for frame in (prices, rates):
        validate_daily_index(frame.index)

    valuation = config.valuation_date
    known_prices = select_as_of(prices, valuation)
    known_rates = select_as_of(rates, valuation)

    # The calendar window excludes its end, so it must stop one day after valuation.
    window_end = (pd.Timestamp(valuation) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    sessions = validate_trading_calendar(known_prices.index, config.start_date, window_end)

    validate_stock_schema(known_prices)
    validate_stock_prices(known_prices)
    actions = validate_corporate_actions(known_prices)
    quotes = validate_risk_free_rates(known_rates, config.rate_series)

    return {
        "passed": not (sessions["missing_sessions"] or sessions["unexpected_dates"]),
        "valuation_date": valuation,
        "stock": {
            **_summarize_known_rows(prices, known_prices, "Close", valuation),
            **sessions,
            **actions,
        },
        "rates": {
            **_summarize_known_rows(rates, known_rates, config.rate_series, valuation),
            **quotes,
        },
    }
