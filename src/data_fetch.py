"""Fetch daily market data without imputing observations or writing snapshots."""

from http.client import HTTPException
from urllib import request
from urllib.parse import urlencode

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFException

from src.config import ExperimentConfig

REQUEST_TIMEOUT_SECONDS = 30


def fetch_stock_history(config: ExperimentConfig) -> pd.DataFrame:
    """Return yfinance history for the configured half-open date range unchanged."""

    # yfinance can turn failed requests into empty frames. Restore its global
    # setting even when the request fails. Run Yahoo fetches sequentially.
    previous = yf.config.debug.hide_exceptions

    try:
        yf.config.debug.hide_exceptions = False

        prices = yf.Ticker(config.ticker).history(
            start=config.start_date,
            end=config.end_date_exclusive,
            interval=config.interval,
            auto_adjust=False,
            actions=True,
            keepna=True,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except (YFException, OSError, HTTPException) as exc:
        raise RuntimeError(f"Yahoo Finance failed for {config.ticker}: {exc}") from exc
    finally:
        yf.config.debug.hide_exceptions = previous

    if prices.empty:
        raise ValueError(f"Yahoo Finance returned no rows for {config.ticker}")

    return prices


def fetch_risk_free_rate(config: ExperimentConfig) -> pd.DataFrame:
    """Select FRED yields in percent for [start_date, end_date_exclusive)."""

    rates = _read_fred_csv(config.rate_series)

    in_window = (rates.index >= config.start_date) & (
        rates.index < config.end_date_exclusive
    )
    selected = rates.loc[in_window]

    if selected.empty:
        raise ValueError(f"No FRED rows for {config.rate_series} in the requested window")

    return selected


def _read_fred_csv(series: str) -> pd.DataFrame:
    """Read one FRED series and check the response before filtering dates."""

    query = urlencode({"id": series})
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?{query}"

    try:
        with request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            rates = pd.read_csv(
                response,
                index_col="observation_date",
                parse_dates=["observation_date"],
                na_values=["."],
            )
    except (OSError, HTTPException) as exc:
        raise RuntimeError(f"FRED request failed for {series}: {exc}") from exc
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"FRED returned an empty CSV for {series}") from exc
    except ValueError as exc:
        raise ValueError(f"Invalid FRED CSV for {series}: {exc}") from exc

    if series not in rates.columns:
        raise ValueError(f"FRED response lacks the requested series {series}")
    if rates.empty:
        raise ValueError(f"FRED returned no rows for {series}")
    if not isinstance(rates.index, pd.DatetimeIndex) or rates.index.hasnans:
        raise ValueError(f"Invalid FRED observation dates for {series}")

    return rates
