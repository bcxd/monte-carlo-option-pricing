"""Live provider checks. Run with python -m pytest -m integration -s."""

import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.data_fetch import fetch_risk_free_rate, fetch_stock_history

pytestmark = pytest.mark.integration


def _check_dates(frame: pd.DataFrame, config: ExperimentConfig) -> None:
    assert not frame.empty
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.is_unique and frame.index.is_monotonic_increasing

    # Keep the exchange-local date even if Yahoo returns a timezone-aware index.
    dates = frame.index.tz_localize(None)
    assert dates.min() >= pd.Timestamp(config.start_date)
    assert dates.max() < pd.Timestamp(config.end_date_exclusive)
    assert dates.max() - dates.min() >= pd.Timedelta(days=365)

    print(f"{len(frame)} rows, {dates.min().date()} to {dates.max().date()}")


def test_live_yahoo_stock_history():
    config = ExperimentConfig()

    prices = fetch_stock_history(config)

    _check_dates(prices, config)
    assert {"Close", "Adj Close", "Dividends", "Stock Splits"} <= set(prices.columns)

    close = prices.loc[config.valuation_date, "Close"]
    assert close > 0

    print(f"{config.ticker} close on {config.valuation_date}: {close:.2f} USD")


def test_live_fred_treasury_yield():
    config = ExperimentConfig()

    rates = fetch_risk_free_rate(config)

    _check_dates(rates, config)

    yields = rates[config.rate_series]
    assert pd.api.types.is_numeric_dtype(yields)

    value = yields.loc[config.valuation_date]
    assert pd.notna(value)

    print(f"{yields.count()} reported, {yields.isna().sum()} missing")
    print(f"{config.rate_series} on {config.valuation_date}: {value:.2f}%")
