"""Turn validated market data into the inputs of the pricing formulas."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.data_validation import build_validation_report, select_as_of


@dataclass(frozen=True)
class PricingInputs:
    """Inputs shared by Black-Scholes and Monte Carlo, with annual decimal rates."""

    spot: float
    strike: float
    rate: float
    volatility: float
    maturity_years: float
    dividend_yield: float
    spot_date: str
    rate_date: str
    return_count: int


def calculate_log_returns(prices: pd.Series) -> pd.Series:
    """Return ln(P_t / P_(t-1)), dated on the later day of each pair."""

    if len(prices) < 2:
        raise ValueError("Log returns require at least two prices")

    values = prices.to_numpy(dtype=float, na_value=np.nan)
    invalid = np.flatnonzero(~np.isfinite(values) | (values <= 0))
    if invalid.size:
        day = prices.index[invalid[0]].date()
        raise ValueError(f"Price on {day} must be positive and finite")

    return pd.Series(np.diff(np.log(values)), index=prices.index[1:], name="log_return")


def annualized_volatility(log_returns: pd.Series, trading_days_per_year: int) -> float:
    """Scale the sample standard deviation of daily returns to one year."""

    if len(log_returns) < 2:
        raise ValueError("Volatility requires at least two returns")

    values = log_returns.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Volatility requires finite returns")

    return float(np.std(values, ddof=1) * np.sqrt(trading_days_per_year))


def continuous_rate(yield_percent: float) -> float:
    """Convert a Treasury constant maturity yield to a continuously compounded rate.

    Treasury quotes these yields in percent with semiannual compounding.
    """

    if not np.isfinite(yield_percent) or yield_percent <= -200:
        raise ValueError(f"Cannot compound a yield of {yield_percent} percent")

    return float(2 * np.log1p(yield_percent / 100 / 2))


def build_pricing_inputs(
    prices: pd.DataFrame, rates: pd.DataFrame, config: ExperimentConfig
) -> PricingInputs:
    """Validate the snapshot, then derive every input from data known at valuation."""

    report = build_validation_report(prices, rates, config)
    stock = report["stock"]
    if not report["passed"]:
        raise ValueError(
            f"Trading calendar mismatch: missing {stock['missing_sessions']}, "
            f"unexpected {stock['unexpected_dates']}"
        )

    # Adj Close removes dividend drops from returns. The option is written on Close.
    known_prices = select_as_of(prices, config.valuation_date)
    returns = calculate_log_returns(known_prices["Adj Close"])
    spot = stock["latest"]
    quote = report["rates"]["latest"]

    return PricingInputs(
        spot=spot["value"],
        strike=spot["value"] * config.strike_ratio,
        rate=continuous_rate(quote["value"]),
        volatility=annualized_volatility(returns, config.trading_days_per_year),
        maturity_years=config.maturity_years,
        dividend_yield=config.dividend_yield,
        spot_date=spot["date"],
        rate_date=quote["date"],
        return_count=len(returns),
    )
