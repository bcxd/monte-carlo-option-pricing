import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from src import features
from src.config import ExperimentConfig


def _daily(values, name="Adj Close"):
    days = pd.bdate_range("2024-06-03", periods=len(values), name="Date")
    return pd.Series(values, index=days, name=name, dtype=float)


def test_log_returns_match_hand_calculation_and_add_up_across_days():
    prices = _daily([100.0, 110.0, 99.0])
    original = prices.copy()

    returns = features.calculate_log_returns(prices)

    # ln(1.1) and ln(0.9); together they equal ln(99 / 100).
    assert returns.to_numpy() == pytest.approx([0.0953101798, -0.1053605157])
    assert returns.sum() == pytest.approx(-0.0100503359)
    assert returns.index.equals(prices.index[1:])
    pd.testing.assert_series_equal(prices, original, check_exact=True)


@pytest.mark.parametrize("bad", [0.0, -5.0, np.nan, np.inf])
def test_log_returns_reject_prices_without_a_logarithm(bad):
    with pytest.raises(ValueError, match="2024-06-04"):
        features.calculate_log_returns(_daily([100.0, bad, 99.0]))


def test_log_returns_need_two_prices():
    with pytest.raises(ValueError, match="two prices"):
        features.calculate_log_returns(_daily([100.0]))


def test_volatility_matches_hand_calculation():
    # Log returns of 100, 110, 99: sample standard deviation 0.141896 per day.
    # Dividing by n instead of n - 1 would give 1.592774.
    returns = _daily([0.0953101798, -0.1053605157])

    assert features.annualized_volatility(returns, 252) == pytest.approx(2.252523, abs=1e-6)


@pytest.mark.parametrize("prices", [[100.0] * 4, [100.0, 110.0, 121.0, 133.1]])
def test_volatility_is_zero_when_every_return_is_equal(prices):
    returns = features.calculate_log_returns(_daily(prices))

    assert features.annualized_volatility(returns, 252) == pytest.approx(0.0, abs=1e-12)


def test_volatility_needs_two_returns():
    with pytest.raises(ValueError, match="two returns"):
        features.annualized_volatility(_daily([0.01]), 252)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_volatility_rejects_missing_or_infinite_returns(bad):
    with pytest.raises(ValueError, match="finite"):
        features.annualized_volatility(_daily([0.01, bad, 0.02]), 252)


@pytest.mark.parametrize(
    "percent, expected", [(4.0, 0.0396052546), (0.0, 0.0), (-1.0, -0.0100250836)]
)
def test_rate_converts_percent_to_continuous_compounding(percent, expected):
    # 4% paid semiannually grows by 1.02 squared, so the rate is 2 ln(1.02).
    assert features.continuous_rate(percent) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -200.0, -250.0])
def test_rate_rejects_yields_that_cannot_be_compounded(bad):
    with pytest.raises(ValueError, match="yield"):
        features.continuous_rate(bad)


@pytest.fixture
def market_data():
    """Two years of synthetic sessions whose Close and Adj Close move differently."""

    calendar = xcals.get_calendar("XNYS", start="2023-12-20", end="2026-01-10")
    sessions = calendar.sessions_in_range("2024-01-02", "2025-12-31")
    step = np.arange(len(sessions))
    prices = pd.DataFrame(
        {
            "Close": 100.0 + step,
            "Adj Close": np.where(step % 2 == 0, 100.0, 101.0),
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=sessions.rename("Date"),
    )
    rates = pd.DataFrame(
        {"DGS3MO": 4.0}, index=pd.bdate_range("2024-01-01", "2025-12-31", name="observation_date")
    )
    return prices, rates


def test_inputs_combine_config_with_values_known_at_valuation(market_data):
    prices, rates = market_data
    rates.loc["2025-06-30", "DGS3MO"] = None
    rates.loc["2025-06-27", "DGS3MO"] = 2.0
    originals = prices.copy(), rates.copy()
    config = ExperimentConfig(
        valuation_date="2025-06-30", strike_ratio=1.1, maturity_years=0.5, dividend_yield=0.01
    )

    inputs = features.build_pricing_inputs(prices, rates, config)

    # 252 sessions in 2024 and 122 through June 2025 give 374 prices, 373 returns.
    assert inputs.return_count == 373
    assert (inputs.spot, inputs.spot_date) == (473.0, "2025-06-30")
    assert inputs.strike == pytest.approx(520.3)
    assert inputs.rate_date == "2025-06-27"
    assert inputs.rate == pytest.approx(0.0199006617)
    assert (inputs.maturity_years, inputs.dividend_yield) == (0.5, 0.01)

    # Adj Close alternates between 100 and 101, so returns are +-ln(1.01),
    # with 187 gains and 186 losses. Close would give a much smaller value.
    size = 0.00995033085
    variance = size**2 * (373 - 1 / 373) / 372
    assert inputs.volatility == pytest.approx((variance * 252) ** 0.5)

    for frame, original in zip((prices, rates), originals):
        pd.testing.assert_frame_equal(frame, original, check_exact=True)


def test_inputs_ignore_prices_and_rates_after_valuation(market_data):
    prices, rates = market_data
    config = ExperimentConfig(valuation_date="2025-06-30")
    before = features.build_pricing_inputs(prices, rates, config)

    prices.loc["2025-07-01":, ["Close", "Adj Close"]] = 9999.0
    rates.loc["2025-07-01":, "DGS3MO"] = 99.0

    assert features.build_pricing_inputs(prices, rates, config) == before


def test_inputs_stop_when_a_session_is_missing(market_data):
    prices, rates = market_data

    with pytest.raises(ValueError, match="missing.*2025-03-14"):
        features.build_pricing_inputs(
            prices.drop(pd.Timestamp("2025-03-14")), rates, ExperimentConfig()
        )


def test_inputs_stop_on_a_price_from_a_closed_market_day(market_data):
    prices, rates = market_data
    prices.loc[pd.Timestamp("2024-07-04")] = [100.0, 100.0, 0.0, 0.0]

    with pytest.raises(ValueError, match="unexpected.*2024-07-04"):
        features.build_pricing_inputs(prices.sort_index(), rates, ExperimentConfig())
