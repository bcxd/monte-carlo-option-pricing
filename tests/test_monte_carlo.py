import numpy as np
import pytest

from src import monte_carlo
from src.black_scholes import black_scholes_call


BENCHMARK = {
    "spot": 100.0,
    "strike": 100.0,
    "rate": 0.05,
    "volatility": 0.20,
    "maturity_years": 1.0,
    "dividend_yield": 0.0,
}


def test_terminal_prices_match_hand_calculation():
    normals = np.array([-1.0, 0.0, 0.5, 1.5])

    prices = monte_carlo.terminal_prices(
        spot=100.0,
        rate=0.05,
        volatility=0.20,
        maturity_years=1.0,
        dividend_yield=0.0,
        normals=normals,
    )

    np.testing.assert_allclose(prices, [84.3665, 103.0455, 113.8828, 139.0968], atol=1e-4)


class FixedNormals:
    """Stand in for a NumPy generator and return the hand-worked draws."""

    def standard_normal(self, size):
        assert size == 4
        return np.array([-1.0, 0.0, 0.5, 1.5])


def test_call_estimate_matches_hand_calculation():
    result = monte_carlo.monte_carlo_call(
        **BENCHMARK,
        n_paths=4,
        confidence_level=0.95,
        rng=FixedNormals(),
    )

    assert result["price"] == pytest.approx(13.3232, abs=1e-4)
    assert result["standard_error"] == pytest.approx(8.4452, abs=1e-4)
    assert result["ci_low"] == pytest.approx(-3.2291, abs=1e-3)
    assert result["ci_high"] == pytest.approx(29.8754, abs=1e-3)


def _estimate(seed=42, confidence_level=0.95):
    return monte_carlo.monte_carlo_call(
        **BENCHMARK,
        n_paths=100_000,
        confidence_level=confidence_level,
        rng=np.random.default_rng(seed),
    )


def test_call_estimate_agrees_with_black_scholes():
    result = _estimate()

    error = abs(result["price"] - black_scholes_call(**BENCHMARK))
    assert error < 4 * result["standard_error"]
    assert result["standard_error"] == pytest.approx(0.047, abs=0.003)


def test_same_seed_repeats_the_estimate_and_another_seed_changes_it():
    assert _estimate(seed=42) == _estimate(seed=42)
    assert _estimate(seed=42)["price"] != _estimate(seed=43)["price"]


def test_higher_confidence_widens_the_interval_around_the_same_price():
    narrow, wide = _estimate(confidence_level=0.95), _estimate(confidence_level=0.99)

    assert wide["price"] == narrow["price"]
    assert wide["ci_low"] < narrow["ci_low"] < narrow["ci_high"] < wide["ci_high"]
