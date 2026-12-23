import pytest

from src import black_scholes


def _price(**changes):
    inputs = {
        "spot": 100.0,
        "strike": 100.0,
        "rate": 0.05,
        "volatility": 0.20,
        "maturity_years": 1.0,
        "dividend_yield": 0.0,
    }
    return black_scholes.black_scholes_call(**{**inputs, **changes})


def test_call_matches_project_benchmark():
    assert _price() == pytest.approx(10.4506, abs=1e-4)


def test_call_with_dividends_matches_numerical_integration():
    # Reference from integrating the discounted payoff under Q, not from the formula.
    assert _price(strike=110.0, dividend_yield=0.03) == pytest.approx(4.797754, abs=1e-6)


def test_call_without_uncertainty_is_the_discounted_gain():
    # 120 - 100 * exp(-0.05)
    assert _price(spot=120.0, volatility=1e-6) == pytest.approx(24.8770575499)


def test_call_far_out_of_the_money_is_worthless():
    assert _price(strike=1e6) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("name", ["spot", "strike", "volatility", "maturity_years"])
@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_call_rejects_nonpositive_inputs(name, bad):
    with pytest.raises(ValueError, match="positive"):
        _price(**{name: bad})


@pytest.mark.parametrize(
    "name", ["spot", "strike", "rate", "volatility", "maturity_years", "dividend_yield"]
)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_call_rejects_missing_or_infinite_inputs(name, bad):
    with pytest.raises(ValueError, match="finite"):
        _price(**{name: bad})
