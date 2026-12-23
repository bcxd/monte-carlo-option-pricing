"""Monte Carlo pricing of a European call under the risk-neutral measure."""

from statistics import NormalDist

import numpy as np


def terminal_prices(
    spot: float,
    rate: float,
    volatility: float,
    maturity_years: float,
    dividend_yield: float,
    normals: np.ndarray,
) -> np.ndarray:
    """Map standard normal draws to risk-neutral stock prices at maturity."""

    drift = (rate - dividend_yield - volatility**2 / 2) * maturity_years
    shocks = volatility * np.sqrt(maturity_years) * normals
    return spot * np.exp(drift + shocks)


def monte_carlo_call(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    maturity_years: float,
    dividend_yield: float,
    n_paths: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Estimate a call price with its standard error and confidence interval."""

    z = rng.standard_normal(n_paths)
    s_t = terminal_prices(
        spot=spot,
        rate=rate,
        volatility=volatility,
        maturity_years=maturity_years,
        dividend_yield=dividend_yield,
        normals=z,
    )

    payoff = np.maximum(s_t - strike, 0)
    xi = np.exp(-rate * maturity_years) * payoff
    call_price = xi.mean()
    se = np.std(xi, ddof=1) / np.sqrt(n_paths)

    # Split the remaining probability equally between the two tails.
    z_score = NormalDist().inv_cdf((1 + confidence_level) / 2)
    margin = z_score * se

    return {
        "price": float(call_price),
        "standard_error": float(se),
        "ci_low": float(call_price - margin),
        "ci_high": float(call_price + margin),
    }
