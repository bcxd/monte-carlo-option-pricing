"""Analytic European call price under Black-Scholes."""

from math import exp, isfinite, log, sqrt
from statistics import NormalDist


def black_scholes_call(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    maturity_years: float,
    dividend_yield: float,
) -> float:
    """Price a call from annual decimal inputs with continuous compounding."""

    values = (spot, strike, rate, volatility, maturity_years, dividend_yield)
    if not all(isfinite(value) for value in values):
        raise ValueError("Black-Scholes inputs must be finite")
    if min(spot, strike, volatility, maturity_years) <= 0:
        raise ValueError("spot, strike, volatility and maturity_years must be positive")

    total_volatility = volatility * sqrt(maturity_years)
    drift = (rate - dividend_yield - volatility**2 / 2) * maturity_years
    d2 = (log(spot / strike) + drift) / total_volatility
    d1 = d2 + total_volatility

    cdf = NormalDist().cdf
    discounted_spot = spot * exp(-dividend_yield * maturity_years)
    discounted_strike = strike * exp(-rate * maturity_years)
    return discounted_spot * cdf(d1) - discounted_strike * cdf(d2)
