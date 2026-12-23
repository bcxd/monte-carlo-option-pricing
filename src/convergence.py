"""Repeat the Monte Carlo estimate to see how it behaves as paths increase."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.features import PricingInputs
from src.monte_carlo import monte_carlo_call


def run_convergence(
    inputs: PricingInputs,
    path_counts: Sequence[int],
    n_repetitions: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Price the call repeatedly for every path count and keep one row per estimate."""

    rows = []
    for n_paths in path_counts:
        for repetition in range(1, n_repetitions + 1):
            # Keep drawing from the same generator. Reseeding here would repeat one price.
            estimate = monte_carlo_call(
                spot=inputs.spot,
                strike=inputs.strike,
                rate=inputs.rate,
                volatility=inputs.volatility,
                maturity_years=inputs.maturity_years,
                dividend_yield=inputs.dividend_yield,
                n_paths=n_paths,
                confidence_level=confidence_level,
                rng=rng,
            )
            rows.append({"n_paths": n_paths, "repetition": repetition, **estimate})

    return pd.DataFrame(rows)


def summarize_convergence(runs: pd.DataFrame, reference_price: float) -> pd.DataFrame:
    """Compare repeated estimates with the reference price, one row per path count."""

    covers = (runs["ci_low"] <= reference_price) & (reference_price <= runs["ci_high"])
    summary = (
        runs.assign(covers=covers)
        .groupby("n_paths")
        .agg(
            n_repetitions=("price", "size"),
            mean_price=("price", "mean"),
            price_sd=("price", "std"),
            mean_standard_error=("standard_error", "mean"),
            covered=("covers", "sum"),
            coverage=("covers", "mean"),
        )
        .reset_index()
    )
    summary.insert(3, "bias", summary["mean_price"] - reference_price)
    return summary
