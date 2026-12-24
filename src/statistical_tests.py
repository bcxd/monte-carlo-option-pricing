"""Test whether the Monte Carlo estimator is biased.

The null hypothesis is that the average estimate equals the Black-Scholes price.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

ALPHA = 0.05


def compare_price(
    price: float, standard_error: float, reference_price: float
) -> dict[str, float]:
    """Return z and the two-sided p-value for one estimate against the reference."""

    if not np.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("standard_error must be positive and finite")

    z = (price - reference_price) / standard_error
    return {"z": float(z), "p_value": float(2 * norm.sf(abs(z)))}


def bias_test(prices: Sequence[float], reference_price: float) -> dict[str, float]:
    """Test whether repeated estimates average to the reference price."""

    values = np.asarray(prices, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Bias requires at least two finite prices")

    bias = values.mean() - reference_price
    standard_error = values.std(ddof=1) / np.sqrt(len(values))
    margin = norm.ppf(1 - ALPHA / 2) * standard_error

    return {
        "bias": float(bias),
        **compare_price(values.mean(), standard_error, reference_price),
        "ci_low": float(bias - margin),
        "ci_high": float(bias + margin),
    }


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Adjust one family of p-values with Holm's step-down method."""

    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("p_values must contain at least one value")
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("p_values must be between 0 and 1")

    order = np.argsort(values, kind="stable")
    scaled = np.minimum(values[order] * np.arange(len(values), 0, -1), 1.0)

    adjusted = np.empty_like(values)
    adjusted[order] = np.maximum.accumulate(scaled)
    return adjusted


def build_bias_table(runs: pd.DataFrame, reference_price: float) -> pd.DataFrame:
    """Test for bias at every path count and adjust the p-values as one family."""

    rows = [
        {"n_paths": n_paths, **bias_test(group["price"], reference_price)}
        for n_paths, group in runs.groupby("n_paths")
    ]
    table = pd.DataFrame(rows)[["n_paths", "bias", "ci_low", "ci_high", "z", "p_value"]]
    table["holm_p_value"] = holm_adjust(table["p_value"])
    table["reject"] = table["holm_p_value"] <= ALPHA
    return table
