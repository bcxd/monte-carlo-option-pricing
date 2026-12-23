"""Hypothesis tests for the Monte Carlo estimator.

H1 (main): the average estimate equals the Black-Scholes price at every path count.
H2: confidence intervals contain that price as often as they claim.
H3: the spread of estimates falls with the square root of the number of paths.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

ALPHA = 0.05
SQUARE_ROOT_RATE = -0.5


def compare_price(
    price: float, standard_error: float, reference_price: float
) -> dict[str, float]:
    """Return z and the two-sided p-value for one estimate against the reference."""

    if not np.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("standard_error must be positive and finite")

    z = (price - reference_price) / standard_error
    return {"z": float(z), "p_value": float(2 * norm.sf(abs(z)))}


def bias_test(prices: Sequence[float], reference_price: float) -> dict[str, float]:
    """H1: test whether repeated estimates average to the reference price."""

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


def coverage_test(
    covered: int, n_repetitions: int, confidence_level: float
) -> dict[str, float]:
    """H2: test whether intervals contain the reference at their stated rate."""

    if not 0 <= covered <= n_repetitions:
        raise ValueError("covered must be between 0 and n_repetitions")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be strictly between 0 and 1")

    result = binomtest(int(covered), int(n_repetitions), confidence_level)
    interval = result.proportion_ci(confidence_level=1 - ALPHA, method="wilson")

    return {
        "coverage": covered / n_repetitions,
        "p_value": float(result.pvalue),
        "ci_low": float(interval.low),
        "ci_high": float(interval.high),
    }


def convergence_rate(
    path_counts: Sequence[int], price_sds: Sequence[float], n_repetitions: int
) -> dict[str, float | bool]:
    """H3: estimate the log-log slope of spread against paths. Theory gives -1/2."""

    counts, sds = np.asarray(path_counts, dtype=float), np.asarray(price_sds, dtype=float)
    if len(np.unique(counts)) < 2 or n_repetitions < 2:
        raise ValueError("A slope requires two path counts and two repetitions")
    if not np.isfinite(sds).all() or (sds <= 0).any():
        raise ValueError("price_sds must be positive and finite")

    x = np.log(counts)
    slope = np.polyfit(x, np.log(sds), 1)[0]

    # The log of a sample SD has a standard error close to 1 / sqrt(2 (R - 1)).
    log_sd_error = 1 / np.sqrt(2 * (n_repetitions - 1))
    standard_error = log_sd_error / np.sqrt(((x - x.mean()) ** 2).sum())
    margin = norm.ppf(1 - ALPHA / 2) * standard_error

    return {
        "slope": float(slope),
        "standard_error": float(standard_error),
        "ci_low": float(slope - margin),
        "ci_high": float(slope + margin),
        "supported": bool(abs(slope - SQUARE_ROOT_RATE) <= margin),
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


def build_hypothesis_table(
    runs: pd.DataFrame,
    summary: pd.DataFrame,
    reference_price: float,
    confidence_level: float,
) -> pd.DataFrame:
    """Test H1 and H2 at every path count, each with its own Holm family, then H3."""

    bias_rows, coverage_rows = [], []
    for row in summary.itertuples():
        prices = runs.loc[runs["n_paths"] == row.n_paths, "price"]
        bias = bias_test(prices, reference_price)
        bias_rows.append(
            {"hypothesis": "H1", "n_paths": row.n_paths, "null_value": 0.0,
             "estimate": bias.pop("bias"), **bias}
        )
        coverage = coverage_test(row.covered, row.n_repetitions, confidence_level)
        coverage_rows.append(
            {"hypothesis": "H2", "n_paths": row.n_paths, "null_value": confidence_level,
             "estimate": coverage.pop("coverage"), **coverage}
        )

    for family in (bias_rows, coverage_rows):
        adjusted = holm_adjust([row["p_value"] for row in family])
        for row, value in zip(family, adjusted):
            row.update(holm_p_value=float(value), reject=bool(value <= ALPHA))

    rate = convergence_rate(
        summary["n_paths"], summary["price_sd"], int(summary["n_repetitions"].min())
    )
    rate_row = {
        "hypothesis": "H3",
        "null_value": SQUARE_ROOT_RATE,
        "estimate": rate["slope"],
        "ci_low": rate["ci_low"],
        "ci_high": rate["ci_high"],
        "reject": not rate["supported"],
    }

    columns = ["hypothesis", "n_paths", "null_value", "estimate", "ci_low", "ci_high",
               "z", "p_value", "holm_p_value", "reject"]
    table = pd.DataFrame([*bias_rows, *coverage_rows, rate_row], columns=columns)
    return table.astype({"n_paths": "Int64"})
