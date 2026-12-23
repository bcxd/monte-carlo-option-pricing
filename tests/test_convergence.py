import numpy as np
import pandas as pd
import pytest

from src import convergence
from src.features import PricingInputs
from src.monte_carlo import monte_carlo_call

OPTION = {
    "spot": 100.0,
    "strike": 100.0,
    "rate": 0.05,
    "volatility": 0.20,
    "maturity_years": 1.0,
    "dividend_yield": 0.0,
}


def _run(seed=42):
    inputs = PricingInputs(
        **OPTION, spot_date="2025-12-31", rate_date="2025-12-31", return_count=501
    )
    return convergence.run_convergence(
        inputs,
        path_counts=(10, 40),
        n_repetitions=3,
        confidence_level=0.95,
        rng=np.random.default_rng(seed),
    )


def test_runs_continue_one_random_stream_in_the_given_order():
    runs = _run()

    rng = np.random.default_rng(42)
    expected = pd.DataFrame(
        {
            "n_paths": n_paths,
            "repetition": repetition,
            **monte_carlo_call(**OPTION, n_paths=n_paths, confidence_level=0.95, rng=rng),
        }
        for n_paths in (10, 40)
        for repetition in (1, 2, 3)
    )
    pd.testing.assert_frame_equal(runs, expected, check_exact=True)
    assert runs["price"].nunique() == 6


def test_runs_repeat_with_the_same_seed_only():
    pd.testing.assert_frame_equal(_run(), _run(), check_exact=True)
    assert _run(seed=43)["price"][0] != _run()["price"][0]


def test_summary_matches_hand_calculation():
    # Reference 10. At 100 paths two of three intervals contain it, at 400 all do.
    # The first interval ends exactly on the reference, which counts as covered.
    runs = pd.DataFrame(
        {
            "n_paths": [100, 100, 100, 400, 400, 400],
            "price": [8.0, 10.0, 15.0, 9.0, 10.0, 11.0],
            "standard_error": [2.0, 3.0, 4.0, 1.0, 1.0, 1.0],
            "ci_low": [6.0, 7.0, 11.0, 8.0, 9.0, 10.0],
            "ci_high": [10.0, 13.0, 19.0, 10.0, 11.0, 12.0],
        }
    )
    original = runs.copy()

    summary = convergence.summarize_convergence(runs, reference_price=10.0)

    assert summary["n_paths"].tolist() == [100, 400]
    assert summary["n_repetitions"].tolist() == [3, 3]
    assert summary["mean_price"].tolist() == [11.0, 10.0]
    assert summary["bias"].tolist() == [1.0, 0.0]
    assert summary["price_sd"].tolist() == pytest.approx([13**0.5, 1.0])
    assert summary["mean_standard_error"].tolist() == [3.0, 1.0]
    assert summary["covered"].tolist() == [2, 3]
    assert summary["coverage"].tolist() == pytest.approx([2 / 3, 1.0])
    pd.testing.assert_frame_equal(runs, original)
