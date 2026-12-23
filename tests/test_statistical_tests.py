import numpy as np
import pandas as pd
import pytest

from src import statistical_tests


def test_price_comparison_matches_hand_calculation():
    # z = (10.392 - 10) / 0.2 = 1.96, which leaves 5% in the two tails.
    above = statistical_tests.compare_price(10.392, 0.2, reference_price=10.0)
    below = statistical_tests.compare_price(9.608, 0.2, reference_price=10.0)

    assert above["z"] == pytest.approx(1.96)
    assert above["p_value"] == pytest.approx(0.05, abs=1e-4)
    assert below["z"] == pytest.approx(-1.96)
    assert below["p_value"] == pytest.approx(above["p_value"])


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_price_comparison_needs_a_usable_standard_error(bad):
    with pytest.raises(ValueError, match="standard_error"):
        statistical_tests.compare_price(10.0, bad, reference_price=10.0)


def test_bias_matches_hand_calculation():
    # Mean 11, sample variance 10 / 3, standard error sqrt(10 / 12) = 0.912871.
    result = statistical_tests.bias_test([9.0, 10.0, 12.0, 13.0], reference_price=10.0)

    assert result["bias"] == pytest.approx(1.0)
    assert result["z"] == pytest.approx(1.095445, abs=1e-6)
    assert result["p_value"] == pytest.approx(0.273322, abs=1e-6)
    assert result["ci_low"] == pytest.approx(-0.789194, abs=1e-6)
    assert result["ci_high"] == pytest.approx(2.789194, abs=1e-6)


@pytest.mark.parametrize("prices", [[10.0], [10.0, 10.0], [10.0, float("nan")]])
def test_bias_needs_finite_prices_that_vary(prices):
    with pytest.raises(ValueError):
        statistical_tests.bias_test(prices, reference_price=10.0)


@pytest.mark.parametrize(
    "covered, n_repetitions, level, p_value",
    [
        # 2 * (45 + 10 + 1) / 1024: eight or more, and the equally rare two or fewer.
        (8, 10, 0.5, 0.109375),
        # 1 - 0.95**10 - 10 * 0.05 * 0.95**9: eight or fewer.
        (8, 10, 0.95, 0.0861383559),
        (475, 500, 0.95, 1.0),
    ],
)
def test_coverage_is_an_exact_two_sided_binomial(covered, n_repetitions, level, p_value):
    result = statistical_tests.coverage_test(covered, n_repetitions, confidence_level=level)

    assert result["coverage"] == covered / n_repetitions
    assert result["p_value"] == pytest.approx(p_value, abs=1e-9)


def test_coverage_interval_uses_the_wilson_formula():
    # Center (0.8 + 1.920729 / 10) / 1.384146, half-width 0.226731 with z = 1.959964.
    result = statistical_tests.coverage_test(8, 10, confidence_level=0.95)

    assert result["ci_low"] == pytest.approx(0.490162, abs=1e-6)
    assert result["ci_high"] == pytest.approx(0.943318, abs=1e-6)


@pytest.mark.parametrize("covered, level", [(-1, 0.95), (11, 0.95), (5, 0.0), (5, 1.0)])
def test_coverage_rejects_impossible_inputs(covered, level):
    with pytest.raises(ValueError):
        statistical_tests.coverage_test(covered, 10, confidence_level=level)


def test_convergence_rate_matches_hand_calculation():
    # A hundred times the paths divides the spread by ten: slope -1/2.
    # Standard error (1 / sqrt(4)) / sqrt(2 * 2.302585**2) = 0.153546.
    result = statistical_tests.convergence_rate([100, 10_000], [2.0, 0.2], n_repetitions=3)

    assert result["slope"] == pytest.approx(-0.5)
    assert result["standard_error"] == pytest.approx(0.153546, abs=1e-6)
    assert result["ci_low"] == pytest.approx(-0.800945, abs=1e-6)
    assert result["ci_high"] == pytest.approx(-0.199055, abs=1e-6)
    assert result["supported"] is True


def test_convergence_rate_detects_spread_that_does_not_shrink():
    result = statistical_tests.convergence_rate([100, 10_000], [2.0, 2.0], n_repetitions=500)

    assert result["supported"] is False


@pytest.mark.parametrize(
    "path_counts, price_sds, n_repetitions",
    [([100], [1.0], 5), ([100, 100], [1.0, 1.0], 5), ([100, 400], [1.0, 0.0], 5),
     ([100, 400], [1.0, 0.5], 1)],
)
def test_convergence_rate_rejects_inputs_without_a_slope(path_counts, price_sds, n_repetitions):
    with pytest.raises(ValueError):
        statistical_tests.convergence_rate(path_counts, price_sds, n_repetitions)


def test_holm_steps_down_and_keeps_the_original_order():
    # Sorted 0.01, 0.03, 0.04 times 3, 2, 1, then never decreasing.
    adjusted = statistical_tests.holm_adjust([0.01, 0.04, 0.03])

    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])
    np.testing.assert_allclose(statistical_tests.holm_adjust([0.5, 0.9]), [1.0, 1.0])


@pytest.mark.parametrize("bad", [[], [0.5, float("nan")], [-0.1], [1.1]])
def test_holm_rejects_values_that_are_not_probabilities(bad):
    with pytest.raises(ValueError):
        statistical_tests.holm_adjust(bad)


def test_hypothesis_table_adjusts_each_family_separately():
    runs = pd.DataFrame(
        {
            "n_paths": [100] * 4 + [10_000] * 4,
            "price": [9.0, 10.0, 12.0, 13.0, 9.9, 10.0, 10.2, 10.3],
        }
    )
    summary = pd.DataFrame(
        {
            "n_paths": [100, 10_000],
            "n_repetitions": [4, 4],
            "price_sd": [1.825742, 0.1825742],
            "covered": [4, 0],
        }
    )

    table = statistical_tests.build_hypothesis_table(
        runs, summary, reference_price=10.0, confidence_level=0.95
    )

    assert table["hypothesis"].tolist() == ["H1", "H1", "H2", "H2", "H3"]
    # Both H1 p-values are 0.273322, so Holm doubles them.
    assert table["holm_p_value"][:2].tolist() == pytest.approx([0.546645] * 2, abs=1e-5)
    # Zero of four covered has probability 0.05**4, doubled within H2 only.
    assert table["p_value"][3] == pytest.approx(0.05**4)
    assert table["holm_p_value"][3] == pytest.approx(2 * 0.05**4)
    assert table["reject"].tolist() == [False, False, False, True, False]
    assert table["null_value"].tolist() == [0.0, 0.0, 0.95, 0.95, -0.5]
