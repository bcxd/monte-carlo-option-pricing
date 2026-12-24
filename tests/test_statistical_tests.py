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


def test_holm_steps_down_and_keeps_the_original_order():
    # Sorted 0.01, 0.03, 0.04 times 3, 2, 1, then never decreasing.
    adjusted = statistical_tests.holm_adjust([0.01, 0.04, 0.03])

    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])
    np.testing.assert_allclose(statistical_tests.holm_adjust([0.5, 0.9]), [1.0, 1.0])


@pytest.mark.parametrize("bad", [[], [0.5, float("nan")], [-0.1], [1.1]])
def test_holm_rejects_values_that_are_not_probabilities(bad):
    with pytest.raises(ValueError):
        statistical_tests.holm_adjust(bad)


def test_bias_table_tests_every_path_count_as_one_family():
    runs = pd.DataFrame(
        {
            "n_paths": [100] * 4 + [10_000] * 4,
            "price": [9.0, 10.0, 12.0, 13.0, 10.9, 11.0, 11.2, 11.3],
        }
    )

    table = statistical_tests.build_bias_table(runs, reference_price=10.0)

    assert table["n_paths"].tolist() == [100, 10_000]
    assert table["bias"].tolist() == pytest.approx([1.0, 1.1])
    # The first p-value is the larger one, so Holm leaves it and doubles the second.
    assert table["p_value"][0] == pytest.approx(0.273322, abs=1e-6)
    assert table["holm_p_value"][0] == pytest.approx(table["p_value"][0])
    assert table["holm_p_value"][1] == pytest.approx(2 * table["p_value"][1])
    assert table["reject"].tolist() == [False, True]
