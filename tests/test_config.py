from dataclasses import FrozenInstanceError

import pytest

from src import config


def test_default_ticker_is_brk_b():
    experiment = config.ExperimentConfig()

    assert experiment.ticker == "BRK-B"


def test_default_market_data_settings():
    experiment = config.ExperimentConfig()

    assert experiment.start_date == "2024-01-01"
    assert experiment.end_date_exclusive == "2026-01-01"
    assert experiment.valuation_date == "2025-12-31"

    assert experiment.interval == "1d"
    assert experiment.trading_days_per_year == 252
    assert experiment.rate_series == "DGS3MO"


def test_default_option_settings():
    experiment = config.ExperimentConfig()

    assert experiment.strike_ratio == 1.0
    assert experiment.maturity_years == 0.25
    assert experiment.dividend_yield == 0.0


def test_default_simulation_settings():
    experiment = config.ExperimentConfig()

    assert experiment.n_paths == 1_000_000
    assert experiment.seed == 42
    assert experiment.confidence_level == 0.95

    assert experiment.convergence_paths == (100, 1_000, 10_000, 100_000, 1_000_000)
    assert experiment.n_repetitions == 500


@pytest.mark.parametrize(
    "field, value",
    [
        ("ticker", "   "),
        ("rate_series", ""),

        ("start_date", "2024-02-31"),
        ("start_date", "20240101"),
        ("end_date_exclusive", "01/01/2026"),
        ("valuation_date", "2025-02-29"),

        ("interval", "1wk"),
        ("trading_days_per_year", 0),
        ("trading_days_per_year", -1),
    ],
)
def test_rejects_invalid_market_settings(field, value):
    with pytest.raises(ValueError):
        config.ExperimentConfig(**{field: value})


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"end_date_exclusive": "2023-12-31"}, id="reversed-range"),
        pytest.param({"valuation_date": "2023-12-31"}, id="before-start"),
        pytest.param({"valuation_date": "2026-01-01"}, id="at-exclusive-end"),
        pytest.param({"valuation_date": "2026-01-02"}, id="after-end"),
        pytest.param({"valuation_date": "2024-06-30"}, id="less-than-one-year-of-history"),
    ],
)
def test_rejects_invalid_date_window(overrides):
    with pytest.raises(ValueError):
        config.ExperimentConfig(**overrides)


@pytest.mark.parametrize(
    "field, value",
    [
        ("strike_ratio", 0.0),
        ("strike_ratio", -0.5),
        ("strike_ratio", float("nan")),

        ("maturity_years", 0.0),
        ("maturity_years", -0.25),
        ("maturity_years", float("inf")),

        ("dividend_yield", -0.01),
        ("dividend_yield", float("nan")),
    ],
)
def test_rejects_invalid_option_settings(field, value):
    with pytest.raises(ValueError):
        config.ExperimentConfig(**{field: value})


@pytest.mark.parametrize(
    "field, value",
    [
        ("n_paths", 0),
        ("n_paths", 1),
        ("seed", -1),

        ("confidence_level", 0.0),
        ("confidence_level", 1.0),
        ("confidence_level", 95),
        ("confidence_level", float("nan")),

        ("convergence_paths", ()),
        ("convergence_paths", (100,)),
        ("convergence_paths", (100, 100)),
        ("convergence_paths", (1, 100)),
        ("n_repetitions", 1),
    ],
)
def test_rejects_invalid_simulation_settings(field, value):
    with pytest.raises(ValueError):
        config.ExperimentConfig(**{field: value})


@pytest.mark.parametrize(
    "field, value",
    [
        ("ticker", None),
        ("rate_series", 3),
        ("trading_days_per_year", 252.5),

        ("n_paths", 10.5),
        ("seed", True),
        ("seed", 1.5),
        ("convergence_paths", [100, 1_000]),
        ("convergence_paths", (100, 200.5)),
        ("n_repetitions", 2.5),
    ],
)
def test_rejects_wrong_setting_types(field, value):
    with pytest.raises((TypeError, ValueError)):
        config.ExperimentConfig(**{field: value})


def test_accepts_one_calendar_year_through_valuation_even_with_later_downloads():
    config.ExperimentConfig(
        start_date="2025-01-01",
        valuation_date="2025-12-31",
        end_date_exclusive="2026-02-01",
    )


def test_leap_day_start_completes_one_year_on_february_28():
    config.ExperimentConfig(start_date="2024-02-29", valuation_date="2025-02-28")


def test_rejects_one_day_short_of_a_year_from_leap_day():
    with pytest.raises(ValueError, match="one calendar year"):
        config.ExperimentConfig(start_date="2024-02-29", valuation_date="2025-02-27")


def test_accepts_small_valid_simulation_and_zero_seed():
    config.ExperimentConfig(n_paths=2, seed=0, convergence_paths=(2, 10), n_repetitions=2)


def test_cannot_reassign_seed():
    experiment = config.ExperimentConfig()

    with pytest.raises(FrozenInstanceError):
        experiment.seed = 123


def test_cannot_delete_ticker():
    experiment = config.ExperimentConfig()

    with pytest.raises(FrozenInstanceError):
        del experiment.ticker


def test_cannot_modify_convergence_paths_in_place():
    experiment = config.ExperimentConfig()

    with pytest.raises(TypeError):
        experiment.convergence_paths[0] = 500
