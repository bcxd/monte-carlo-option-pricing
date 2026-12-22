from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite


def _parse_date(name: str, value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid YYYY-MM-DD date") from exc

    if parsed.isoformat() != value:
        raise ValueError(f"{name} must use YYYY-MM-DD")

    return parsed


def _require_integer(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _require_finite(name: str, value: float) -> None:
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated settings for one European call pricing experiment."""

    ticker: str = "BRK-B"
    start_date: str = "2024-01-01"
    end_date_exclusive: str = "2026-01-01"
    valuation_date: str = "2025-12-31"
    interval: str = "1d"
    trading_days_per_year: int = 252
    rate_series: str = "DGS3MO"

    strike_ratio: float = 1.0
    maturity_years: float = 0.25
    dividend_yield: float = 0.0

    n_paths: int = 1_000_000
    seed: int = 42
    confidence_level: float = 0.95
    convergence_paths: tuple[int, ...] = (100, 1_000, 10_000, 100_000, 1_000_000)
    n_repetitions: int = 500

    def __post_init__(self) -> None:
        self._validate_market_data()
        self._validate_option()
        self._validate_simulation()

    def _validate_market_data(self) -> None:
        for name, value in (("ticker", self.ticker), ("rate_series", self.rate_series)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

        if self.interval != "1d":
            raise ValueError("interval must be '1d' for daily returns")

        _require_integer("trading_days_per_year", self.trading_days_per_year, 1)

        self._validate_date_window()

    def _validate_date_window(self) -> None:
        """Count history through the valuation day, even if downloads end later."""

        start = _parse_date("start_date", self.start_date)
        end = _parse_date("end_date_exclusive", self.end_date_exclusive)
        valuation = _parse_date("valuation_date", self.valuation_date)

        if not start <= valuation < end:
            raise ValueError("Expected start_date <= valuation_date < end_date_exclusive")

        # A window starting Feb 29 runs through Feb 28 of the following year.
        if (start.month, start.day) == (2, 29):
            anniversary = date(start.year + 1, 3, 1)
        else:
            anniversary = start.replace(year=start.year + 1)

        if valuation + timedelta(days=1) < anniversary:
            raise ValueError("At least one calendar year is required through valuation_date")

    def _validate_option(self) -> None:
        _require_finite("strike_ratio", self.strike_ratio)
        _require_finite("maturity_years", self.maturity_years)
        _require_finite("dividend_yield", self.dividend_yield)

        if self.strike_ratio <= 0:
            raise ValueError("strike_ratio must be positive")
        if self.maturity_years <= 0:
            raise ValueError("maturity_years must be positive")
        if self.dividend_yield < 0:
            raise ValueError("dividend_yield must be non-negative")

    def _validate_simulation(self) -> None:
        _require_integer("n_paths", self.n_paths, 2)
        _require_integer("seed", self.seed, 0)
        _require_integer("n_repetitions", self.n_repetitions, 2)

        _require_finite("confidence_level", self.confidence_level)
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be strictly between 0 and 1")

        self._validate_convergence_paths()

    def _validate_convergence_paths(self) -> None:
        if not isinstance(self.convergence_paths, tuple):
            raise TypeError("convergence_paths must be a tuple")

        for count in self.convergence_paths:
            _require_integer("convergence_paths entry", count, 2)

        if len(set(self.convergence_paths)) < 2:
            raise ValueError("convergence_paths needs at least two distinct path counts")
