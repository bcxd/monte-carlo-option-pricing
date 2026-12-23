from datetime import datetime, timezone

import exchange_calendars as xcals
import pandas as pd
import pytest

from src import fetch_snapshot
from src.config import ExperimentConfig
from src.data_io import load_snapshot

RETRIEVED = datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def market(monkeypatch):
    """Replace both providers with synthetic data that a test can damage first."""

    calendar = xcals.get_calendar("XNYS", start="2023-12-20", end="2026-01-10")
    sessions = calendar.sessions_in_range("2024-01-02", "2025-12-31")
    days = pd.bdate_range("2024-01-01", "2025-12-31", name="observation_date")
    data = {
        "prices": pd.DataFrame(
            {"Close": 100.0, "Adj Close": 100.0, "Dividends": 0.0, "Stock Splits": 0.0},
            index=sessions.rename("Date"),
        ),
        "rates": pd.DataFrame({"DGS3MO": 4.0}, index=days),
    }
    monkeypatch.setattr(fetch_snapshot, "fetch_stock_history", lambda config: data["prices"])
    monkeypatch.setattr(fetch_snapshot, "fetch_risk_free_rate", lambda config: data["rates"])
    return data


def _fetch(folder):
    return fetch_snapshot.fetch_snapshot(folder, ExperimentConfig(), retrieved_at=RETRIEVED)


def test_good_download_is_saved_and_has_no_problems(market, tmp_path):
    folder = _fetch(tmp_path)

    assert folder == tmp_path / "20260102T100000000000Z"
    prices, rates, _ = load_snapshot(folder)
    assert (len(prices), len(rates)) == (len(market["prices"]), len(market["rates"]))
    assert fetch_snapshot.find_problems(folder, ExperimentConfig()) == []


def test_missing_and_unexpected_days_are_reported_and_raw_files_kept(market, tmp_path):
    prices = market["prices"].drop(pd.Timestamp("2025-03-14"))
    prices.loc[pd.Timestamp("2024-07-04")] = [100.0, 100.0, 0.0, 0.0]
    market["prices"] = prices.sort_index()

    folder = _fetch(tmp_path)

    assert fetch_snapshot.find_problems(folder, ExperimentConfig()) == [
        "Missing trading days: 2025-03-14",
        "Unexpected dates: 2024-07-04",
    ]
    assert len(load_snapshot(folder)[0]) == len(prices)


def test_invalid_values_are_reported_and_raw_files_kept(market, tmp_path):
    market["prices"].loc["2025-03-14", "Close"] = -1.0

    folder = _fetch(tmp_path)

    problems = fetch_snapshot.find_problems(folder, ExperimentConfig())
    assert problems == ["Close on 2025-03-14 must be positive, got -1.0"]
    assert load_snapshot(folder)[0].loc["2025-03-14", "Close"] == -1.0


def test_provider_failure_saves_nothing(market, tmp_path, monkeypatch):
    def fail(config):
        raise RuntimeError("FRED is unavailable")

    monkeypatch.setattr(fetch_snapshot, "fetch_risk_free_rate", fail)

    with pytest.raises(RuntimeError, match="FRED is unavailable"):
        _fetch(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_command_succeeds_only_for_usable_data(market, tmp_path, capsys):
    fetch_snapshot.main(["--raw", str(tmp_path / "good")])
    assert "Ready to use" in capsys.readouterr().out

    market["prices"].loc["2025-03-14", "Close"] = -1.0
    with pytest.raises(SystemExit, match="Do not use.*2025-03-14"):
        fetch_snapshot.main(["--raw", str(tmp_path / "bad")])
