"""Check validation together with snapshot storage. Only the marked test uses the network."""

import socket
from datetime import datetime, timezone

import exchange_calendars as xcals
import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.data_fetch import fetch_risk_free_rate, fetch_stock_history
from src.data_io import load_snapshot, save_snapshot
from src.data_validation import build_validation_report

RETRIEVED = datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("This test must stay offline")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def market_data():
    """Synthetic prices on real NYSE sessions and yields that skip market holidays."""

    calendar = xcals.get_calendar("XNYS", start="2023-12-20", end="2026-01-10")
    sessions = calendar.sessions_in_range("2024-01-02", "2025-12-31")
    close = [100 + day / 8 for day in range(len(sessions))]
    prices = pd.DataFrame(
        {"Close": close, "Adj Close": close, "Dividends": 0.0, "Stock Splits": 0.0},
        index=sessions.tz_localize("America/New_York").rename("Date"),
    )

    weekdays = pd.bdate_range("2024-01-01", "2025-12-31", name="observation_date")
    rates = pd.DataFrame({"DGS3MO": 4.25}, index=weekdays)
    rates.loc[~weekdays.isin(sessions), "DGS3MO"] = None
    return prices, rates


def _report_after_replay(prices, rates, config, folder):
    save_snapshot(prices, rates, config, folder, retrieved_at=RETRIEVED)
    stock_copy, rate_copy, _ = load_snapshot(folder)
    return build_validation_report(stock_copy, rate_copy, config)


def test_replayed_snapshot_gives_the_same_report_offline(no_network, market_data, tmp_path):
    prices, rates = market_data
    config = ExperimentConfig()

    replayed = _report_after_replay(prices, rates, config, tmp_path / "snapshot")

    prices.index = prices.index.tz_localize(None)
    assert replayed == build_validation_report(prices, rates, config)
    assert replayed["passed"] is True
    assert replayed["stock"]["row_count"] == 502
    assert replayed["stock"]["latest"]["date"] == "2025-12-31"
    assert "2025-12-25" in replayed["rates"]["missing_dates"]


def test_values_after_valuation_never_change_the_report(no_network, market_data, tmp_path):
    prices, rates = market_data
    config = ExperimentConfig(valuation_date="2025-06-30")
    before = _report_after_replay(prices, rates, config, tmp_path / "before")

    prices.loc["2025-07-01":, ["Close", "Adj Close"]] = 9999.0
    rates.loc["2025-07-01":, "DGS3MO"] = 99.0
    after = _report_after_replay(prices, rates, config, tmp_path / "after")

    assert before == after
    assert after["stock"]["latest"]["date"] == "2025-06-30"
    assert after["stock"]["rows_after_valuation"] > 0


def test_missing_session_survives_storage_and_fails_the_report(
    no_network, market_data, tmp_path
):
    prices, rates = market_data
    incomplete = prices[prices.index.strftime("%Y-%m-%d") != "2025-03-14"]

    report = _report_after_replay(incomplete, rates, ExperimentConfig(), tmp_path / "gap")

    assert report["passed"] is False
    assert report["stock"]["missing_sessions"] == ("2025-03-14",)


@pytest.mark.integration
def test_live_data_passes_validation_after_replay(tmp_path):
    config = ExperimentConfig()
    prices = fetch_stock_history(config)
    rates = fetch_risk_free_rate(config)

    report = _report_after_replay(prices, rates, config, tmp_path / "live")

    assert report["passed"] is True
    assert report["stock"]["latest"]["date"] == config.valuation_date
    print(report["stock"]["latest"], report["rates"]["latest"])
