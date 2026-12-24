import json
import socket
from dataclasses import asdict
from datetime import datetime, timezone

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from src import run_experiment
from src.config import ExperimentConfig
from src.data_io import save_snapshot

CREATED = datetime(2026, 12, 24, 1, 2, 3, tzinfo=timezone.utc)


@pytest.fixture
def config():
    return ExperimentConfig(n_paths=2_000, convergence_paths=(50, 200), n_repetitions=20)


@pytest.fixture
def snapshot(tmp_path, monkeypatch, config):
    """Synthetic market data saved like a download, with the network switched off."""

    def refuse(*args, **kwargs):
        raise AssertionError("This test must stay offline")

    monkeypatch.setattr(socket.socket, "connect", refuse)

    calendar = xcals.get_calendar("XNYS", start="2023-12-20", end="2026-01-10")
    sessions = calendar.sessions_in_range("2024-01-02", "2025-12-31")
    close = 100 + np.arange(len(sessions)) % 3
    prices = pd.DataFrame(
        {"Close": close, "Adj Close": close, "Dividends": 0.0, "Stock Splits": 0.0},
        index=sessions.rename("Date"),
    )
    days = pd.bdate_range("2024-01-01", "2025-12-31", name="observation_date")
    rates = pd.DataFrame({"DGS3MO": 4.0}, index=days)
    return save_snapshot(prices, rates, config, tmp_path / "snapshot", retrieved_at=CREATED)


def _run(snapshot, config, folder):
    return run_experiment.run_experiment(snapshot, folder, config, created_at=CREATED)


def test_experiment_saves_everything_needed_to_repeat_it(snapshot, config, tmp_path):
    folder = _run(snapshot, config, tmp_path / "results")

    assert {path.name for path in folder.iterdir()} == {
        "metadata.json",
        "convergence_runs.csv",
        "convergence_summary.csv",
        "hypothesis_tests.csv",
        "convergence.png",
    }
    assert len(pd.read_csv(folder / "convergence_runs.csv")) == 40
    assert len(pd.read_csv(folder / "convergence_summary.csv")) == 2
    assert len(pd.read_csv(folder / "hypothesis_tests.csv")) == 2
    assert (folder / "convergence.png").read_bytes().startswith(b"\x89PNG")

    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    source = json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["created_at_utc"] == "2026-12-24T01:02:03Z"
    assert metadata["config"] == json.loads(json.dumps(asdict(config)))
    assert metadata["snapshot"]["id"] == "snapshot"
    assert metadata["snapshot"]["stock_sha256"] == source["stock"]["sha256"]
    assert metadata["snapshot"]["rates_sha256"] == source["rates"]["sha256"]
    assert metadata["random_streams"] == {"main": 42, "convergence": [42, 1]}

    result = metadata["result"]
    error = result["monte_carlo"]["price"] - result["black_scholes_price"]
    assert result["z"] == pytest.approx(error / result["monte_carlo"]["standard_error"])


def test_experiment_repeats_exactly_with_the_same_settings(snapshot, config, tmp_path):
    first = _run(snapshot, config, tmp_path / "first")
    second = _run(snapshot, config, tmp_path / "second")

    for name in ("convergence_runs", "convergence_summary", "hypothesis_tests"):
        assert (first / f"{name}.csv").read_bytes() == (second / f"{name}.csv").read_bytes()


def test_convergence_does_not_reuse_the_main_draws(snapshot, tmp_path):
    config = ExperimentConfig(n_paths=50, convergence_paths=(50, 200), n_repetitions=2)

    folder = _run(snapshot, config, tmp_path / "results")

    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    first = pd.read_csv(folder / "convergence_runs.csv")["price"][0]
    assert first != metadata["result"]["monte_carlo"]["price"]
