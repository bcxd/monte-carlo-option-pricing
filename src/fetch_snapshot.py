"""Download market data, save it untouched, then check that it can be used."""

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from src.config import ExperimentConfig
from src.data_fetch import fetch_risk_free_rate, fetch_stock_history
from src.data_io import load_snapshot, save_snapshot
from src.data_validation import build_validation_report


def fetch_snapshot(raw: Path, config: ExperimentConfig, *, retrieved_at: datetime) -> Path:
    """Download both series and save them before any check, so bad data stays on record."""

    prices = fetch_stock_history(config)
    rates = fetch_risk_free_rate(config)

    folder = raw / f"{retrieved_at.astimezone(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    return save_snapshot(prices, rates, config, folder, retrieved_at=retrieved_at)


def find_problems(folder: Path, config: ExperimentConfig) -> list[str]:
    """Validate the saved files, as the experiment will, and list what is wrong."""

    prices, rates, _ = load_snapshot(folder)
    try:
        stock = build_validation_report(prices, rates, config)["stock"]
    except ValueError as error:
        return [str(error)]

    problems = []
    if stock["missing_sessions"]:
        problems.append(f"Missing trading days: {', '.join(stock['missing_sessions'])}")
    if stock["unexpected_dates"]:
        problems.append(f"Unexpected dates: {', '.join(stock['unexpected_dates'])}")
    return problems


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    raw = parser.parse_args(arguments).raw

    config = ExperimentConfig()
    folder = fetch_snapshot(raw, config, retrieved_at=datetime.now(timezone.utc))
    problems = find_problems(folder, config)
    if problems:
        sys.exit(f"Do not use {folder}: {'; '.join(problems)}")

    print(f"Ready to use: {folder}")


if __name__ == "__main__":
    main()
