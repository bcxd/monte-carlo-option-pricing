"""Run the whole pricing experiment from a saved snapshot, without the network."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.artifacts import (
    REPOSITORY,
    build_run_id,
    describe_code,
    describe_environment,
    save_experiment,
)
from src.black_scholes import black_scholes_call
from src.config import ExperimentConfig
from src.convergence import run_convergence, summarize_convergence
from src.data_io import load_snapshot
from src.features import build_pricing_inputs
from src.monte_carlo import monte_carlo_call
from src.plots import plot_convergence
from src.statistical_tests import ALPHA, build_hypothesis_table, compare_price

OPTION_FIELDS = (
    "spot", "strike", "rate", "volatility", "maturity_years", "dividend_yield"
)


def run_experiment(
    snapshot: Path, results: Path, config: ExperimentConfig, *, created_at: datetime
) -> Path:
    """Price the call both ways, test the estimator and save the run."""

    code = describe_code(REPOSITORY)
    prices, rates, source = load_snapshot(snapshot)
    inputs = build_pricing_inputs(prices, rates, config)
    option = {name: getattr(inputs, name) for name in OPTION_FIELDS}

    # Separate streams keep the repeated study independent of the main estimate.
    streams = {"main": config.seed, "convergence": [config.seed, 1]}

    reference = black_scholes_call(**option)
    estimate = monte_carlo_call(
        **option,
        n_paths=config.n_paths,
        confidence_level=config.confidence_level,
        rng=np.random.default_rng(streams["main"]),
    )
    comparison = compare_price(estimate["price"], estimate["standard_error"], reference)

    runs = run_convergence(
        inputs,
        config.convergence_paths,
        config.n_repetitions,
        config.confidence_level,
        rng=np.random.default_rng(streams["convergence"]),
    )
    summary = summarize_convergence(runs, reference)
    hypotheses = build_hypothesis_table(runs, summary, reference, config.confidence_level)

    timestamp = created_at.astimezone(timezone.utc).isoformat(timespec="seconds")
    metadata = {
        "created_at_utc": timestamp.replace("+00:00", "Z"),
        "code": code,
        "environment": describe_environment(),
        "snapshot": {
            "id": snapshot.name,
            "retrieved_at_utc": source["retrieved_at_utc"],
            "stock_sha256": source["stock"]["sha256"],
            "rates_sha256": source["rates"]["sha256"],
        },
        "config": asdict(config),
        "random_streams": streams,
        "alpha": ALPHA,
        "pricing_inputs": asdict(inputs),
        "result": {
            "black_scholes_price": reference,
            "monte_carlo": estimate,
            "difference": estimate["price"] - reference,
            **comparison,
        },
    }

    return save_experiment(
        results / build_run_id(created_at, code["commit"]),
        metadata,
        tables={
            "convergence_runs": runs,
            "convergence_summary": summary,
            "hypothesis_tests": hypotheses,
        },
        draw_figure=lambda path: plot_convergence(runs, summary, reference, path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="folder such as data/raw/<snapshot_id>")
    parser.add_argument("--results", type=Path, default=Path("results/runs"))
    arguments = parser.parse_args()

    folder = run_experiment(
        arguments.snapshot,
        arguments.results,
        ExperimentConfig(),
        created_at=datetime.now(timezone.utc),
    )
    print(folder)


if __name__ == "__main__":
    main()
