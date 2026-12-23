"""Draw the convergence figure used in the report."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"


def _style(axes, title: str, ylabel: str) -> None:
    axes.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold", pad=10)
    axes.set_xlabel("Number of paths (log scale)", color=MUTED)
    axes.set_ylabel(ylabel, color=MUTED)
    axes.tick_params(colors=MUTED, length=0, which="both")
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side, spine in axes.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def plot_convergence(
    runs: pd.DataFrame, summary: pd.DataFrame, reference_price: float, path: Path
) -> None:
    """Show estimates closing in on Black-Scholes and their spread shrinking."""

    paths = summary["n_paths"].to_numpy(dtype=float)
    repetitions = int(summary["n_repetitions"].min())
    low, high = runs.groupby("n_paths")["price"].quantile([0.025, 0.975]).unstack().to_numpy().T
    mean = summary["mean_price"].to_numpy()

    figure = Figure(figsize=(11, 4.6), layout="constrained")
    left, right = figure.subplots(1, 2)

    _style(left, "Estimates close in on Black-Scholes", "Call price (USD)")
    left.set_xscale("log")
    left.axhline(reference_price, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1,
                 label=f"Black-Scholes price: {reference_price:.4f}")
    left.vlines(paths, low, high, color=BLUE, linewidth=2, zorder=2,
                label=f"Middle 95% of {repetitions} estimates")
    left.plot(paths, mean, "o", color=BLUE, markersize=8, markeredgecolor="white",
              markeredgewidth=1.5, zorder=3, label=f"Mean of {repetitions} estimates")

    _style(right, "Spread falls with the square root of paths", "USD (log scale)")
    right.set_xscale("log")
    right.set_yscale("log")
    spread = summary["price_sd"].to_numpy()
    guide = spread[0] * np.sqrt(paths[0] / paths)
    right.plot(paths, guide, color=MUTED, linewidth=1.5, dashes=(4, 2.7), zorder=1,
               label="Slope of -1/2 from the first point")
    right.plot(paths, spread, "o", color=BLUE, markersize=8, markeredgecolor="white",
               markeredgewidth=1.5, zorder=2, label="SD of the estimates")
    right.plot(paths, summary["mean_standard_error"], "D", markerfacecolor="none",
               markeredgecolor=ORANGE, markeredgewidth=2, markersize=13, zorder=3,
               label="Mean reported standard error")

    for axes in (left, right):
        axes.legend(frameon=False, labelcolor=INK, loc="upper right", fontsize=9)

    figure.savefig(path, dpi=200, facecolor="white", format="png")
