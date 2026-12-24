"""Save each experiment run in its own folder with everything needed to repeat it."""

import json
import platform
import subprocess
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

REPOSITORY = Path(__file__).resolve().parent.parent
PACKAGES = ("numpy", "pandas", "scipy", "matplotlib", "exchange-calendars", "yfinance")


def build_run_id(created_at: datetime, commit: str) -> str:
    """Name a run after its UTC time and short commit."""

    if created_at.utcoffset() is None:
        raise ValueError("created_at requires a timezone")
    return f"{created_at.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}_{commit[:7]}"


def describe_code(repository: Path) -> dict[str, str | bool | None]:
    """Return the commit and whether there were uncommitted changes, if Git is there."""

    if not (repository / ".git").exists():
        return {"commit": "unknown", "dirty": None}

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=repository, check=True, capture_output=True, text=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def describe_environment() -> dict:
    """Return the Python, system and package versions."""

    return {
        "python": platform.python_version(),
        "system": platform.platform(),
        "packages": {name: version(name) for name in PACKAGES},
    }


def save_experiment(
    directory: Path,
    metadata: Mapping,
    tables: Mapping[str, pd.DataFrame],
    draw_figure: Callable[[Path], None],
) -> Path:
    """Write metadata, tables and the figure into a new folder, or nothing at all."""

    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)

    # Stage on the same filesystem so that only a complete run becomes visible.
    with TemporaryDirectory(dir=directory.parent, prefix=".staging-") as temporary:
        stage = Path(temporary) / "run"
        stage.mkdir()

        text = json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False)
        (stage / "metadata.json").write_text(text + "\n", encoding="utf-8", newline="\n")
        for name, table in tables.items():
            table.to_csv(stage / f"{name}.csv", index=False, lineterminator="\n")
        draw_figure(stage / "convergence.png")

        stage.rename(directory)

    return directory
