import json
import subprocess
from datetime import datetime, timezone

import pandas as pd
import pytest

from src import artifacts

CREATED = datetime(2026, 12, 24, 1, 2, 3, tzinfo=timezone.utc)
TABLE = pd.DataFrame({"n_paths": [100], "price": [0.1 + 0.2]})


def _save(folder, metadata=None, draw_figure=None):
    return artifacts.save_experiment(
        folder / "run",
        metadata={"seed": 42} if metadata is None else metadata,
        tables={"convergence_runs": TABLE},
        draw_figure=draw_figure or (lambda path: path.write_bytes(b"figure")),
    )


def test_run_id_names_the_utc_time_and_commit():
    assert artifacts.build_run_id(CREATED, "abcdef1234567") == "20261224T010203Z_abcdef1"

    with pytest.raises(ValueError, match="timezone"):
        artifacts.build_run_id(datetime(2026, 12, 24), "abcdef1234567")


def test_saved_run_can_be_read_back_exactly(tmp_path):
    folder = _save(tmp_path)

    assert {path.name for path in folder.iterdir()} == {
        "metadata.json", "convergence_runs.csv", "convergence.png"
    }
    assert json.loads((folder / "metadata.json").read_text(encoding="utf-8")) == {"seed": 42}
    pd.testing.assert_frame_equal(
        pd.read_csv(folder / "convergence_runs.csv"), TABLE, check_exact=True
    )


def test_existing_run_is_never_overwritten(tmp_path):
    folder = _save(tmp_path)

    with pytest.raises(FileExistsError):
        _save(tmp_path, metadata={"seed": 7})

    assert json.loads((folder / "metadata.json").read_text(encoding="utf-8")) == {"seed": 42}


def test_failed_save_leaves_nothing_behind(tmp_path):
    def fail(path):
        raise RuntimeError("drawing failed")

    with pytest.raises(RuntimeError, match="drawing failed"):
        _save(tmp_path, draw_figure=fail)
    with pytest.raises(ValueError):
        _save(tmp_path, metadata={"price": float("nan")})

    assert list(tmp_path.iterdir()) == []


def test_environment_records_versions():
    environment = artifacts.describe_environment()

    assert environment["packages"]["numpy"]
    assert environment["packages"]["scipy"]
    assert environment["python"].startswith("3.")


def test_code_records_the_commit_and_uncommitted_changes(tmp_path):
    def git(*arguments):
        identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com")
        subprocess.run(["git", *identity, *arguments], cwd=tmp_path, check=True)

    git("init", "--quiet")
    git("commit", "--quiet", "--allow-empty", "--message", "first")

    clean = artifacts.describe_code(tmp_path)
    (tmp_path / "new.txt").write_text("change")
    changed = artifacts.describe_code(tmp_path)

    assert len(clean["commit"]) == 40
    assert clean["dirty"] is False
    assert changed == {"commit": clean["commit"], "dirty": True}


def test_code_without_git_history_is_recorded_as_unknown(tmp_path):
    # A ZIP downloaded from GitHub has no .git folder, but must still run.
    assert artifacts.describe_code(tmp_path) == {"commit": "unknown", "dirty": None}
