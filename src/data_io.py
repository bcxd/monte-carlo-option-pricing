"""Persist daily data snapshots and read them without network access."""

import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.config import ExperimentConfig

SNAPSHOT_VERSION = 1
DATE_FORMAT = "%Y-%m-%d"
YIELD_UNIT = "percent per year"
STOCK_SOURCE = "Yahoo Finance"
RATE_SOURCE = "FRED"
ACQUISITION_FIELDS = (
    "ticker", "rate_series", "start_date", "end_date_exclusive", "valuation_date", "interval"
)


def save_raw_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write daily observations with the provider's local date and index name."""

    if frame.empty:
        raise ValueError("Cannot save an empty frame")

    path.parent.mkdir(parents=True, exist_ok=True)

    # Open outside the cleanup block so an existing file is never removed.
    stream = path.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            frame.to_csv(stream, date_format=DATE_FORMAT, lineterminator="\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    return path


def _csv_name(identifier: str) -> str:
    """Keep provider identifiers inside the snapshot directory on Windows and POSIX."""

    if not isinstance(identifier, str) or not identifier.strip() or any(
        char in identifier for char in "/\\:"
    ):
        raise ValueError("Invalid snapshot identifier")
    return f"{identifier}.csv"


def _file_metadata(path: Path, source: str) -> dict:
    """Derive the file description and digest from the same saved bytes."""

    content = path.read_bytes()
    frame = pd.read_csv(BytesIO(content))

    return {
        "source": source,
        "filename": path.name,
        "row_count": len(frame),
        "columns": list(frame.columns),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def build_metadata(
    directory: Path, config: ExperimentConfig, *, retrieved_at: datetime
) -> dict:
    """Record the requested local dates and the UTC retrieval timestamp."""

    if retrieved_at.utcoffset() is None:
        raise ValueError("retrieved_at requires a timezone")

    timestamp = retrieved_at.astimezone(timezone.utc).isoformat()
    stock = _file_metadata(directory / _csv_name(config.ticker), STOCK_SOURCE)
    rates = _file_metadata(directory / _csv_name(config.rate_series), RATE_SOURCE)
    rates["unit"] = YIELD_UNIT

    return {
        "version": SNAPSHOT_VERSION,
        "retrieved_at_utc": timestamp.replace("+00:00", "Z"),
        **{name: getattr(config, name) for name in ACQUISITION_FIELDS},
        "stock": stock,
        "rates": rates,
    }


def save_snapshot(
    prices: pd.DataFrame,
    rates: pd.DataFrame,
    config: ExperimentConfig,
    directory: Path,
    *,
    retrieved_at: datetime,
) -> Path:
    """Write the pair of daily series into a new snapshot directory."""

    stock_name = _csv_name(config.ticker)
    rate_name = _csv_name(config.rate_series)

    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)

    # Stage on the same filesystem. Only a complete, readable bundle becomes visible.
    with TemporaryDirectory(dir=directory.parent, prefix=".staging-") as temporary:
        stage = Path(temporary) / "snapshot"
        save_raw_csv(prices, stage / stock_name)
        save_raw_csv(rates, stage / rate_name)

        metadata = build_metadata(stage, config, retrieved_at=retrieved_at)
        with (stage / "metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)

        load_snapshot(stage)
        stage.rename(directory)

    return directory


def _read_daily_csv(path: Path, details: dict, source: str) -> pd.DataFrame:
    """Verify and parse the same bytes so the check covers exactly what we use."""

    if details.get("filename") != path.name or details.get("source") != source:
        raise ValueError(f"Unexpected source or filename for {path.name}")

    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != details.get("sha256"):
        raise ValueError(f"SHA-256 mismatch for {path.name}")

    frame = pd.read_csv(
        BytesIO(content), index_col=0, parse_dates=[0], date_format=DATE_FORMAT
    )
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.hasnans:
        raise ValueError(f"Invalid daily dates in {path.name}")
    count = details.get("row_count")
    if frame.empty or type(count) is not int or len(frame) != count:
        raise ValueError(f"Unexpected row count for {path.name}")
    if [frame.index.name, *frame.columns] != details.get("columns"):
        raise ValueError(f"Unexpected columns for {path.name}")

    return frame


def _check_metadata(metadata: dict) -> ExperimentConfig:
    """Reconstruct the acquisition settings used for this snapshot."""

    if not isinstance(metadata, dict):
        raise ValueError("Snapshot metadata must be a JSON object")

    version = metadata.get("version")
    if type(version) is not int or version != SNAPSHOT_VERSION:
        raise ValueError("Missing or unsupported snapshot metadata version")
    if not all(isinstance(metadata.get(key), dict) for key in ("stock", "rates")):
        raise ValueError("Missing stock or rates metadata")
    if metadata["rates"].get("unit") != YIELD_UNIT:
        raise ValueError("Unexpected yield unit")

    try:
        config = ExperimentConfig(**{key: metadata[key] for key in ACQUISITION_FIELDS})
        retrieved = datetime.fromisoformat(metadata["retrieved_at_utc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid acquisition metadata") from exc
    if retrieved.tzinfo != timezone.utc:
        raise ValueError("Retrieval time must be UTC")

    return config


def load_snapshot(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return stock, rates and metadata offline. Dates are timezone-free local days."""

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    config = _check_metadata(metadata)

    prices = _read_daily_csv(
        directory / _csv_name(config.ticker), metadata["stock"], STOCK_SOURCE
    )
    rates = _read_daily_csv(
        directory / _csv_name(config.rate_series), metadata["rates"], RATE_SOURCE
    )

    if config.rate_series not in rates.columns or "Close" not in prices.columns:
        raise ValueError("Snapshot is missing the configured series or stock close")

    start = pd.Timestamp(config.start_date)
    end = pd.Timestamp(config.end_date_exclusive)
    for name, frame in (("stock", prices), ("rates", rates)):
        if frame.index.min() < start or frame.index.max() >= end:
            raise ValueError(f"{name} dates fall outside the acquisition window")

    return prices, rates, metadata
