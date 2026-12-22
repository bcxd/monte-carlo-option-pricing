import hashlib
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from src import data_io
from src.config import ExperimentConfig

RETRIEVED = datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc)


@pytest.fixture
def prices():
    return pd.DataFrame(
        {"Close": [100.1, 101.2], "Adj Close": [99.8, 101.2]},
        index=pd.DatetimeIndex(
            ["2024-03-08", "2024-03-11"], tz="America/New_York", name="Date"
        ),
    )


@pytest.fixture
def rates():
    return pd.DataFrame(
        {"DGS3MO": [4.25, None, 3.67]},
        index=pd.DatetimeIndex(
            ["2024-03-08", "2024-03-11", "2024-03-12"], name="observation_date"
        ),
    )


def test_save_raw_csv_writes_stock_prices_with_local_trading_dates(tmp_path):
    prices = pd.DataFrame(
        {
            "Close": [100.25, 101.50],
            "Adj Close": [99.75, 101.50],
            "Dividends": [0.0, 0.5],
            "Stock Splits": [0.0, 0.0],
        },
        index=pd.DatetimeIndex(
            ["2024-03-08", "2024-03-11"], tz="America/New_York", name="Date"
        ),
    )
    original = prices.copy()
    path = tmp_path / "raw" / "BRK-B.csv"

    saved = data_io.save_raw_csv(prices, path)

    assert saved == path
    assert path.is_file()
    expected = original.reset_index()
    expected["Date"] = ["2024-03-08", "2024-03-11"]
    pd.testing.assert_frame_equal(pd.read_csv(path), expected)
    pd.testing.assert_frame_equal(prices, original)


def test_save_raw_csv_preserves_fred_percent_and_missing_observations(tmp_path):
    rates = pd.DataFrame(
        {"DGS3MO": [4.25, None, 3.67]},
        index=pd.DatetimeIndex(
            ["2024-07-03", "2024-07-04", "2024-07-05"], name="observation_date"
        ),
    )
    original = rates.copy()
    path = tmp_path / "raw" / "DGS3MO.csv"

    saved = data_io.save_raw_csv(rates, path)

    assert saved == path
    assert path.is_file()
    expected = pd.DataFrame(
        {
            "observation_date": ["2024-07-03", "2024-07-04", "2024-07-05"],
            "DGS3MO": [4.25, None, 3.67],
        }
    )
    pd.testing.assert_frame_equal(pd.read_csv(path), expected)
    pd.testing.assert_frame_equal(rates, original)


def test_save_raw_csv_never_overwrites_an_existing_file(tmp_path, prices):
    path = tmp_path / "prices.csv"
    path.write_bytes(b"original snapshot")
    with pytest.raises(FileExistsError):
        data_io.save_raw_csv(prices, path)
    assert path.read_bytes() == b"original snapshot"


def test_empty_frame_is_rejected_before_writing(tmp_path):
    path = tmp_path / "empty.csv"
    with pytest.raises(ValueError):
        data_io.save_raw_csv(pd.DataFrame(), path)
    assert not path.exists()


def test_metadata_describes_both_files(tmp_path, prices, rates):
    stock = data_io.save_raw_csv(prices, tmp_path / "BRK-B.csv")
    data_io.save_raw_csv(rates, tmp_path / "DGS3MO.csv")

    meta = data_io.build_metadata(tmp_path, ExperimentConfig(), retrieved_at=RETRIEVED)

    assert meta["retrieved_at_utc"] == "2026-01-02T10:00:00Z"
    assert meta["ticker"] == "BRK-B"
    assert meta["rate_series"] == "DGS3MO"
    assert meta["start_date"] == "2024-01-01"
    assert meta["end_date_exclusive"] == "2026-01-01"
    assert meta["interval"] == "1d"
    assert meta["stock"]["row_count"] == 2
    assert meta["stock"]["filename"] == stock.name
    assert meta["stock"]["source"] == "Yahoo Finance"
    assert meta["stock"]["sha256"] == hashlib.sha256(stock.read_bytes()).hexdigest()
    assert meta["rates"]["row_count"] == 3
    assert meta["rates"]["source"] == "FRED"
    assert meta["rates"]["unit"] == "percent per year"


def test_metadata_rejects_ambiguous_retrieval_time(tmp_path):
    with pytest.raises(ValueError, match="timezone"):
        data_io.build_metadata(tmp_path, ExperimentConfig(), retrieved_at=datetime(2026, 1, 2))


@pytest.fixture
def snapshot(tmp_path, prices, rates):
    return data_io.save_snapshot(
        prices, rates, ExperimentConfig(), tmp_path / "raw" / "study", retrieved_at=RETRIEVED
    )


def test_snapshot_contains_exactly_two_csvs_and_metadata(snapshot):
    assert {p.name for p in snapshot.iterdir()} == {"BRK-B.csv", "DGS3MO.csv", "metadata.json"}
    meta = json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))
    assert meta["rates"]["sha256"] == hashlib.sha256((snapshot / "DGS3MO.csv").read_bytes()).hexdigest()


def test_snapshot_cannot_be_replaced(snapshot, prices, rates):
    before = {p.name: p.read_bytes() for p in snapshot.iterdir()}
    with pytest.raises(FileExistsError):
        data_io.save_snapshot(prices * 2, rates, ExperimentConfig(), snapshot, retrieved_at=RETRIEVED)
    assert before == {p.name: p.read_bytes() for p in snapshot.iterdir()}


def test_snapshot_uses_custom_identifiers(tmp_path, prices, rates):
    config = ExperimentConfig(ticker="AAPL", rate_series="DGS1")
    folder = data_io.save_snapshot(
        prices, rates.rename(columns={"DGS3MO": "DGS1"}), config, tmp_path / "custom",
        retrieved_at=RETRIEVED,
    )
    assert (folder / "AAPL.csv").is_file()
    assert (folder / "DGS1.csv").is_file()


def test_load_snapshot_restores_local_dates_and_values(snapshot, prices, rates):
    loaded_prices, loaded_rates, meta = data_io.load_snapshot(snapshot)
    pd.testing.assert_frame_equal(loaded_prices, prices.tz_localize(None), check_exact=True)
    pd.testing.assert_frame_equal(loaded_rates, rates, check_exact=True)
    assert meta == json.loads((snapshot / "metadata.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("missing", ["metadata.json", "BRK-B.csv", "DGS3MO.csv"])
def test_load_snapshot_requires_all_three_files(snapshot, missing):
    (snapshot / missing).unlink()
    with pytest.raises(FileNotFoundError):
        data_io.load_snapshot(snapshot)


@pytest.mark.parametrize("name", ["BRK-B.csv", "DGS3MO.csv"])
def test_load_rejects_changed_csv_bytes(snapshot, name):
    with (snapshot / name).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        data_io.load_snapshot(snapshot)


@pytest.mark.parametrize(
    "section, key, wrong",
    [
        ("stock", "row_count", 100),
        ("stock", "row_count", 2.0),
        ("stock", "filename", "../other.csv"),
        ("rates", "columns", ["observation_date", "OTHER"]),
        ("rates", "source", "unknown"),
        ("rates", "unit", "decimal"),
    ],
)
def test_load_rejects_inconsistent_file_metadata(snapshot, section, key, wrong):
    path = snapshot / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta[section][key] = wrong
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        data_io.load_snapshot(snapshot)


@pytest.mark.parametrize("invalid", ["{}", "[]", "not-json"])
def test_load_rejects_invalid_manifest(snapshot, invalid):
    (snapshot / "metadata.json").write_text(invalid, encoding="utf-8")
    with pytest.raises(ValueError):
        data_io.load_snapshot(snapshot)


def test_snapshot_rejects_identifier_used_as_directory(tmp_path, prices, rates):
    with pytest.raises(ValueError, match="identifier"):
        data_io.save_snapshot(
            prices, rates, ExperimentConfig(ticker="../outside"), tmp_path / "study",
            retrieved_at=RETRIEVED,
        )
    assert not (tmp_path / "outside.csv").exists()


def test_failed_standalone_csv_write_removes_partial_file(tmp_path, prices, monkeypatch):
    def fail_write(stream, **kwargs):
        stream.write("Date,Close")
        raise OSError("disk full")

    monkeypatch.setattr(prices, "to_csv", fail_write)
    path = tmp_path / "prices.csv"
    with pytest.raises(OSError, match="disk full"):
        data_io.save_raw_csv(prices, path)
    assert not path.exists()


@pytest.mark.parametrize("failure_stage", ["second_csv", "metadata"])
def test_incomplete_snapshot_is_never_published(tmp_path, prices, rates, monkeypatch, failure_stage):
    folder = tmp_path / "snapshot"
    other = tmp_path / "keep.txt"
    other.write_bytes(b"existing")

    def fail_write(*args, **kwargs):
        assert not folder.exists()
        raise OSError("disk full")

    if failure_stage == "second_csv":
        monkeypatch.setattr(rates, "to_csv", fail_write)
    else:
        monkeypatch.setattr(data_io.json, "dump", fail_write)

    with pytest.raises(OSError, match="disk full"):
        data_io.save_snapshot(prices, rates, ExperimentConfig(), folder, retrieved_at=RETRIEVED)
    assert list(tmp_path.iterdir()) == [other]
    assert other.read_bytes() == b"existing"


def test_snapshot_with_wrong_series_is_not_published(tmp_path, prices, rates):
    folder = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="configured series"):
        data_io.save_snapshot(
            prices, rates, ExperimentConfig(rate_series="DGS1"), folder, retrieved_at=RETRIEVED
        )
    assert not folder.exists()


def test_snapshot_converts_retrieval_time_to_utc(tmp_path, prices, rates):
    local_time = datetime(2026, 1, 2, 1, 30, tzinfo=timezone(timedelta(hours=7)))
    folder = data_io.save_snapshot(
        prices, rates, ExperimentConfig(), tmp_path / "study", retrieved_at=local_time
    )
    _, _, meta = data_io.load_snapshot(folder)
    assert meta["retrieved_at_utc"] == "2026-01-01T18:30:00Z"


@pytest.mark.parametrize(
    "field, value",
    [
        ("version", True),
        ("version", 2),
        ("retrieved_at_utc", "2026-01-02T10:00:00"),
        ("retrieved_at_utc", "2026-01-02T10:00:00+07:00"),
        ("start_date", "2024-03-09"),  # Excludes the first observation in the CSVs.
    ],
)
def test_load_checks_metadata_values(snapshot, field, value):
    path = snapshot / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta[field] = value
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError):
        data_io.load_snapshot(snapshot)


def test_snapshot_rejects_rate_on_exclusive_end(tmp_path, prices, rates):
    rates.loc[pd.Timestamp("2026-01-01")] = 4.0
    folder = tmp_path / "study"
    with pytest.raises(ValueError, match="window"):
        data_io.save_snapshot(
            prices, rates, ExperimentConfig(), folder, retrieved_at=RETRIEVED
        )
    assert not folder.exists()
