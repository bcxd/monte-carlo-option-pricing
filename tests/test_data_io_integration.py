"""Exercise both live providers, disk persistence and offline replay together."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.config import ExperimentConfig
from src.data_fetch import fetch_risk_free_rate, fetch_stock_history
from src.data_io import load_snapshot, save_snapshot


@pytest.mark.integration
def test_live_snapshot_round_trip(tmp_path):
    config = ExperimentConfig()
    prices = fetch_stock_history(config)
    rates = fetch_risk_free_rate(config)
    retrieved = datetime.now(timezone.utc)

    folder = save_snapshot(
        prices, rates, config, tmp_path / "live", retrieved_at=retrieved
    )
    stock_copy, rate_copy, metadata = load_snapshot(folder)

    # Compare local calendar dates using the same datetime storage resolution.
    for original, restored in ((prices, stock_copy), (rates, rate_copy)):
        expected = original.copy()
        expected.index = original.index.tz_localize(None).as_unit("us")
        pd.testing.assert_frame_equal(restored, expected, check_freq=False, check_exact=True)
    assert metadata["stock"]["row_count"] == len(prices)
    assert metadata["rates"]["row_count"] == len(rates)
    print(f"Verified {len(prices)} stock rows and {len(rates)} rate rows")
