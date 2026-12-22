from io import BytesIO
from urllib.error import HTTPError, URLError
from unittest.mock import patch

import pandas as pd
import pytest
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

from src import data_fetch
from src.config import ExperimentConfig


@pytest.mark.parametrize(
    "experiment",
    [
        pytest.param(ExperimentConfig(), id="default-brk-b"),
        pytest.param(
            ExperimentConfig(
                ticker="AAPL",
                start_date="2023-01-01",
                end_date_exclusive="2025-01-01",
                valuation_date="2024-12-31",
            ),
            id="custom-ticker-and-window",
        ),
    ],
)
def test_fetch_stock_history_uses_config_and_preserves_source_data(experiment):
    raw = pd.DataFrame(
        {
            "Close": [100.0, None],
            "Adj Close": [99.0, None],
            "Dividends": [1.0, 0.0],
            "Stock Splits": [0.0, 0.0],
        },
        index=pd.DatetimeIndex(["2024-06-03", "2024-06-04"], name="Date"),
    )

    previous = yf.config.debug.hide_exceptions

    with patch("yfinance.Ticker") as ticker:
        history = ticker.return_value.history
        history.return_value = raw.copy()

        result = data_fetch.fetch_stock_history(experiment)

    assert yf.config.debug.hide_exceptions == previous

    ticker.assert_called_once_with(experiment.ticker)
    history.assert_called_once_with(
        start=experiment.start_date,
        end=experiment.end_date_exclusive,
        interval=experiment.interval,
        auto_adjust=False,
        actions=True,
        keepna=True,
        timeout=30,
    )

    pd.testing.assert_frame_equal(result, raw)


@pytest.mark.parametrize(
    "experiment",
    [
        pytest.param(ExperimentConfig(), id="default-dgs3mo"),
        pytest.param(
            ExperimentConfig(
                rate_series="DGS1",
                start_date="2023-01-01",
                end_date_exclusive="2025-01-01",
                valuation_date="2024-12-31",
            ),
            id="custom-series-and-window",
        ),
    ],
)
def test_fetch_risk_free_rate_preserves_percent_and_missing_dates(experiment):
    series = experiment.rate_series
    start = pd.Timestamp(experiment.start_date)
    end = pd.Timestamp(experiment.end_date_exclusive)
    day = pd.Timedelta(days=1)

    csv = (
        f"observation_date,{series}\n"
        f"{start - day:%Y-%m-%d},5.10\n"
        f"{start:%Y-%m-%d},4.25\n"
        f"{start + day:%Y-%m-%d},.\n"
        f"{start + 2 * day:%Y-%m-%d},\n"
        f"{end - day:%Y-%m-%d},3.67\n"
        f"{end:%Y-%m-%d},3.60\n"
    )

    with patch("urllib.request.urlopen", return_value=BytesIO(csv.encode())) as fetch:
        result = data_fetch.fetch_risk_free_rate(experiment)

    fetch.assert_called_once_with(
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", timeout=30
    )

    expected = pd.DataFrame(
        {series: [4.25, None, None, 3.67]},
        index=pd.DatetimeIndex(
            [start, start + day, start + 2 * day, end - day], name="observation_date"
        ),
    )

    pd.testing.assert_frame_equal(result, expected)


def test_fetch_stock_history_rejects_empty_response():
    experiment = ExperimentConfig()

    with patch("yfinance.Ticker") as ticker:
        ticker.return_value.history.return_value = pd.DataFrame(columns=["Close"])

        with pytest.raises(ValueError, match=experiment.ticker):
            data_fetch.fetch_stock_history(experiment)


@pytest.mark.parametrize(
    "csv",
    [
        pytest.param("", id="empty-body"),
        pytest.param("observation_date,DGS3MO\n", id="header-only"),
        pytest.param(
            "observation_date,DGS3MO\n2023-12-29,5.10\n2026-01-01,3.60\n",
            id="no-rows-in-window",
        ),
    ],
)
def test_fetch_risk_free_rate_rejects_empty_response(csv):
    experiment = ExperimentConfig()

    with patch("urllib.request.urlopen", return_value=BytesIO(csv.encode())):
        with pytest.raises(ValueError, match=experiment.rate_series):
            data_fetch.fetch_risk_free_rate(experiment)


def test_fred_preserves_a_window_with_only_missing_yields():
    # A dated observation without a quote is different from an absent row.
    body = b"observation_date,DGS3MO\n2024-01-01,.\n"

    with patch("urllib.request.urlopen", return_value=BytesIO(body)):
        rates = data_fetch.fetch_risk_free_rate(ExperimentConfig())

    assert len(rates) == 1
    assert pd.isna(rates.loc["2024-01-01", "DGS3MO"])


@pytest.mark.parametrize("error", [TimeoutError("timeout"), YFRateLimitError()])
def test_stock_fetch_reports_provider_error_and_restores_settings(error):
    previous = yf.config.debug.hide_exceptions

    def fail_request(**kwargs):
        assert yf.config.debug.hide_exceptions is False
        raise error

    with patch("yfinance.Ticker") as ticker:
        ticker.return_value.history.side_effect = fail_request

        with pytest.raises(RuntimeError, match="Yahoo Finance.*BRK-B") as caught:
            data_fetch.fetch_stock_history(ExperimentConfig())

    assert caught.value.__cause__ is error
    assert yf.config.debug.hide_exceptions == previous


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("timeout"),
        URLError("connection failed"),
        HTTPError("https://fred.stlouisfed.org", 503, "Service Unavailable", {}, None),
    ],
)
def test_fred_fetch_reports_network_error_with_cause(error):
    with patch("urllib.request.urlopen", side_effect=error):
        with pytest.raises(RuntimeError, match="FRED.*DGS3MO") as caught:
            data_fetch.fetch_risk_free_rate(ExperimentConfig())

    assert caught.value.__cause__ is error


@pytest.mark.parametrize(
    "body",
    [
        b"<html>Service temporarily unavailable</html>",
        b"observation_date,OTHER\n2024-06-03,4.25\n",
        b"observation_date,DGS3MO\nnot-a-date,4.25\n",
        b"observation_date,DGS3MO\n2024-06-03,4.25\n,4.30\n",
    ],
)
def test_fred_fetch_rejects_unexpected_response_format(body):
    with patch("urllib.request.urlopen", return_value=BytesIO(body)):
        with pytest.raises(ValueError, match="FRED.*DGS3MO"):
            data_fetch.fetch_risk_free_rate(ExperimentConfig())
