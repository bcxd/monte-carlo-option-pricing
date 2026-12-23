import json

import exchange_calendars as xcals
import pandas as pd
import pytest

from src import data_validation
from src.config import ExperimentConfig


@pytest.fixture
def stock_frame():
    """Minimal daily inputs for spot, return estimation and corporate actions."""

    return pd.DataFrame(
        {
            "Close": [100.0, 101.0],
            "Adj Close": [99.5, 101.0],
            "Dividends": [0.0, 0.5],
            "Stock Splits": [0.0, 0.0],
        },
        index=pd.DatetimeIndex(["2024-06-03", "2024-06-04"], name="Date"),
    )


@pytest.mark.parametrize("extra_columns", [False, True], ids=["minimal", "with-volume"])
def test_stock_schema_accepts_valid_input_without_mutation(stock_frame, extra_columns):
    if extra_columns:
        stock_frame["Volume"] = [1200, 1500]
    original = stock_frame.copy()

    result = data_validation.validate_stock_schema(stock_frame)

    assert result is None
    pd.testing.assert_frame_equal(stock_frame, original, check_exact=True)


@pytest.mark.parametrize("column", ["Close", "Adj Close", "Dividends", "Stock Splits"])
def test_stock_schema_identifies_missing_column(stock_frame, column):
    incomplete = stock_frame.drop(columns=[column])

    with pytest.raises(ValueError, match=column):
        data_validation.validate_stock_schema(incomplete)


def test_stock_schema_rejects_duplicate_column_names(stock_frame):
    duplicate = pd.concat([stock_frame, stock_frame[["Close"]]], axis=1)

    with pytest.raises(ValueError, match="Close"):
        data_validation.validate_stock_schema(duplicate)


@pytest.mark.parametrize(
    "column, values",
    [
        ("Close", ["100.0", "101.0"]),
        ("Adj Close", [True, False]),
        ("Dividends", ["none", "0.5"]),
        ("Stock Splits", [False, False]),
    ],
)
def test_stock_schema_rejects_text_and_boolean_fields(stock_frame, column, values):
    stock_frame[column] = values

    with pytest.raises(ValueError, match=column):
        data_validation.validate_stock_schema(stock_frame)


@pytest.mark.parametrize("tz", [None, "America/New_York"])
def test_daily_index_allows_weekends_and_local_timezone(tz):
    # Friday and Monday straddle the US daylight saving change.
    index = pd.DatetimeIndex(["2024-03-08", "2024-03-11"], tz=tz)
    original = index.copy()

    assert data_validation.validate_daily_index(index) is None
    pd.testing.assert_index_equal(index, original)


@pytest.mark.parametrize(
    "index, message",
    [
        (pd.Index(["2024-06-03"]), "DatetimeIndex"),
        (pd.DatetimeIndex([]), "empty"),
        (pd.DatetimeIndex(["2024-06-03", pd.NaT]), "NaT"),
        (pd.DatetimeIndex(["2024-06-04", "2024-06-03"]), "order"),
        (pd.DatetimeIndex(["2024-06-03", "2024-06-03"]), "2024-06-03"),
        (
            pd.DatetimeIndex(
                ["2024-06-03 09:30", "2024-06-03 21:00"], tz="America/New_York"
            ),
            "2024-06-03",
        ),
    ],
    ids=["string", "empty", "missing", "reversed", "repeated", "same-local-day"],
)
def test_daily_index_rejects_invalid_dates(index, message):
    with pytest.raises(ValueError, match=message):
        data_validation.validate_daily_index(index)


def test_stock_prices_accept_positive_values_without_mutation(stock_frame):
    stock_frame["Close"] = [1, 200]
    stock_frame["Adj Close"] = [0.01, 199.75]
    original = stock_frame.copy()

    assert data_validation.validate_stock_prices(stock_frame) is None
    pd.testing.assert_frame_equal(stock_frame, original, check_exact=True)


@pytest.mark.parametrize("column", ["Close", "Adj Close"])
@pytest.mark.parametrize(
    "value, reason",
    [
        (float("nan"), "missing"),
        (pd.NA, "missing"),
        (0.0, "positive"),
        (-0.01, "positive"),
        (float("inf"), "finite"),
        (float("-inf"), "finite"),
    ],
    ids=["nan", "nullable", "zero", "negative", "inf", "negative-inf"],
)
def test_invalid_price_reports_column_day_and_reason(stock_frame, column, value, reason):
    if value is pd.NA:
        stock_frame[column] = stock_frame[column].astype("Float64")
    stock_frame.loc["2024-06-04", column] = value
    original = stock_frame.copy()

    with pytest.raises(ValueError) as caught:
        data_validation.validate_stock_prices(stock_frame)

    message = str(caught.value)
    assert column in message
    assert "2024-06-04" in message
    assert reason in message
    pd.testing.assert_frame_equal(stock_frame, original, check_exact=True)


@pytest.mark.parametrize("ratio", [2.0, 0.5], ids=["split", "reverse-split"])
def test_corporate_actions_report_events_without_adjusting_prices(stock_frame, ratio):
    stock_frame.loc["2024-06-03", "Stock Splits"] = ratio
    original = stock_frame.copy()

    result = data_validation.validate_corporate_actions(stock_frame)

    assert result["dividend_dates"] == ("2024-06-04",)
    assert result["split_dates"] == ("2024-06-03",)
    assert result["adjusted_price_differences"] == 1
    pd.testing.assert_frame_equal(stock_frame, original, check_exact=True)


def test_zero_actions_and_identical_closes_are_valid(stock_frame):
    stock_frame["Dividends"] = 0.0
    stock_frame["Adj Close"] = stock_frame["Close"]

    result = data_validation.validate_corporate_actions(stock_frame)

    assert result["dividend_dates"] == result["split_dates"] == ()
    assert result["adjusted_price_differences"] == 0


@pytest.mark.parametrize("column", ["Dividends", "Stock Splits"])
@pytest.mark.parametrize("value", [-0.5, float("nan"), float("inf"), float("-inf")])
def test_invalid_corporate_action_identifies_field_and_date(stock_frame, column, value):
    stock_frame.loc["2024-06-04", column] = value

    with pytest.raises(ValueError, match=f"{column}.*2024-06-04"):
        data_validation.validate_corporate_actions(stock_frame)


@pytest.mark.parametrize(
    "start, end, sessions",
    [
        ("2024-07-03", "2024-07-08", ["2024-07-03", "2024-07-05"]),
        ("2025-01-08", "2025-01-11", ["2025-01-08", "2025-01-10"]),
    ],
    ids=["early-close-holiday-weekend", "special-nyse-closure"],
)
def test_calendar_recognizes_exchange_sessions(start, end, sessions):
    index = pd.DatetimeIndex(sessions, tz="America/New_York")

    result = data_validation.validate_trading_calendar(index, start, end)

    assert result == {"missing_sessions": (), "unexpected_dates": ()}


def test_calendar_detects_gaps_at_both_window_edges_and_inside():
    index = pd.DatetimeIndex(["2024-06-04", "2024-06-06"])

    result = data_validation.validate_trading_calendar(index, "2024-06-03", "2024-06-08")

    assert result["missing_sessions"] == ("2024-06-03", "2024-06-05", "2024-06-07")
    assert result["unexpected_dates"] == ()


def test_calendar_flags_weekend_and_exclusive_end_even_if_market_is_open():
    index = pd.DatetimeIndex(["2024-06-07", "2024-06-08", "2024-06-10"])

    result = data_validation.validate_trading_calendar(index, "2024-06-07", "2024-06-10")

    assert result["missing_sessions"] == ()
    assert result["unexpected_dates"] == ("2024-06-08", "2024-06-10")


def test_calendar_rejects_repeated_dates_before_comparing_sets():
    index = pd.DatetimeIndex(["2024-06-03", "2024-06-03"])

    with pytest.raises(ValueError, match="Duplicate"):
        data_validation.validate_trading_calendar(index, "2024-06-03", "2024-06-04")


def test_calendar_rejects_reversed_window():
    with pytest.raises(ValueError, match="start_date"):
        data_validation.validate_trading_calendar(
            pd.DatetimeIndex(["2024-06-03"]), "2024-06-04", "2024-06-03"
        )


@pytest.fixture
def rate_frame():
    return pd.DataFrame(
        {"DGS3MO": [4.25, None, 0.0, -0.1]},
        index=pd.DatetimeIndex(
            ["2024-07-03", "2024-07-04", "2024-07-05", "2024-07-08"],
            name="observation_date",
        ),
    )


@pytest.mark.parametrize("series", ["DGS3MO", "DGS1"])
def test_rates_preserve_percent_zero_negative_and_missing_quotes(rate_frame, series):
    rates = rate_frame.rename(columns={"DGS3MO": series}).astype("Float64")
    original = rates.copy()

    result = data_validation.validate_risk_free_rates(rates, series)

    assert result["observed_count"] == 3
    assert result["missing_dates"] == ("2024-07-04",)
    pd.testing.assert_frame_equal(rates, original, check_exact=True)


def test_rates_require_requested_series(rate_frame):
    with pytest.raises(ValueError, match="DGS1"):
        data_validation.validate_risk_free_rates(rate_frame, "DGS1")


def test_rates_reject_duplicate_series(rate_frame):
    duplicate = pd.concat([rate_frame, rate_frame], axis=1)
    with pytest.raises(ValueError, match="DGS3MO"):
        data_validation.validate_risk_free_rates(duplicate, "DGS3MO")


@pytest.mark.parametrize("value", [True, "4.25", float("nan"), float("inf"), float("-inf")])
def test_rates_reject_invalid_or_entirely_missing_series(rate_frame, value):
    rate_frame["DGS3MO"] = value
    with pytest.raises(ValueError, match="DGS3MO"):
        data_validation.validate_risk_free_rates(rate_frame, "DGS3MO")


def test_rates_reject_infinity_even_among_valid_and_missing_yields(rate_frame):
    rate_frame.loc["2024-07-05", "DGS3MO"] = float("inf")
    with pytest.raises(ValueError, match="DGS3MO.*2024-07-05"):
        data_validation.validate_risk_free_rates(rate_frame, "DGS3MO")


def test_rates_reuse_daily_index_validation(rate_frame):
    with pytest.raises(ValueError, match="order"):
        data_validation.validate_risk_free_rates(rate_frame.iloc[::-1], "DGS3MO")


def test_as_of_keeps_valuation_day_and_drops_later_prices():
    prices = pd.DataFrame(
        {"Close": [100.0, 101.0, 999.0]},
        index=pd.DatetimeIndex(["2025-06-27", "2025-06-30", "2025-07-01"], name="Date"),
    )
    original = prices.copy()

    known = data_validation.select_as_of(prices, "2025-06-30")

    assert known["Close"].tolist() == [100.0, 101.0]
    pd.testing.assert_frame_equal(prices, original, check_exact=True)


def test_latest_observation_uses_last_known_rate_when_valuation_day_is_missing():
    rates = pd.DataFrame(
        {"DGS3MO": [3.69, None, 3.64]},
        index=pd.DatetimeIndex(
            ["2025-12-24", "2025-12-25", "2025-12-26"], name="observation_date"
        ),
    )

    day, value = data_validation.latest_observation(rates, "DGS3MO", "2025-12-25")

    assert day == pd.Timestamp("2025-12-24")
    assert value == 3.69


def test_latest_observation_explains_when_no_earlier_rate_exists():
    rates = pd.DataFrame(
        {"DGS3MO": [None, 5.46]},
        index=pd.DatetimeIndex(["2024-01-01", "2024-01-02"], name="observation_date"),
    )

    with pytest.raises(ValueError, match="DGS3MO.*2024-01-01"):
        data_validation.latest_observation(rates, "DGS3MO", "2024-01-01")


def test_as_of_requires_timezone_free_snapshot_dates():
    prices = pd.DataFrame(
        {"Close": [101.0]},
        index=pd.DatetimeIndex(["2025-06-30"], tz="America/New_York", name="Date"),
    )

    with pytest.raises(ValueError, match="snapshot"):
        data_validation.select_as_of(prices, "2025-06-30")


@pytest.fixture
def report_inputs():
    """One year plus a week of complete sessions, with valuation before the last row."""

    config = ExperimentConfig(
        start_date="2024-01-01", valuation_date="2024-12-31", end_date_exclusive="2025-01-04"
    )
    calendar = xcals.get_calendar("XNYS", start="2023-12-20", end="2025-01-10")
    sessions = calendar.sessions_in_range("2024-01-02", "2025-01-03")
    prices = pd.DataFrame(
        {"Close": 100.0, "Adj Close": 100.0, "Dividends": 0.0, "Stock Splits": 0.0},
        index=sessions,
    )
    rates = pd.DataFrame({"DGS3MO": 4.25}, index=pd.bdate_range("2024-01-01", "2025-01-03"))
    rates.loc["2024-12-31", "DGS3MO"] = None
    return prices, rates, config


def test_report_summarizes_only_data_known_at_valuation(report_inputs):
    prices, rates, config = report_inputs
    originals = prices.copy(), rates.copy()

    report = data_validation.build_validation_report(prices, rates, config)

    assert report["passed"] is True
    assert report["valuation_date"] == "2024-12-31"

    stock = report["stock"]
    assert (stock["row_count"], stock["rows_after_valuation"]) == (252, 2)
    assert (stock["first_date"], stock["last_date"]) == ("2024-01-02", "2024-12-31")
    assert stock["latest"] == {"date": "2024-12-31", "value": 100.0}
    assert stock["missing_sessions"] == stock["unexpected_dates"] == ()
    assert stock["dividend_dates"] == stock["split_dates"] == ()

    summary = report["rates"]
    assert (summary["row_count"], summary["rows_after_valuation"]) == (262, 3)
    assert summary["missing_dates"] == ("2024-12-31",)
    assert summary["latest"] == {"date": "2024-12-30", "value": 4.25}

    json.dumps(report, allow_nan=False)
    for frame, original in zip((prices, rates), originals):
        pd.testing.assert_frame_equal(frame, original, check_exact=True)


@pytest.mark.parametrize("day", ["2024-01-02", "2024-06-05", "2024-12-31"])
def test_report_fails_when_a_session_is_missing(report_inputs, day):
    prices, rates, config = report_inputs

    report = data_validation.build_validation_report(
        prices.drop(pd.Timestamp(day)), rates, config
    )

    assert report["passed"] is False
    assert report["stock"]["missing_sessions"] == (day,)


def test_report_fails_on_a_price_from_a_closed_market_day(report_inputs):
    prices, rates, config = report_inputs
    prices.loc[pd.Timestamp("2024-07-04")] = [100.0, 100.0, 0.0, 0.0]

    report = data_validation.build_validation_report(prices.sort_index(), rates, config)

    assert report["passed"] is False
    assert report["stock"]["unexpected_dates"] == ("2024-07-04",)


@pytest.mark.parametrize(
    "table, column, value",
    [(0, "Close", -1.0), (0, "Dividends", -1.0), (1, "DGS3MO", float("inf"))],
    ids=["price", "dividend", "rate"],
)
def test_report_stops_on_invalid_values(report_inputs, table, column, value):
    report_inputs[table].loc["2024-06-05", column] = value

    with pytest.raises(ValueError, match=f"{column}.*2024-06-05"):
        data_validation.build_validation_report(*report_inputs)


def test_report_rejects_text_prices(report_inputs):
    prices, rates, config = report_inputs

    with pytest.raises(ValueError, match="Close must contain real numbers"):
        data_validation.build_validation_report(prices.astype({"Close": str}), rates, config)


def test_report_rejects_a_snapshot_with_no_prices_by_valuation(report_inputs):
    prices, rates, config = report_inputs

    with pytest.raises(ValueError, match="empty"):
        data_validation.build_validation_report(prices.loc["2025-01-01":], rates, config)
