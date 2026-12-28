import numpy as np
import pandas as pd
import pytest

from volatility.backtest import improvement_interval, qlike, train_test
from volatility.data import HORIZON, VARIANCE_FLOOR, add_features, daily_variance, load_dataset


def make_prices(days=80, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(rng.normal(0, 0.02, days).cumsum())
    opened = close * np.exp(rng.normal(0, 0.01, days))
    top, bottom = np.maximum(opened, close), np.minimum(opened, close)
    dates = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame({"Date": dates, "Open": opened, "High": top * 1.01, "Low": bottom * 0.99, "Close": close})


def test_features_do_not_change_when_future_prices_change():
    prices, today = make_prices(), 40
    changed = prices.copy()
    changed.loc[today + 1 :, ["Open", "High", "Low", "Close"]] *= [1, 1.5, 0.5, 1]
    columns = ["var_1", "var_5", "var_22", "ewma"]
    before, after = add_features(prices), add_features(changed)
    pd.testing.assert_series_equal(before.loc[today, columns], after.loc[today, columns])
    assert before.loc[today, "target"] != after.loc[today, "target"]


def test_target_is_the_mean_of_the_next_days_only():
    prices, today = make_prices(), 40
    expected = daily_variance(prices)[today + 1 : today + 1 + HORIZON].mean()
    assert add_features(prices).loc[today, "target"] == pytest.approx(expected)


def test_variance_ignores_a_stock_split_and_has_a_floor():
    prices = make_prices()
    split = prices.copy()
    split.loc[40:, ["Open", "High", "Low", "Close"]] /= 10
    np.testing.assert_allclose(daily_variance(prices), daily_variance(split))
    flat = pd.DataFrame({"Open": [5.0], "High": [5.0], "Low": [5.0], "Close": [5.0]})
    assert daily_variance(flat).item() == VARIANCE_FLOOR


def test_training_outcomes_end_before_the_test_year():
    data = add_features(make_prices(400)).dropna()
    train, test = train_test(data, 2021)
    assert train["target_end"].max() < pd.Timestamp("2021-01-01") <= test["Date"].min()


def test_qlike_is_zero_only_for_a_perfect_forecast():
    assert qlike(np.array([2.0]), np.array([2.0])).item() == pytest.approx(0)
    assert qlike(np.array([2.0]), np.array([1.0])).item() > 0


def test_interval_matches_a_constant_improvement():
    dates = pd.bdate_range("2020-01-01", periods=300)
    losses = pd.DataFrame({"Date": dates, "EWMA": 1.0, "Model": 0.9})
    assert improvement_interval(losses, "Model") == pytest.approx((0.1, 0.1))


def test_loader_skips_empty_and_combined_files(tmp_path):
    make_prices().to_csv(tmp_path / "AAA.csv", index=False)
    make_prices().to_csv(tmp_path / "NIFTY50_all.csv", index=False)
    (tmp_path / "EMPTY.csv").write_text("Date,Open,High,Low,Close\n")
    assert set(load_dataset(tmp_path)["stock"]) == {"AAA"}
