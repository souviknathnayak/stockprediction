"""Walk-forward comparison of volatility forecasts."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .data import FEATURES, load_dataset

BASELINE = "EWMA"
HAR_FEATURES = ["log_var_1", "log_var_5", "log_var_22"]


def qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Standard loss for variance forecasts; zero is perfect, lower is better."""
    ratio = actual / forecast
    return ratio - np.log(ratio) - 1


def train_test(data: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train only on rows whose 5-day outcome was already known when the year began."""
    start = pd.Timestamp(year, 1, 1)
    return data[data["target_end"] < start], data[data["Date"].dt.year == year]


def fit_predict(model, features: list[str], train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    log_target = np.log(train["target"])
    model.fit(train[features], log_target)
    residuals = log_target - model.predict(train[features])
    correction = np.exp(residuals).mean()  # exp(mean of logs) underestimates the mean
    return np.exp(model.predict(test[features])) * correction


def forecast_year(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    boosting = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, random_state=0,
        early_stopping=False,
    )
    return {
        "Last 5 days": test["var_5"].to_numpy(),
        "EWMA": test["ewma"].to_numpy(),
        "HAR": fit_predict(LinearRegression(), HAR_FEATURES, train, test),
        "HAR + market": fit_predict(LinearRegression(), FEATURES, train, test),
        "Gradient boosting": fit_predict(boosting, FEATURES, train, test),
    }


def run(data: pd.DataFrame, first_year: int, last_year: int) -> pd.DataFrame:
    """Return one row per stock and day, with each model's loss."""
    results = []
    for year in range(first_year, last_year + 1):
        train, test = train_test(data, year)
        losses = {k: qlike(test["target"].to_numpy(), f) for k, f in forecast_year(train, test).items()}
        results.append(pd.DataFrame({"Date": test["Date"].to_numpy(), **losses}))
    return pd.concat(results, ignore_index=True)


def improvement_interval(losses: pd.DataFrame, model: str, draws: int = 2000) -> tuple[float, float]:
    """95% interval for the loss reduction vs the baseline, resampling whole quarters.

    Stocks move together and targets overlap, so rows are far from independent.
    """
    quarters = losses.groupby(losses["Date"].dt.to_period("Q"))[[BASELINE, model]].sum().to_numpy()
    picks = np.random.default_rng(0).integers(len(quarters), size=(draws, len(quarters)))
    totals = quarters[picks].sum(axis=1)
    low, high = np.percentile(1 - totals[:, 1] / totals[:, 0], [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Dataset"))
    parser.add_argument("--first-year", type=int, default=2010)
    parser.add_argument("--last-year", type=int, default=2021)
    args = parser.parse_args()

    losses = run(load_dataset(args.data), args.first_year, args.last_year)
    models = [c for c in losses if c != "Date"]
    yearly = losses.groupby(losses["Date"].dt.year)[models].mean()
    print(f"{len(losses):,} forecasts, {losses['Date'].min():%d %b %Y} to {losses['Date'].max():%d %b %Y}\n")
    print(f"{'Model':<19}{'QLIKE':>7}{'vs EWMA':>9}{'95% interval':>18}{'Years better':>14}")
    for model in models:
        mean, change, interval, wins = losses[model].mean(), "", "", ""
        if model != BASELINE:
            low, high = improvement_interval(losses, model)
            change = f"{1 - mean / losses[BASELINE].mean():+.1%}"
            interval = f"{low:+.1%} to {high:+.1%}"
            wins = f"{(yearly[model] < yearly[BASELINE]).sum()} of {len(yearly)}"
        print(f"{model:<19}{mean:>7.3f}{change:>9}{interval:>18}{wins:>14}")
    print("\nQLIKE by year (lower is better)\n" + yearly.round(3).to_string())


if __name__ == "__main__":
    main()
