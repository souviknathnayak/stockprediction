"""Load prices and build features that use only past information."""
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 5  # trading days ahead
NOT_PRICES = {"NIFTY50_all", "stock_metadata"}
VARIANCE_FLOOR = 1e-6  # about 0.1% daily volatility; covers days with no price movement
FEATURES = ["log_var_1", "log_var_5", "log_var_22", "log_market_5", "log_market_22"]


def daily_variance(prices: pd.DataFrame) -> pd.Series:
    """Garman-Klass variance. It uses prices within one day, so stock splits do not distort it."""
    high_low = np.log(prices["High"] / prices["Low"])
    close_open = np.log(prices["Close"] / prices["Open"])
    variance = 0.5 * high_low**2 - (2 * np.log(2) - 1) * close_open**2
    return variance.clip(lower=VARIANCE_FLOOR)


def add_features(prices: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Features at date t use data up to t; the target covers t+1 to t+horizon."""
    frame = prices[["Date"]].copy()
    variance = daily_variance(prices)
    for days in (1, 5, 22):
        frame[f"var_{days}"] = variance.rolling(days).mean()
        frame[f"log_var_{days}"] = np.log(frame[f"var_{days}"])
    frame["ewma"] = variance.ewm(alpha=0.06, adjust=False).mean()
    frame["target"] = variance.rolling(horizon).mean().shift(-horizon)
    frame["target_end"] = prices["Date"].shift(-horizon)
    return frame


def load_dataset(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.csv")):
        if path.stem in NOT_PRICES:
            continue
        prices = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date", ignore_index=True)
        if not prices.empty:  # INFRATEL.csv has a header only
            frames.append(add_features(prices).assign(stock=path.stem))
    data = pd.concat(frames, ignore_index=True)
    for days in (5, 22):
        market = data.groupby("Date")[f"var_{days}"].transform("mean")
        data[f"log_market_{days}"] = np.log(market)
    return data.dropna().sort_values(["Date", "stock"], ignore_index=True)
