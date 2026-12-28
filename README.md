# NIFTY 50 volatility forecasting

[![tests](https://github.com/souviknathnayak/stockprediction/actions/workflows/tests.yml/badge.svg)](https://github.com/souviknathnayak/stockprediction/actions/workflows/tests.yml)

Forecasts how much each NIFTY 50 stock will move over the next five trading days, tested on 11 years of unseen data.

It forecasts **volatility, not direction**. Daily price direction is close to unpredictable, while volatility comes in clusters, and it feeds risk limits, position sizing and option pricing.

## Results

137,187 forecasts from January 2010 to April 2021. QLIKE is a standard loss for volatility forecasts; lower is better.

| Model | QLIKE | vs EWMA | 95% interval | Years better |
|---|---:|---:|---:|---:|
| Last 5 days | 0.304 | -25.7% | -39.5% to -12.2% | 1 of 12 |
| EWMA (baseline) | 0.242 | | | |
| HAR | 0.231 | +4.3% | -5.2% to +12.3% | 6 of 12 |
| **HAR + market** | **0.216** | **+10.5%** | **+1.8% to +18.8%** | **8 of 12** |
| Gradient boosting | 0.220 | +9.1% | +1.2% to +15.7% | 8 of 12 |

**What this shows**

- Market-wide volatility helps. HAR alone is not reliably better than the baseline; adding the market is.
- Gradient boosting did not beat the five-feature linear model, so the simpler one wins.
- The gain is uneven: largest in turbulent years such as 2020, and absent in 2014, 2015, 2017 and 2021.

## Method

- **Volatility measure:** Garman-Klass, from each day's open, high, low and close. Working within a day avoids false jumps from stock splits.
- **Baseline:** EWMA with decay 0.94, the RiskMetrics convention.
- **HAR:** linear regression on average volatility over the last 1, 5 and 22 days.
- **Walk-forward test:** for each year, train only on earlier data. Rows whose five-day outcome runs into the test year are dropped.
- **Intervals:** resample whole quarters, because stocks move together and five-day targets overlap.

Model settings were fixed before the test was run and were not tuned.

## Run it

Requires Python 3.11+.

```bash
pip install -r requirements.txt
python -m volatility.backtest
pytest
```

## Limitations

- **Survivorship bias:** the data covers recent index members, not companies that dropped out.
- Overnight moves are not included, so total risk is understated.
- Data ends in April 2021. No trading strategy or costs are tested, and this is not investment advice.

The first exploration of this data is kept in [`notebooks/`](notebooks/original_exploration.ipynb).
