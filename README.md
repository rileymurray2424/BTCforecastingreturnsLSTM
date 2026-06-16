# Time-Series Forecasting of Bitcoin Returns Using LSTM Neural Networks

A multivariate LSTM framework for forecasting short-horizon Bitcoin returns from engineered technical indicators, with an end-to-end pipeline from data ingestion through a backtested long/short trading strategy.

*Riley Murray and James Onyegbosi*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rileymurray2424/BTCforecastingreturnsLSTM/blob/main/BTC_Returns_Forecasting_LSTM.ipynb)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)

---

## Overview

Bitcoin's high volatility and 24/7 trading make it a rich testbed for machine-learning approaches to financial forecasting. Traditional linear time-series models struggle to capture the nonlinearities and long-range dependencies in crypto markets; LSTM networks are designed to retain information across time and offer a natural alternative.

This project builds a multivariate LSTM that ingests trend, momentum, volatility, and volume signals to predict the 5-day forward log return of BTC-USD. The emphasis is on a **clean, reproducible pipeline** with strict separation of feature engineering, model training, and strategy evaluation — and on honest out-of-sample reporting rather than an over-fit equity curve.

## Methodology

**Data.** Daily BTC-USD from Yahoo Finance (`yfinance`), 2019-01-01 → 2025-12-31 (~2,556 observations), forward/back-filled for any gaps.

**Features (7).** Computed from price and volume:

| Feature | Description |
|---|---|
| Log return | `log(P_t) − log(P_{t−1})` — stationary return series |
| RSI (14) | Momentum / overbought–oversold oscillator |
| MACD | `EMA₁₂ − EMA₂₆` trend-following momentum |
| MACD signal | `EMA₉(MACD)` |
| Volatility (20) | 20-day rolling std of log returns |
| Volatility (50) | 50-day rolling std of log returns |
| Volume change | Period-over-period % change in volume |

**Target.** 5-day forward cumulative log return.

**Splits (time-ordered, no shuffling).**

| Split | Range | Rows |
|---|---|---|
| Train | 2019-02 → 2023-12 | 1,776 |
| Validation | 2024 | 367 |
| Test | 2025 | 360 |

**Preprocessing.** `MinMaxScaler(−1, 1)` fit on train only; rolling windows of length **50** built into LSTM input sequences.

## Model Architecture

```python
Sequential([
    LSTM(64, return_sequences=True, recurrent_dropout=0.1),
    Dropout(0.2),
    LSTM(32, recurrent_dropout=0.1),
    Dropout(0.2),
    Dense(8, activation='relu'),
    Dense(1)
])
```

- **Optimizer:** Adam (lr `1e-3`), **Loss:** MSE
- **Regularization:** dropout + recurrent dropout, `EarlyStopping` (patience 10), `ReduceLROnPlateau`
- **Parameters:** ~31K

## Results

**Forecast accuracy** (5-day forward log return):

| Metric | Validation | Test |
|---|---|---|
| MSE | 0.003697 | 0.002184 |
| MAE | 0.048068 | 0.036125 |
| Directional Accuracy | 50.79% | 50.32% |
| Spearman IC | 0.0835 | 0.0015 |

**Backtested strategy** (asymmetric quantile thresholds: long above the 70th and short below the 30th percentile of validation predictions; 10 bps cost per position change):

| Metric | LSTM Strategy | Buy & Hold |
|---|---|---|
| Total Return | 80.83% | −38.91% |
| Sharpe (annualized, 365d) | 1.041 | −0.663 |
| Max Drawdown | −59.75% | −83.08% |
| Win Rate | 30.65% | 52.58% |

### Interpretation

The point-forecast edge is effectively nil out-of-sample: test Spearman IC ≈ 0 and directional accuracy ≈ 50% (coin-flip). The strategy's outperformance over buy-and-hold comes largely from the asymmetric thresholds tilting the book net-short into Bitcoin's 2025 drawdown and from drawdown reduction — **not** from reliable return prediction. The equity curve should be read as a single-path backtest, not as evidence of persistent alpha.

## Getting Started

**Colab (recommended).** Click the badge above — no setup required.

**Local.**

```bash
git clone https://github.com/rileymurray2424/BTCforecastingreturnsLSTM.git
cd BTCforecastingreturnsLSTM
pip install numpy pandas matplotlib scikit-learn scipy tensorflow yfinance
jupyter notebook BTC_Returns_Forecasting_LSTM.ipynb
```

## Repository Structure

```
BTCforecastingreturnsLSTM/
├── BTC_Returns_Forecasting_LSTM.ipynb   # Full pipeline: data → features → LSTM → backtest
└── README.md
```

## Roadmap

- Benchmark against stochastic models: GBM, Heston, and Merton/Bates jump-diffusion
- Add HMM-based regime detection to condition the strategy on market state
- Walk-forward / purged cross-validation to replace the single train-test split
- Hyperparameter search over sequence length, architecture, and signal thresholds

## Disclaimer

For research and educational purposes only. Nothing here is investment advice. Past backtested performance does not indicate future results.
