# Repository Audit Report

**Repository:** `https://github.com/Sidtyagi001/Stock-Price-Prediction`  
**Audit Date:** December 2026  
**Original Scope:** Educational Jupyter Notebook demonstrating Linear Regression on historical Apple (`AAPL`) stock data.

---

## 1. Existing Implementation

The original repository contains three files:

| File | Size / Rows | Purpose |
|------|-------------|---------|
| `AAPL.csv` | 1,090 trading days (2013-09-03 to 2017-12-28), 13 columns | Historical OHLCV, Dividend, Split, and split/dividend-adjusted columns (`Adj_Open`, `Adj_High`, `Adj_Low`, `Adj_Close`, `Adj_Volume`). |
| `Stock_Price_Prediction(Data_Science).ipynb` | 26 cells (Google Colab export) | Exploratory inspection (`head`, `tail`, `info`, `isnull`), simple feature engineering (`HL_PCT`, `PCT_change`), random `train_test_split`, `LinearRegression`, and MSE evaluation. |
| `README.md` | 3 lines | Brief objective statement describing Linear Regression on stock data. |

Original `AAPL.csv` schema:
`Date, Open, High, Low, Close, Volume, Dividend, Split, Adj_Open, Adj_High, Adj_Low, Adj_Close, Adj_Volume`

Notably, `AAPL.csv` has **zero missing values**, is ordered in **reverse chronological order** (2017-12-28 first, 2013-09-03 last), and reflects Apple's 7-for-1 stock split in June 2014 (unadjusted `Close` transitions from ~$500 to ~$90 while `Adj_Close` remains continuous from ~$15.48 to ~$41.16).

---

## 2. Current Strengths

- **Clean baseline dataset:** `AAPL.csv` includes both unadjusted and split/dividend-adjusted OHLCV columns with no missing values.
- **Educational clarity:** The original notebook is concise and approachable for beginners learning the scikit-learn workflow (`fit` / `predict` / `metrics`).
- **Sound adjusted-price intuition:** It correctly dropped unadjusted `Open/High/Low/Close/Volume` in favor of `Adj_*` columns to avoid the 2014 stock-split discontinuity.
- **Preservation value:** Both `AAPL.csv` and `Stock_Price_Prediction(Data_Science).ipynb` remain intact as historical references.

---

## 3. Technical Weaknesses & Critical Issues

| Severity | Finding | Location | Impact |
|----------|---------|----------|--------|
| **Critical** | **Direct target leakage:** `PCT_change` is included in both `X` (`feature_cols = ['Adj_Close', 'Adj_Volume', 'HL_PCT', 'PCT_change']`) and `Y = df1['PCT_change']`. | Notebook cells 19–25 | Produces an artificial MSE of `7.72e-31` (machine epsilon) — the model merely learns the identity function. |
| **Critical** | **Random shuffling on time series:** `train_test_split(X, Y)` defaults to `shuffle=True`. | Notebook cell 19 | Leaks future market regimes into training, invalidating out-of-sample evaluation. |
| **High** | **Reverse chronological ordering:** `AAPL.csv` starts on `2017-12-28` and ends on `2013-09-03`; the notebook never sorts ascending by `Date`. | `AAPL.csv` / Notebook cell 3 | Any rolling, lag, or split operation without sorting operates backward in time. |
| **High** | **No forecasting horizon:** Target is same-day `PCT_change`, not a future price/return at `t + h`. | Notebook cell 19 | Cannot generate forward-looking predictions. |
| **Medium** | **No-op `fillna` & sentinel value:** `df1.fillna(value=-99999)` is neither reassigned nor `inplace=True`; using `-99999` would severely distort linear models. | Notebook cell 17 | Fails to handle nulls safely if new data contains gaps. |
| **Medium** | **Deprecated scikit-learn parameter:** Notebook output shows `LinearRegression(..., normalize=False)`, removed in scikit-learn 1.2+. | Notebook cell 22 | Breaks reproducibility on modern Python/scikit-learn environments. |
| **Low** | **Minor bug:** `data.describe` is missing parentheses `()`. | Notebook cell 6 | Prints the bound method repr instead of summary statistics. |
| **Low** | **Inadequate metrics & no baselines:** Only reports MSE; no MAE, RMSE, MAPE, R², Directional Accuracy, or naive baseline comparison. | Notebook cell 25 | Impossible to tell whether the model outperforms a simple persistence forecast. |

---

## 4. Missing Functionality

- Modular Python architecture with separated data, feature, modeling, evaluation, visualization, and service layers.
- Live/recent market data integration (Yahoo Finance, optional Alpha Vantage / FMP) with caching, timezone handling, and explicit data-source labeling.
- Multi-market support (US equities, Indian NSE equities, ETFs, indices) with ticker validation.
- Technical and statistical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic, OBV, VWAP, rolling volatility, momentum, lagged returns).
- Multi-model suite: Ridge, Lasso, Random Forest, XGBoost, LightGBM, SVR, Gradient Boosting, LSTM, GRU, and Time-Series Transformer.
- Chronological train/validation/test splits, walk-forward validation, and naive baselines.
- Permanent Prediction vs Reality tracker (SQLite/JSON append-only log).
- Strategy backtesting with transaction costs, slippage, drawdown, and Sharpe ratio.
- Interactive financial dashboard (Streamlit + Plotly) with institutional dark theme.
- Automated unit tests (`pytest`), dependency management, environment templates, and open-source documentation.

---

## 5. Recommended Architecture

```text
Stock-Price-Prediction/
├── app.py                        # Streamlit multi-page research terminal
├── config/                       # Centralized settings, tickers, paths, env vars
├── data/                         # Data loaders, cache, bundled AAPL.csv preserved at root
├── preprocessing/                # Cleaning, sorting, chronological splits, scaling
├── features/                     # Technical & statistical indicators, target builder
├── models/                       # ML (sklearn/XGB/LGBM) & DL (PyTorch LSTM/GRU/Transformer)
├── forecasting/                  # Horizon forecasting & Prediction vs Reality tracker
├── evaluation/                   # Metrics, naive baselines, walk-forward, backtesting
├── visualization/                # Plotly institutional dark-theme chart builders
├── services/                     # Orchestration layer connecting UI to backend engines
├── artifacts/                    # Saved models, metadata, prediction log DB (gitignored)
├── notebooks/                    # Reference copy note (original notebook kept at root)
├── tests/                        # Pytest suite verifying leakage-free pipelines
├── docs/                         # Audit report, usage, architecture guide, SEO, images
├── AAPL.csv                      # Original dataset (preserved untouched)
└── Stock_Price_Prediction(Data_Science).ipynb  # Original notebook (preserved untouched)
```

---

## 6. Modernization Strategy

1. **Preserve history:** Keep `AAPL.csv` and `Stock_Price_Prediction(Data_Science).ipynb` intact at the repository root.
2. **Fix fundamentals first:** Sort all time series chronologically, build strictly lagged/causal features, split chronologically, fit scalers on training data only, and compare against naive persistence baselines.
3. **Layer capabilities cleanly:** Build pure, testable Python modules (`config`, `data`, `preprocessing`, `features`, `models`, `evaluation`, `forecasting`, `visualization`, `services`) before wiring the Streamlit UI.
4. **Be honest with data & metrics:** Never fabricate data when APIs fail; distinguish live/delayed/cached/local historical data; persist every forecast append-only so past predictions are never overwritten.
5. **Verify thoroughly:** Run `pytest`, launch the real Streamlit app, inspect pages and charts, capture genuine screenshots, and align all documentation with the verified code.
