<div align="center">

# 📈 QuantSight AI — Stock Market Prediction & Intelligence Platform

**A modular, leak-free AI stock market forecasting and quantitative research terminal built with Python, scikit-learn, XGBoost, LightGBM, PyTorch, Streamlit, and Plotly.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Charts-Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%7C%20LightGBM-10B981)](https://xgboost.readthedocs.io/)
[![Tests](https://img.shields.io/badge/pytest-18%20passed-16a34a)](tests/test_platform.py)

[Overview](#project-overview) • [Screenshots](#screenshots-gallery) • [Features](#features) • [Architecture](#architecture) • [Installation](#installation) • [Usage](#usage-guide) • [FAQ](#faq) • [Disclaimer](#disclaimer)

</div>

---

## Project Overview

**QuantSight AI** transforms the original educational Linear Regression notebook (`Stock_Price_Prediction(Data_Science).ipynb` + `AAPL.csv`, both preserved untouched at the repository root) into a complete, production-structured **Stock Market AI Prediction and Intelligence Platform**.

Stock price forecasting is inherently difficult because financial time series are noisy, non-stationary, and sensitive to regime shifts. A naive notebook that shuffles rows or includes same-day returns as features can appear artificially accurate while failing completely in live markets. See [docs/AUDIT_REPORT.md](docs/AUDIT_REPORT.md) for the exact technical audit of the original notebook (including target leakage, reverse-chronological sorting, and random shuffling).

### What Makes This Platform Different

- **Zero Future-Data Leakage:** Chronological ascending ordering, strictly causal technical indicators, forward-only fill imputation, future-return target alignment (`Close[t+h] / Close[t] - 1`), and train-only `StandardScaler` fitting.
- **Honest Baselines:** Every model (ML and Deep Learning) is benchmarked against **Naive Persistence** and **5-Day Moving Average** baselines on out-of-sample chronological test splits.
- **Permanent Prediction Tracking:** An append-only SQLite ledger records every forecast with its model version and target date — past forecasts are never overwritten when new models train.
- **Multi-Market Data Transparency:** Explicitly distinguishes delayed/live API data (`yfinance`, optional Alpha Vantage & FMP), cached snapshots, local historical CSVs, and uploaded datasets. Never fabricates data when an API fails.

---

## Screenshots Gallery

All screenshots below are captured directly from the live running Streamlit application (`http://localhost:8501`).

### Market Overview Terminal
![QuantSight AI Market Overview dashboard showing AAPL live delayed price, KPI cards, and historical price performance area chart](docs/images/dashboard-overview.png)
*Market Overview displaying live/delayed `AAPL` data from Yahoo Finance, period return KPI cards, source status badge, and interactive historical area chart.*

### AI Model Laboratory
![QuantSight AI Model Laboratory displaying out-of-sample test leaderboard comparing Linear Regression against naive persistence baseline](docs/images/model-comparison.png)
*AI Model Laboratory benchmarking traditional ML and PyTorch deep learning algorithms on MAE, RMSE, MAPE, R², Directional Accuracy, and Naive RMSE baseline.*

> **Note:** Additional views (`Stock Analysis`, `AI Prediction Center`, `Stock Comparison`, `Backtesting Lab`, `Data Center`, and `Prediction Tracker`) are interactive inside the live app. Run `streamlit run app.py` to explore all 8 modules.

---

## Features

### 1. Multi-Model Forecasting Engine (11 Algorithms)
- **Traditional Machine Learning:** Linear Regression *(original baseline preserved)*, Ridge Regression, Lasso Regression, Random Forest Regressor, Gradient Boosting Regressor, XGBoost, LightGBM, Support Vector Regression (SVR).
- **Deep Learning (PyTorch):** LSTM, GRU, and a compact Time-Series Transformer encoder trained with `AdamW`, `HuberLoss`, gradient clipping, and early stopping.
- **Evaluation Suite:** MAE, RMSE, zero-safe MAPE, R², Directional Accuracy, training/inference timing, feature importances (ML), and train/validation loss curves (DL).
- **Uncertainty Intervals:** 95% forecast intervals derived from out-of-sample validation residual standard deviation (`±1.96σ`).

### 2. Market Data Engine
- **Yahoo Finance (`yfinance`):** Works out of the box with no API key for US equities (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `TSLA`, `AMZN`), Indian NSE equities (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `ICICIBANK.NS`, `SBIN.NS`), ETFs (`SPY`, `QQQ`), and indices (`^GSPC`, `^NSEI`, `^IXIC`).
- **Optional API Providers:** Alpha Vantage (`ALPHA_VANTAGE_API_KEY`) and Financial Modeling Prep (`FMP_API_KEY`).
- **Offline & Custom CSV Support:** Includes the latest full historical dataset `data/AAPL_latest.csv` (11,602 rows, `1980-12-12` → `2026-12-24`), preserves the original `AAPL.csv` (2013–2017) untouched, and supports drag-and-drop CSV upload in the sidebar.
- **Disk TTL Caching & Data Quality Checks:** Detects missing values, duplicate dates, invalid OHLC rows, zero-volume days, and non-monotonic ordering.

### 3. Causal Technical & Statistical Indicators
- **Trend:** SMA (10, 20, 50), EMA (12, 26), Price-to-SMA ratios.
- **Momentum:** RSI (14), MACD (12, 26, 9), Stochastic Oscillator (%K, %D), 10-day Momentum.
- **Volatility:** Bollinger Bands (upper, lower, width, %B), ATR (14), annualized rolling volatility (10D, 20D).
- **Volume:** OBV (On-Balance Volume), Volume Ratio (20D), Rolling VWAP (20D).
- **Returns & Lags:** 1D/5D/21D returns, lagged returns (1, 2, 3, 5), rolling mean/std, candle ratios (`hl_pct`, `oc_pct`).

### 4. Interactive 8-Module Research Terminal
| Module | Capabilities |
|--------|-------------|
| **Market Overview** | Latest adjusted close, daily % change, OHLCV snapshot, period return, technical regime summary. |
| **Stock Analysis** | Candlestick/OHLC/Line charts, Volume, SMA/EMA/Bollinger overlays, RSI (14), MACD (12, 26, 9), zoom windows. |
| **AI Prediction Center** | Forward forecast, 95% residual interval, actual vs predicted out-of-sample chart, automatic tracker logging. |
| **AI Model Laboratory** | Multi-model training & leaderboard, Naive baseline markers, feature importances, DL loss curves, residual errors. |
| **Stock Comparison** | Aligned trading-date comparison (Base = 100), annualized volatility, max drawdown, Sharpe ratio, correlation heatmap. |
| **Backtesting Lab** | Expanding-window walk-forward validation + non-overlapping long-only strategy backtest with costs & slippage. |
| **Data Center** | Provider metadata, quality audit JSON, force refresh, standardized OHLCV CSV export. |
| **Prediction Tracker** | Append-only SQLite forecast ledger with automatic reconciliation against actual market data. |

---

## Architecture

```mermaid
flowchart LR
    A[Market Data Providers\nyfinance / Alpha Vantage / FMP / CSV] --> B[Preprocessing Pipeline\nSort, Deduplicate, Causal ffill]
    B --> C[Feature Engineering\nSMA, EMA, RSI, MACD, BB, ATR, OBV, VWAP]
    C --> D[Supervised Dataset\nTarget: Close t+h / Close t - 1]
    D --> E[Chronological Split 70/15/15\nTrain-Only StandardScaler]
    E --> F[ML Models\nLR, Ridge, Lasso, RF, GB, XGB, LGBM, SVR]
    E --> G[PyTorch Deep Learning\nLSTM, GRU, Transformer]
    F --> H[Evaluation & Baselines\nMAE, RMSE, MAPE, R2, DA vs Naive]
    G --> H
    H --> I[Backtesting & Walk-Forward]
    H --> J[SQLite Prediction Tracker\nAppend-Only Ledger]
    H --> K[Streamlit + Plotly Dashboard\napp.py]
    I --> K
    J --> K
```

### Directory Structure

```text
Stock-Price-Prediction/
├── app.py                                      # Streamlit + Plotly research terminal (8 modules)
├── .streamlit/config.toml                      # Institutional dark-theme configuration
├── config/                                     # Centralized settings, watchlists, feature groups, logging
├── data/                                       # Multi-provider market data loaders & disk TTL cache
├── preprocessing/                              # OHLCV standardization, quality checks, chronological split
├── features/                                   # Causal technical indicators & leak-free target builder
├── models/                                     # 8 traditional ML + 3 PyTorch DL models & persistence
├── evaluation/                                 # Metrics, naive baselines, walk-forward & strategy backtest
├── forecasting/                                # Append-only SQLite Prediction vs Reality tracker
├── visualization/                              # Dark-theme Plotly chart builders
├── services/                                   # Orchestration layer connecting UI to backend
├── tests/                                      # pytest suite (18 passing tests)
├── artifacts/                                  # Runtime models, cache, logs, predictions.db (gitignored)
├── docs/                                       # Audit report, usage guide, developer guide, SEO, images/
├── notebooks/                                  # Pointer to preserved original notebook
├── AAPL.csv                                    # Preserved original dataset (2013–2017)
├── Stock_Price_Prediction(Data_Science).ipynb  # Preserved original Colab notebook
├── llms.txt                                    # AI-readable project summary
├── pyproject.toml                              # pytest configuration
├── requirements.txt                            # Pinned minimum dependencies
├── .env.example                                # Environment variable template
├── CONTRIBUTING.md
├── SECURITY.md
├── CHANGELOG.md
└── CODE_OF_CONDUCT.md
```

---

## Technology Stack

| Layer | Technologies | Role |
|-------|-------------|------|
| **Core Data** | Python 3.11+, NumPy, Pandas, SciPy | Time-series alignment, numerical computation, causal indicators |
| **Machine Learning** | scikit-learn, XGBoost, LightGBM, joblib | Traditional ML forecasting, scaling, model persistence |
| **Deep Learning** | PyTorch (CPU or CUDA) | LSTM, GRU, and Transformer sequential regressors |
| **Market Data** | yfinance, Requests, python-dotenv | Historical & delayed OHLCV APIs, optional API key config |
| **Dashboard & Viz** | Streamlit, Plotly | Responsive dark financial terminal & interactive charts |
| **Persistence** | SQLite (stdlib `sqlite3`) | Append-only Prediction vs Reality forecast ledger |
| **Testing** | pytest | Automated verification of leakage-free pipelines and models |

---

## Installation

### Prerequisites
- Python **3.11+** (recommended for smooth wheels across PyTorch, XGBoost, and LightGBM)
- Git

### Windows 10/11 (PowerShell)

```powershell
git clone https://github.com/Sidtyagi001/Stock-Price-Prediction.git
cd Stock-Price-Prediction
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

### Linux / macOS

```bash
git clone https://github.com/Sidtyagi001/Stock-Price-Prediction.git
cd Stock-Price-Prediction
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

> **Tip (Faster CPU-only PyTorch install):** If you don't need CUDA, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.

### Optional API Keys (`.env`)
Yahoo Finance (`yfinance`) requires **no API key**. To enable Alpha Vantage or Financial Modeling Prep, populate `.env`:
```env
ALPHA_VANTAGE_API_KEY=your_key_here
FMP_API_KEY=your_key_here
```

### Troubleshooting
- **`ModuleNotFoundError` when running tests:** Use `pytest -v` from the repo root (`pyproject.toml` sets `pythonpath = ["."]`), or run `python -m pytest -v`.
- **Yahoo Finance rate limits / offline mode:** Switch the sidebar **Data Provider** to `local` to explore the bundled `AAPL.csv` dataset offline.

---

## Usage Guide

1. **Launch:** Run `streamlit run app.py` and open `http://localhost:8501`.
2. **Pick a Stock:** Choose from US Equities, Indian NSE Equities, ETFs & Indices, or enter any valid ticker symbol (e.g., `NVDA`, `TCS.NS`, `SPY`).
3. **Inspect Charts:** Use **Stock Analysis** for candlesticks, moving averages, Bollinger Bands, RSI, and MACD.
4. **Benchmark Models:** Open **AI Model Laboratory**, select any combination of ML and DL models, and click **Train & Benchmark Selected Models**.
5. **Track Real Accuracy:** Forecasts are logged permanently in **Prediction Tracker** and automatically reconciled once their target trading date completes.
6. **Run Tests:**
   ```bash
   pytest -v
   ```
   Verified locally: **18 passed** on the latest `data/AAPL_latest.csv` dataset (11,602 rows, `1980-12-12` → `2026-12-24`).

See [docs/USAGE.md](docs/USAGE.md) and [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) for detailed guides.

---

## FAQ

**What is stock price prediction using machine learning?**  
It applies statistical and machine learning models to historical price, volume, and technical indicator data to estimate probabilistic future returns or price movements.

**How does this project work?**  
It ingests OHLCV data, sorts it chronologically, computes strictly causal technical indicators, splits data into chronological train/validation/test sets, trains models to predict future *returns*, maps returns back to price levels, evaluates against naive baselines, and logs forecasts in SQLite.

**Which ML and deep learning algorithms are supported?**  
11 models total: Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost, LightGBM, SVR, PyTorch LSTM, PyTorch GRU, and a PyTorch Time-Series Transformer.

**Can I analyze US and Indian stocks?**  
Yes. Any ticker supported by Yahoo Finance works, including US symbols (`AAPL`, `MSFT`, `NVDA`) and Indian NSE symbols (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`).

**Does it use live stock market data?**  
By default it uses Yahoo Finance (`yfinance`), which provides delayed/historical market data (not tick-by-tick real-time exchange feeds). The UI explicitly labels whether data is `LIVE OR DELAYED`, `CACHED`, or `LOCAL HISTORICAL`.

**Can I use my own stock dataset?**  
Yes. Upload any CSV containing `Date`, `Open`, `High`, `Low`, and `Close` columns via the sidebar uploader.

**How accurate are the predictions?**  
Accuracy varies widely by ticker, market regime, and horizon. On `AAPL` (1-day horizon, out-of-sample test split), the Linear Regression baseline achieved RMSE **5.6240** vs. Naive Persistence **5.1217** (MAPE **1.32%**, Directional Accuracy **47.5%**). Honest out-of-sample reporting is prioritized over inflated leaked metrics.

**Can it guarantee stock market profits?**  
No. Financial markets are stochastic and unpredictable. No machine learning model can guarantee returns.

---

## Disclaimer

This repository is for **educational, research, and portfolio demonstration purposes only**. Nothing produced by this software constitutes financial, investment, legal, or tax advice. Stock markets carry substantial risk of loss; historical performance and simulated backtests do not guarantee future results. Data from third-party APIs may be delayed, incomplete, or subject to provider terms.

---

## Additional Documentation

- [Repository Audit Report](docs/AUDIT_REPORT.md)
- [Usage Guide](docs/USAGE.md)
- [Architecture & Developer Guide](docs/PROJECT_GUIDE.md)
- [SEO, AEO & AIO Notes](docs/SEO.md)
- [AI Summary (`llms.txt`)](llms.txt)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Changelog](CHANGELOG.md)
