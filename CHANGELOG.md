# Changelog

All notable changes to this project are documented in this file.

## [2.0.0] — 2026-12-26

### Added
- **Modular Python Architecture:** `config/`, `data/`, `preprocessing/`, `features/`, `models/`, `evaluation/`, `forecasting/`, `visualization/`, `services/`, `tests/`, and `docs/`.
- **Market Data Engine:** Yahoo Finance (`yfinance`), optional Alpha Vantage & Financial Modeling Prep integrations, local/uploaded CSV loader, TTL disk caching, ticker validation, timezone normalization, and explicit data-source labeling.
- **Causal Feature Engineering:** SMA, EMA, RSI, MACD, Bollinger Bands, ATR, Stochastic Oscillator, OBV, rolling VWAP, realized volatility, momentum, lagged returns, and candle ratios.
- **11 Forecasting Models:** Linear Regression (baseline), Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost, LightGBM, SVR, PyTorch LSTM, PyTorch GRU, and PyTorch Time-Series Transformer.
- **Evaluation & Backtesting:** MAE, RMSE, safeguarded MAPE, R², Directional Accuracy, naive persistence & 5-day moving average baselines, expanding walk-forward validation, and long-only strategy backtesting with transaction costs and slippage.
- **Prediction vs Reality Tracker:** Append-only SQLite ledger logging forecasts permanently and reconciling matured targets against actual market prices.
- **Streamlit + Plotly Terminal:** 8-module institutional dark-theme dashboard (`app.py`).
- **Testing & Documentation:** `pytest` suite, audit report, architecture guide, usage guide, SEO notes, `llms.txt`, `CONTRIBUTING.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`.

### Fixed
- Resolved direct target leakage (`PCT_change` used as both feature and target) present in the original notebook.
- Sorted reverse-chronological `AAPL.csv` ascending by `Date` prior to feature generation and splitting.
- Replaced random `train_test_split` with strictly chronological train/validation/test partitioning.
- Replaced deprecated `LinearRegression(normalize=False)` and no-op `fillna(-99999)`.

### Preserved
- Kept original `AAPL.csv` and `Stock_Price_Prediction(Data_Science).ipynb` untouched at the repository root.

## [1.0.0] — Initial Release
- Educational Colab notebook demonstrating Linear Regression on historical `AAPL.csv`.
