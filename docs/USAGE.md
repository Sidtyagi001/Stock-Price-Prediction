# Usage Guide

## 1. Launch the Dashboard

```bash
streamlit run app.py
```

The terminal opens in your browser (default: `http://localhost:8501`).

## 2. Select a Market & Data Source

In the left sidebar:
- Pick a preset category (**US Equities**, **Indian Equities (NSE)**, **ETFs & Indices**) or type any custom ticker (e.g., `AAPL`, `MSFT`, `NVDA`, `RELIANCE.NS`, `TCS.NS`, `SPY`).
- Choose a **Data Provider**:
  - `yfinance` — Default, no API key required.
  - `local` — Loads the preserved bundled `AAPL.csv` (2013-09-03 to 2017-12-28) offline.
  - `alpha_vantage` / `fmp` — Require API keys in `.env`.
- Choose **History Period** (`6mo` to `max`) and **Interval** (`1d`, `1wk`, `1mo`).
- Optionally upload your own OHLCV CSV file.
- Set **Forecast Horizon** (1–20 trading days) and toggle **Feature Groups**.

## 3. Explore the 8 Modules

1. **Market Overview** — Live/latest adjusted close, daily % change, OHLCV snapshot, period return, historical area chart, and quick technical signal summary.
2. **Stock Analysis** — Candlestick, OHLC, or Line chart with Volume, SMA 20/50, EMA 12/26, Bollinger Bands, zoom windows, RSI (14), and MACD (12, 26, 9).
3. **AI Prediction Center** — Train any of the 11 models, inspect out-of-sample actual vs predicted prices, view the forward forecast marker with its 95% residual interval, and log the forecast automatically.
4. **AI Model Laboratory** — Train and compare multiple ML and Deep Learning models side by side on MAE, RMSE, MAPE, R², Directional Accuracy, training time, and Naive Persistence baseline comparison. Inspect feature importances (ML) or train/val loss curves (DL).
5. **Stock Comparison** — Align multiple tickers to their exact overlapping trading dates, compare normalized performance (Base = 100), annualized volatility, max drawdown, Sharpe ratio, and return correlations.
6. **Backtesting Lab** — Run expanding-window walk-forward validation and simulate a long-only directional strategy with transaction costs and slippage compared against Buy & Hold.
7. **Data Center** — Inspect data source status, quality diagnostics (missing values, monotonicity, duplicates), JSON metadata, and download standardized OHLCV CSV exports.
8. **Prediction Tracker** — Review every forecast permanently stored in SQLite. Matured forecasts automatically reconcile against actual market prices when new data loads.
