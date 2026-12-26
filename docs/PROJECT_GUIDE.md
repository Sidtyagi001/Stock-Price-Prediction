# Project Architecture & Developer Guide

## Data Flow Pipeline

1. **Acquisition (`data/market_data.py`):** Fetches OHLCV data via `yfinance`, optional `alpha_vantage`/`fmp`, or local/uploaded CSV with TTL caching under `artifacts/cache/`.
2. **Standardization (`preprocessing/pipeline.py`):** Normalizes column names, converts timezone-aware timestamps cleanly, removes duplicates, sorts ascending by `Date`, and forward-fills gaps causally.
3. **Feature Engineering (`features/technical_indicators.py`):** Computes causal indicators (`SMA`, `EMA`, `RSI`, `MACD`, `Bollinger Bands`, `ATR`, `Stochastic`, `OBV`, `VWAP`, returns, lags, volatility). Builds future return target `Close[t+h]/Close[t] - 1` while separating the latest unlabeled row for forward inference.
4. **Training & Validation (`models/trainer.py`, `models/deep_learning.py`):** Splits strictly chronologically (70/15/15 default), fits `StandardScaler` on training data only, trains ML or PyTorch models, compares against naive persistence and MA(5) baselines, and persists versioned artifacts under `artifacts/models/`.
5. **Evaluation & Backtesting (`evaluation/metrics.py`):** Computes MAE, RMSE, safeguarded MAPE, R², Directional Accuracy, and non-overlapping strategy backtests with costs and slippage.
6. **Tracking (`forecasting/tracker.py`):** Logs every generated forecast append-only into SQLite (`artifacts/predictions.db`) and reconciles matured target dates against actual prices.
7. **Orchestration & UI (`services/platform_service.py`, `app.py`, `visualization/charts.py`):** Exposes clean Python service functions consumed by the Streamlit + Plotly dashboard.

## Running Tests

```bash
pytest -v
```

## Extension Points

- **Add a new ML model:** Register its name in `config/settings.py:ALL_MODEL_NAMES` and add its builder branch in `models/trainer.py:_build_sklearn_estimator`.
- **Add a new technical indicator:** Compute it causally in `features/technical_indicators.py:add_technical_indicators` and list it inside `config/settings.py:DEFAULT_FEATURE_GROUPS`.
- **Add a new data provider:** Implement a `_fetch_<provider>` returning `DataResult` in `data/market_data.py`.
