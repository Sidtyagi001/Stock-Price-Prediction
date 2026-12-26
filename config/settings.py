"""Centralized configuration for the Stock AI Prediction & Intelligence Platform."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
CACHE_DIR = ARTIFACTS_DIR / "cache"
LOGS_DIR = ARTIFACTS_DIR / "logs"
PREDICTION_DB_PATH = ARTIFACTS_DIR / "predictions.db"
LEGACY_AAPL_CSV = BASE_DIR / "AAPL.csv"
LATEST_AAPL_CSV = BASE_DIR / "data" / "AAPL_latest.csv"

for _dir in (ARTIFACTS_DIR, MODELS_DIR, CACHE_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


MARKET_WATCHLIST: Dict[str, List[str]] = {
    "US Equities": ["AAPL", "MSFT", "NVDA", "GOOGL", "TSLA", "AMZN"],
    "Indian Equities (NSE)": [
        "RELIANCE.NS",
        "TCS.NS",
        "INFY.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "SBIN.NS",
    ],
    "ETFs & Indices": ["SPY", "QQQ", "^GSPC", "^NSEI", "^IXIC"],
}

AVAILABLE_PERIODS: List[str] = ["6mo", "1y", "2y", "5y", "10y", "max"]
AVAILABLE_INTERVALS: List[str] = ["1d", "1wk", "1mo"]

DEFAULT_FEATURE_GROUPS: Dict[str, List[str]] = {
    "Trend (SMA/EMA)": [
        "sma_10", "sma_20", "sma_50", "ema_12", "ema_26",
        "price_to_sma_20", "price_to_sma_50",
    ],
    "Momentum (RSI/MACD/Stoch)": [
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "stoch_k", "stoch_d", "momentum_10",
    ],
    "Volatility (BB/ATR)": [
        "bb_upper", "bb_lower", "bb_width", "bb_pct",
        "atr_14", "rolling_vol_10", "rolling_vol_20",
    ],
    "Volume (OBV/VWAP)": [
        "obv", "volume_ratio_20", "vwap_20",
    ],
    "Returns & Lags": [
        "return_1d", "return_5d", "return_21d",
        "return_lag_1", "return_lag_2", "return_lag_3", "return_lag_5",
        "rolling_mean_10", "rolling_std_10",
        "hl_pct", "oc_pct",
    ],
}

ALL_MODEL_NAMES: List[str] = [
    "Linear Regression",
    "Ridge Regression",
    "Lasso Regression",
    "Random Forest",
    "Gradient Boosting",
    "XGBoost",
    "LightGBM",
    "SVR",
    "LSTM",
    "GRU",
    "Transformer",
]

DEEP_LEARNING_MODELS: List[str] = ["LSTM", "GRU", "Transformer"]


@dataclass(frozen=True)
class AppConfig:
    """Application runtime configuration loaded from environment variables."""

    default_provider: str = field(
        default_factory=lambda: os.getenv("DEFAULT_DATA_PROVIDER", "yfinance").lower()
    )
    default_ticker: str = field(
        default_factory=lambda: os.getenv("DEFAULT_TICKER", "AAPL").upper()
    )
    default_period: str = field(
        default_factory=lambda: os.getenv("DEFAULT_PERIOD", "5y")
    )
    default_interval: str = field(
        default_factory=lambda: os.getenv("DEFAULT_INTERVAL", "1d")
    )
    cache_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("DATA_CACHE_TTL_SECONDS", "900"))
    )
    random_seed: int = field(
        default_factory=lambda: int(os.getenv("RANDOM_SEED", "42"))
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper()
    )
    alpha_vantage_api_key: str = field(
        default_factory=lambda: os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
    )
    fmp_api_key: str = field(
        default_factory=lambda: os.getenv("FMP_API_KEY", "").strip()
    )


config = AppConfig()
