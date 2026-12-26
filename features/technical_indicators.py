"""Causal technical indicators, statistical features, and leak-free target builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import DEFAULT_FEATURE_GROUPS


@dataclass
class SupervisedDataset:
    """Model-ready supervised dataset with strict separation of features and future target."""

    X: pd.DataFrame
    y_price: pd.Series
    y_return: pd.Series
    dates: pd.Series
    current_close: pd.Series
    latest_features: pd.DataFrame
    latest_date: pd.Timestamp
    latest_close: float
    feature_columns: List[str]
    horizon: int
    price_col: str


def add_technical_indicators(df: pd.DataFrame, price_col: str = "Adj_Close") -> pd.DataFrame:
    """Compute strictly causal technical & statistical indicators using data up to time t.

    Requires df sorted ascending by Date.
    """
    out = df.copy()
    if "Date" in out.columns:
        out = out.sort_values("Date", ascending=True).reset_index(drop=True)

    # Prefer split/dividend-adjusted columns consistently when available
    if price_col == "Adj_Close" and "Adj_Close" in out.columns:
        close = out["Adj_Close"].astype(float)
        if "Adj_High" in out.columns and "Adj_Low" in out.columns and "Adj_Open" in out.columns:
            high = out["Adj_High"].astype(float)
            low = out["Adj_Low"].astype(float)
            opn = out["Adj_Open"].astype(float)
        else:
            ratio = (close / out["Close"].replace(0, np.nan)).fillna(1.0)
            high = out["High"].astype(float) * ratio
            low = out["Low"].astype(float) * ratio
            opn = out["Open"].astype(float) * ratio
        vol = out["Adj_Volume"].astype(float) if "Adj_Volume" in out.columns else out["Volume"].astype(float)
    else:
        close = out["Close"].astype(float)
        high = out["High"].astype(float)
        low = out["Low"].astype(float)
        opn = out["Open"].astype(float)
        vol = out["Volume"].astype(float)

    # Trend: SMA & EMA
    out["sma_10"] = close.rolling(10, min_periods=10).mean()
    out["sma_20"] = close.rolling(20, min_periods=20).mean()
    out["sma_50"] = close.rolling(50, min_periods=50).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()
    out["price_to_sma_20"] = close / out["sma_20"].replace(0, np.nan) - 1.0
    out["price_to_sma_50"] = close / out["sma_50"].replace(0, np.nan) - 1.0

    # Returns & lags
    out["return_1d"] = close.pct_change(1)
    out["return_5d"] = close.pct_change(5)
    out["return_21d"] = close.pct_change(21)
    for lag in (1, 2, 3, 5):
        out[f"return_lag_{lag}"] = out["return_1d"].shift(lag)

    out["rolling_mean_10"] = out["return_1d"].rolling(10, min_periods=10).mean()
    out["rolling_std_10"] = out["return_1d"].rolling(10, min_periods=10).std()
    out["rolling_vol_10"] = out["rolling_std_10"] * np.sqrt(252.0)
    out["rolling_vol_20"] = out["return_1d"].rolling(20, min_periods=20).std() * np.sqrt(252.0)

    # Candle microstructure ratios (causal at close of bar t)
    out["hl_pct"] = (high - low) / close.replace(0, np.nan)
    out["oc_pct"] = (close - opn) / opn.replace(0, np.nan)

    # RSI (14) — Wilder-style EWM smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD (12, 26, 9)
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_mid = out["sma_20"]
    bb_std = close.rolling(20, min_periods=20).std()
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0, np.nan)
    out["bb_pct"] = (close - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)

    # ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # Stochastic Oscillator (14, 3)
    lowest_14 = low.rolling(14, min_periods=14).min()
    highest_14 = high.rolling(14, min_periods=14).max()
    out["stoch_k"] = 100.0 * (close - lowest_14) / (highest_14 - lowest_14).replace(0, np.nan)
    out["stoch_d"] = out["stoch_k"].rolling(3, min_periods=3).mean()

    # Momentum (10)
    out["momentum_10"] = close - close.shift(10)

    # Volume indicators: OBV, Volume Ratio, Rolling VWAP (20)
    direction = np.sign(close.diff().fillna(0.0))
    out["obv"] = (direction * vol).cumsum()
    vol_sma20 = vol.rolling(20, min_periods=20).mean()
    out["volume_ratio_20"] = vol / vol_sma20.replace(0, np.nan)

    typical_price = (high + low + close) / 3.0
    tp_vol = typical_price * vol
    out["vwap_20"] = tp_vol.rolling(20, min_periods=20).sum() / vol.rolling(20, min_periods=20).sum().replace(0, np.nan)

    out["model_close"] = close
    return out


def get_available_feature_columns(selected_groups: Optional[List[str]] = None) -> List[str]:
    """Return ordered list of feature columns for the selected feature groups."""
    groups = selected_groups or list(DEFAULT_FEATURE_GROUPS.keys())
    cols: List[str] = []
    for g in groups:
        for col in DEFAULT_FEATURE_GROUPS.get(g, []):
            if col not in cols:
                cols.append(col)
    return cols


def build_supervised_dataset(
    df_with_features: pd.DataFrame,
    horizon: int = 1,
    feature_columns: Optional[List[str]] = None,
    price_col: str = "Adj_Close",
) -> SupervisedDataset:
    """Build strictly leak-free supervised dataset targeting future price at t + horizon.

    Target at row t is Close[t + horizon] (and return_target = Close[t+h]/Close[t] - 1).
    The latest available row (where future target is unknown) is separated into `latest_features`.
    """
    if horizon < 1:
        raise ValueError("Forecast horizon must be >= 1.")

    cols = feature_columns or get_available_feature_columns()
    missing = [c for c in cols if c not in df_with_features.columns]
    if missing:
        raise ValueError(f"Missing engineered feature columns: {missing}")

    work = df_with_features.copy()
    close_series = work["model_close"] if "model_close" in work.columns else work[price_col]

    work["target_price"] = close_series.shift(-horizon)
    work["target_return"] = (work["target_price"] / close_series.replace(0, np.nan)) - 1.0

    # Replace infinities safely
    work[cols] = work[cols].replace([np.inf, -np.inf], np.nan)

    # Latest valid row for forward-looking prediction (target intentionally unknown)
    valid_feature_rows = work.dropna(subset=cols)
    if valid_feature_rows.empty:
        raise ValueError("Insufficient historical data to compute technical indicators.")

    latest_row = valid_feature_rows.iloc[[-1]]
    latest_features = latest_row[cols].copy()
    latest_date = pd.Timestamp(latest_row["Date"].iloc[0])
    latest_close = float(close_series.loc[latest_row.index[0]])

    # Training/evaluation rows: both features and future target known
    labeled = work.dropna(subset=cols + ["target_price", "target_return"]).reset_index(drop=True)
    if len(labeled) < 40:
        raise ValueError(
            f"Only {len(labeled)} labeled rows available after feature warm-up (need >= 40). "
            "Select a longer history period or smaller horizon."
        )

    return SupervisedDataset(
        X=labeled[cols].copy(),
        y_price=labeled["target_price"].astype(float).copy(),
        y_return=labeled["target_return"].astype(float).copy(),
        dates=labeled["Date"].copy(),
        current_close=labeled["model_close"].astype(float).copy()
        if "model_close" in labeled.columns
        else labeled[price_col].astype(float).copy(),
        latest_features=latest_features,
        latest_date=latest_date,
        latest_close=latest_close,
        feature_columns=list(cols),
        horizon=horizon,
        price_col=price_col,
    )
