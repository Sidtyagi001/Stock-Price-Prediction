"""Chronological preprocessing, data quality auditing, and leak-free splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


REQUIRED_PRICE_COLUMNS = ("Open", "High", "Low", "Close")


@dataclass
class ChronologicalSplit:
    """Strictly chronological train/validation/test partition."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    dates_train: pd.Series
    dates_val: pd.Series
    dates_test: pd.Series
    close_train: pd.Series
    close_val: pd.Series
    close_test: pd.Series


def standardize_ohlcv(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV columns, handle timezones, remove duplicates, sort ascending."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"])

    df = raw_df.copy()
    rename_map: Dict[str, str] = {}
    for col in df.columns:
        low = col.strip().lower().replace(" ", "_")
        if low in ("date", "datetime", "timestamp"):
            rename_map[col] = "Date"
        elif low == "open":
            rename_map[col] = "Open"
        elif low == "high":
            rename_map[col] = "High"
        elif low == "low":
            rename_map[col] = "Low"
        elif low == "close":
            rename_map[col] = "Close"
        elif low in ("adj_close", "adjclose", "adjusted_close"):
            rename_map[col] = "Adj_Close"
        elif low == "volume":
            rename_map[col] = "Volume"

    df = df.rename(columns=rename_map)

    if "Date" not in df.columns:
        raise ValueError("Dataset must contain a 'Date' column.")

    missing_req = [c for c in REQUIRED_PRICE_COLUMNS if c not in df.columns]
    if missing_req:
        raise ValueError(f"Dataset is missing required OHLC columns: {missing_req}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_convert(None)
    df = df.dropna(subset=["Date"])

    for col in ("Open", "High", "Low", "Close", "Adj_Close", "Volume"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Adj_Close" not in df.columns or df["Adj_Close"].isna().all():
        df["Adj_Close"] = df["Close"]

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    # If Adj_Close exists and differs meaningfully from raw Close (e.g. legacy AAPL 7:1 split),
    # keep both columns intact so indicators can consistently use Close or Adj_Close.
    df = df.drop_duplicates(subset=["Date"], keep="last")
    df = df.sort_values("Date", ascending=True).reset_index(drop=True)

    # Causal forward-fill only (no backward-fill that peeks at future prices)
    df[["Open", "High", "Low", "Close", "Adj_Close", "Volume"]] = (
        df[["Open", "High", "Low", "Close", "Adj_Close", "Volume"]].ffill()
    )
    df = df.dropna(subset=["Close", "Adj_Close"]).reset_index(drop=True)
    df["Volume"] = df["Volume"].fillna(0.0)

    keep_cols = ["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"]
    extra_cols = [c for c in ("Dividend", "Split", "Adj_Open", "Adj_High", "Adj_Low", "Adj_Volume") if c in df.columns]
    return df[keep_cols + extra_cols]


def compute_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Audit dataset completeness, monotonicity, duplicates, and price anomalies."""
    if df is None or df.empty:
        return {"rows": 0, "status": "empty"}

    dates = pd.to_datetime(df["Date"])
    is_sorted = bool(dates.is_monotonic_increasing)
    duplicate_dates = int(dates.duplicated().sum())
    missing_counts = {col: int(df[col].isna().sum()) for col in ("Open", "High", "Low", "Close", "Adj_Close", "Volume") if col in df.columns}
    total_missing = sum(missing_counts.values())
    zero_volume_days = int((df["Volume"] == 0).sum()) if "Volume" in df.columns else 0
    invalid_ohlc = int(((df["High"] < df["Low"]) | (df["Close"] <= 0)).sum())
    split_ratio_jump = int((df["Close"].pct_change().abs() > 0.35).sum())

    status = "healthy"
    if total_missing > 0 or invalid_ohlc > 0 or not is_sorted:
        status = "warning"

    return {
        "rows": int(len(df)),
        "start_date": dates.iloc[0].strftime("%Y-%m-%d"),
        "end_date": dates.iloc[-1].strftime("%Y-%m-%d"),
        "is_chronological": is_sorted,
        "duplicate_dates": duplicate_dates,
        "total_missing": total_missing,
        "missing_by_column": missing_counts,
        "zero_volume_days": zero_volume_days,
        "invalid_ohlc_rows": invalid_ohlc,
        "large_jump_days_gt_35pct": split_ratio_jump,
        "status": status,
    }


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    current_close: pd.Series,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> ChronologicalSplit:
    """Split time-series data strictly in chronological order without shuffling."""
    n = len(X)
    if n < 30:
        raise ValueError(f"Need at least 30 rows for chronological splitting; got {n}.")
    if not (0.4 <= train_ratio < 0.9) or not (0.05 <= val_ratio < 0.4) or (train_ratio + val_ratio >= 0.98):
        raise ValueError("Invalid train/validation split ratios.")

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return ChronologicalSplit(
        X_train=X.iloc[:train_end].copy(),
        y_train=y.iloc[:train_end].copy(),
        X_val=X.iloc[train_end:val_end].copy(),
        y_val=y.iloc[train_end:val_end].copy(),
        X_test=X.iloc[val_end:].copy(),
        y_test=y.iloc[val_end:].copy(),
        dates_train=dates.iloc[:train_end].copy(),
        dates_val=dates.iloc[train_end:val_end].copy(),
        dates_test=dates.iloc[val_end:].copy(),
        close_train=current_close.iloc[:train_end].copy(),
        close_val=current_close.iloc[train_end:val_end].copy(),
        close_test=current_close.iloc[val_end:].copy(),
    )


def fit_transform_scalers(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on training set only to prevent leakage."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train.values)
    X_val_s = scaler.transform(X_val.values)
    X_test_s = scaler.transform(X_test.values)
    return X_train_s, X_val_s, X_test_s, scaler
