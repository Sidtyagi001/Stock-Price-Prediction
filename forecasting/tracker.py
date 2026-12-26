"""Append-only Prediction vs Reality tracker backed by SQLite.

Every forecast is permanently logged with creation time, model version, input timestamp,
horizon, and target date. Past forecasts are never overwritten when new models train.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from pandas.tseries.offsets import BDay

from config.settings import PREDICTION_DB_PATH


class PredictionTracker:
    """Persistent append-only forecast ledger."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or PREDICTION_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    input_date TEXT NOT NULL,
                    input_close REAL NOT NULL,
                    predicted_price REAL NOT NULL,
                    predicted_return_pct REAL NOT NULL,
                    ci_low REAL,
                    ci_high REAL,
                    horizon_days INTEGER NOT NULL,
                    target_date TEXT NOT NULL,
                    actual_price REAL,
                    actual_date TEXT,
                    abs_error REAL,
                    pct_error REAL,
                    directional_correct INTEGER,
                    status TEXT NOT NULL DEFAULT 'PENDING'
                )
                """
            )
            conn.commit()

    def log_prediction(
        self,
        symbol: str,
        model_name: str,
        model_version: str,
        input_date: pd.Timestamp | str,
        input_close: float,
        predicted_price: float,
        predicted_return_pct: float,
        horizon_days: int,
        ci_low: Optional[float] = None,
        ci_high: Optional[float] = None,
    ) -> int:
        """Append a new forecast record (never overwrites existing records)."""
        in_dt = pd.Timestamp(input_date)
        target_dt = in_dt + BDay(int(horizon_days))
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, symbol, model_name, model_version,
                    input_date, input_close, predicted_price, predicted_return_pct,
                    ci_low, ci_high, horizon_days, target_date, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    created_at,
                    symbol.upper(),
                    model_name,
                    model_version,
                    in_dt.strftime("%Y-%m-%d"),
                    float(input_close),
                    float(predicted_price),
                    float(predicted_return_pct),
                    float(ci_low) if ci_low is not None else None,
                    float(ci_high) if ci_high is not None else None,
                    int(horizon_days),
                    target_dt.strftime("%Y-%m-%d"),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_all(self, symbol: Optional[str] = None) -> pd.DataFrame:
        """Fetch logged predictions ordered newest first."""
        query = "SELECT * FROM predictions"
        params: tuple = ()
        if symbol:
            query += " WHERE symbol = ?"
            params = (symbol.upper(),)
        query += " ORDER BY id DESC"

        with self._connect() as conn:
            return pd.read_sql_query(query, conn, params=params)

    def reconcile_with_market_data(self, symbol: str, price_df: pd.DataFrame) -> int:
        """Resolve PENDING forecasts whose target date has completed in market data."""
        if price_df is None or price_df.empty:
            return 0

        df = price_df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date", ascending=True)
        close_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"

        with self._connect() as conn:
            pending = pd.read_sql_query(
                "SELECT id, input_close, predicted_price, target_date FROM predictions "
                "WHERE symbol = ? AND status = 'PENDING'",
                conn,
                params=(symbol.upper(),),
            )
            if pending.empty:
                return 0

            updated = 0
            for _, row in pending.iterrows():
                target_dt = pd.Timestamp(row["target_date"])
                matches = df[df["Date"] >= target_dt]
                if matches.empty:
                    continue
                actual_row = matches.iloc[0]
                actual_price = float(actual_row[close_col])
                actual_date = actual_row["Date"].strftime("%Y-%m-%d")
                pred_price = float(row["predicted_price"])
                in_close = float(row["input_close"])

                abs_err = abs(actual_price - pred_price)
                pct_err = (abs_err / max(abs(actual_price), 1e-8)) * 100.0
                dir_ok = int(
                    ((actual_price - in_close) >= 0) == ((pred_price - in_close) >= 0)
                )

                conn.execute(
                    """
                    UPDATE predictions
                    SET actual_price = ?, actual_date = ?, abs_error = ?,
                        pct_error = ?, directional_correct = ?, status = 'RESOLVED'
                    WHERE id = ?
                    """,
                    (actual_price, actual_date, abs_err, pct_err, dir_ok, int(row["id"])),
                )
                updated += 1
            conn.commit()
            return updated

    def summary_stats(self, symbol: Optional[str] = None) -> Dict[str, float | int]:
        """Compute aggregate tracker statistics."""
        df = self.get_all(symbol=symbol)
        total = len(df)
        resolved = df[df["status"] == "RESOLVED"] if not df.empty else pd.DataFrame()
        n_res = len(resolved)
        if n_res == 0:
            return {
                "total_forecasts": total,
                "pending": total,
                "resolved": 0,
                "mean_abs_error": 0.0,
                "mean_pct_error": 0.0,
                "directional_accuracy": 0.0,
            }
        return {
            "total_forecasts": total,
            "pending": total - n_res,
            "resolved": n_res,
            "mean_abs_error": round(float(resolved["abs_error"].mean()), 4),
            "mean_pct_error": round(float(resolved["pct_error"].mean()), 2),
            "directional_accuracy": round(float(resolved["directional_correct"].mean() * 100.0), 2),
        }
