"""Orchestration service connecting dashboard UI to data, feature, modeling, and evaluation engines."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.settings import DEEP_LEARNING_MODELS
from data.market_data import DataResult, fetch_market_data, fetch_multiple_stocks
from evaluation.metrics import run_strategy_backtest
from features.technical_indicators import (
    SupervisedDataset,
    add_technical_indicators,
    build_supervised_dataset,
    get_available_feature_columns,
)
from forecasting.tracker import PredictionTracker
from models.trainer import ModelRunResult, train_and_evaluate_model, walk_forward_validate


def prepare_engineered_dataset(
    data_result: DataResult,
    horizon: int = 1,
    feature_groups: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, SupervisedDataset]:
    """Compute indicators and build a leak-free supervised dataset."""
    enriched = add_technical_indicators(data_result.df, price_col="Adj_Close")
    feature_cols = get_available_feature_columns(feature_groups)
    dataset = build_supervised_dataset(
        enriched,
        horizon=horizon,
        feature_columns=feature_cols,
        price_col="Adj_Close",
    )
    return enriched, dataset


def run_model_suite(
    model_names: List[str],
    dataset: SupervisedDataset,
    symbol: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    dl_epochs: int = 18,
    dl_seq_len: int = 20,
    persist: bool = True,
    log_predictions: bool = True,
    tracker: Optional[PredictionTracker] = None,
) -> Tuple[Dict[str, ModelRunResult], pd.DataFrame, Dict[str, str]]:
    """Train one or more models, build comparison table, and optionally log forecasts."""
    results: Dict[str, ModelRunResult] = {}
    errors: Dict[str, str] = {}
    rows: List[Dict[str, Any]] = []
    use_tracker = tracker or (PredictionTracker() if log_predictions else None)

    for name in model_names:
        try:
            params: Dict[str, Any] = {}
            if name in DEEP_LEARNING_MODELS:
                params = {"epochs": dl_epochs, "seq_len": dl_seq_len}

            res = train_and_evaluate_model(
                model_name=name,
                dataset=dataset,
                symbol=symbol,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                params=params,
                persist=persist,
            )
            results[name] = res

            if log_predictions and use_tracker is not None:
                use_tracker.log_prediction(
                    symbol=symbol,
                    model_name=name,
                    model_version=res.model_version,
                    input_date=res.latest_date,
                    input_close=res.latest_close,
                    predicted_price=res.forecast_price,
                    predicted_return_pct=res.forecast_return_pct,
                    horizon_days=res.horizon,
                    ci_low=res.ci_low,
                    ci_high=res.ci_high,
                )

            rows.append(
                {
                    "Model": name,
                    "Type": "Deep Learning" if res.is_deep_learning else "Traditional ML",
                    "MAE": round(res.test_metrics.mae, 4),
                    "RMSE": round(res.test_metrics.rmse, 4),
                    "Naive RMSE": round(res.naive_test_metrics.rmse, 4),
                    "Beats Naive": "Yes" if res.test_metrics.rmse < res.naive_test_metrics.rmse else "No",
                    "MAPE (%)": round(res.test_metrics.mape, 2),
                    "R²": round(res.test_metrics.r2, 4),
                    "Directional Accuracy (%)": round(res.test_metrics.directional_accuracy, 2),
                    "Forecast Price": round(res.forecast_price, 2),
                    "Forecast (%)": round(res.forecast_return_pct, 2),
                    "Train Time (s)": round(res.training_time_sec, 3),
                    "Status": "Ready",
                }
            )
        except Exception as exc:
            errors[name] = str(exc)

    comp_df = pd.DataFrame(rows)
    if not comp_df.empty:
        comp_df = comp_df.sort_values("RMSE", ascending=True).reset_index(drop=True)
    return results, comp_df, errors


def compute_stock_comparison(
    symbols: List[str],
    period: str = "2y",
    interval: str = "1d",
    provider: str = "yfinance",
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Mathematically fair aligned comparison of multiple stocks."""
    results, errors = fetch_multiple_stocks(symbols, period=period, interval=interval, provider=provider)
    if len(results) < 2:
        return {}, errors

    price_series: Dict[str, pd.Series] = {}
    vol_series: Dict[str, pd.Series] = {}
    for sym, res in results.items():
        df = res.df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")
        close_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
        price_series[sym] = df[close_col]
        vol_series[sym] = df["Volume"]

    aligned = pd.DataFrame(price_series).dropna()
    if aligned.empty or len(aligned) < 5:
        return {}, errors

    normalized = (aligned / aligned.iloc[0]) * 100.0
    returns = aligned.pct_change().dropna()
    corr = returns.corr()

    metrics_rows = []
    for sym in aligned.columns:
        r = returns[sym]
        total_ret = float((aligned[sym].iloc[-1] / aligned[sym].iloc[0] - 1.0) * 100.0)
        ann_vol = float(r.std() * np.sqrt(252.0) * 100.0)
        sharpe = float((r.mean() / r.std()) * np.sqrt(252.0)) if r.std() > 1e-12 else 0.0
        peak = aligned[sym].cummax()
        max_dd = float(((aligned[sym] / peak) - 1.0).min() * 100.0)
        metrics_rows.append(
            {
                "Symbol": sym,
                "Start Price": round(float(aligned[sym].iloc[0]), 2),
                "End Price": round(float(aligned[sym].iloc[-1]), 2),
                "Total Return (%)": round(total_ret, 2),
                "Annualized Volatility (%)": round(ann_vol, 2),
                "Max Drawdown (%)": round(max_dd, 2),
                "Sharpe Ratio": round(sharpe, 2),
                "Avg Volume": int(vol_series[sym].reindex(aligned.index).mean()),
            }
        )

    payload = {
        "aligned_prices": aligned,
        "normalized": normalized,
        "returns": returns,
        "correlation": corr,
        "metrics_table": pd.DataFrame(metrics_rows),
        "start_date": aligned.index[0].strftime("%Y-%m-%d"),
        "end_date": aligned.index[-1].strftime("%Y-%m-%d"),
        "aligned_days": int(len(aligned)),
    }
    return payload, errors


__all__ = [
    "fetch_market_data",
    "prepare_engineered_dataset",
    "run_model_suite",
    "walk_forward_validate",
    "run_strategy_backtest",
    "compute_stock_comparison",
    "PredictionTracker",
]
