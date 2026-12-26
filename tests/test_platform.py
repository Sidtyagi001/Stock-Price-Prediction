"""Comprehensive pytest suite verifying leakage-free pipelines and core platform engines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.settings import LATEST_AAPL_CSV, LEGACY_AAPL_CSV
from data.market_data import load_local_csv, validate_ticker
from evaluation.metrics import (
    compute_metrics,
    naive_persistence_baseline,
    run_strategy_backtest,
    safe_mape,
)
from features.technical_indicators import add_technical_indicators, build_supervised_dataset
from forecasting.tracker import PredictionTracker
from models.trainer import train_and_evaluate_model, walk_forward_validate
from preprocessing.pipeline import chronological_split, compute_data_quality


def test_validate_ticker():
    assert validate_ticker(" aapl ") == "AAPL"
    assert validate_ticker("RELIANCE.NS") == "RELIANCE.NS"
    assert validate_ticker("^GSPC") == "^GSPC"
    with pytest.raises(ValueError):
        validate_ticker("BAD TICKER!!")
    with pytest.raises(ValueError):
        validate_ticker("")


def test_legacy_aapl_loads_chronologically():
    res = load_local_csv(csv_path=LEGACY_AAPL_CSV, symbol="AAPL")
    assert res.symbol == "AAPL"
    assert len(res.df) == 1090
    dates = pd.to_datetime(res.df["Date"])
    assert dates.is_monotonic_increasing, "Legacy reverse-ordered AAPL.csv must be sorted ascending"
    assert dates.iloc[0].strftime("%Y-%m-%d") == "2013-09-03"
    assert dates.iloc[-1].strftime("%Y-%m-%d") == "2017-12-28"
    q = compute_data_quality(res.df)
    assert q["is_chronological"] is True
    assert q["total_missing"] == 0


def test_latest_aapl_dataset_loaded_by_default():
    assert LATEST_AAPL_CSV.exists(), "data/AAPL_latest.csv must exist"
    res = load_local_csv(symbol="AAPL")
    assert res.symbol == "AAPL"
    assert len(res.df) >= 11000
    dates = pd.to_datetime(res.df["Date"])
    assert dates.is_monotonic_increasing
    assert dates.iloc[-1] >= pd.Timestamp("2026-12-01")
    q = compute_data_quality(res.df)
    assert q["status"] == "healthy"
    assert q["total_missing"] == 0


def test_technical_indicators_and_zero_leakage_target():
    res = load_local_csv(symbol="AAPL")
    enriched = add_technical_indicators(res.df, price_col="Adj_Close")
    for col in ("sma_10", "sma_20", "sma_50", "ema_12", "ema_26", "rsi_14", "macd", "bb_upper", "atr_14", "stoch_k", "obv", "vwap_20"):
        assert col in enriched.columns

    horizon = 3
    ds = build_supervised_dataset(enriched, horizon=horizon)
    assert ds.horizon == horizon
    assert "target_price" not in ds.feature_columns
    assert "target_return" not in ds.feature_columns
    assert len(ds.latest_features) == 1

    # Verify target strictly equals Adj_Close shifted by -horizon
    lookup = enriched.set_index("Date")["Adj_Close"]
    sample_idx = 10
    d_t = ds.dates.iloc[sample_idx]
    pos_in_enriched = enriched.index[enriched["Date"] == d_t][0]
    expected_future = float(enriched.loc[pos_in_enriched + horizon, "Adj_Close"])
    assert np.isclose(ds.y_price.iloc[sample_idx], expected_future, rtol=1e-6)
    assert np.isclose(ds.current_close.iloc[sample_idx], float(lookup.loc[d_t]), rtol=1e-6)


def test_chronological_split_ordering():
    res = load_local_csv(symbol="AAPL")
    enriched = add_technical_indicators(res.df)
    ds = build_supervised_dataset(enriched, horizon=1)
    split = chronological_split(ds.X, ds.y_return, ds.dates, ds.current_close)
    assert pd.Timestamp(split.dates_train.max()) < pd.Timestamp(split.dates_val.min())
    assert pd.Timestamp(split.dates_val.max()) < pd.Timestamp(split.dates_test.min())


def test_safe_mape_and_baselines():
    y_true = np.array([100.0, 102.0, 0.0, 105.0])
    y_pred = np.array([101.0, 100.0, 1.0, 104.0])
    curr = np.array([99.0, 100.0, 1.0, 103.0])
    m = safe_mape(y_true, y_pred)
    assert np.isfinite(m) and m > 0
    metrics = compute_metrics(y_true, y_pred, curr)
    assert 0.0 <= metrics.directional_accuracy <= 100.0
    _, naive = naive_persistence_baseline(np.array([102.0, 103.0, 101.0]), np.array([100.0, 102.0, 103.0]))
    assert naive.rmse > 0


@pytest.mark.parametrize(
    "model_name",
    ["Linear Regression", "Ridge Regression", "Random Forest", "XGBoost", "LightGBM", "SVR", "Gradient Boosting"],
)
def test_traditional_ml_models_train_and_predict(model_name):
    res = load_local_csv(symbol="AAPL")
    enriched = add_technical_indicators(res.df)
    ds = build_supervised_dataset(enriched, horizon=1)
    run = train_and_evaluate_model(model_name, ds, symbol="AAPL", persist=False)
    assert np.isfinite(run.test_metrics.rmse)
    assert np.isfinite(run.forecast_price) and run.forecast_price > 0
    assert run.ci_low <= run.ci_high
    assert len(run.test_pred) == len(run.test_actual)


@pytest.mark.parametrize("model_name", ["LSTM", "GRU", "Transformer"])
def test_deep_learning_models_smoke(model_name):
    res = load_local_csv(symbol="AAPL")
    enriched = add_technical_indicators(res.df)
    ds = build_supervised_dataset(enriched, horizon=1)
    run = train_and_evaluate_model(
        model_name,
        ds,
        symbol="AAPL",
        params={"epochs": 2, "seq_len": 10, "hidden_size": 16},
        persist=False,
    )
    assert np.isfinite(run.test_metrics.rmse)
    assert np.isfinite(run.forecast_price) and run.forecast_price > 0
    assert len(run.loss_history["train"]) >= 1


def test_walk_forward_and_backtest():
    res = load_local_csv(symbol="AAPL")
    enriched = add_technical_indicators(res.df)
    ds = build_supervised_dataset(enriched, horizon=1)
    wf = walk_forward_validate("Ridge Regression", ds, n_splits=3)
    assert len(wf) == 3
    assert "RMSE" in wf.columns and "Naive RMSE" in wf.columns

    run = train_and_evaluate_model("Linear Regression", ds, symbol="AAPL", persist=False)
    bt = run_strategy_backtest(
        dates=run.test_dates,
        current_close=run.test_current_close,
        actual_future_close=run.test_actual,
        predicted_future_close=run.test_pred,
        horizon=1,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )
    assert "equity_curve" in bt and "summary" in bt
    assert len(bt["equity_curve"]) == len(run.test_actual)


def test_prediction_tracker_append_and_reconcile(tmp_path):
    db_file = tmp_path / "test_preds.db"
    tracker = PredictionTracker(db_path=db_file)

    id1 = tracker.log_prediction(
        symbol="AAPL",
        model_name="Linear Regression",
        model_version="v1",
        input_date="2017-12-20",
        input_close=41.94,
        predicted_price=42.10,
        predicted_return_pct=0.38,
        horizon_days=1,
        ci_low=41.0,
        ci_high=43.2,
    )
    id2 = tracker.log_prediction(
        symbol="AAPL",
        model_name="XGBoost",
        model_version="v2",
        input_date="2017-12-28",
        input_close=41.15,
        predicted_price=41.40,
        predicted_return_pct=0.61,
        horizon_days=1,
    )
    assert id2 > id1

    res = load_local_csv(csv_path=LEGACY_AAPL_CSV, symbol="AAPL")
    updated = tracker.reconcile_with_market_data("AAPL", res.df)
    assert updated == 1  # id1 matured; id2 target is after dataset end

    stats = tracker.summary_stats(symbol="AAPL")
    assert stats["total_forecasts"] == 2
    assert stats["resolved"] == 1
    assert stats["pending"] == 1
