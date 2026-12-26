"""Unified model registry, training, walk-forward validation, and persistence."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.svm import SVR

from config.logging_config import get_logger
from config.settings import DEEP_LEARNING_MODELS, MODELS_DIR, config
from evaluation.metrics import (
    EvaluationMetrics,
    compute_metrics,
    moving_average_baseline,
    naive_persistence_baseline,
)
from features.technical_indicators import SupervisedDataset
from models.deep_learning import predict_torch_regressor, train_torch_regressor
from preprocessing.pipeline import ChronologicalSplit, chronological_split, fit_transform_scalers

logger = get_logger(__name__)


@dataclass
class ModelRunResult:
    """Complete result bundle for a single trained model run."""

    model_name: str
    model_version: str
    symbol: str
    horizon: int
    is_deep_learning: bool
    train_metrics: EvaluationMetrics
    val_metrics: EvaluationMetrics
    test_metrics: EvaluationMetrics
    naive_test_metrics: EvaluationMetrics
    ma5_test_metrics: EvaluationMetrics
    training_time_sec: float
    inference_time_sec: float
    test_dates: pd.Series
    test_actual: np.ndarray
    test_pred: np.ndarray
    test_current_close: np.ndarray
    val_residual_std: float
    latest_date: pd.Timestamp
    latest_close: float
    forecast_price: float
    forecast_return_pct: float
    ci_low: float
    ci_high: float
    feature_importance: Dict[str, float] = field(default_factory=dict)
    loss_history: Dict[str, List[float]] = field(default_factory=dict)
    artifact_path: Optional[str] = None
    trained_at: str = ""
    feature_columns: List[str] = field(default_factory=list)


def _build_sklearn_estimator(name: str, seed: int, params: Optional[Dict[str, Any]] = None):
    p = params or {}
    if name == "Linear Regression":
        return LinearRegression()
    if name == "Ridge Regression":
        return Ridge(alpha=float(p.get("alpha", 1.0)))
    if name == "Lasso Regression":
        return Lasso(alpha=float(p.get("alpha", 0.0005)), max_iter=10000, random_state=seed)
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 200)),
            max_depth=int(p.get("max_depth", 8)),
            min_samples_leaf=int(p.get("min_samples_leaf", 3)),
            random_state=seed,
            n_jobs=-1,
        )
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(
            n_estimators=int(p.get("n_estimators", 150)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 3)),
            random_state=seed,
        )
    if name == "SVR":
        return SVR(
            C=float(p.get("C", 1.0)),
            epsilon=float(p.get("epsilon", 0.005)),
            kernel=str(p.get("kernel", "rbf")),
        )
    if name == "XGBoost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=int(p.get("n_estimators", 200)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            max_depth=int(p.get("max_depth", 4)),
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbosity=0,
            n_jobs=-1,
        )
    if name == "LightGBM":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=int(p.get("n_estimators", 200)),
            learning_rate=float(p.get("learning_rate", 0.04)),
            num_leaves=int(p.get("num_leaves", 20)),
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown traditional ML model: {name}")


def _extract_feature_importance(estimator: Any, feature_columns: List[str]) -> Dict[str, float]:
    """Return normalized feature importance dictionary where available."""
    raw = None
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()

    if raw is None or len(raw) != len(feature_columns):
        return {}
    total = float(np.sum(raw))
    if total <= 1e-12:
        return {c: 0.0 for c in feature_columns}
    pairs = sorted(zip(feature_columns, raw / total), key=lambda kv: kv[1], reverse=True)
    return {k: round(float(v), 5) for k, v in pairs}


def _save_artifact(
    model_obj: Any,
    scaler: Any,
    run_meta: Dict[str, Any],
    is_deep_learning: bool,
) -> str:
    safe_sym = run_meta["symbol"].replace(".", "_").replace("^", "")
    safe_name = run_meta["model_name"].lower().replace(" ", "_")
    version = run_meta["model_version"]
    stem = f"{safe_sym}_{safe_name}_h{run_meta['horizon']}_{version}"
    meta_path = MODELS_DIR / f"{stem}.meta.json"

    if is_deep_learning:
        import torch

        model_path = MODELS_DIR / f"{stem}.pt"
        torch.save(model_obj.state_dict(), model_path)
        scaler_path = MODELS_DIR / f"{stem}.scaler.joblib"
        joblib.dump(scaler, scaler_path)
        run_meta["scaler_path"] = str(scaler_path)
    else:
        model_path = MODELS_DIR / f"{stem}.joblib"
        joblib.dump({"model": model_obj, "scaler": scaler}, model_path)

    run_meta["model_path"] = str(model_path)
    meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    return str(model_path)


def train_and_evaluate_model(
    model_name: str,
    dataset: SupervisedDataset,
    symbol: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    params: Optional[Dict[str, Any]] = None,
    persist: bool = True,
    seed: Optional[int] = None,
) -> ModelRunResult:
    """Train a single model to predict future returns (Close[t+h]/Close[t]-1), then map to price.

    Predicting returns rather than raw price levels avoids tree-model extrapolation failure
    and keeps Linear Regression grounded on stationary-ish targets.
    """
    use_seed = config.random_seed if seed is None else seed
    p = params or {}
    is_dl = model_name in DEEP_LEARNING_MODELS

    split: ChronologicalSplit = chronological_split(
        dataset.X,
        dataset.y_return,
        dataset.dates,
        dataset.current_close,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    X_tr_s, X_va_s, X_te_s, scaler = fit_transform_scalers(
        split.X_train, split.X_val, split.X_test
    )
    latest_s = scaler.transform(dataset.latest_features.values)

    y_tr_ret = split.y_train.to_numpy(dtype=float)
    y_va_ret = split.y_val.to_numpy(dtype=float)
    y_te_ret = split.y_test.to_numpy(dtype=float)

    c_tr = split.close_train.to_numpy(dtype=float)
    c_va = split.close_val.to_numpy(dtype=float)
    c_te = split.close_test.to_numpy(dtype=float)

    actual_tr = c_tr * (1.0 + y_tr_ret)
    actual_va = c_va * (1.0 + y_va_ret)
    actual_te = c_te * (1.0 + y_te_ret)

    t0 = time.perf_counter()
    loss_history: Dict[str, List[float]] = {}
    feat_imp: Dict[str, float] = {}

    if is_dl:
        seq_len = int(p.get("seq_len", 20))
        epochs = int(p.get("epochs", 18))
        batch_size = int(p.get("batch_size", 32))
        lr = float(p.get("learning_rate", 1e-3))
        hidden_size = int(p.get("hidden_size", 48))

        model_obj, tr_losses, va_losses = train_torch_regressor(
            model_type=model_name,
            X_train_s=X_tr_s,
            y_train_ret=y_tr_ret,
            X_val_s=X_va_s,
            y_val_ret=y_va_ret,
            seq_len=seq_len,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            hidden_size=hidden_size,
            seed=use_seed,
        )
        train_time = time.perf_counter() - t0
        loss_history = {"train": tr_losses, "val": va_losses}

        t1 = time.perf_counter()
        # Pad start of train set causally by repeating first row for shape alignment
        pad_tr = np.repeat(X_tr_s[:1], max(0, seq_len - 1), axis=0)
        pred_tr_ret = predict_torch_regressor(model_obj, pad_tr, X_tr_s, seq_len=seq_len)
        pred_va_ret = predict_torch_regressor(model_obj, X_tr_s, X_va_s, seq_len=seq_len)
        ctx_te = np.vstack([X_tr_s, X_va_s])
        pred_te_ret = predict_torch_regressor(model_obj, ctx_te, X_te_s, seq_len=seq_len)
        ctx_latest = np.vstack([X_tr_s, X_va_s, X_te_s])
        latest_ret_pred = float(predict_torch_regressor(model_obj, ctx_latest, latest_s, seq_len=seq_len)[0])
        infer_time = time.perf_counter() - t1
    else:
        model_obj = _build_sklearn_estimator(model_name, seed=use_seed, params=p)
        model_obj.fit(X_tr_s, y_tr_ret)
        train_time = time.perf_counter() - t0
        feat_imp = _extract_feature_importance(model_obj, dataset.feature_columns)

        t1 = time.perf_counter()
        pred_tr_ret = model_obj.predict(X_tr_s)
        pred_va_ret = model_obj.predict(X_va_s)
        pred_te_ret = model_obj.predict(X_te_s)
        latest_ret_pred = float(model_obj.predict(latest_s)[0])
        infer_time = time.perf_counter() - t1

    # Guard against extreme uncalibrated linear extrapolation
    clip_bound = 0.50
    pred_tr_ret = np.clip(pred_tr_ret, -clip_bound, clip_bound)
    pred_va_ret = np.clip(pred_va_ret, -clip_bound, clip_bound)
    pred_te_ret = np.clip(pred_te_ret, -clip_bound, clip_bound)
    latest_ret_pred = float(np.clip(latest_ret_pred, -clip_bound, clip_bound))

    pred_tr = c_tr * (1.0 + pred_tr_ret)
    pred_va = c_va * (1.0 + pred_va_ret)
    pred_te = c_te * (1.0 + pred_te_ret)

    tr_metrics = compute_metrics(actual_tr, pred_tr, c_tr)
    va_metrics = compute_metrics(actual_va, pred_va, c_va)
    te_metrics = compute_metrics(actual_te, pred_te, c_te)
    _, naive_metrics = naive_persistence_baseline(actual_te, c_te)
    _, ma5_metrics = moving_average_baseline(actual_te, c_te, window=5)

    # Prediction interval from validation return residual std (95% approx +/- 1.96 sigma)
    val_resid = y_va_ret - pred_va_ret
    val_resid_std = float(np.std(val_resid)) if len(val_resid) > 2 else 0.02
    forecast_price = dataset.latest_close * (1.0 + latest_ret_pred)
    ci_low = dataset.latest_close * max(0.01, (1.0 + latest_ret_pred - 1.96 * val_resid_std))
    ci_high = dataset.latest_close * (1.0 + latest_ret_pred + 1.96 * val_resid_std)

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")

    artifact_path = None
    if persist:
        meta = {
            "model_name": model_name,
            "model_version": version,
            "symbol": symbol.upper(),
            "horizon": dataset.horizon,
            "trained_at": trained_at,
            "is_deep_learning": is_dl,
            "feature_columns": dataset.feature_columns,
            "test_metrics": te_metrics.to_dict(),
            "naive_test_metrics": naive_metrics.to_dict(),
            "training_time_sec": round(train_time, 4),
        }
        artifact_path = _save_artifact(model_obj, scaler, meta, is_dl)

    logger.info(
        "Trained %s on %s (h=%d) | Test RMSE=%.4f (Naive=%.4f) | DA=%.1f%% | %.2fs",
        model_name,
        symbol,
        dataset.horizon,
        te_metrics.rmse,
        naive_metrics.rmse,
        te_metrics.directional_accuracy,
        train_time,
    )

    return ModelRunResult(
        model_name=model_name,
        model_version=version,
        symbol=symbol.upper(),
        horizon=dataset.horizon,
        is_deep_learning=is_dl,
        train_metrics=tr_metrics,
        val_metrics=va_metrics,
        test_metrics=te_metrics,
        naive_test_metrics=naive_metrics,
        ma5_test_metrics=ma5_metrics,
        training_time_sec=round(train_time, 4),
        inference_time_sec=round(infer_time, 4),
        test_dates=split.dates_test.reset_index(drop=True),
        test_actual=actual_te,
        test_pred=pred_te,
        test_current_close=c_te,
        val_residual_std=val_resid_std,
        latest_date=dataset.latest_date,
        latest_close=dataset.latest_close,
        forecast_price=float(forecast_price),
        forecast_return_pct=float(latest_ret_pred * 100.0),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        feature_importance=feat_imp,
        loss_history=loss_history,
        artifact_path=artifact_path,
        trained_at=trained_at,
        feature_columns=dataset.feature_columns,
    )


def walk_forward_validate(
    model_name: str,
    dataset: SupervisedDataset,
    n_splits: int = 5,
    min_train_ratio: float = 0.50,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Expanding-window walk-forward validation (strictly chronological, zero leakage)."""
    if model_name in DEEP_LEARNING_MODELS:
        raise ValueError("Walk-forward UI sweep currently runs traditional ML models for speed.")

    n = len(dataset.X)
    start_idx = int(n * min_train_ratio)
    fold_size = max(15, (n - start_idx) // max(1, n_splits))
    use_seed = config.random_seed if seed is None else seed
    rows: List[Dict[str, Any]] = []

    for fold in range(n_splits):
        train_end = start_idx + fold * fold_size
        test_end = min(n, train_end + fold_size)
        if train_end >= n or test_end - train_end < 5:
            break

        X_tr = dataset.X.iloc[:train_end]
        y_tr = dataset.y_return.iloc[:train_end].to_numpy(dtype=float)
        X_te = dataset.X.iloc[train_end:test_end]
        y_te = dataset.y_return.iloc[train_end:test_end].to_numpy(dtype=float)
        c_te = dataset.current_close.iloc[train_end:test_end].to_numpy(dtype=float)

        X_tr_s, _, X_te_s, _ = fit_transform_scalers(X_tr, X_te, X_te)
        est = _build_sklearn_estimator(model_name, seed=use_seed)
        est.fit(X_tr_s, y_tr)
        pred_ret = np.clip(est.predict(X_te_s), -0.5, 0.5)

        actual = c_te * (1.0 + y_te)
        pred = c_te * (1.0 + pred_ret)
        m = compute_metrics(actual, pred, c_te)
        _, naive_m = naive_persistence_baseline(actual, c_te)

        rows.append(
            {
                "Fold": fold + 1,
                "Train Rows": train_end,
                "Test Start": pd.Timestamp(dataset.dates.iloc[train_end]).strftime("%Y-%m-%d"),
                "Test End": pd.Timestamp(dataset.dates.iloc[test_end - 1]).strftime("%Y-%m-%d"),
                "Test Samples": m.n_samples,
                "MAE": round(m.mae, 4),
                "RMSE": round(m.rmse, 4),
                "Naive RMSE": round(naive_m.rmse, 4),
                "Beats Naive": m.rmse < naive_m.rmse,
                "MAPE (%)": round(m.mape, 2),
                "Directional Accuracy (%)": round(m.directional_accuracy, 2),
            }
        )
    return pd.DataFrame(rows)
