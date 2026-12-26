"""Regression evaluation metrics, naive baselines, walk-forward validation, and backtesting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class EvaluationMetrics:
    """Standard forecasting evaluation metrics."""

    mae: float
    rmse: float
    mape: float
    r2: float
    directional_accuracy: float
    n_samples: int

    def to_dict(self) -> Dict[str, float]:
        return {
            "MAE": round(self.mae, 4),
            "RMSE": round(self.rmse, 4),
            "MAPE (%)": round(self.mape, 2),
            "R²": round(self.r2, 4),
            "Directional Accuracy (%)": round(self.directional_accuracy, 2),
            "Samples": self.n_samples,
        }


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Mean Absolute Percentage Error with zero-division safeguards."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_t), eps)
    mask = np.abs(y_t) > eps
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_t[mask] - y_p[mask]) / denom[mask])) * 100.0)


def directional_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    current_close: np.ndarray,
) -> float:
    """Percentage of predictions that correctly forecast the sign of (future - current)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    c = np.asarray(current_close, dtype=float)
    actual_dir = np.sign(y_t - c)
    pred_dir = np.sign(y_p - c)
    return float(np.mean(actual_dir == pred_dir) * 100.0)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    current_close: np.ndarray,
) -> EvaluationMetrics:
    """Compute full suite of regression + directional metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    c = np.asarray(current_close, dtype=float)

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mape = safe_mape(y_t, y_p)
    r2 = float(r2_score(y_t, y_p)) if len(y_t) > 1 and np.std(y_t) > 1e-12 else 0.0
    da = directional_accuracy(y_t, y_p, c)

    return EvaluationMetrics(
        mae=mae,
        rmse=rmse,
        mape=mape,
        r2=r2,
        directional_accuracy=da,
        n_samples=int(len(y_t)),
    )


def naive_persistence_baseline(
    y_true: np.ndarray,
    current_close: np.ndarray,
) -> tuple[np.ndarray, EvaluationMetrics]:
    """Random-walk persistence baseline: predict future price == current price."""
    y_pred = np.asarray(current_close, dtype=float).copy()
    return y_pred, compute_metrics(y_true, y_pred, current_close)


def moving_average_baseline(
    y_true: np.ndarray,
    current_close: np.ndarray,
    window: int = 5,
) -> tuple[np.ndarray, EvaluationMetrics]:
    """Simple causal moving-average baseline shifted by 1 step."""
    s = pd.Series(np.asarray(current_close, dtype=float))
    y_pred = s.rolling(window, min_periods=1).mean().to_numpy()
    return y_pred, compute_metrics(y_true, y_pred, current_close)


def run_strategy_backtest(
    dates: pd.Series,
    current_close: np.ndarray,
    actual_future_close: np.ndarray,
    predicted_future_close: np.ndarray,
    horizon: int = 1,
    transaction_cost_bps: float = 10.0,
    slippage_bps: float = 5.0,
    threshold_pct: float = 0.0,
    initial_capital: float = 10_000.0,
) -> Dict[str, object]:
    """Evaluate a simple long-only directional strategy with realistic costs & slippage.

    Note: Forecasting accuracy != trading profitability. Always compare vs Buy & Hold.
    """
    c = np.asarray(current_close, dtype=float)
    f = np.asarray(actual_future_close, dtype=float)
    p = np.asarray(predicted_future_close, dtype=float)
    d = pd.to_datetime(dates).reset_index(drop=True)

    # Step through non-overlapping horizon blocks to avoid overlapping return inflation
    indices = np.arange(0, len(c), max(1, horizon))
    c_s, f_s, p_s, d_s = c[indices], f[indices], p[indices], d.iloc[indices].reset_index(drop=True)

    pred_ret = (p_s / np.maximum(c_s, 1e-8)) - 1.0
    actual_ret = (f_s / np.maximum(c_s, 1e-8)) - 1.0

    signals = (pred_ret > (threshold_pct / 100.0)).astype(float)
    cost_rate = (transaction_cost_bps + slippage_bps) / 10_000.0
    prev_signals = np.roll(signals, 1)
    prev_signals[0] = 0.0
    turnover = np.abs(signals - prev_signals)

    strat_ret = signals * actual_ret - turnover * cost_rate
    bh_ret = actual_ret

    strat_equity = initial_capital * np.cumprod(1.0 + strat_ret)
    bh_equity = initial_capital * np.cumprod(1.0 + bh_ret)

    def _max_drawdown(equity: np.ndarray) -> float:
        peak = np.maximum.accumulate(equity)
        dd = (equity / np.maximum(peak, 1e-8)) - 1.0
        return float(np.min(dd) * 100.0)

    periods_per_year = 252.0 / max(1, horizon)
    strat_std = float(np.std(strat_ret))
    bh_std = float(np.std(bh_ret))
    strat_sharpe = (float(np.mean(strat_ret)) / strat_std * np.sqrt(periods_per_year)) if strat_std > 1e-12 else 0.0
    bh_sharpe = (float(np.mean(bh_ret)) / bh_std * np.sqrt(periods_per_year)) if bh_std > 1e-12 else 0.0

    total_strat_return = float((strat_equity[-1] / initial_capital - 1.0) * 100.0) if len(strat_equity) else 0.0
    total_bh_return = float((bh_equity[-1] / initial_capital - 1.0) * 100.0) if len(bh_equity) else 0.0
    win_rate = float(np.mean(strat_ret[signals > 0] > 0) * 100.0) if np.any(signals > 0) else 0.0

    equity_df = pd.DataFrame(
        {
            "Date": d_s,
            "Strategy Equity": strat_equity,
            "Buy & Hold Equity": bh_equity,
            "Signal": signals,
            "Strategy Return": strat_ret,
            "Buy & Hold Return": bh_ret,
        }
    )

    return {
        "equity_curve": equity_df,
        "summary": {
            "Initial Capital ($)": round(initial_capital, 2),
            "Strategy Final ($)": round(float(strat_equity[-1]) if len(strat_equity) else initial_capital, 2),
            "Buy & Hold Final ($)": round(float(bh_equity[-1]) if len(bh_equity) else initial_capital, 2),
            "Strategy Return (%)": round(total_strat_return, 2),
            "Buy & Hold Return (%)": round(total_bh_return, 2),
            "Strategy Max Drawdown (%)": round(_max_drawdown(strat_equity), 2),
            "Buy & Hold Max Drawdown (%)": round(_max_drawdown(bh_equity), 2),
            "Strategy Sharpe": round(strat_sharpe, 2),
            "Buy & Hold Sharpe": round(bh_sharpe, 2),
            "Win Rate (%)": round(win_rate, 2),
            "Trades (Signal Changes)": int(np.sum(turnover > 0)),
            "Cost + Slippage (bps)": round(transaction_cost_bps + slippage_bps, 1),
        },
    }
