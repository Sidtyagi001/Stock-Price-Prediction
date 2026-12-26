"""Institutional dark-theme Plotly chart builders for the financial terminal."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Design palette — refined institutional dark terminal
BG_PANEL = "#0b1120"
BG_PLOT = "#0f172a"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
TEXT_PRIMARY = "#e2e8f0"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_BLUE = "#3b82f6"
ACCENT_INDIGO = "#818cf8"
ACCENT_AMBER = "#f59e0b"
ACCENT_GREEN = "#10b981"
ACCENT_RED = "#ef4444"
ACCENT_PURPLE = "#a855f7"

SERIES_COLORS = [
    ACCENT_CYAN,
    ACCENT_AMBER,
    ACCENT_GREEN,
    ACCENT_PURPLE,
    "#fb7185",
    "#2dd4bf",
    "#60a5fa",
]


def _apply_terminal_layout(fig: go.Figure, title: str = "", height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=TEXT_PRIMARY, family="Inter, sans-serif"),
            x=0.01,
            y=0.96,
        ),
        paper_bgcolor=BG_PANEL,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_PRIMARY, family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=52, r=24, t=72, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_MUTED),
        ),
        hovermode="x unified",
        xaxis=dict(gridcolor=GRID_COLOR, zeroline=False, showline=True, linecolor=GRID_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zeroline=False, showline=True, linecolor=GRID_COLOR),
    )
    return fig


def plot_price_sparkline(df: pd.DataFrame, symbol: str, currency: str = "USD") -> go.Figure:
    """Clean area chart for Market Overview."""
    close_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
    positive = df[close_col].iloc[-1] >= df[close_col].iloc[0]
    color = ACCENT_GREEN if positive else ACCENT_RED
    fill = "rgba(16, 185, 129, 0.14)" if positive else "rgba(239, 68, 68, 0.14)"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df[close_col],
            mode="lines",
            name=f"{symbol} Adj Close",
            line=dict(color=color, width=2.2),
            fill="tozeroy",
            fillcolor=fill,
            hovertemplate="%{x|%Y-%m-%d}<br>" + currency + " %{y:,.2f}<extra></extra>",
        )
    )
    return _apply_terminal_layout(fig, f"{symbol} Historical Price Performance", height=360)


def plot_candlestick_analysis(
    df: pd.DataFrame,
    symbol: str,
    show_sma: bool = True,
    show_ema: bool = False,
    show_bb: bool = True,
    chart_type: str = "Candlestick",
) -> go.Figure:
    """Interactive candlestick/OHLC chart with technical overlays and volume pane."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.74, 0.26],
    )

    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df["Date"],
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=symbol,
                increasing_line_color=ACCENT_GREEN,
                decreasing_line_color=ACCENT_RED,
            ),
            row=1,
            col=1,
        )
    elif chart_type == "OHLC":
        fig.add_trace(
            go.Ohlc(
                x=df["Date"],
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=symbol,
                increasing_line_color=ACCENT_GREEN,
                decreasing_line_color=ACCENT_RED,
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["Close"],
                mode="lines",
                name=f"{symbol} Close",
                line=dict(color=ACCENT_CYAN, width=2.0),
            ),
            row=1,
            col=1,
        )

    if show_sma and "sma_20" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["sma_20"], name="SMA 20", line=dict(color=ACCENT_AMBER, width=1.4)),
            row=1,
            col=1,
        )
    if show_sma and "sma_50" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["sma_50"], name="SMA 50", line=dict(color=ACCENT_INDIGO, width=1.4)),
            row=1,
            col=1,
        )
    if show_ema and "ema_12" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["ema_12"], name="EMA 12", line=dict(color=ACCENT_CYAN, width=1.3, dash="dot")),
            row=1,
            col=1,
        )
    if show_ema and "ema_26" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["ema_26"], name="EMA 26", line=dict(color=ACCENT_PURPLE, width=1.3, dash="dot")),
            row=1,
            col=1,
        )
    if show_bb and "bb_upper" in df.columns and "bb_lower" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["bb_upper"], name="BB Upper", line=dict(color="rgba(148,163,184,0.45)", width=1)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["bb_lower"],
                name="BB Lower",
                line=dict(color="rgba(148,163,184,0.45)", width=1),
                fill="tonexty",
                fillcolor="rgba(56,189,248,0.06)",
            ),
            row=1,
            col=1,
        )

    bar_colors = [
        "rgba(16,185,129,0.55)" if c >= o else "rgba(239,68,68,0.55)"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(x=df["Date"], y=df["Volume"], name="Volume", marker_color=bar_colors, showlegend=False),
        row=2,
        col=1,
    )

    _apply_terminal_layout(fig, f"{symbol} Price Action & Volume", height=520)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(gridcolor=GRID_COLOR, row=2, col=1)
    fig.update_yaxes(gridcolor=GRID_COLOR, title_text="Price", row=1, col=1)
    fig.update_yaxes(gridcolor=GRID_COLOR, title_text="Vol", row=2, col=1)
    return fig


def plot_rsi_macd(df: pd.DataFrame) -> go.Figure:
    """Dual oscillator chart: RSI (14) and MACD (12, 26, 9)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("RSI (14)", "MACD (12, 26, 9)"),
    )
    if "rsi_14" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["rsi_14"], name="RSI 14", line=dict(color=ACCENT_CYAN, width=1.8)),
            row=1,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color=ACCENT_RED, opacity=0.6, row=1, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=ACCENT_GREEN, opacity=0.6, row=1, col=1)

    if "macd" in df.columns:
        hist_colors = [ACCENT_GREEN if v >= 0 else ACCENT_RED for v in df["macd_hist"].fillna(0)]
        fig.add_trace(
            go.Bar(x=df["Date"], y=df["macd_hist"], name="Histogram", marker_color=hist_colors, opacity=0.55),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["macd"], name="MACD", line=dict(color=ACCENT_CYAN, width=1.6)),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["Date"], y=df["macd_signal"], name="Signal", line=dict(color=ACCENT_AMBER, width=1.4)),
            row=2,
            col=1,
        )

    _apply_terminal_layout(fig, "Momentum & Trend Oscillators", height=420)
    fig.update_yaxes(range=[0, 100], gridcolor=GRID_COLOR, row=1, col=1)
    fig.update_yaxes(gridcolor=GRID_COLOR, row=2, col=1)
    fig.update_xaxes(gridcolor=GRID_COLOR, row=2, col=1)
    return fig


def plot_actual_vs_predicted(
    dates: pd.Series,
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str,
    symbol: str,
    forecast_date: Optional[pd.Timestamp] = None,
    forecast_price: Optional[float] = None,
    ci_low: Optional[float] = None,
    ci_high: Optional[float] = None,
) -> go.Figure:
    """Plot out-of-sample actual vs predicted prices plus optional forward forecast marker."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=actual,
            mode="lines",
            name="Actual Price",
            line=dict(color=TEXT_PRIMARY, width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=predicted,
            mode="lines",
            name=f"{model_name} (Test)",
            line=dict(color=ACCENT_CYAN, width=2.0, dash="dash"),
        )
    )

    if forecast_date is not None and forecast_price is not None:
        fig.add_trace(
            go.Scatter(
                x=[forecast_date],
                y=[forecast_price],
                mode="markers+text",
                name="Forward Forecast",
                marker=dict(color=ACCENT_AMBER, size=11, symbol="diamond"),
                text=[f"Forecast: {forecast_price:,.2f}"],
                textposition="top center",
            )
        )
        if ci_low is not None and ci_high is not None:
            fig.add_trace(
                go.Scatter(
                    x=[forecast_date, forecast_date],
                    y=[ci_low, ci_high],
                    mode="lines",
                    name="95% Interval",
                    line=dict(color=ACCENT_AMBER, width=3),
                    opacity=0.65,
                )
            )

    return _apply_terminal_layout(fig, f"{symbol} — Actual vs Predicted ({model_name})", height=430)


def plot_model_comparison_bar(comp_df: pd.DataFrame, metric: str = "RMSE", naive_val: Optional[float] = None) -> go.Figure:
    """Horizontal bar chart comparing trained models on a chosen metric."""
    ascending = metric != "Directional Accuracy (%)" and metric != "R²"
    ordered = comp_df.sort_values(metric, ascending=ascending)
    colors = [ACCENT_PURPLE if row.get("Type") == "Deep Learning" else ACCENT_CYAN for _, row in ordered.iterrows()]

    fig = go.Figure(
        go.Bar(
            x=ordered[metric],
            y=ordered["Model"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" if metric in ("MAE", "RMSE", "R²") else f"{v:.2f}%" for v in ordered[metric]],
            textposition="outside",
        )
    )
    if naive_val is not None:
        fig.add_vline(
            x=naive_val,
            line_dash="dash",
            line_color=ACCENT_AMBER,
            annotation_text=f"Naive Baseline ({naive_val:.4f})",
            annotation_position="top right",
            annotation_font_color=ACCENT_AMBER,
        )
    _apply_terminal_layout(fig, f"Model Comparison — {metric}", height=max(320, 42 * len(ordered)))
    fig.update_layout(yaxis=dict(autorange="reversed", gridcolor=GRID_COLOR))
    return fig


def plot_feature_importance(feat_imp: Dict[str, float], model_name: str, top_n: int = 15) -> go.Figure:
    """Top-N normalized feature importance chart."""
    items = list(feat_imp.items())[:top_n]
    if not items:
        return _apply_terminal_layout(go.Figure(), "Feature importance not available", height=260)
    names = [k for k, _ in items][::-1]
    vals = [v * 100.0 for _, v in items][::-1]
    fig = go.Figure(
        go.Bar(x=vals, y=names, orientation="h", marker_color=ACCENT_INDIGO)
    )
    _apply_terminal_layout(fig, f"Top {len(items)} Feature Importances — {model_name} (%)", height=390)
    return fig


def plot_normalized_comparison(price_df: pd.DataFrame) -> go.Figure:
    """Indexed to 100 performance comparison for aligned multi-stock analysis."""
    fig = go.Figure()
    for i, col in enumerate(price_df.columns):
        fig.add_trace(
            go.Scatter(
                x=price_df.index,
                y=price_df[col],
                mode="lines",
                name=col,
                line=dict(color=SERIES_COLORS[i % len(SERIES_COLORS)], width=2.1),
            )
        )
    fig.add_hline(y=100, line_dash="dot", line_color=TEXT_MUTED, opacity=0.5)
    return _apply_terminal_layout(fig, "Normalized Price Performance (Base = 100)", height=420)


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Daily return correlation matrix heatmap."""
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_df.values,
            x=list(corr_df.columns),
            y=list(corr_df.index),
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=np.round(corr_df.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=12),
        )
    )
    return _apply_terminal_layout(fig, "Daily Return Correlation Matrix", height=360)


def plot_equity_curve(equity_df: pd.DataFrame, model_name: str, symbol: str) -> go.Figure:
    """Strategy vs Buy & Hold equity curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity_df["Date"],
            y=equity_df["Strategy Equity"],
            mode="lines",
            name=f"{model_name} Strategy",
            line=dict(color=ACCENT_CYAN, width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=equity_df["Date"],
            y=equity_df["Buy & Hold Equity"],
            mode="lines",
            name="Buy & Hold Benchmark",
            line=dict(color=ACCENT_AMBER, width=2.0, dash="dash"),
        )
    )
    return _apply_terminal_layout(fig, f"{symbol} — Backtest Equity Curve ($10,000 Initial)", height=410)


def plot_residuals(dates: pd.Series, actual: np.ndarray, predicted: np.ndarray) -> go.Figure:
    """Forecast error (actual - predicted) over time."""
    resid = actual - predicted
    colors = [ACCENT_GREEN if r >= 0 else ACCENT_RED for r in resid]
    fig = go.Figure(go.Bar(x=dates, y=resid, marker_color=colors, name="Residual (Actual - Pred)"))
    fig.add_hline(y=0, line_color=TEXT_MUTED, line_width=1)
    return _apply_terminal_layout(fig, "Out-of-Sample Forecast Errors", height=300)


def plot_training_loss(loss_history: Dict[str, List[float]], model_name: str) -> go.Figure:
    """Deep learning train vs validation Huber loss curve."""
    fig = go.Figure()
    epochs = list(range(1, len(loss_history.get("train", [])) + 1))
    fig.add_trace(go.Scatter(x=epochs, y=loss_history.get("train", []), name="Train Loss", line=dict(color=ACCENT_CYAN, width=2)))
    fig.add_trace(go.Scatter(x=epochs, y=loss_history.get("val", []), name="Val Loss", line=dict(color=ACCENT_AMBER, width=2)))
    _apply_terminal_layout(fig, f"{model_name} — Training & Validation Loss", height=300)
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Huber Loss")
    return fig
