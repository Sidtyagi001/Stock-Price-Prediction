"""Stock AI Prediction & Intelligence Platform — Streamlit Research Terminal."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pandas.tseries.offsets import BDay

from config.settings import (
    ALL_MODEL_NAMES,
    AVAILABLE_INTERVALS,
    AVAILABLE_PERIODS,
    DEEP_LEARNING_MODELS,
    DEFAULT_FEATURE_GROUPS,
    MARKET_WATCHLIST,
    config,
)
from data.market_data import DataProviderError, DataResult, load_local_csv, validate_ticker
from services.platform_service import (
    PredictionTracker,
    compute_stock_comparison,
    fetch_market_data,
    prepare_engineered_dataset,
    run_model_suite,
    run_strategy_backtest,
    walk_forward_validate,
)
from visualization.charts import (
    plot_actual_vs_predicted,
    plot_candlestick_analysis,
    plot_correlation_heatmap,
    plot_equity_curve,
    plot_feature_importance,
    plot_model_comparison_bar,
    plot_normalized_comparison,
    plot_price_sparkline,
    plot_residuals,
    plot_rsi_macd,
    plot_training_loss,
)

st.set_page_config(
    page_title="QuantSight AI — Stock Market Intelligence Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Institutional dark terminal styling
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #0f1d38 0%, #060b16 42%, #050912 100%);
            color: #e2e8f0;
        }
        section[data-testid="stSidebar"] {
            background-color: #0b1120;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .terminal-header {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(14, 116, 144, 0.16));
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin-bottom: 1.1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .terminal-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f8fafc;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .terminal-sub {
            font-size: 0.85rem;
            color: #94a3b8;
            margin-top: 0.2rem;
        }
        .status-badge {
            display: inline-block;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            background: rgba(56, 189, 248, 0.14);
            color: #38bdf8;
            border: 1px solid rgba(56, 189, 248, 0.35);
        }
        .badge-local {
            background: rgba(245, 158, 11, 0.14);
            color: #fbbf24;
            border-color: rgba(245, 158, 11, 0.35);
        }
        .badge-green {
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border-color: rgba(16, 185, 129, 0.35);
        }
        .metric-card {
            background: rgba(15, 23, 42, 0.86);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
            min-height: 98px;
            display: flex;
            flex-direction: column;
            justify-content: center;
        }
        .metric-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: clamp(0.96rem, 1.15vw, 1.22rem);
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.25;
            overflow-wrap: anywhere;
        }
        .metric-delta-pos {
            font-size: 0.82rem;
            color: #10b981;
            font-weight: 600;
            margin-top: 0.15rem;
        }
        .metric-delta-neg {
            font-size: 0.82rem;
            color: #ef4444;
            font-weight: 600;
            margin-top: 0.15rem;
        }
        .metric-delta-neutral {
            font-size: 0.82rem;
            color: #94a3b8;
            margin-top: 0.15rem;
        }
        .section-note {
            background: rgba(15, 23, 42, 0.72);
            border-left: 3px solid #38bdf8;
            padding: 0.65rem 0.9rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.84rem;
            color: #cbd5e1;
            margin: 0.6rem 0 1rem 0;
        }
        .disclaimer-box {
            background: rgba(245, 158, 11, 0.08);
            border: 1px solid rgba(245, 158, 11, 0.28);
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            font-size: 0.78rem;
            color: #fde68a;
            margin-top: 1rem;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _metric_card(label: str, value: str, delta: str = "", delta_kind: str = "neutral") -> str:
    cls = {
        "pos": "metric-delta-pos",
        "neg": "metric-delta-neg",
    }.get(delta_kind, "metric-delta-neutral")
    delta_html = f'<div class="{cls}">{delta}</div>' if delta else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f"{delta_html}</div>"
    )


def _currency_symbol(code: str) -> str:
    return {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£"}.get((code or "USD").upper(), f"{code} ")


@st.cache_data(ttl=600, show_spinner=False)
def _cached_fetch(symbol: str, period: str, interval: str, provider: str, refresh_nonce: int) -> DataResult:
    return fetch_market_data(
        symbol=symbol,
        period=period,
        interval=interval,
        provider=provider,
        use_cache=(refresh_nonce == 0),
        force_refresh=(refresh_nonce > 0),
    )


# -----------------------------------------------------------------------------
# Sidebar Navigation & Global Controls
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 📈 QuantSight AI")
st.sidebar.caption("Stock Market Forecasting & Research Terminal")

page = st.sidebar.radio(
    "Workspace",
    [
        "Market Overview",
        "Stock Analysis",
        "AI Prediction Center",
        "AI Model Laboratory",
        "Stock Comparison",
        "Backtesting Lab",
        "Data Center",
        "Prediction Tracker",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Market Data Controls")

market_cat = st.sidebar.selectbox("Watchlist Preset", list(MARKET_WATCHLIST.keys()), index=0)
preset_ticker = st.sidebar.selectbox("Quick Select Ticker", MARKET_WATCHLIST[market_cat], index=0)
custom_ticker = st.sidebar.text_input("Or Enter Custom Ticker", value="", placeholder="e.g. NVDA, TCS.NS, SPY")
raw_ticker = custom_ticker.strip() if custom_ticker.strip() else preset_ticker

provider = st.sidebar.selectbox(
    "Data Provider",
    ["yfinance", "local", "alpha_vantage", "fmp"],
    index=0 if config.default_provider == "yfinance" else ["yfinance", "local", "alpha_vantage", "fmp"].index(config.default_provider)
    if config.default_provider in ["yfinance", "local", "alpha_vantage", "fmp"]
    else 0,
    help="Yahoo Finance requires no API key. 'local' loads the preserved legacy AAPL.csv dataset.",
)
period = st.sidebar.selectbox("History Period", AVAILABLE_PERIODS, index=AVAILABLE_PERIODS.index("5y"))
interval = st.sidebar.selectbox("Interval", AVAILABLE_INTERVALS, index=0)

if "refresh_nonce" not in st.session_state:
    st.session_state.refresh_nonce = 0

if st.sidebar.button("↻ Force Refresh Data", use_container_width=True):
    st.session_state.refresh_nonce += 1
    st.cache_data.clear()

uploaded_csv = st.sidebar.file_uploader("Upload Custom CSV (optional)", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.subheader("Forecasting Setup")
horizon = st.sidebar.slider("Forecast Horizon (trading days)", min_value=1, max_value=20, value=1)
selected_feature_groups = st.sidebar.multiselect(
    "Feature Groups",
    list(DEFAULT_FEATURE_GROUPS.keys()),
    default=list(DEFAULT_FEATURE_GROUPS.keys()),
)

st.sidebar.markdown(
    '<div class="disclaimer-box"><strong>Research Tool Only:</strong> Forecasts are probabilistic model outputs on historical data — not financial advice or guaranteed returns.</div>',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Load Selected Market Data
# -----------------------------------------------------------------------------
try:
    ticker = validate_ticker(raw_ticker)
except ValueError as err:
    st.error(str(err))
    st.stop()

data_result: DataResult | None = None
load_error: str | None = None

try:
    if uploaded_csv is not None:
        data_result = load_local_csv(uploaded_file=uploaded_csv, symbol=ticker)
    else:
        with st.spinner(f"Loading {ticker} from {provider}..."):
            data_result = _cached_fetch(ticker, period, interval, provider, st.session_state.refresh_nonce)
except DataProviderError as exc:
    load_error = str(exc)
except Exception as exc:
    load_error = f"Unexpected error loading market data: {exc}"

if data_result is None:
    st.error(f"Could not load market data for **{ticker}** via **{provider}**.")
    st.info(load_error or "Unknown provider error.")
    st.warning("No fabricated data was substituted. Switch Data Provider to **local** in the sidebar to explore the bundled `AAPL.csv` dataset offline.")
    st.stop()

# Header Banner
badge_class = "status-badge badge-green" if data_result.data_status == "live_or_delayed" else "status-badge badge-local"
st.markdown(
    f"""
    <div class="terminal-header">
        <div>
            <div class="terminal-title">QuantSight AI &nbsp;|&nbsp; {data_result.symbol}</div>
            <div class="terminal-sub">{data_result.source_label} &nbsp;•&nbsp; {data_result.quality.get('rows', 0):,} bars &nbsp;•&nbsp; {data_result.quality.get('start_date', '')} → {data_result.quality.get('end_date', '')}</div>
        </div>
        <div>
            <span class="{badge_class}">{data_result.data_status.replace('_', ' ')}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Prepare features
if not selected_feature_groups:
    selected_feature_groups = list(DEFAULT_FEATURE_GROUPS.keys())

try:
    enriched_df, supervised_ds = prepare_engineered_dataset(
        data_result, horizon=horizon, feature_groups=selected_feature_groups
    )
except Exception as feat_err:
    st.error(f"Feature engineering failed: {feat_err}")
    st.stop()

# Session state for trained model results
context_key = f"{data_result.symbol}|{data_result.provider}|{period}|{interval}|h{horizon}|{','.join(sorted(selected_feature_groups))}"
if st.session_state.get("model_context_key") != context_key:
    st.session_state.model_context_key = context_key
    st.session_state.model_results = {}
    st.session_state.model_comp_df = pd.DataFrame()

tracker = PredictionTracker()
cur_sym = _currency_symbol(data_result.currency)
latest = data_result.df.iloc[-1]
prev = data_result.df.iloc[-2] if len(data_result.df) > 1 else latest
price_col = "Adj_Close" if "Adj_Close" in data_result.df.columns else "Close"
last_price = float(latest[price_col])
prev_price = float(prev[price_col])
day_chg = last_price - prev_price
day_chg_pct = (day_chg / prev_price * 100.0) if prev_price else 0.0
chg_kind = "pos" if day_chg >= 0 else "neg"
chg_sign = "+" if day_chg >= 0 else ""

# =============================================================================
# PAGE 1: MARKET OVERVIEW
# =============================================================================
if page == "Market Overview":
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(
        _metric_card("Latest Adj Close", f"{cur_sym}{last_price:,.2f}", f"{chg_sign}{day_chg:,.2f} ({chg_sign}{day_chg_pct:.2f}%)", chg_kind),
        unsafe_allow_html=True,
    )
    c2.markdown(_metric_card("Open / Prev Close", f"{cur_sym}{float(latest['Open']):,.2f}", f"Prev: {cur_sym}{prev_price:,.2f}"), unsafe_allow_html=True)
    c3.markdown(_metric_card("Day Range", f"{cur_sym}{float(latest['Low']):,.2f} – {cur_sym}{float(latest['High']):,.2f}", "High / Low"), unsafe_allow_html=True)
    c4.markdown(_metric_card("Volume", f"{int(latest['Volume']):,}", f"Date: {pd.Timestamp(latest['Date']).strftime('%Y-%m-%d')}"), unsafe_allow_html=True)
    period_ret = (float(data_result.df[price_col].iloc[-1]) / float(data_result.df[price_col].iloc[0]) - 1.0) * 100.0
    c5.markdown(
        _metric_card("Period Return", f"{period_ret:+.2f}%", f"{len(data_result.df)} trading bars", "pos" if period_ret >= 0 else "neg"),
        unsafe_allow_html=True,
    )

    st.plotly_chart(plot_price_sparkline(data_result.df, data_result.symbol, data_result.currency), use_container_width=True)

    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Recent Trading Sessions")
        tail_df = data_result.df.tail(12).copy()
        tail_df["Date"] = pd.to_datetime(tail_df["Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(tail_df.iloc[::-1][["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"]], use_container_width=True, hide_index=True)

    with right:
        st.subheader("Snapshot Technical Signals")
        last_ind = enriched_df.dropna(subset=["rsi_14", "sma_20", "sma_50", "macd"]).iloc[-1]
        rsi_val = float(last_ind["rsi_14"])
        rsi_state = "Overbought" if rsi_val > 70 else ("Oversold" if rsi_val < 30 else "Neutral")
        trend_state = "Bullish (SMA20 > SMA50)" if last_ind["sma_20"] > last_ind["sma_50"] else "Bearish (SMA20 < SMA50)"
        macd_state = "Positive" if last_ind["macd"] > last_ind["macd_signal"] else "Negative"
        vol_ann = float(last_ind["rolling_vol_20"] * 100.0) if pd.notna(last_ind["rolling_vol_20"]) else 0.0

        s1, s2 = st.columns(2)
        s1.markdown(_metric_card("RSI (14)", f"{rsi_val:.1f}", rsi_state), unsafe_allow_html=True)
        s2.markdown(_metric_card("20D Ann. Volatility", f"{vol_ann:.1f}%", "Realized"), unsafe_allow_html=True)
        st.markdown(f'<div class="section-note"><strong>Trend Regime:</strong> {trend_state} &nbsp;|&nbsp; <strong>MACD Crossover:</strong> {macd_state} &nbsp;|&nbsp; <strong>Updated:</strong> {data_result.fetched_at} UTC</div>', unsafe_allow_html=True)
        st.markdown(
            """
            **Quick Workflow:**
            1. Inspect charts & oscillators in **Stock Analysis**.
            2. Train & benchmark ML + Deep Learning models in **AI Model Laboratory**.
            3. Inspect forward forecasts & intervals in **AI Prediction Center**.
            4. Verify walk-forward & strategy returns in **Backtesting Lab**.
            """
        )

# =============================================================================
# PAGE 2: STOCK ANALYSIS
# =============================================================================
elif page == "Stock Analysis":
    st.subheader(f"Interactive Technical Analysis — {data_result.symbol}")
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns(5)
    chart_type = ctrl1.selectbox("Chart Type", ["Candlestick", "OHLC", "Line"])
    show_sma = ctrl2.checkbox("SMA 20 / 50", value=True)
    show_ema = ctrl3.checkbox("EMA 12 / 26", value=False)
    show_bb = ctrl4.checkbox("Bollinger Bands", value=True)
    lookback = ctrl5.selectbox("Zoom Window", ["3M", "6M", "1Y", "2Y", "All"], index=2)

    view_df = enriched_df.copy()
    if lookback != "All":
        bars_map = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504}
        view_df = view_df.tail(bars_map[lookback])

    st.plotly_chart(
        plot_candlestick_analysis(view_df, data_result.symbol, show_sma=show_sma, show_ema=show_ema, show_bb=show_bb, chart_type=chart_type),
        use_container_width=True,
    )
    st.plotly_chart(plot_rsi_macd(view_df), use_container_width=True)

    with st.expander("Inspect Engineered Feature Table (Latest 25 Bars)"):
        cols_preview = ["Date", "Close", "sma_20", "sma_50", "rsi_14", "macd", "atr_14", "stoch_k", "obv", "vwap_20", "rolling_vol_20"]
        disp = view_df[[c for c in cols_preview if c in view_df.columns]].tail(25).copy()
        disp["Date"] = pd.to_datetime(disp["Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(disp.iloc[::-1], use_container_width=True, hide_index=True)

# =============================================================================
# PAGE 3: AI PREDICTION CENTER
# =============================================================================
elif page == "AI Prediction Center":
    st.subheader(f"AI Prediction Center — {data_result.symbol} ({horizon}-Day Horizon)")
    st.markdown(
        '<div class="section-note"><strong>Leak-Free Design:</strong> Models predict future <em>returns</em> (Close[t+h]/Close[t] − 1) using strictly causal features available at time <em>t</em>. Past test performance is separated from the forward-looking forecast marker below.</div>',
        unsafe_allow_html=True,
    )

    col_sel, col_btn = st.columns([2, 1])
    chosen_model = col_sel.selectbox("Forecasting Model", ALL_MODEL_NAMES, index=0)
    run_single = col_btn.button("🚀 Generate Forecast", type="primary", use_container_width=True)

    if run_single or (chosen_model not in st.session_state.model_results and not st.session_state.model_results):
        with st.spinner(f"Training {chosen_model} on {data_result.symbol} (chronological split)..."):
            res_map, comp_df, errs = run_model_suite(
                model_names=[chosen_model],
                dataset=supervised_ds,
                symbol=data_result.symbol,
                dl_epochs=16,
                dl_seq_len=20,
                persist=True,
                log_predictions=True,
                tracker=tracker,
            )
            if errs:
                st.error(f"Training failed: {errs}")
            else:
                st.session_state.model_results.update(res_map)
                if st.session_state.model_comp_df.empty:
                    st.session_state.model_comp_df = comp_df
                else:
                    merged = pd.concat([st.session_state.model_comp_df, comp_df], ignore_index=True)
                    st.session_state.model_comp_df = merged.drop_duplicates(subset=["Model"], keep="last").sort_values("RMSE")

    if chosen_model in st.session_state.model_results:
        res = st.session_state.model_results[chosen_model]
        target_dt = res.latest_date + BDay(res.horizon)
        delta_kind = "pos" if res.forecast_return_pct >= 0 else "neg"

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.markdown(
            _metric_card(f"{res.horizon}D Forecast", f"{cur_sym}{res.forecast_price:,.2f}", f"{res.forecast_return_pct:+.2f}% vs latest", delta_kind),
            unsafe_allow_html=True,
        )
        m2.markdown(_metric_card("95% Interval", f"{cur_sym}{res.ci_low:,.2f} – {cur_sym}{res.ci_high:,.2f}", f"Target: {target_dt.strftime('%Y-%m-%d')}"), unsafe_allow_html=True)
        m3.markdown(_metric_card("Test RMSE", f"{res.test_metrics.rmse:.4f}", f"Naive: {res.naive_test_metrics.rmse:.4f}", "pos" if res.test_metrics.rmse < res.naive_test_metrics.rmse else "neg"), unsafe_allow_html=True)
        m4.markdown(_metric_card("Directional Acc.", f"{res.test_metrics.directional_accuracy:.1f}%", f"Naive: {res.naive_test_metrics.directional_accuracy:.1f}%"), unsafe_allow_html=True)
        m5.markdown(_metric_card("Test MAPE", f"{res.test_metrics.mape:.2f}%", f"R²: {res.test_metrics.r2:.3f}"), unsafe_allow_html=True)

        st.plotly_chart(
            plot_actual_vs_predicted(
                dates=res.test_dates,
                actual=res.test_actual,
                predicted=res.test_pred,
                model_name=res.model_name,
                symbol=res.symbol,
                forecast_date=target_dt,
                forecast_price=res.forecast_price,
                ci_low=res.ci_low,
                ci_high=res.ci_high,
            ),
            use_container_width=True,
        )
        st.caption(f"Forecast logged permanently to Prediction Tracker as **{res.model_name} ({res.model_version})** at {res.trained_at} UTC.")
    else:
        st.info(f"Click **Generate Forecast** to train **{chosen_model}** and log a new prediction.")

# =============================================================================
# PAGE 4: AI MODEL LABORATORY
# =============================================================================
elif page == "AI Model Laboratory":
    st.subheader(f"AI Model Laboratory — Benchmark ML & Deep Learning ({data_result.symbol})")
    default_models = ["Linear Regression", "Ridge Regression", "Random Forest", "XGBoost", "LightGBM", "Gradient Boosting"]
    selected_models = st.multiselect("Models to Train & Compare", ALL_MODEL_NAMES, default=default_models)
    c2, c3, c4 = st.columns([1, 1, 1])
    dl_epochs = c2.slider("DL Epochs (LSTM/GRU/Transformer)", 6, 40, 15)
    dl_seq_len = c3.slider("DL Sequence Window", 10, 40, 20)
    log_preds = c4.checkbox("Log forecasts to Tracker", value=True)
    if st.button("⚡ Train & Benchmark Selected Models", type="primary", disabled=len(selected_models) == 0):
        with st.spinner(f"Training {len(selected_models)} model(s) chronologically on {data_result.symbol}..."):
            res_map, comp_df, errs = run_model_suite(
                model_names=selected_models,
                dataset=supervised_ds,
                symbol=data_result.symbol,
                dl_epochs=dl_epochs,
                dl_seq_len=dl_seq_len,
                persist=True,
                log_predictions=log_preds,
                tracker=tracker,
            )
            st.session_state.model_results.update(res_map)
            st.session_state.model_comp_df = comp_df
            for m, e in errs.items():
                st.warning(f"{m}: {e}")

    comp_df = st.session_state.get("model_comp_df", pd.DataFrame())
    if not comp_df.empty:
        st.subheader("Out-of-Sample Test Leaderboard (Lower RMSE is Better)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        metric_pick = st.selectbox("Comparison Chart Metric", ["RMSE", "MAE", "MAPE (%)", "Directional Accuracy (%)", "R²"], index=0)
        any_res = next(iter(st.session_state.model_results.values()))
        naive_lookup = {
            "RMSE": any_res.naive_test_metrics.rmse,
            "MAE": any_res.naive_test_metrics.mae,
            "MAPE (%)": any_res.naive_test_metrics.mape,
            "Directional Accuracy (%)": any_res.naive_test_metrics.directional_accuracy,
            "R²": any_res.naive_test_metrics.r2,
        }
        st.plotly_chart(plot_model_comparison_bar(comp_df, metric=metric_pick, naive_val=naive_lookup.get(metric_pick)), use_container_width=True)

        inspect_name = st.selectbox("Inspect Model Details", list(st.session_state.model_results.keys()), index=0)
        inspect_res = st.session_state.model_results[inspect_name]
        left, right = st.columns(2)
        with left:
            if inspect_res.is_deep_learning and inspect_res.loss_history:
                st.plotly_chart(plot_training_loss(inspect_res.loss_history, inspect_res.model_name), use_container_width=True)
            else:
                st.plotly_chart(plot_feature_importance(inspect_res.feature_importance, inspect_res.model_name), use_container_width=True)
        with right:
            st.plotly_chart(plot_residuals(inspect_res.test_dates, inspect_res.test_actual, inspect_res.test_pred), use_container_width=True)
    else:
        st.info("Select one or more algorithms above (including **LSTM**, **GRU**, or **Transformer**) and click **Train & Benchmark Selected Models**.")

# =============================================================================
# PAGE 5: STOCK COMPARISON
# =============================================================================
elif page == "Stock Comparison":
    st.subheader("Stock Comparison Laboratory")
    st.markdown(
        '<div class="section-note">All comparisons are mathematically aligned to the exact intersection of trading dates and normalized to <strong>Base = 100</strong> for fair relative return analysis.</div>',
        unsafe_allow_html=True,
    )
    cmp_input = st.text_input("Tickers to Compare (comma-separated)", value="AAPL, MSFT, NVDA, GOOGL")
    cmp_period = st.selectbox("Comparison Period", ["6mo", "1y", "2y", "5y"], index=2)
    cmp_provider = "yfinance" if provider == "local" else provider

    if st.button("📊 Run Aligned Comparison", type="primary"):
        tickers = [t.strip().upper() for t in cmp_input.split(",") if t.strip()]
        if len(tickers) < 2:
            st.warning("Enter at least 2 valid ticker symbols.")
        else:
            with st.spinner(f"Fetching and aligning {', '.join(tickers)}..."):
                payload, errs = compute_stock_comparison(tickers, period=cmp_period, interval="1d", provider=cmp_provider)
            for sym, msg in errs.items():
                st.warning(f"{sym}: {msg}")
            if not payload:
                st.error("Insufficient overlapping data to compare the selected symbols.")
            else:
                st.success(f"Aligned window: **{payload['start_date']} → {payload['end_date']}** ({payload['aligned_days']} common trading days).")
                st.plotly_chart(plot_normalized_comparison(payload["normalized"]), use_container_width=True)
                l, r = st.columns([1.25, 1])
                with l:
                    st.subheader("Risk & Return Metrics")
                    st.dataframe(payload["metrics_table"], use_container_width=True, hide_index=True)
                with r:
                    st.plotly_chart(plot_correlation_heatmap(payload["correlation"]), use_container_width=True)

# =============================================================================
# PAGE 6: BACKTESTING LAB
# =============================================================================
elif page == "Backtesting Lab":
    st.subheader(f"Backtesting & Walk-Forward Validation — {data_result.symbol}")
    st.markdown(
        '<div class="section-note"><strong>Important:</strong> Forecasting accuracy (RMSE / Directional Accuracy) is distinct from trading profitability. Strategy simulation below uses non-overlapping horizon blocks with transaction costs and slippage.</div>',
        unsafe_allow_html=True,
    )

    tab_wf, tab_bt = st.tabs(["Walk-Forward Validation", "Strategy Backtest"])

    with tab_wf:
        wf_models = [m for m in ALL_MODEL_NAMES if m not in DEEP_LEARNING_MODELS]
        wf_c1, wf_c2, wf_c3 = st.columns([2, 1, 1])
        wf_model = wf_c1.selectbox("Model", wf_models, index=0)
        wf_splits = wf_c2.slider("Expanding Folds", 3, 8, 5)
        if wf_c3.button("Run Walk-Forward", type="primary", use_container_width=True):
            with st.spinner(f"Running {wf_splits}-fold expanding walk-forward validation..."):
                wf_df = walk_forward_validate(wf_model, supervised_ds, n_splits=wf_splits)
            st.dataframe(wf_df, use_container_width=True, hide_index=True)
            beats = int(wf_df["Beats Naive"].sum()) if not wf_df.empty else 0
            st.info(f"**{wf_model}** beat the naive persistence baseline in **{beats}/{len(wf_df)}** chronological folds.")

    with tab_bt:
        if not st.session_state.model_results:
            st.info("Train at least one model in **AI Model Laboratory** or **AI Prediction Center** first to run a strategy backtest.")
        else:
            bt_c1, bt_c2, bt_c3, bt_c4 = st.columns(4)
            bt_model = bt_c1.selectbox("Trained Model", list(st.session_state.model_results.keys()))
            cost_bps = bt_c2.number_input("Transaction Cost (bps)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
            slip_bps = bt_c3.number_input("Slippage (bps)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
            thresh_pct = bt_c4.number_input("Min Predicted Return (%)", min_value=-5.0, max_value=10.0, value=0.0, step=0.1)

            res = st.session_state.model_results[bt_model]
            bt = run_strategy_backtest(
                dates=res.test_dates,
                current_close=res.test_current_close,
                actual_future_close=res.test_actual,
                predicted_future_close=res.test_pred,
                horizon=res.horizon,
                transaction_cost_bps=cost_bps,
                slippage_bps=slip_bps,
                threshold_pct=thresh_pct,
            )
            s = bt["summary"]
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.markdown(_metric_card("Strategy Return", f"{s['Strategy Return (%)']:+.2f}%", f"B&H: {s['Buy & Hold Return (%)']:+.2f}%"), unsafe_allow_html=True)
            k2.markdown(_metric_card("Strategy Sharpe", f"{s['Strategy Sharpe']:.2f}", f"B&H: {s['Buy & Hold Sharpe']:.2f}"), unsafe_allow_html=True)
            k3.markdown(_metric_card("Max Drawdown", f"{s['Strategy Max Drawdown (%)']:.2f}%", f"B&H: {s['Buy & Hold Max Drawdown (%)']:.2f}%"), unsafe_allow_html=True)
            k4.markdown(_metric_card("Win Rate", f"{s['Win Rate (%)']:.1f}%", f"Trades: {s['Trades (Signal Changes)']}"), unsafe_allow_html=True)
            k5.markdown(_metric_card("Cost + Slippage", f"{s['Cost + Slippage (bps)']:.1f} bps", "Per turnover event"), unsafe_allow_html=True)

            st.plotly_chart(plot_equity_curve(bt["equity_curve"], res.model_name, res.symbol), use_container_width=True)
            st.plotly_chart(plot_residuals(res.test_dates, res.test_actual, res.test_pred), use_container_width=True)

# =============================================================================
# PAGE 7: DATA CENTER
# =============================================================================
elif page == "Data Center":
    st.subheader("Data Center & Quality Diagnostics")
    q = data_result.quality
    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(_metric_card("Provider", data_result.provider.upper(), data_result.data_status.replace("_", " ")), unsafe_allow_html=True)
    d2.markdown(_metric_card("Rows Loaded", f"{q.get('rows', 0):,}", f"{q.get('start_date', '')} → {q.get('end_date', '')}"), unsafe_allow_html=True)
    d3.markdown(_metric_card("Missing Values", f"{q.get('total_missing', 0)}", f"Status: {q.get('status', 'unknown').upper()}", "pos" if q.get("total_missing", 0) == 0 else "neg"), unsafe_allow_html=True)
    d4.markdown(_metric_card("Chronological", "Yes" if q.get("is_chronological") else "No", f"Duplicates: {q.get('duplicate_dates', 0)}"), unsafe_allow_html=True)

    st.json(
        {
            "symbol": data_result.symbol,
            "source_label": data_result.source_label,
            "fetched_at_utc": data_result.fetched_at,
            "interval": data_result.interval,
            "period": data_result.period,
            "currency": data_result.currency,
            "quality_report": q,
        }
    )

    csv_bytes = data_result.df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"⬇ Download {data_result.symbol} Standardized OHLCV CSV",
        data=csv_bytes,
        file_name=f"{data_result.symbol}_{data_result.interval}_ohlcv.csv",
        mime="text/csv",
    )

# =============================================================================
# PAGE 8: PREDICTION TRACKER
# =============================================================================
elif page == "Prediction Tracker":
    st.subheader("Prediction vs Reality Tracker (Append-Only Ledger)")
    reconciled = tracker.reconcile_with_market_data(data_result.symbol, data_result.df)
    if reconciled > 0:
        st.success(f"Reconciled **{reconciled}** matured forecast(s) against actual {data_result.symbol} market data.")

    stats = tracker.summary_stats(symbol=data_result.symbol)
    t1, t2, t3, t4, t5 = st.columns(5)
    t1.markdown(_metric_card("Total Logged", str(stats["total_forecasts"]), data_result.symbol), unsafe_allow_html=True)
    t2.markdown(_metric_card("Pending", str(stats["pending"]), "Awaiting target date"), unsafe_allow_html=True)
    t3.markdown(_metric_card("Resolved", str(stats["resolved"]), "Compared vs actual"), unsafe_allow_html=True)
    t4.markdown(_metric_card("Mean % Error", f"{stats['mean_pct_error']:.2f}%", "Resolved only"), unsafe_allow_html=True)
    t5.markdown(_metric_card("Directional Acc.", f"{stats['directional_accuracy']:.1f}%", "Resolved only"), unsafe_allow_html=True)

    ledger_df = tracker.get_all(symbol=data_result.symbol)
    if ledger_df.empty:
        st.info(f"No forecasts logged yet for **{data_result.symbol}**. Generate a forecast in **AI Prediction Center** or **AI Model Laboratory** to start tracking.")
    else:
        st.dataframe(ledger_df, use_container_width=True, hide_index=True)
