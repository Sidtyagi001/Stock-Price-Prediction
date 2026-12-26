"""Market data acquisition, validation, caching, and quality reporting."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from config.logging_config import get_logger
from config.settings import CACHE_DIR, LATEST_AAPL_CSV, LEGACY_AAPL_CSV, config
from preprocessing.pipeline import compute_data_quality, standardize_ohlcv

logger = get_logger(__name__)

TICKER_PATTERN = re.compile(r"^[A-Za-z0-9\^\.\-\=]{1,20}$")


class DataProviderError(RuntimeError):
    """Raised when a market data provider fails or returns invalid data."""


@dataclass
class DataResult:
    """Container returned by all market data loaders."""

    symbol: str
    df: pd.DataFrame
    provider: str
    data_status: str  # "live_or_delayed" | "cached" | "local_historical" | "uploaded"
    source_label: str
    fetched_at: str
    interval: str
    period: str
    currency: str = "USD"
    metadata: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)


def validate_ticker(symbol: str) -> str:
    """Validate and normalize a stock ticker symbol."""
    cleaned = (symbol or "").strip().upper()
    if not cleaned or not TICKER_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid ticker symbol '{symbol}'. Use letters, digits, '.', '-', '=', or '^' (1-20 chars)."
        )
    return cleaned


def _cache_paths(symbol: str, provider: str, period: str, interval: str) -> tuple[Path, Path]:
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", f"{provider}_{symbol}_{period}_{interval}")
    return CACHE_DIR / f"{safe}.csv", CACHE_DIR / f"{safe}.meta.json"


def _read_cache(
    symbol: str, provider: str, period: str, interval: str, ttl_seconds: int
) -> Optional[DataResult]:
    csv_path, meta_path = _cache_paths(symbol, provider, period, interval)
    if not csv_path.exists() or not meta_path.exists():
        return None
    try:
        age = time.time() - meta_path.stat().st_mtime
        if age > ttl_seconds:
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = pd.read_csv(csv_path, parse_dates=["Date"])
        df = standardize_ohlcv(raw)
        if df.empty:
            return None
        return DataResult(
            symbol=symbol,
            df=df,
            provider=provider,
            data_status="cached",
            source_label=f"Cached ({provider}, {int(age)}s old)",
            fetched_at=meta.get("fetched_at", ""),
            interval=interval,
            period=period,
            currency=meta.get("currency", "USD"),
            metadata=meta.get("metadata", {}),
            quality=compute_data_quality(df),
        )
    except Exception as exc:
        logger.warning("Cache read failed for %s: %s", symbol, exc)
        return None


def _write_cache(result: DataResult) -> None:
    csv_path, meta_path = _cache_paths(
        result.symbol, result.provider, result.period, result.interval
    )
    try:
        result.df.to_csv(csv_path, index=False)
        meta_path.write_text(
            json.dumps(
                {
                    "symbol": result.symbol,
                    "provider": result.provider,
                    "fetched_at": result.fetched_at,
                    "interval": result.interval,
                    "period": result.period,
                    "currency": result.currency,
                    "metadata": result.metadata,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("Cache write failed for %s: %s", result.symbol, exc)


def load_local_csv(
    csv_path: Path | str | None = None,
    symbol: str = "AAPL",
    uploaded_file: Any = None,
    source_label: Optional[str] = None,
) -> DataResult:
    """Load and standardize a local CSV file (defaults to latest bundled AAPL_latest.csv)."""
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file)
        status = "uploaded"
        label = source_label or "Uploaded CSV Dataset"
        chosen_name = "uploaded_csv"
    else:
        if csv_path is not None:
            path = Path(csv_path)
            label = source_label or f"Local CSV ({path.name})"
        elif LATEST_AAPL_CSV.exists():
            path = LATEST_AAPL_CSV
            label = source_label or "Local Latest Dataset (AAPL_latest.csv)"
        else:
            path = LEGACY_AAPL_CSV
            label = source_label or "Local Legacy CSV (AAPL.csv)"
        if not path.exists():
            raise DataProviderError(f"Local CSV file not found: {path}")
        raw = pd.read_csv(path)
        status = "local_historical"
        chosen_name = path.name

    df = standardize_ohlcv(raw)
    if df.empty:
        raise DataProviderError("CSV contains no valid OHLCV rows after standardization.")

    return DataResult(
        symbol=symbol.upper(),
        df=df,
        provider="local",
        data_status=status,
        source_label=label,
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        interval="1d",
        period="local",
        currency="USD",
        metadata={"rows": len(df), "file": chosen_name},
        quality=compute_data_quality(df),
    )


def _fetch_yfinance(symbol: str, period: str, interval: str) -> DataResult:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    try:
        hist = ticker.history(period=period, interval=interval, auto_adjust=False)
    except Exception as exc:
        raise DataProviderError(f"Yahoo Finance request failed for '{symbol}': {exc}") from exc

    if hist is None or hist.empty:
        raise DataProviderError(
            f"No market data returned by Yahoo Finance for ticker '{symbol}' "
            f"(period={period}, interval={interval}). Verify the ticker symbol."
        )

    hist = hist.reset_index()
    # Handle Date/Datetime column naming
    if "Datetime" in hist.columns and "Date" not in hist.columns:
        hist = hist.rename(columns={"Datetime": "Date"})

    df = standardize_ohlcv(hist)
    if df.empty:
        raise DataProviderError(f"Yahoo Finance returned empty OHLCV rows for '{symbol}'.")

    currency = "INR" if symbol.endswith((".NS", ".BO")) else "USD"
    metadata: Dict[str, Any] = {}
    try:
        info = ticker.info or {}
        if isinstance(info, dict):
            currency = str(info.get("currency") or currency)
            metadata["exchange"] = str(info.get("exchange") or "")
            metadata["market_cap"] = info.get("marketCap")
    except Exception:
        pass

    return DataResult(
        symbol=symbol,
        df=df,
        provider="yfinance",
        data_status="live_or_delayed",
        source_label="Yahoo Finance (Delayed / Historical API)",
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        interval=interval,
        period=period,
        currency=currency,
        metadata=metadata,
        quality=compute_data_quality(df),
    )


def _fetch_alpha_vantage(symbol: str, interval: str) -> DataResult:
    api_key = config.alpha_vantage_api_key
    if not api_key:
        raise DataProviderError(
            "ALPHA_VANTAGE_API_KEY is not configured. Add it to your .env file or switch provider."
        )

    func = "TIME_SERIES_DAILY_ADJUSTED"
    series_key = "Time Series (Daily)"
    if interval == "1wk":
        func = "TIME_SERIES_WEEKLY_ADJUSTED"
        series_key = "Weekly Adjusted Time Series"
    elif interval == "1mo":
        func = "TIME_SERIES_MONTHLY_ADJUSTED"
        series_key = "Monthly Adjusted Time Series"

    url = "https://www.alphavantage.co/query"
    params = {"function": func, "symbol": symbol, "outputsize": "full", "apikey": api_key}
    try:
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        raise DataProviderError(f"Alpha Vantage request failed: {exc}") from exc

    if series_key not in payload:
        note = payload.get("Note") or payload.get("Error Message") or payload.get("Information")
        raise DataProviderError(f"Alpha Vantage error for '{symbol}': {note or 'Missing series'}")

    rows = []
    for date_str, values in payload[series_key].items():
        rows.append(
            {
                "Date": date_str,
                "Open": float(values.get("1. open", 0.0)),
                "High": float(values.get("2. high", 0.0)),
                "Low": float(values.get("3. low", 0.0)),
                "Close": float(values.get("4. close", 0.0)),
                "Adj_Close": float(values.get("5. adjusted close", values.get("4. close", 0.0))),
                "Volume": float(values.get("6. volume", values.get("5. volume", 0.0))),
            }
        )
    df = standardize_ohlcv(pd.DataFrame(rows))
    return DataResult(
        symbol=symbol,
        df=df,
        provider="alpha_vantage",
        data_status="live_or_delayed",
        source_label="Alpha Vantage API",
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        interval=interval,
        period="full",
        currency="USD",
        quality=compute_data_quality(df),
    )


def _fetch_fmp(symbol: str, period: str, interval: str) -> DataResult:
    api_key = config.fmp_api_key
    if not api_key:
        raise DataProviderError(
            "FMP_API_KEY is not configured. Add it to your .env file or switch provider."
        )
    url = f"https://financialmodelingprep.com/api/v3/historical-price-full/{symbol}"
    try:
        resp = requests.get(url, params={"apikey": api_key}, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        raise DataProviderError(f"Financial Modeling Prep request failed: {exc}") from exc

    historical = payload.get("historical")
    if not historical:
        raise DataProviderError(f"FMP returned no historical data for '{symbol}'.")

    df = standardize_ohlcv(
        pd.DataFrame(historical).rename(
            columns={
                "date": "Date",
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
                "adjClose": "Adj_Close",
                "volume": "Volume",
            }
        )
    )
    return DataResult(
        symbol=symbol,
        df=df,
        provider="fmp",
        data_status="live_or_delayed",
        source_label="Financial Modeling Prep API",
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        interval=interval,
        period=period,
        currency="USD",
        quality=compute_data_quality(df),
    )


def fetch_market_data(
    symbol: str,
    period: str = "5y",
    interval: str = "1d",
    provider: Optional[str] = None,
    use_cache: bool = True,
    force_refresh: bool = False,
) -> DataResult:
    """Fetch OHLCV market data from the configured provider with transparent caching.

    Never silently substitutes fabricated data on API failure.
    """
    ticker = validate_ticker(symbol)
    chosen = (provider or config.default_provider).lower()

    if chosen == "local":
        return load_local_csv(symbol=ticker)

    if use_cache and not force_refresh:
        cached = _read_cache(ticker, chosen, period, interval, config.cache_ttl_seconds)
        if cached is not None:
            logger.info("Serving cached %s data for %s", chosen, ticker)
            return cached

    if chosen == "yfinance":
        result = _fetch_yfinance(ticker, period=period, interval=interval)
    elif chosen == "alpha_vantage":
        result = _fetch_alpha_vantage(ticker, interval=interval)
    elif chosen == "fmp":
        result = _fetch_fmp(ticker, period=period, interval=interval)
    else:
        raise DataProviderError(f"Unsupported data provider: '{chosen}'.")

    _write_cache(result)
    logger.info("Fetched %d rows for %s via %s", len(result.df), ticker, chosen)
    return result


def fetch_multiple_stocks(
    symbols: List[str],
    period: str = "2y",
    interval: str = "1d",
    provider: Optional[str] = None,
) -> tuple[Dict[str, DataResult], Dict[str, str]]:
    """Fetch multiple tickers, returning (successes, errors) without failing the batch."""
    results: Dict[str, DataResult] = {}
    errors: Dict[str, str] = {}
    for sym in symbols:
        try:
            results[sym.upper()] = fetch_market_data(
                sym, period=period, interval=interval, provider=provider
            )
        except Exception as exc:
            errors[sym.upper()] = str(exc)
    return results, errors
