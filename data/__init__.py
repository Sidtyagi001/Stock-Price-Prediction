"""Market data package."""
from data.market_data import (
    DataProviderError,
    DataResult,
    fetch_market_data,
    fetch_multiple_stocks,
    load_local_csv,
    validate_ticker,
)

__all__ = [
    "DataProviderError",
    "DataResult",
    "fetch_market_data",
    "fetch_multiple_stocks",
    "load_local_csv",
    "validate_ticker",
]
