"""Deterministic offline data helpers for the statistical-arbitrage demo."""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_cointegrated_prices(
    y_ticker: str,
    x_ticker: str,
    start: str = "2015-01-01",
    end: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a positive, cointegrated pair with a stationary OU spread.

    These series exercise the pipeline deterministically. They are not market
    observations and are not evidence of live strategy performance.
    """
    end = end or "2024-12-31"
    dates = pd.bdate_range(start=start, end=end)
    if len(dates) < 120:
        raise ValueError("synthetic demo requires at least 120 business days")

    rng = np.random.default_rng(seed)
    x_log = np.log(100.0) + np.cumsum(rng.normal(0.00025, 0.009, len(dates)))

    spread = np.zeros(len(dates))
    for i in range(1, len(dates)):
        spread[i] = 0.96 * spread[i - 1] + rng.normal(0.0, 0.012)

    x_price = np.exp(x_log)
    y_price = np.exp(np.log(8.0) + 0.55 * x_log + spread)
    return pd.DataFrame({y_ticker: y_price, x_ticker: x_price}, index=dates)
