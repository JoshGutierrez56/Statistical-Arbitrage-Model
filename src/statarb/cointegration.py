"""
cointegration.py  ·  statistical-arbitrage
===========================================
Engle-Granger two-step cointegration framework.

Two series X_t and Y_t are cointegrated if:
    1. Both are I(1) — unit root processes
    2. There exists β such that Y_t − β·X_t is I(0) — stationary

Step 1: OLS regression  Y_t = α + β·X_t + ε_t
Step 2: ADF test on residuals  ε_t = Y_t − α̂ − β̂·X_t
        H0: residuals have unit root (NO cointegration)
        Reject H0 → cointegrated pair

Critical values for the ADF cointegration test
differ from the standard ADF critical values because
β is estimated from the data. We use MacKinnon (1994)
response surface critical values.

Reference: Engle & Granger (1987) "Co-Integration and Error
           Correction: Representation, Estimation, and Testing."
           Econometrica, 55(2), 251-276.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

# MacKinnon (1994) critical values for EG cointegration test
# Two regressors (intercept + slope), T = ∞
EG_CRIT = {0.01: -3.90, 0.05: -3.34, 0.10: -3.04}


@dataclass
class CointegrationResult:
    """Result of the Engle-Granger cointegration test."""
    y_ticker:    str
    x_ticker:    str
    hedge_ratio: float      # β: how many units of X per unit of Y
    intercept:   float      # α (long-run mean of spread)
    adf_stat:    float      # ADF statistic on residuals
    p_value:     float      # approx p-value
    coint_1pct:  bool       # significant at 1%
    coint_5pct:  bool       # significant at 5%
    spread:      pd.Series  # Y − α − β·X (stationary spread)
    r2:          float      # R² of OLS regression


def _adf_test(series: np.ndarray, lags: int = 1) -> Tuple[float, float]:
    """
    Augmented Dickey-Fuller test.
    H0: series has unit root (non-stationary).
    Returns (adf_statistic, approx_p_value).
    """
    n     = len(series)
    dy    = np.diff(series)
    y_lag = series[:-1]

    # Build regressor matrix: [Δy_{t-1}, ..., Δy_{t-p}, y_{t-1}, 1]
    X_cols = [y_lag]
    for lag in range(1, lags + 1):
        if lag < len(dy):
            X_cols.append(np.pad(dy[:-lag] if lag > 0 else dy,
                                 (lag, 0), constant_values=np.nan))
    X_cols.append(np.ones(len(y_lag)))
    X = np.column_stack(X_cols)

    # Drop NaNs
    mask = ~np.any(np.isnan(X), axis=1) & ~np.isnan(dy)
    X, dy_c = X[mask], dy[mask]

    if len(dy_c) < 10:
        return np.nan, 1.0

    try:
        coef, *_ = np.linalg.lstsq(X, dy_c, rcond=None)
        resid    = dy_c - X @ coef
        s2       = (resid @ resid) / (len(resid) - X.shape[1])
        XtX_inv  = np.linalg.inv(X.T @ X + 1e-12 * np.eye(X.shape[1]))
        se_rho   = np.sqrt(s2 * XtX_inv[0, 0])
        t_stat   = coef[0] / max(se_rho, 1e-12)
    except np.linalg.LinAlgError:
        return np.nan, 1.0

    # Approximate p-value via MacKinnon response surface (Cheung & Lai 1995)
    # Simplified: map t-stat to rough percentile assuming asymptotic normal
    p_approx = float(stats.norm.cdf(t_stat))   # one-sided (want negative)
    return float(t_stat), p_approx


def test_cointegration(
    y:        pd.Series,
    x:        pd.Series,
    lags:     int = 1,
) -> CointegrationResult:
    """
    Engle-Granger cointegration test for a single pair (y, x).

    Parameters
    ----------
    y, x  : price series (levels, not returns)
    lags  : ADF lag order for residuals

    Returns
    -------
    CointegrationResult
    """
    # Align
    common = y.index.intersection(x.index)
    y_, x_ = y.reindex(common).dropna(), x.reindex(common).dropna()
    common2 = y_.index.intersection(x_.index)
    y_, x_  = y_[common2].values, x_[common2].values

    # Step 1: OLS  y = α + β·x + ε
    X_ols = np.column_stack([np.ones(len(x_)), x_])
    try:
        coef, *_ = np.linalg.lstsq(X_ols, y_, rcond=None)
    except np.linalg.LinAlgError:
        logger.warning("OLS failed for %s~%s", y.name, x.name)
        coef = np.array([0.0, 1.0])

    alpha, beta = coef
    resid       = y_ - alpha - beta * x_
    ss_res      = (resid ** 2).sum()
    ss_tot      = ((y_ - y_.mean()) ** 2).sum()
    r2          = 1 - ss_res / max(ss_tot, 1e-12)

    # Step 2: ADF on residuals
    adf_stat, p_val = _adf_test(resid, lags=lags)

    # Compare to MacKinnon critical values
    coint_1pct = adf_stat < EG_CRIT[0.01] if not np.isnan(adf_stat) else False
    coint_5pct = adf_stat < EG_CRIT[0.05] if not np.isnan(adf_stat) else False

    spread = pd.Series(resid, index=common2, name=f"{y.name}−{beta:.3f}·{x.name}")

    return CointegrationResult(
        y_ticker=str(y.name), x_ticker=str(x.name),
        hedge_ratio=beta, intercept=alpha,
        adf_stat=adf_stat, p_value=p_val,
        coint_1pct=coint_1pct, coint_5pct=coint_5pct,
        spread=spread, r2=r2,
    )


def screen_pairs(
    prices:     pd.DataFrame,
    min_r2:     float = 0.80,
    lags:       int   = 1,
) -> pd.DataFrame:
    """
    Screen all pairs in a price DataFrame for cointegration.
    Returns a ranked DataFrame of cointegrated pairs.

    Parameters
    ----------
    prices  : wide DataFrame, cols = tickers, rows = dates (levels)
    min_r2  : minimum R² of the OLS regression to keep a pair
    """
    tickers = prices.columns.tolist()
    rows    = []

    for i, y_tick in enumerate(tickers):
        for x_tick in tickers[i+1:]:
            res = test_cointegration(prices[y_tick], prices[x_tick], lags=lags)
            if res.r2 < min_r2:
                continue
            rows.append({
                "Y":           res.y_ticker,
                "X":           res.x_ticker,
                "hedge_ratio": round(res.hedge_ratio, 4),
                "intercept":   round(res.intercept, 4),
                "ADF_stat":    round(res.adf_stat, 4) if not np.isnan(res.adf_stat) else np.nan,
                "p_value":     round(res.p_value, 4),
                "coint_5pct":  res.coint_5pct,
                "coint_1pct":  res.coint_1pct,
                "R2":          round(res.r2, 4),
            })

    if not rows:
        logger.warning("No cointegrated pairs found with min_R²=%.2f", min_r2)
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("ADF_stat")   # most negative = strongest
    logger.info("Screened %d pairs → %d with R²>%.2f | %d cointegrated at 5%%",
                len(tickers) * (len(tickers)-1) // 2, len(df),
                min_r2, df["coint_5pct"].sum())
    return df
