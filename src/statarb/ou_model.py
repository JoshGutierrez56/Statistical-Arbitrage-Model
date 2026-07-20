"""
ou_model.py  ·  statistical-arbitrage
=======================================
Ornstein-Uhlenbeck process model for the spread.

The Spread as an OU Process
----------------------------
If Y and X are cointegrated, the spread S_t = Y_t − β·X_t follows
an Ornstein-Uhlenbeck (mean-reverting) process:

    dS_t = κ(μ − S_t)dt + σ·dW_t

Parameters
----------
    μ  : long-run mean of the spread (should ≈ 0 for a zero-cost pair)
    κ  : mean-reversion speed (higher = faster reversion)
    σ  : diffusion coefficient (spread volatility)

Half-life: t₁/₂ = ln(2)/κ — how long until the spread is halfway back to mean

Estimation via AR(1) discretisation
-------------------------------------
In discrete time with interval Δt = 1 day:

    S_t = a + b·S_{t-1} + ε_t

Mapping to OU parameters:
    κ = −ln(b)/Δt
    μ = a/(1−b)
    σ = std(ε)/√(2κ·Δt/(1−e^{−2κΔt}))  ≈ std(ε)/√Δt for small Δt

Trading signals
---------------
    z_t = (S_t − μ_t) / σ_t     (rolling z-score of the spread)

    Entry long  spread: z_t < −entry_z  (buy Y, sell X)
    Entry short spread: z_t > +entry_z  (sell Y, buy X)
    Exit:               |z_t| < exit_z
    Stop:               |z_t| > stop_z

Reference: Avellaneda & Lee (2010) "Statistical Arbitrage in the
           U.S. Equities Market." Quantitative Finance 10(7).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class OUParams:
    """Estimated OU process parameters."""
    mu:        float    # long-run mean
    kappa:     float    # mean-reversion speed (per day)
    sigma:     float    # annualised diffusion
    half_life: float    # days to half-reversion
    ar1_b:     float    # AR(1) coefficient (discrete-time equivalent)
    ar1_se:    float    # SE of b (for hypothesis testing)
    r2:        float    # R² of AR(1) fit
    t_stat:    float    # t-stat for b < 1 (mean reversion significance)
    p_value:   float    # p-value for b < 1


def estimate_ou(spread: pd.Series) -> OUParams:
    """
    Estimate OU parameters from a spread series via AR(1) regression.

    Parameters
    ----------
    spread : pd.Series  — stationary spread (from cointegration step)
    """
    s = spread.dropna().values
    n = len(s)

    y = s[1:]
    x = s[:-1]

    # OLS: y = a + b·x + ε
    X = np.column_stack([np.ones(n-1), x])
    try:
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    except np.linalg.LinAlgError:
        coef = np.array([0.0, 0.9])

    a, b     = coef
    resid    = y - X @ coef
    s2       = (resid @ resid) / (n - 3)
    XtX_inv  = np.linalg.inv(X.T @ X + 1e-12 * np.eye(2))
    se_b     = np.sqrt(s2 * XtX_inv[1, 1])

    # OU parameters
    dt       = 1.0                           # daily observations
    kappa    = max(-np.log(abs(b)) / dt, 1e-6)
    mu       = a / max(1 - b, 1e-8)
    sigma_e  = resid.std()
    sigma_ann = sigma_e * np.sqrt(252)       # annualised diffusion
    half_life = np.log(2) / kappa

    # t-test: H0: b = 1 (unit root, no mean reversion)
    t_stat = (b - 1.0) / max(se_b, 1e-10)
    p_val  = float(stats.t.cdf(t_stat, df=n-3))  # one-sided: want b < 1

    ss_res = (resid ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2     = 1 - ss_res / max(ss_tot, 1e-12)

    logger.info("OU params: κ=%.4f μ=%.4f σ_ann=%.2f%% half-life=%.1f days",
                kappa, mu, sigma_ann * 100, half_life)

    return OUParams(
        mu=mu, kappa=kappa, sigma=sigma_ann, half_life=half_life,
        ar1_b=b, ar1_se=se_b, r2=r2, t_stat=t_stat, p_value=p_val,
    )


# ── Z-score signal generation ────────────────────────────────────────────────

def zscore_signal(
    spread:       pd.Series,
    roll_window:  int   = 60,
    entry_z:      float = 2.0,
    exit_z:       float = 0.5,
    stop_z:       float = 3.0,
) -> pd.DataFrame:
    """
    Generate mean-reversion trading signals from the spread z-score.

    z_t = (S_t − rolling_mean_t) / rolling_std_t

    Signal rules
    ------------
    +1 : long spread  (z < −entry_z  → spread below average → buy Y, sell X)
    −1 : short spread (z > +entry_z  → spread above average → sell Y, buy X)
     0 : flat         (|z| < exit_z or |z| > stop_z)

    Returns
    -------
    pd.DataFrame  — spread, zscore, signal, regime
    """
    roll_mean = spread.rolling(roll_window, min_periods=roll_window // 2).mean()
    roll_std  = spread.rolling(roll_window, min_periods=roll_window // 2).std()
    zscore    = (spread - roll_mean) / roll_std.replace(0, np.nan)

    df         = pd.DataFrame({"spread": spread, "zscore": zscore})
    df["signal"] = 0

    # Stateful signal generation — hold position until exit
    position = 0
    signals  = []
    for z in zscore.values:
        if np.isnan(z):
            signals.append(0)
            continue
        if position == 0:
            if z < -entry_z:
                position = 1
            elif z > entry_z:
                position = -1
        elif position == 1:
            if z > -exit_z or abs(z) > stop_z:
                position = 0
        elif position == -1:
            if z < exit_z or abs(z) > stop_z:
                position = 0
        signals.append(position)

    df["signal"] = signals
    df["regime"] = df["signal"].map({1: "Long Spread", -1: "Short Spread", 0: "Flat"})

    n_trades = int((df["signal"].diff().abs() > 0).sum())
    long_pct = float((df["signal"] == 1).mean() * 100)
    short_pct = float((df["signal"] == -1).mean() * 100)
    logger.info("Signals: %d trades | long %.1f%% | short %.1f%% | flat %.1f%%",
                n_trades, long_pct, short_pct, 100 - long_pct - short_pct)
    return df
