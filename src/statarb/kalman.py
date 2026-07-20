"""
kalman.py  ·  statistical-arbitrage
=====================================
Kalman filter for dynamic (time-varying) hedge ratio estimation.

The Problem with Static OLS
----------------------------
OLS computes a single β over the entire history:
    Y_t = α + β·X_t + ε_t

But the relationship between two stocks changes over time — different earnings
cycles, sector rotations, macro regimes. A static β is stale by construction.

Kalman Filter State-Space Model
---------------------------------
We model the hedge ratio as a latent random walk:

    Observation:  Y_t = β_t·X_t + α_t + v_t    v_t ~ N(0, V)
    Transition:   β_t = β_{t-1} + w_t            w_t ~ N(0, W)
                  α_t = α_{t-1} + u_t            u_t ~ N(0, U)

This lets β_t "float" to track structural shifts in the relationship.

The Kalman gain K_t controls how aggressively we update our estimate:
    K_t = P_t·X_t / (X_t²·P_t + V)     (simplified scalar case)

High observation noise V → slow adaptation (closer to static OLS)
High process noise W    → fast adaptation (more responsive to recent data)

Practical parameter choice
---------------------------
We calibrate W/V (the "delta" ratio) from the data:
    δ = W / V ≈ 0.0001  (very slow drift, appropriate for liquid pairs)

Reference: Hamilton (1994) "Time Series Analysis", Ch. 13
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class KalmanResult:
    """Output of the Kalman filter hedge ratio estimator."""
    beta:        pd.Series   # dynamic hedge ratio β_t
    alpha:       pd.Series   # dynamic intercept α_t
    spread:      pd.Series   # dynamic spread: Y_t − β_t·X_t − α_t
    pred_error:  pd.Series   # one-step prediction error
    pred_var:    pd.Series   # prediction error variance
    beta_se:     pd.Series   # standard error of β_t estimate


class KalmanHedgeRatio:
    """
    Kalman filter estimator for dynamic hedge ratio.

    Parameters
    ----------
    delta : float
        W/V ratio — controls speed of adaptation.
        Smaller δ → slower adaptation (smoother β_t).
        Typical range: 0.00001 (very slow) to 0.001 (fast).
    V     : float
        Observation noise variance. Default = 1.0 (scales with δ).
    """

    def __init__(self, delta: float = 0.0001, V: float = 1.0) -> None:
        self.delta = delta
        self.V     = V
        self.W     = delta * np.eye(2)     # 2D: [β, α]

    def fit(
        self,
        y: pd.Series,
        x: pd.Series,
    ) -> KalmanResult:
        """
        Run the Kalman filter and return dynamic hedge ratio estimates.

        Parameters
        ----------
        y, x : price series (levels or log-prices) — must be aligned
        """
        common = y.index.intersection(x.index)
        y_, x_ = y.reindex(common).values, x.reindex(common).values
        n = len(y_)

        # State: θ_t = [β_t, α_t]ᵀ
        theta   = np.zeros((n, 2))
        P       = np.zeros((n, 2, 2))   # covariance of state estimate
        e       = np.zeros(n)           # prediction error
        Q       = np.zeros(n)           # prediction error variance
        beta_se = np.zeros(n)

        # Initialise: θ_0 = [1, 0], P_0 = large (diffuse prior)
        theta[0] = np.array([1.0, 0.0])
        P[0]     = np.eye(2) * 10.0

        for t in range(1, n):
            # Transition: θ_t|t-1 = θ_{t-1}, P_t|t-1 = P_{t-1} + W
            F       = theta[t-1]          # state prediction = previous state
            P_pred  = P[t-1] + self.W     # prediction covariance

            # Observation vector: h_t = [x_t, 1]
            h       = np.array([x_[t], 1.0])

            # Prediction error: e_t = y_t − h_tᵀ θ_{t|t-1}
            e[t]    = y_[t] - h @ theta[t-1]

            # Innovation variance: Q_t = h_t P_{t|t-1} h_tᵀ + V
            Q[t]    = h @ P_pred @ h + self.V

            # Kalman gain: K_t = P_{t|t-1} h_t / Q_t
            K       = P_pred @ h / max(Q[t], 1e-10)

            # Update state: θ_{t|t} = θ_{t|t-1} + K_t · e_t
            theta[t] = theta[t-1] + K * e[t]

            # Update covariance: P_{t|t} = (I − K h_t) P_{t|t-1}
            P[t]    = (np.eye(2) - np.outer(K, h)) @ P_pred

            # Standard error of β estimate
            beta_se[t] = np.sqrt(P[t][0, 0])

        beta_s   = pd.Series(theta[:, 0], index=common, name="β_kalman")
        alpha_s  = pd.Series(theta[:, 1], index=common, name="α_kalman")
        spread_s = pd.Series(y_ - theta[:, 0] * x_ - theta[:, 1],
                             index=common, name="spread_kalman")
        e_s      = pd.Series(e, index=common, name="pred_error")
        Q_s      = pd.Series(Q, index=common, name="pred_var")
        se_s     = pd.Series(beta_se, index=common, name="beta_se")

        logger.info("Kalman filter: β_final=%.4f ± %.4f  |  α_final=%.4f",
                    float(theta[-1, 0]), float(beta_se[-1]), float(theta[-1, 1]))

        return KalmanResult(
            beta=beta_s, alpha=alpha_s, spread=spread_s,
            pred_error=e_s, pred_var=Q_s, beta_se=se_s,
        )


def compare_hedge_ratios(
    y: pd.Series,
    x: pd.Series,
    delta: float = 0.0001,
) -> pd.DataFrame:
    """
    Compare static OLS hedge ratio vs Kalman dynamic hedge ratio.

    Returns
    -------
    pd.DataFrame  — date, ols_beta, kalman_beta, ols_spread, kalman_spread
    """
    # OLS static β
    common = y.index.intersection(x.index)
    y_, x_ = y[common].values, x[common].values
    X_ols  = np.column_stack([x_, np.ones(len(x_))])
    coef, *_ = np.linalg.lstsq(X_ols, y_, rcond=None)
    ols_beta  = coef[0]
    ols_alpha = coef[1]

    ols_spread    = y_ - ols_alpha - ols_beta * x_
    ols_spread_s  = pd.Series(ols_spread, index=common, name="ols_spread")
    ols_beta_s    = pd.Series(ols_beta, index=common, name="ols_beta")

    # Kalman dynamic β
    kf     = KalmanHedgeRatio(delta=delta)
    kr     = kf.fit(y[common], x[common])

    return pd.DataFrame({
        "ols_beta":     ols_beta_s,
        "kalman_beta":  kr.beta,
        "ols_spread":   ols_spread_s,
        "kalman_spread": kr.spread,
    })
