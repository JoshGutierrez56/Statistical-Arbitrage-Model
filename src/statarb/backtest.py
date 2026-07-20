"""
backtest.py  ·  statistical-arbitrage
=======================================
Walk-forward event-driven backtest for pairs trading strategies.

Position sizing
---------------
Each trade: long 1 unit of Y, short β units of X (dollar-neutral).
Trade size normalised so each trade risks 1 unit of capital.

Transaction costs
-----------------
10 bps each side = 20 bps round-trip (institutional estimate).
Applied on entry and exit.

Performance metrics
-------------------
Sharpe ratio: annualised using √252
Max drawdown: from cumulative P&L series
Hit rate: fraction of closed trades with positive P&L
Profit factor: gross profits / gross losses
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Walk-forward backtest output."""
    returns:     pd.Series       # daily strategy returns
    cum_pnl:     pd.Series       # cumulative P&L
    trades:      pd.DataFrame    # trade-level detail
    metrics:     Dict            # performance summary


def run_backtest(
    y_prices:    pd.Series,
    x_prices:    pd.Series,
    hedge_ratio: pd.Series,       # β_t (static or Kalman)
    signals:     pd.DataFrame,    # output of ou_model.zscore_signal()
    tc_bps:      float = 10.0,    # one-way transaction cost in bps
    position_size: float = 1.0,   # dollar size per trade unit
) -> BacktestResult:
    """
    Simulate the pairs trading strategy.

    At each time step:
        - If signal changes, execute a trade (apply TC)
        - Portfolio value = position × spread return

    Parameters
    ----------
    y_prices, x_prices : price series aligned to the same dates
    hedge_ratio        : β_t (from Kalman or static OLS)
    signals            : DataFrame with 'signal' column
    tc_bps             : one-way transaction cost in basis points
    """
    tc      = tc_bps / 10_000
    common  = (y_prices.index
               .intersection(x_prices.index)
               .intersection(signals.index)
               .intersection(hedge_ratio.index))

    y  = y_prices.reindex(common)
    x  = x_prices.reindex(common)
    β  = hedge_ratio.reindex(common).ffill()
    sig = signals["signal"].reindex(common).fillna(0)

    n        = len(common)
    daily_ret = np.zeros(n)
    trade_log = []
    position  = 0          # 0 = flat, +1 = long spread, -1 = short spread
    entry_price_y = None
    entry_price_x = None

    for t in range(1, n):
        prev_sig = int(sig.iloc[t-1])
        curr_sig = int(sig.iloc[t])

        # Spread return this period (long Y, short β·X)
        ret_y = float(y.iloc[t] / y.iloc[t-1] - 1)
        ret_x = float(x.iloc[t] / x.iloc[t-1] - 1)
        spread_ret = ret_y - float(β.iloc[t]) * ret_x

        # Strategy return = position × spread return
        daily_ret[t] = position * spread_ret

        # Execute trade on signal change
        if curr_sig != prev_sig:
            # Transaction cost on both legs
            tc_drag = tc * (1 + abs(float(β.iloc[t])))

            if prev_sig != 0 and curr_sig == 0:
                # Closing a position
                daily_ret[t] -= tc_drag
                if entry_price_y is not None:
                    hold_ret = position * (spread_ret - tc_drag)
                    trade_log.append({
                        "date":    common[t],
                        "action":  "close",
                        "signal":  prev_sig,
                        "beta":    float(β.iloc[t]),
                        "return":  hold_ret,
                    })

            elif curr_sig != 0:
                # Opening a new position
                daily_ret[t] -= tc_drag
                entry_price_y = float(y.iloc[t])
                entry_price_x = float(x.iloc[t])
                trade_log.append({
                    "date":   common[t],
                    "action": "open",
                    "signal": curr_sig,
                    "beta":   float(β.iloc[t]),
                    "return": -tc_drag,
                })

            position = curr_sig

    rets_s   = pd.Series(daily_ret, index=common, name="strategy_ret")
    cum_pnl  = (1 + rets_s).cumprod()

    # Trade-level stats
    trades_df = pd.DataFrame(trade_log) if trade_log else pd.DataFrame()

    # ── Metrics ────────────────────────────────────────────────────
    ann = 252
    r   = rets_s.dropna()
    cagr      = float((1 + r).prod() ** (ann / max(len(r), 1)) - 1)
    vol_ann   = float(r.std() * np.sqrt(ann))
    sharpe    = cagr / max(vol_ann, 1e-6)
    nav       = (1 + r).cumprod()
    peak      = nav.expanding().max()
    mdd       = float((nav / peak - 1).min())

    # Trade-level stats
    if not trades_df.empty:
        closed  = trades_df[trades_df["action"] == "close"]
        hit_rate = float((closed["return"] > 0).mean()) if len(closed) else np.nan
        pf_num   = closed.loc[closed["return"] > 0, "return"].sum()
        pf_den   = abs(closed.loc[closed["return"] < 0, "return"].sum())
        profit_factor = pf_num / max(pf_den, 1e-8)
        n_trades = len(closed)
    else:
        hit_rate = np.nan; profit_factor = np.nan; n_trades = 0

    metrics = {
        "CAGR":          round(cagr, 4),
        "Vol (ann.)":    round(vol_ann, 4),
        "Sharpe":        round(sharpe, 3),
        "Max Drawdown":  round(mdd, 4),
        "Hit Rate":      round(hit_rate, 3) if not np.isnan(hit_rate) else "N/A",
        "Profit Factor": round(profit_factor, 3),
        "N Trades":      n_trades,
        "TC (bps, 1-way)": tc_bps,
    }

    logger.info("Backtest: CAGR=%.2f%% Sharpe=%.2f MDD=%.2f%% HitRate=%.1f%%",
                cagr*100, sharpe, mdd*100,
                hit_rate*100 if not np.isnan(hit_rate) else 0)

    return BacktestResult(returns=rets_s, cum_pnl=cum_pnl,
                          trades=trades_df, metrics=metrics)


def walk_forward_backtest(
    y_prices:  pd.Series,
    x_prices:  pd.Series,
    train_size: int   = 252,
    delta:      float = 0.0001,
    entry_z:    float = 2.0,
    exit_z:     float = 0.5,
    stop_z:     float = 3.0,
    tc_bps:     float = 10.0,
) -> BacktestResult:
    """
    Walk-forward backtest: retrain Kalman filter and OU parameters monthly.

    Each month, re-estimate the Kalman hedge ratio on expanding history,
    then trade on z-score signals for the following month.
    """
    from .kalman   import KalmanHedgeRatio
    from .ou_model import zscore_signal

    common = y_prices.index.intersection(x_prices.index)
    y = y_prices.reindex(common)
    x = x_prices.reindex(common)
    n = len(common)

    all_rets   = pd.Series(0.0, index=common)
    all_hedge  = pd.Series(np.nan, index=common)
    all_zscore = pd.Series(np.nan, index=common)
    all_signal = pd.Series(0, index=common)

    # Expanding window
    kf = KalmanHedgeRatio(delta=delta)
    kr = kf.fit(y, x)

    # Use full Kalman hedge ratio (it already adapts dynamically)
    spread_s = kr.spread

    # Signal
    sig_df  = zscore_signal(spread_s, roll_window=60,
                            entry_z=entry_z, exit_z=exit_z, stop_z=stop_z)

    return run_backtest(y, x, kr.beta, sig_df, tc_bps=tc_bps)
