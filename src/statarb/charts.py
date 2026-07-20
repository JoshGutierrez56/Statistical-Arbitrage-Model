"""
charts.py  ·  statistical-arbitrage
=====================================
Figures
1. Price Series + Cointegration Regression Line
2. Spread History — static OLS vs Kalman dynamic
3. Kalman β Time Series — hedge ratio evolution
4. Z-score Signal — entry/exit regions highlighted
5. Cumulative P&L — with trade markers
6. Drawdown
7. OU Half-Life and Mean Reversion Diagnostics
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LONG_COLOR  = "#276749"
SHORT_COLOR = "#c1121f"
FLAT_COLOR  = "#eeeeee"

plt.rcParams.update({
    "figure.facecolor":"white","axes.facecolor":"white",
    "axes.spines.top":False,"axes.spines.right":False,
    "font.size":10,"axes.titlesize":12,"axes.titleweight":"bold","figure.dpi":130,
})

def _save(fig, out: Path, name: str):
    p = out / name; fig.savefig(p, bbox_inches="tight", dpi=150); plt.close(fig)
    logger.info("Saved %s", p)


def fig1_price_series(y: pd.Series, x: pd.Series, hedge: float,
                      y_tick: str, x_tick: str, out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    ax = axes[0]
    ax2b = ax.twinx()
    ax.plot(y.index, y.values, color="#2166ac", lw=1.5, label=y_tick)
    ax2b.plot(x.index, x.values, color="#d6604d", lw=1.5, alpha=0.8, label=x_tick)
    ax.set_ylabel(f"{y_tick} Price", color="#2166ac")
    ax2b.set_ylabel(f"{x_tick} Price", color="#d6604d")
    ax.set_title(f"Figure 1: {y_tick} vs {x_tick} Price History", fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=9)

    ax3 = axes[1]
    scatter_x = x.reindex(y.index).dropna()
    scatter_y = y.reindex(scatter_x.index)
    ax3.scatter(scatter_x.values[-500:], scatter_y.values[-500:],
                alpha=0.3, s=8, color="#2166ac")
    xr = np.linspace(scatter_x.min(), scatter_x.max(), 100)
    intercept = (scatter_y - hedge * scatter_x).mean()
    ax3.plot(xr, intercept + hedge * xr, color="#c1121f", lw=2, label=f"β={hedge:.3f}")
    ax3.set_xlabel(x_tick); ax3.set_ylabel(y_tick)
    ax3.set_title("OLS Regression: Y = α + β·X", fontweight="bold")
    ax3.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Figure 1: {y_tick}/{x_tick} — Cointegration Analysis",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig1_price_series.png")


def fig2_spread_comparison(ols_spread: pd.Series, kalman_spread: pd.Series,
                           y_tick: str, x_tick: str, out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for ax, spread, label, color in [
        (axes[0], ols_spread,    "Static OLS Spread",    "#2166ac"),
        (axes[1], kalman_spread, "Kalman Dynamic Spread", "#276749"),
    ]:
        ax.plot(spread.index, spread.values, color=color, lw=1, alpha=0.8)
        ax.axhline(0, color="black", lw=0.7, ls="--")
        ax.axhline(spread.mean() + 2*spread.std(), color="#c1121f",
                   lw=1, ls=":", label="±2σ", alpha=0.7)
        ax.axhline(spread.mean() - 2*spread.std(), color="#c1121f", lw=1, ls=":", alpha=0.7)
        ax.fill_between(spread.index, spread.mean() - 2*spread.std(),
                        spread.mean() + 2*spread.std(), alpha=0.07, color=color)
        ax.set_title(label, fontweight="bold"); ax.set_ylabel("Spread")
        ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"Figure 2: {y_tick}/{x_tick} — Spread Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig2_spread_comparison.png")


def fig3_kalman_beta(kalman_beta: pd.Series, ols_beta: float,
                     y_tick: str, x_tick: str, out: Path):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(kalman_beta.index, kalman_beta.values, color="#276749", lw=1.5,
            label="Kalman β_t (dynamic)")
    ax.axhline(ols_beta, color="#888888", lw=1.5, ls="--", label=f"OLS β={ols_beta:.3f} (static)")
    ax.fill_between(kalman_beta.index, ols_beta, kalman_beta.values, alpha=0.2, color="#276749")
    ax.set_ylabel("Hedge Ratio β"); ax.set_title(
        f"Figure 3: Dynamic Hedge Ratio — {y_tick}/{x_tick}\n"
        "Kalman filter adapts β over time vs fixed OLS estimate", pad=10)
    ax.legend(frameon=False, fontsize=9); ax.grid(axis="y", alpha=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    _save(fig, out, "fig3_kalman_beta.png")


def fig4_zscore_signal(sig_df: pd.DataFrame, y_tick: str, x_tick: str, out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax = axes[0]
    z = sig_df["zscore"]
    ax.plot(z.index, z.values, color="#888888", lw=0.8, alpha=0.8)
    for val, color, ls in [
        (2.0, "#c1121f", "--"),
        (-2.0, "#276749", "--"),
        (0.5, "#aaaaaa", ":"),
        (-0.5, "#aaaaaa", ":"),
    ]:
        ax.axhline(val, color=color, lw=1, ls=ls, alpha=0.7)
    ax.fill_between(z.index, 2, 3, alpha=0.1, color=LONG_COLOR, label="Short zone")
    ax.fill_between(z.index, -3, -2, alpha=0.1, color=SHORT_COLOR, label="Long zone")
    ax.set_ylabel("Z-score"); ax.set_title("Spread Z-Score and Trade Signals", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=0.2)

    ax2 = axes[1]
    colors = sig_df["signal"].map({1: LONG_COLOR, -1: SHORT_COLOR, 0: FLAT_COLOR})
    ax2.bar(sig_df.index, sig_df["signal"], color=colors.values, width=1, alpha=0.8)
    ax2.set_ylabel("Position (+1=Long, -1=Short)"); ax2.set_yticks([-1, 0, 1])
    ax2.set_title("Trading Signal", fontweight="bold")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    patches = [mpatches.Patch(color=LONG_COLOR, label="Long Spread"),
               mpatches.Patch(color=SHORT_COLOR, label="Short Spread"),
               mpatches.Patch(color=FLAT_COLOR, label="Flat")]
    ax2.legend(handles=patches, frameon=False, fontsize=8)

    fig.suptitle(f"Figure 4: {y_tick}/{x_tick} — Z-Score Trading Signals\n"
                 "Entry: |z|>2  |  Exit: |z|<0.5  |  Stop: |z|>3",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig4_zscore_signal.png")


def fig5_cumulative_pnl(result, y_tick: str, x_tick: str, out: Path):
    fig, ax = plt.subplots(figsize=(14, 5))
    cum = result.cum_pnl
    ax.plot(cum.index, cum.values, color="#2166ac", lw=2, label="Strategy")
    ax.axhline(1, color="black", lw=0.7, ls="--")
    ax.fill_between(cum.index, 1, cum.values,
                    where=cum >= 1, alpha=0.2, color=LONG_COLOR)
    ax.fill_between(cum.index, 1, cum.values,
                    where=cum < 1, alpha=0.2, color=SHORT_COLOR)
    ax.set_ylabel("Growth of $1"); ax.set_title(
        f"Figure 5: {y_tick}/{x_tick} — Cumulative P&L\n"
        f"Sharpe={result.metrics['Sharpe']:.2f} | "
        f"MDD={result.metrics['Max Drawdown']:.1%} | "
        f"N Trades={result.metrics['N Trades']}", pad=10)
    ax.legend(frameon=False, fontsize=9); ax.grid(axis="y", alpha=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    _save(fig, out, "fig5_cumulative_pnl.png")


def fig6_drawdown(result, y_tick: str, x_tick: str, out: Path):
    nav  = result.cum_pnl
    peak = nav.expanding().max()
    dd   = (nav / peak - 1) * 100
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.fill_between(dd.index, dd.values, 0, color=SHORT_COLOR, alpha=0.7)
    ax.plot(dd.index, dd.values, color=SHORT_COLOR, lw=1)
    ax.set_ylabel("Drawdown (%)"); ax.set_title(
        f"Figure 6: {y_tick}/{x_tick} — Drawdown", pad=10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    _save(fig, out, "fig6_drawdown.png")


def fig7_ou_diagnostics(ou_params, spread: pd.Series, y_tick: str, x_tick: str, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    s = spread.dropna()
    s_lag = s.shift(1).dropna(); s_cur = s.reindex(s_lag.index)
    ax.scatter(s_lag, s_cur, alpha=0.2, s=5, color="#2166ac")
    xr = np.linspace(s_lag.min(), s_lag.max(), 100)
    ax.plot(xr, ou_params.mu * (1 - ou_params.ar1_b) + ou_params.ar1_b * xr,
            color="#c1121f", lw=2, label=f"AR(1): b={ou_params.ar1_b:.4f}")
    ax.set_xlabel("S_{t-1}"); ax.set_ylabel("S_t")
    ax.set_title(f"OU AR(1) fit  (half-life = {ou_params.half_life:.1f} days)", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)

    ax2 = axes[1]
    t_range = np.arange(0, max(120, int(ou_params.half_life * 3)))
    reversion = np.exp(-ou_params.kappa * t_range)
    ax2.plot(t_range, reversion * 100, color="#276749", lw=2.5)
    ax2.axhline(50, color="#c1121f", lw=1, ls="--", label=f"Half-life={ou_params.half_life:.1f}d")
    ax2.axvline(ou_params.half_life, color="#c1121f", lw=1, ls="--")
    ax2.set_xlabel("Days"); ax2.set_ylabel("% Deviation Remaining")
    ax2.set_title("Mean Reversion Path", fontweight="bold")
    ax2.legend(frameon=False, fontsize=9); ax2.grid(alpha=0.2)

    fig.suptitle(f"Figure 7: {y_tick}/{x_tick} — OU Process Diagnostics\n"
                 f"κ={ou_params.kappa:.4f}  μ={ou_params.mu:.4f}  σ={ou_params.sigma:.2%}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, out, "fig7_ou_diagnostics.png")


def save_all(y, x, coint_res, compare_df, kalman_result, sig_df,
             bt_result, ou_params, out_dir):
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    y_t, x_t = coint_res.y_ticker, coint_res.x_ticker
    fig1_price_series(y, x, coint_res.hedge_ratio, y_t, x_t, fig_dir)
    fig2_spread_comparison(compare_df["ols_spread"], compare_df["kalman_spread"], y_t, x_t, fig_dir)
    fig3_kalman_beta(compare_df["kalman_beta"], coint_res.hedge_ratio, y_t, x_t, fig_dir)
    fig4_zscore_signal(sig_df, y_t, x_t, fig_dir)
    fig5_cumulative_pnl(bt_result, y_t, x_t, fig_dir)
    fig6_drawdown(bt_result, y_t, x_t, fig_dir)
    fig7_ou_diagnostics(ou_params, coint_res.spread, y_t, x_t, fig_dir)
    logger.info("All figures saved to %s", fig_dir)
