#!/usr/bin/env python3
"""
run_statarb.py  ·  statistical-arbitrage
=========================================
Statistical Arbitrage — Cointegration + Kalman + OU + Backtest.

Usage
-----
    python run_statarb.py --y SPY --x QQQ
    python run_statarb.py --y AAPL --x MSFT --start 2018-01-01
    python run_statarb.py --screen                   # screen top S&P pairs
    python run_statarb.py --offline                  # synthetic data
"""
from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
import numpy as np, pandas as pd

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S")
logger = logging.getLogger("statarb_pipeline")
OUT = Path("outputs")


def _configure_console() -> None:
    """Keep Unicode status output from crashing on legacy Windows consoles."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass

# Curated pairs with known economic rationale
KNOWN_PAIRS = [
    ("SPY", "QQQ"),    # S&P 500 vs NASDAQ 100
    ("XOM", "CVX"),    # Integrated oil majors
    ("JPM", "BAC"),    # US money-center banks
    ("KO",  "PEP"),    # Consumer staples duopoly
    ("AAPL","MSFT"),   # Mega-cap tech
    ("GLD", "SLV"),    # Precious metals
]


def main(args):
    _configure_console()
    sys.path.insert(0, "src")
    from statarb.cointegration import test_cointegration, screen_pairs
    from statarb.kalman        import KalmanHedgeRatio, compare_hedge_ratios
    from statarb.ou_model      import estimate_ou, zscore_signal
    from statarb.backtest      import walk_forward_backtest
    from statarb.charts        import save_all

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)

    logger.info("="*60)
    logger.info("  Statistical Arbitrage  |  %s / %s", args.y, args.x)
    logger.info("="*60)

    # ── Data ──────────────────────────────────────────────────────────
    if args.offline:
        from statarb.data import synthetic_cointegrated_prices
        prices = synthetic_cointegrated_prices(
            args.y, args.x, args.start, args.end
        )
        y_prices = prices[args.y]
        x_prices = prices[args.x]
    else:
        try:
            import yfinance as yf
            tickers = [args.y, args.x]
            raw = yf.download(tickers, start=args.start, end=args.end,
                              auto_adjust=True, progress=False)
            prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
            prices.index = pd.DatetimeIndex(prices.index)
            if hasattr(prices.index, "tz") and prices.index.tz:
                prices.index = prices.index.tz_localize(None)
            y_prices = prices[args.y].dropna()
            x_prices = prices[args.x].dropna()
        except Exception as exc:
            logger.warning("yfinance failed (%s) — synthetic fallback", exc)
            from statarb.data import synthetic_cointegrated_prices
            prices = synthetic_cointegrated_prices(
                args.y, args.x, args.start, args.end
            )
            y_prices = prices[args.y]
            x_prices = prices[args.x]

    common = y_prices.index.intersection(x_prices.index)
    y_prices, x_prices = y_prices[common], x_prices[common]
    logger.info("Data: %d observations (%s → %s)",
                len(common), common[0].date(), common[-1].date())

    # ── Pair screening (optional) ─────────────────────────────────────
    if args.screen:
        logger.info("Screening known pairs for cointegration...")
        all_prices = pd.DataFrame({args.y: y_prices, args.x: x_prices})
        screen_df  = screen_pairs(all_prices)
        if not screen_df.empty:
            print("\n┌─ Cointegration Screen ──────────────────────────")
            print(screen_df.to_string(index=False))
            print("└─────────────────────────────────────────────────\n")
            screen_df.to_csv(OUT / "tables" / "pair_screen.csv", index=False)

    # ── Cointegration test ────────────────────────────────────────────
    logger.info("Testing cointegration: %s ~ %s", args.y, args.x)
    coint_res = test_cointegration(y_prices, x_prices)

    print(f"\n┌─ Cointegration: {args.y} ~ {args.x} ──────────────────")
    print(f"  Hedge ratio β : {coint_res.hedge_ratio:.4f}")
    print(f"  Intercept α   : {coint_res.intercept:.4f}")
    print(f"  ADF statistic : {coint_res.adf_stat:.4f}")
    print(f"  R²            : {coint_res.r2:.4f}")
    print(f"  Cointegrated (5%): {'✓ YES' if coint_res.coint_5pct else '✗ NO'}")
    print(f"  Cointegrated (1%): {'✓ YES' if coint_res.coint_1pct else '✗ NO'}")
    print("└─────────────────────────────────────────────────────────\n")

    # ── Kalman filter hedge ratio ─────────────────────────────────────
    logger.info("Fitting Kalman filter (δ=%.4f)...", args.delta)
    compare_df = compare_hedge_ratios(y_prices, x_prices, delta=args.delta)

    # ── OU process parameters ─────────────────────────────────────────
    kalman_spread = compare_df["kalman_spread"]
    ou_params     = estimate_ou(kalman_spread)

    print(f"\n┌─ OU Process Parameters ─────────────────────────────")
    print(f"  Mean reversion κ : {ou_params.kappa:.6f}")
    print(f"  Long-run mean μ  : {ou_params.mu:.6f}")
    print(f"  Diffusion σ (ann): {ou_params.sigma:.2%}")
    print(f"  Half-life        : {ou_params.half_life:.1f} days")
    print(f"  AR(1) b          : {ou_params.ar1_b:.6f}  (t={ou_params.t_stat:.3f})")
    print("└─────────────────────────────────────────────────────────\n")

    # ── Z-score signals ───────────────────────────────────────────────
    sig_df = zscore_signal(kalman_spread, roll_window=args.roll_window,
                           entry_z=args.entry_z, exit_z=args.exit_z, stop_z=args.stop_z)

    # ── Backtest ──────────────────────────────────────────────────────
    logger.info("Running walk-forward backtest...")
    bt = walk_forward_backtest(
        y_prices, x_prices, delta=args.delta,
        entry_z=args.entry_z, exit_z=args.exit_z, stop_z=args.stop_z,
        tc_bps=args.tc_bps,
    )

    print("\n┌─ Backtest Results ──────────────────────────────────────")
    for k, v in bt.metrics.items():
        print(f"  {k:<22}: {v}")
    print("└─────────────────────────────────────────────────────────\n")

    # ── Save ──────────────────────────────────────────────────────────
    kf = __import__("statarb.kalman", fromlist=["KalmanHedgeRatio"]).KalmanHedgeRatio(args.delta)
    kalman_result = kf.fit(y_prices, x_prices)

    save_all(y_prices, x_prices, coint_res, compare_df, kalman_result,
             sig_df, bt, ou_params, OUT)

    pd.Series(bt.metrics).to_csv(OUT / "tables" / "backtest_metrics.csv", header=False)
    sig_df.to_csv(OUT / "tables" / "signals.csv")
    compare_df.to_csv(OUT / "tables" / "hedge_ratios.csv")

    logger.info("="*60)
    logger.info("  Complete  |  Sharpe=%.2f | Half-life=%.1f days",
                bt.metrics["Sharpe"], ou_params.half_life)
    logger.info("="*60)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Statistical Arbitrage — Pairs Trading")
    p.add_argument("--y",           default="SPY",  help="Long leg ticker")
    p.add_argument("--x",           default="QQQ",  help="Short leg ticker")
    p.add_argument("--start",       default="2015-01-01")
    p.add_argument("--end",         default=None)
    p.add_argument("--delta",       type=float, default=0.0001,
                   help="Kalman filter process noise ratio W/V")
    p.add_argument("--roll-window", type=int,   default=60,
                   help="Rolling window for z-score normalisation")
    p.add_argument("--entry-z",     type=float, default=2.0)
    p.add_argument("--exit-z",      type=float, default=0.5)
    p.add_argument("--stop-z",      type=float, default=3.0)
    p.add_argument("--tc-bps",      type=float, default=10.0,
                   help="One-way transaction cost in basis points")
    p.add_argument("--screen",      action="store_true",
                   help="Screen pair for cointegration before trading")
    p.add_argument("--offline",     action="store_true")
    main(p.parse_args())
