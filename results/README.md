# Verified results

The committed evidence was generated with:

```bash
python run_statarb.py --offline --start 2018-01-01 --end 2024-01-01
```

Recorded synthetic-pair result:

- CAGR: 1.34%
- Annualized volatility: 4.98%
- Sharpe ratio: 0.268
- Maximum drawdown: -6.65%
- Trades: 61
- Transaction cost: 10 bps one-way
- Estimated OU half-life: approximately 0.6 day

Artifacts:

- `synthetic_backtest_metrics.csv` - strategy metrics
- `synthetic_signals.csv` - dated z-scores, positions, and returns
- `synthetic_cumulative_pnl.png` - cumulative net P&L
- `synthetic_ou_diagnostics.png` - fitted mean-reversion diagnostics

The pair is deliberately generated to be cointegrated. Its high hit rate and profit factor are artifacts of the simulation and are not evidence that a live equity pair is tradable.
