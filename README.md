# Statistical Arbitrage and Pairs Trading

A pairs-research pipeline combining Engle-Granger cointegration, a dynamic Kalman hedge ratio, Ornstein-Uhlenbeck diagnostics, z-score signals, transaction costs, and an event-driven backtest.

## Verified result

The reproducible offline evidence in [`results/`](results/README.md) uses a deliberately cointegrated synthetic pair:

- CAGR: 1.34%
- Annualized volatility: 4.98%
- Sharpe: 0.268
- Maximum drawdown: -6.65%
- Trades: 61
- Transaction cost: 10 bps one-way
- Estimated OU half-life: approximately 0.6 day

The simulation is designed to mean-revert. Its unusually high hit rate and profit factor are not evidence that a live pair is tradable.

## Reproduce

```bash
python -m pip install -r requirements.txt
python run_statarb.py --offline --start 2018-01-01 --end 2024-01-01
python -m pytest -q
```

## Live-data examples

```bash
python run_statarb.py --y XOM --x CVX
python run_statarb.py --y KO --x PEP
python run_statarb.py --y JPM --x BAC --entry-z 1.5 --exit-z 0.3 --tc-bps 5
```

Cointegration is a statistical property of a particular sample, not an economic guarantee. A live-data pair should be screened out-of-sample and reviewed for borrow, liquidity, execution, and structural-break risk.

## Pipeline

1. Test a price pair for cointegration.
2. Estimate a time-varying hedge ratio with a Kalman filter.
3. Fit an OU approximation and compute a rolling z-score.
4. Enter and exit the spread at configured thresholds.
5. Apply transaction costs and record dated positions and returns.
6. Export metrics and seven diagnostic figures.

Working artifacts are written to `outputs/`; reviewed compact evidence is committed under [`results/`](results/README.md).

Python 3.10+ is recommended. This software is educational research, not investment advice.
