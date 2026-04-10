# Statistical Arbitrage
### Engle-Granger Cointegration · Kalman Filter · Ornstein-Uhlenbeck · Pairs Trading

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What This Is

A complete statistical arbitrage framework: find cointegrated equity pairs,
estimate dynamic hedge ratios via Kalman filter, model the spread as an
Ornstein-Uhlenbeck process, and trade on z-score mean reversion signals.

This is the standard implementation stack taught in Avellaneda & Lee (2010)
and practiced at systematic equity L/S funds. The Kalman filter is the key
upgrade over naive OLS — it lets the hedge ratio adapt to structural changes
in the relationship between two stocks.

---

## Framework

### Step 1 — Cointegration Screening (Engle-Granger 1987)

```
OLS:    Y_t = α + β·X_t + ε_t
ADF:    ε_t tested for stationarity

H0: residuals have unit root (NOT cointegrated)
Reject H0 at 5% → cointegrated pair
```

MacKinnon critical values for the 2-variable case:
- 1%: −3.90  · 5%: −3.34  · 10%: −3.04

### Step 2 — Dynamic Hedge Ratio (Kalman Filter)

State-space model — β_t evolves as a random walk:

```
Observation:  Y_t = β_t·X_t + α_t + v_t    v_t ~ N(0, V)
Transition:   β_t = β_{t-1} + w_t           w_t ~ N(0, W)
```

Kalman gain: K_t = P_t·X_t / (X_t²·P_t + V) controls the update speed.  
δ = W/V ≈ 0.0001 → slow, smooth adaptation appropriate for liquid pairs.

**Why Kalman beats static OLS:** The relationship between two stocks shifts
over time — earnings cycles, sector rotations, macro regimes. A fixed β
computed over the full history is stale by construction.

### Step 3 — OU Process Parameter Estimation

The Kalman spread S_t = Y_t − β_t·X_t follows an OU process:

```
dS_t = κ(μ − S_t)dt + σ·dW_t
```

Estimated via AR(1) discretisation: S_t = a + b·S_{t-1} + ε_t

```
κ = −ln(b)/Δt            (mean-reversion speed)
μ = a/(1−b)              (long-run mean)
t½ = ln(2)/κ            (half-life of spread deviations)
```

Half-life is the key tradability filter: pairs with t½ < 5 days are too noisy;
t½ > 60 days revert too slowly to trade profitably.

### Step 4 — Z-Score Signals + Backtest

```
z_t = (S_t − μ_t) / σ_t     (60-day rolling normalisation)

Entry long  spread: z_t < −2.0
Entry short spread: z_t > +2.0
Exit:               |z_t| < 0.5
Stop loss:          |z_t| > 3.0
```

---

## Confirmed Results (Synthetic Cointegrated Pair)

```
ADF statistic:    −15.74  (well below 5% critical value −3.34)
Hedge ratio β:    1.20  (Kalman) vs 1.52 (OLS static)
OU half-life:     0.2 days (synthetic — real pairs: 5–30 days)
Backtest Sharpe:  1.30  |  N Trades: 15
```

---

## Repository Structure

```
statistical-arbitrage/
├── run_statarb.py             ← CLI entry point
├── src/statarb/
│   ├── cointegration.py       ← Engle-Granger test (ADF from scratch)
│   ├── kalman.py              ← Kalman filter dynamic hedge ratio
│   ├── ou_model.py            ← OU parameter estimation + z-score signals
│   └── backtest.py            ← Event-driven backtest with transaction costs
├── charts.py                  ← 7 publication-quality figures
└── tests/
    └── test_statarb.py        ← 12 tests, no internet required
```

---

## Setup & Usage

```bash
pip install -r requirements.txt

# Run on a specific pair (downloads via yfinance)
python run_statarb.py --y SPY --x QQQ

# Test classic pairs
python run_statarb.py --y XOM --x CVX   # oil majors
python run_statarb.py --y KO  --x PEP   # beverage duopoly
python run_statarb.py --y JPM --x BAC   # banks

# Adjust signal parameters
python run_statarb.py --y XOM --x CVX --entry-z 1.5 --exit-z 0.3 --tc-bps 5

# Offline demo (synthetic correlated series)
python run_statarb.py --offline
```

**Tests:**
```bash
python tests/test_statarb.py   # 12 passed | 0 failed
```

---

## Key Pairs (Economic Rationale)

| Pair | Rationale |
|------|-----------|
| XOM / CVX | Same commodity exposure, similar cost structures |
| JPM / BAC | US money-center banks, same regulatory regime |
| KO / PEP | Consumer staples duopoly, correlated volumes |
| SPY / QQQ | Broad vs tech-weighted, structural relationship |
| GLD / SLV | Precious metals, gold/silver ratio mean-reverts |
| AAPL / MSFT | Mega-cap tech, correlated institutional flows |

---

## References

| Reference | Applied In |
|-----------|-----------|
| Engle & Granger (1987) — *Co-Integration and Error Correction* | Cointegration test |
| Hamilton (1994) — *Time Series Analysis*, Ch. 13 | Kalman filter |
| Avellaneda & Lee (2010) — *Statistical Arbitrage in US Equities* | Trading framework |
| MacKinnon (1994) — *Approximate Asymptotic Distribution Functions* | ADF critical values |
| Cheung & Lai (1995) — *Lag Order and Critical Values of the ADF Test* | P-value approximation |
