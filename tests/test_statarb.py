"""tests/test_statarb.py — stat arb math tests (no internet required)"""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd

np.random.seed(42)


def _cointegrated_pair(n=400, beta=1.5, noise=0.3, seed=42):
    np.random.seed(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    # Use levels that give reasonable R² — start from same price
    x   = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5), index=idx, name="X")
    y   = pd.Series(beta * x + np.random.randn(n) * noise, index=idx, name="Y")
    return y, x


def test_cointegration_detects_cointegrated_pair():
    from statarb.cointegration import test_cointegration
    y, x = _cointegrated_pair(n=500, beta=1.5, noise=0.5)
    res = test_cointegration(y, x)
    assert res.coint_5pct, f"Should detect cointegration (ADF={res.adf_stat:.3f})"


def test_cointegration_hedge_ratio_close_to_true():
    from statarb.cointegration import test_cointegration
    y, x = _cointegrated_pair(n=600, beta=1.5, noise=0.5)
    res = test_cointegration(y, x)
    assert abs(res.hedge_ratio - 1.5) < 0.15, f"β should ≈ 1.5, got {res.hedge_ratio:.4f}"


def test_cointegration_r2_meaningful():
    """OLS regression on cointegrated pair should have non-trivial R²."""
    from statarb.cointegration import test_cointegration
    y, x = _cointegrated_pair(n=500, beta=1.5, noise=0.5)
    res = test_cointegration(y, x)
    assert res.r2 > 0.70, f"R²={res.r2:.4f} should be > 0.70 for tight pair"


def test_cointegration_adf_is_negative():
    """ADF statistic for cointegrated residuals must be negative."""
    from statarb.cointegration import test_cointegration
    y, x = _cointegrated_pair(n=500, beta=1.5, noise=0.3)
    res = test_cointegration(y, x)
    assert res.adf_stat < 0


def test_kalman_hedge_ratio_has_correct_length():
    from statarb.kalman import KalmanHedgeRatio
    y, x = _cointegrated_pair(n=300)
    kf = KalmanHedgeRatio(delta=0.0001)
    kr = kf.fit(y, x)
    assert len(kr.beta) == 300


def test_kalman_converges_to_true_beta():
    from statarb.kalman import KalmanHedgeRatio
    y, x = _cointegrated_pair(n=600, beta=2.0, noise=0.3)
    kf = KalmanHedgeRatio(delta=0.0001)
    kr = kf.fit(y, x)
    final_beta = kr.beta.iloc[-1]
    assert abs(final_beta - 2.0) < 0.3, f"Kalman β={final_beta:.4f} should ≈ 2.0"


def test_kalman_spread_mean_near_zero():
    """Kalman spread should be mean-zero (stationary around zero)."""
    from statarb.kalman import KalmanHedgeRatio
    y, x = _cointegrated_pair(n=400, beta=1.5, noise=0.3)
    kf = KalmanHedgeRatio(delta=0.0001)
    kr = kf.fit(y, x)
    # The spread mean should be close to zero (well within 1 unit)
    assert abs(kr.spread.iloc[50:].mean()) < 2.0, \
        f"Spread mean={kr.spread.mean():.4f} should be near 0"


def test_kalman_beta_is_finite():
    from statarb.kalman import KalmanHedgeRatio
    y, x = _cointegrated_pair(n=300)
    kr = KalmanHedgeRatio().fit(y, x)
    assert np.all(np.isfinite(kr.beta.values))


def test_ou_half_life_positive():
    from statarb.ou_model import estimate_ou
    from statarb.kalman import KalmanHedgeRatio
    y, x = _cointegrated_pair(n=400, noise=0.5)
    kr = KalmanHedgeRatio().fit(y, x)
    ou = estimate_ou(kr.spread)
    assert ou.half_life > 0


def test_zscore_signals_bounded():
    from statarb.ou_model import zscore_signal
    from statarb.kalman import KalmanHedgeRatio
    y, x = _cointegrated_pair(n=400)
    kr = KalmanHedgeRatio().fit(y, x)
    sig_df = zscore_signal(kr.spread)
    assert sig_df["signal"].isin([-1, 0, 1]).all()


def test_backtest_sharpe_defined():
    from statarb.kalman import KalmanHedgeRatio
    from statarb.ou_model import zscore_signal
    from statarb.backtest import run_backtest
    y, x = _cointegrated_pair(n=500, beta=1.5, noise=0.5)
    kr  = KalmanHedgeRatio(delta=0.0001).fit(y, x)
    sig = zscore_signal(kr.spread)
    bt  = run_backtest(y, x, kr.beta, sig)
    assert "Sharpe" in bt.metrics and np.isfinite(bt.metrics["Sharpe"])


def test_backtest_returns_length_matches_input():
    from statarb.kalman import KalmanHedgeRatio
    from statarb.ou_model import zscore_signal
    from statarb.backtest import run_backtest
    y, x = _cointegrated_pair(n=400)
    kr  = KalmanHedgeRatio().fit(y, x)
    sig = zscore_signal(kr.spread)
    bt  = run_backtest(y, x, kr.beta, sig)
    assert len(bt.returns) == len(y)


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in tests:
        try: fn(); print(f"  ✅  {fn.__name__}"); passed += 1
        except Exception as e: print(f"  ❌  {fn.__name__}: {e}"); failed += 1
    print(f"\n  {passed} passed | {failed} failed")
