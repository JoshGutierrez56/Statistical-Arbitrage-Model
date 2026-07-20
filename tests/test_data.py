import sys

sys.path.insert(0, "src")

import numpy as np

from statarb.cointegration import test_cointegration as run_cointegration_test
from statarb.data import synthetic_cointegrated_prices


def test_synthetic_pair_is_deterministic_positive_and_cointegrated():
    first = synthetic_cointegrated_prices("Y", "X", "2020-01-01", "2023-12-31")
    second = synthetic_cointegrated_prices("Y", "X", "2020-01-01", "2023-12-31")

    assert first.equals(second)
    assert np.isfinite(first.to_numpy()).all()
    assert (first > 0).all().all()
    assert run_cointegration_test(first["Y"], first["X"]).coint_5pct
