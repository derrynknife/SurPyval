"""The GeneralizedGamma at parameters so far out that a square overflows."""

import numpy as np
import pytest

from surpyval import GeneralizedGamma


@pytest.mark.parametrize("Q", [-2933.0, -3.0, -1e-3, 1e-3, 3.0, 2933.0])
@pytest.mark.parametrize("sigma", [1e-60, 1e-110, 1e-140, 1e-152, 1e-160])
@pytest.mark.parametrize("mu", [-19.35, 19.35])
def test_the_density_far_out_where_a_square_overflows(mu, sigma, Q):
    """With s = Q (ln x - mu) / sigma, the log density is -(e^s - 1 - s) / Q^2
    and terms of a few hundreds. The square of s was divided by, which is
    infinite from 1.3e154 on, and the log density was +340 for -7e149."""
    s = Q * (np.log(3.18) - mu) / sigma
    found = GeneralizedGamma.log_df(np.array([3.18]), mu, sigma, Q)[0]
    if s > 0:
        assert found == -np.inf
    else:
        assert found == pytest.approx((s + 1.0) / Q / Q, rel=1e-9)
