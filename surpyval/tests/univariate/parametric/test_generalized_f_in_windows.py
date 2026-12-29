"""A GeneralizedF of a few units, each seen through a window of its own
(#2544)."""

import warnings

import numpy as np
import pytest

import surpyval as sp

#: Seven failures and two units still running. The Laplace law of the log time
#: that fits best has no failures above its middle to 1e-12 of its rates
X = [12.886, 4.485, 9.603, 4.254, 3.846, 3.031, 3.551, 12.617, 9.576]
WINDOWS = dict(
    c=[0] * 7 + [1] * 2,
    tl=[0, 2, 2, 2, 2, 2, 0, 5, 2],
    tr=[15] * 7 + [np.inf] * 2,
)


@pytest.mark.slow
def test_a_limit_with_a_rate_of_0_is_no_crash():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.GeneralizedF.fit(X, **WINDOWS)
    said = [str(w.message) for w in caught]
    # It says why there is no fit, and nothing of numpy's
    assert len(said) == 1 and "No finite maximum found" in said[0]
    assert "highest in its limit as P runs to infinity" in said[0]
    assert model.maximum == "no finite maximum"
    assert np.isfinite(model.neg_ll())


@pytest.mark.parametrize("number", [float, np.float64])
def test_no_member_is_on_a_ridge_with_a_rate_of_0(number):
    ridge = sp.GeneralizedF._ridge_params
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for a, b in ((0.5, 0.0), (0.0, 0.5), (1e-320, 1.0)):
            found = ridge(number(1.0), number(a), number(b), 1e-10)
            assert not np.isfinite(found).all()
        mu, sigma, Q, P = ridge(number(1.0), number(0.5), number(2.0), 0.1)
    # (the shapes a c = 0.05 and b c = 0.2)
    assert mu == 1.0 and sigma == pytest.approx(0.1 * 5)
    assert Q == pytest.approx(15 / 5) and P == pytest.approx((25 - 9) / 2)
