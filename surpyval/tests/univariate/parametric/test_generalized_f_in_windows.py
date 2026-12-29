"""A GeneralizedF of a few units, each seen through a window of its own
(#2544)."""

import warnings

import numpy as np
import pytest
from autograd import grad

import surpyval as sp
from surpyval.univariate.parametric.distributions._laplace_limit import (
    best_laplace,
    laplace_neg_ll,
)
from surpyval.utils.surpyval_data import SurpyvalData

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
    # (no more likely than the best of the limits, at 60 digits)
    assert 14.7763096597 - 1e-9 < model.neg_ll() < 14.7765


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


#: Laws ``(mu, a, b)`` and their negative log-likelihood of the sample at 60
#: digits
LAWS = [
    ((1.108827, 15330.31, 1.024e-12), 14.776882311310),
    ((1.108892598075666, 1e6, 1e-9), 14.776314036794),
    ((1.5, 3.0, 2.0), 19.606183764846),
    ((1.5, 3.0, 1e-9), 16.908657054270),
    ((1.5, 1e-9, 3.0), 65.294591701996),
]


def _data():
    windows = np.column_stack([WINDOWS["tl"], WINDOWS["tr"]])
    return SurpyvalData(X, WINDOWS["c"], None, windows)


@pytest.mark.parametrize("law, exact", LAWS)
def test_the_limit_keeps_its_digits_at_a_rate_next_to_0(law, exact):
    """The member next to the first was 0.015 more likely than it, and
    than every law."""
    assert laplace_neg_ll(_data(), law) == pytest.approx(exact, abs=1e-10)


def test_the_limits_value_is_that_of_the_law_it_names():
    data = _data()

    def neg_ll(params):
        return sp.GeneralizedF._neg_ll_func(data, *params, 0.0, 0.0, 1.0)

    with np.errstate(all="ignore"):
        found = sp.GeneralizedF._ridge_limits(neg_ll, [2.0, 0.5, 0.3, 1], data)
    value, law = found["best"]
    assert value == laplace_neg_ll(data, law)
    # The laws come down to this one at 60 digits, its rate below mu without
    # end and that above it 0
    assert 14.7763096597 - 1e-10 < value < 14.7763096597 + 1e-7
    assert laplace_neg_ll(data, best_laplace(data)) == pytest.approx(
        14.7763096597, abs=1e-8
    )


#: Where the fit starts from, next to the generalised gamma's limit: one of
#: the shapes is 1e-22
NEXT_TO_ONE = [1.108892598075666, 1.4472488526407845, -1e11, 0.1]


def test_a_tail_next_to_1_keeps_its_digits():
    """Against 60 digits. It had three, and the likelihood of the sample was
    0.0004 above what it is, and above every law's."""
    F = sp.GeneralizedF
    assert F.log_sf(3.5, *NEXT_TO_ONE) == pytest.approx(
        -9.9409559649900401e-13, rel=1e-13, abs=0
    )
    assert F.log_ff(3.5, *NEXT_TO_ONE) == pytest.approx(
        -27.636943019338741, rel=1e-14
    )
    neg_ll = F._neg_ll_func(_data(), *NEXT_TO_ONE, 0.0, 0.0, 1.0)
    assert neg_ll == pytest.approx(14.77630966245959, abs=1e-11)


@pytest.mark.parametrize("Q", [-1e11, 1e11])
def test_the_slopes_of_a_tail_next_to_1(Q):
    F, x = sp.GeneralizedF, 3.5 if Q < 0 else 2.2
    f = F.log_sf if Q < 0 else F.log_ff
    params = [*NEXT_TO_ONE[:2], Q, 0.1]
    # (that in P is lost in the rounding of the difference)
    for j, step in enumerate((1e-7, 1e-6, 1e5)):

        def at(value, j=j):
            return f(
                x, *[value if i == j else p for i, p in enumerate(params)]
            )

        ends = [at(params[j] + k * step) for k in (-1, 1)]
        slope = (ends[1] - ends[0]) / (2 * step)
        assert grad(at)(params[j]) == pytest.approx(slope, rel=1e-5, abs=0)
