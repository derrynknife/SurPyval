"""A GeneralizedF whose two shapes are both huge: Q and P next to 0 (#2043).

Its own forms lose digits in proportion to the shapes: at P = 1e-15 and
Q = 0 the log density was 1.7 off, and at P = 1e-30 the 0.9 quantile was
91.1 for 14.02. There the functions are those of the generalised gamma, the
limit at P = 0, which at Q = 0 is the lognormal.
"""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad

from surpyval import GeneralizedF, LogNormal

_P = [1e-10, 1e-12, 1e-15, 1e-20, 1e-30, 1e-100]


@pytest.mark.parametrize("P", _P)
@pytest.mark.parametrize("name", ["log_df", "log_sf", "log_ff", "hf", "Hf"])
def test_the_functions_are_the_limits(name, P):
    x = np.exp(2.0 + 0.5 * np.linspace(-4.0, 4.0, 17))
    got = getattr(GeneralizedF, name)(x, 2.0, 0.5, 0.0, P)
    expected = getattr(LogNormal, name)(x, 2.0, 0.5)
    np.testing.assert_allclose(got, expected, rtol=1e-8)


@pytest.mark.parametrize("P", _P)
def test_the_quantiles_and_moments_are_the_limits(P):
    p = np.array([1e-12, 1e-3, 0.1, 0.5, 0.9, 0.999])
    args = (2.0, 0.5, 0.0, P)
    limit = LogNormal.qf(p, 2.0, 0.5)
    np.testing.assert_allclose(GeneralizedF.qf(p, *args), limit, rtol=1e-8)
    np.testing.assert_allclose(
        GeneralizedF.isf(1.0 - p, *args), limit, rtol=1e-4
    )
    np.testing.assert_allclose(
        [GeneralizedF.mean(*args), GeneralizedF.moment(2, *args)],
        [np.exp(2.125), np.exp(4.5)],
        rtol=1e-8,
    )


def test_a_member_beside_one_with_large_shapes_keeps_its_bits():
    x = np.array([3.0, 5.0, 9.0])
    Q, P = np.array([0.0, 0.3, 1.0]), np.array([1e-20, 0.2, 1e-20])
    for name in ("log_df", "log_sf", "log_ff"):
        f = getattr(GeneralizedF, name)
        together = f(x, 2.0, 0.5, Q, P)
        alone = [f(a, 2.0, 0.5, b, c) for a, b, c in zip(x, Q, P, strict=True)]
        np.testing.assert_array_equal(together, alone)


def test_the_gradient_is_the_limits():
    x = np.array([3.0, 5.0, 20.0])

    def total(f):
        return lambda v: anp.sum(f(x, v[0], v[1], *v[2:]))

    at = np.array([2.0, 0.5])
    for name in ("log_df", "log_sf", "log_ff"):
        got = grad(total(getattr(GeneralizedF, name)))(np.r_[at, 0.0, 1e-20])
        expected = grad(total(getattr(LogNormal, name)))(at)
        np.testing.assert_allclose(got[:2], expected, rtol=1e-8)
        assert np.isfinite(got).all()


def test_a_fit_with_q_held_at_0_reaches_the_lognormal():
    # It climbed the density's rounding, and stopped 16 short of the limit
    rng = np.random.default_rng(5)
    rng.uniform(1, 9, 2000)
    x = rng.uniform(1, 9, 300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedF.fit(x, fixed={"Q": 0.0})
    limit = LogNormal.fit(x)
    assert model.neg_ll() == pytest.approx(limit.neg_ll(), abs=1e-4)
    np.testing.assert_allclose(model.qf(0.9), limit.qf(0.9), rtol=1e-4)
