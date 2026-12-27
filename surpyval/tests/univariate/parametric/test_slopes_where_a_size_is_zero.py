"""Slopes at a point where the code takes the size of a number that is 0
there. Autograd's slope of ``abs`` at 0 is 0, whatever the slopes on its two
sides: a GeneralizedGamma's log survival at ``exp(mu)`` had a slope of 0 in
``mu``, and its bound there no width (#2416)."""

import numpy as np
import pytest
from autograd import grad

import surpyval as sp
from surpyval.univariate.parametric.distributions._stable import softplus

LIVES = [4, 7, 9, 10, 12, 15, 18, 21, 26, 40]
NEAR_ZERO = [0.0, 0.001, 0.05, -0.001, -0.05]


@pytest.mark.parametrize("Q", NEAR_ZERO)
@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_the_bound_at_the_scale_is_that_beside_it_2416(Q, on):
    model = sp.GeneralizedGamma.fit(LIVES, fixed={"Q": Q})
    t = float(np.exp(model.params[0]))
    below, at, above = model.cb([t * (1 - 1e-7), t, t * (1 + 1e-7)], on=on)
    np.testing.assert_allclose(at, (below + above) / 2, rtol=1e-6)
    if on == "sf" and Q == 0:
        np.testing.assert_allclose(at, [0.2710998, 0.7289002], atol=1e-6)


def test_the_bound_at_the_scale_with_every_parameter_free_2416():
    x = np.random.default_rng(3).lognormal(2.0, 0.5, 200)
    model = sp.GeneralizedGamma.fit(x)
    assert abs(model.params[2]) < 0.1
    t = float(np.exp(model.params[0]))
    below, at, above = model.cb([t * (1 - 1e-7), t, t * (1 + 1e-7)], on="sf")
    np.testing.assert_allclose(at, (below + above) / 2, rtol=1e-6)


def _slope(of, at, step):
    """By a central difference of the fourth order."""
    f = [of(at + k * step) for k in (-2, -1, 1, 2)]
    return (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * step)


@pytest.mark.parametrize("Q", NEAR_ZERO)
@pytest.mark.parametrize("name", ["log_sf", "log_ff"])
def test_the_slope_in_mu_at_the_scale_2416(Q, name):
    mu = 0.0

    def of(m):
        x = np.array([1.0])
        return getattr(sp.GeneralizedGamma, name)(x, m, 0.5, Q)[0]

    found = grad(of)(mu)
    assert found == pytest.approx(_slope(of, mu, 1e-3), rel=1e-8)
    if Q == 0:
        sign = 1 if name == "log_sf" else -1
        assert found == pytest.approx(sign * 1.5957691216057308, rel=1e-12)
    assert grad(grad(of))(mu) == pytest.approx(
        _slope(grad(of), mu, 1e-3), rel=1e-7
    )


@pytest.mark.parametrize("name", ["log_sf", "log_ff", "log_df"])
def test_a_generalized_f_has_its_slope_in_q_at_0_2416(name):
    def of(q):
        x = np.array([5.0])
        return getattr(sp.GeneralizedF, name)(x, 1.8, 0.5, q, 0.5)[0]

    found = grad(of)(0.0)
    assert abs(found) > 1e-3
    assert found == pytest.approx(_slope(of, 0.0, 1e-3), rel=1e-7)


def test_the_curvature_of_a_logistic_at_its_location_2416():
    assert grad(softplus)(0.0) == 0.5
    assert grad(grad(softplus))(0.0) == 0.25
    for dist, mu, sigma, right in (
        (sp.Logistic, 5.0, 2.0, -1 / 8),
        (sp.LogLogistic, 5.0, 2.0, -2 / 25),
    ):

        def of(m):
            return dist.log_df(np.array([5.0]), m, sigma)[0]

        assert grad(grad(of))(mu) == pytest.approx(right, rel=1e-12)
