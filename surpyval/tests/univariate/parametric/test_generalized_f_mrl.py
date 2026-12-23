"""The mean residual life of a GeneralizedF by one fixed rule (#2043).

It was the integral of the survival function, 500 to 900 calls of it a
time, and up to 94 s next to the generalised gamma edge. The references
are mpmath's at 40 digits, from the density.
"""

import numpy as np
import pytest
from scipy.special import ndtr

import surpyval as sp
from surpyval import GeneralizedF

# (x, (mu, sigma, Q, P), mean residual life)
_LIVES = [
    (5.0, (1.5, 0.6, 0.5, 1.0), 3.6358690309459365),
    (0.1, (1.5, 0.6, 0.5, 1.0), 4.83319645036265),
    (1e6, (1.5, 0.6, 0.5, 1.0), 428571.4285714501),
    (5.0, (1.5, 0.6, -0.3, 1e-8), 4.11220711071692),
    (12.0, (2.0, 0.4, 0.0, 1e-15), 2.795112099075834),
    (3.0, (1.5, 0.6, 1.0, 1e-12), 2.503615061787954),
    (1e-20, (1.5, 0.6, 8.0, 0.2), 1.0195627910977128),
    (2.0, (1.0, 5.0, 0.1, 1e-3), 221401.5923381111),
    (1.0, (0.0, 0.025, 0.2, 40.0), 0.12287800497308696),
    # (a density level for a long way, that then falls off)
    (2.5, (1.0, 0.1, 100.0, 1e-12), 0.11927523147727821),
    (2.5, (1.0, 0.1, 50.0, 1e-12), 0.1273887598174647),
]


@pytest.mark.parametrize("x, params, expected", _LIVES)
def test_a_mean_residual_life_without_a_quadrature(
    monkeypatch, x, params, expected
):
    def refused(*args, **kwargs):
        raise AssertionError("a quadrature")

    monkeypatch.setattr("scipy.integrate.quad", refused)
    got = GeneralizedF.mrl(x, *params)
    np.testing.assert_allclose(got, expected, rtol=2e-14)


@pytest.mark.parametrize("x", [1e-3, 7.0, 30.0, 90.0])
def test_next_to_p_0_it_is_the_lognormals(x):
    # Q = 0 and P = 1e-40: shapes of 1e40
    z = (np.log(x) - 2.0) / 0.4
    expected = np.exp(2.08) * ndtr(0.4 - z) / ndtr(-z) - x
    got = GeneralizedF.mrl(x, 2.0, 0.4, 0.0, 1e-40)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_the_edges():
    params = (1.5, 0.6, 0.5, 1.0)
    mean = GeneralizedF.mean(*params)
    got = GeneralizedF.mrl([-2.0, 0.0, 1e-300, np.nan], *params)
    np.testing.assert_allclose(got, [mean + 2.0, mean, mean, np.nan])
    # an infinite mean, and one next to it
    assert GeneralizedF.mrl(3.0, 2.0, 0.3, 0.2, 40.0) == np.inf
    # (the log-logistic, Q = 0 and P = 1, of shape 1 / 0.999)
    np.testing.assert_allclose(
        GeneralizedF.mrl(4.0, 1.0, 0.999 * np.sqrt(2.0), 0.0, 1.0),
        sp.LogLogistic.mrl(4.0, np.e, 1.0 / 0.999),
        rtol=1e-10,
    )


def test_wald_bounds_take_no_quadrature(monkeypatch):
    x = GeneralizedF.random(150, 2.0, 0.5, 0.5, 1.0, random_state=1)
    model = GeneralizedF.fit(x)

    def refused(*args, **kwargs):
        raise AssertionError("a quadrature")

    monkeypatch.setattr("scipy.integrate.quad", refused)
    # the ends the quadrature gave
    np.testing.assert_allclose(
        model.mrl_cb([6.799, 15.623]),
        [[3.1885584859, 5.0062352525], [2.4022032204, 8.9019442338]],
        rtol=1e-8,
    )
