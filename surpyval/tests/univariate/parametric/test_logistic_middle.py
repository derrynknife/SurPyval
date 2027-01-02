"""The derivatives of the logistic and log-logistic functions at an age that
is the middle of the law to the last digit (#2364).

autograd took the second derivative of ``softplus`` through an ``abs`` and a
``maximum``, whose kinks at 0 cancel in the value and not in the derivative:
the curvature of ``log_sf`` there was 0 and not 1/4."""

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import elementwise_grad, grad, hessian, make_jvp, make_vjp

import surpyval as sp
from surpyval.univariate.parametric import parametric
from surpyval.univariate.parametric.distributions._stable import softplus

Z = [0.0, -0.0, 1e-300, -1e-300, 1e-12, -1e-12, 1e-3, -1e-3, 1.0, -1.0]
Z += [5.0, -5.0, 40.0, -40.0, 700.0, -700.0, 800.0, -800.0]


def p(z):
    """The logistic function, without rounding to 1 minus itself."""
    e = np.exp(-np.abs(z))
    return np.where(np.asarray(z) > 0, 1.0, e) / (1.0 + e)


def test_the_value_is_the_formulas_to_the_last_bit():
    z = np.r_[Z, np.random.default_rng(2364).normal(size=2000) * 30]
    want = np.maximum(z, 0.0) + np.log1p(np.exp(-np.abs(z)))
    np.testing.assert_array_equal(softplus(z), want)
    assert softplus(0.0) == np.log(2.0)


def test_its_slope_is_what_it_was_to_the_last_bit():
    # The searches of a GeneralizedF near its limit turn on those bits
    def formula(z):
        return anp.maximum(z, 0.0) + anp.log1p(anp.exp(-anp.abs(z)))

    rng = np.random.default_rng(2364)
    z, g = np.r_[Z, rng.normal(size=5000) * 30], rng.normal(size=5000 + 18)
    np.testing.assert_array_equal(
        make_vjp(softplus)(z)[0](g), make_vjp(formula)(z)[0](g)
    )


def test_its_derivatives():
    z = np.array(Z)
    first = elementwise_grad(softplus)
    second = elementwise_grad(first)
    third = elementwise_grad(second)
    np.testing.assert_allclose(first(z), p(z), rtol=1e-14, atol=0)
    np.testing.assert_allclose(second(z), p(z) * p(-z), rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        third(z), p(z) * p(-z) * (p(-z) - p(z)), rtol=1e-12, atol=1e-16
    )
    assert second(0.0) == 0.25


def test_its_derivatives_in_forward_mode():
    # By which the bounds take their gradients, all times at once: without
    # the rule they went back to one pass for each
    z = np.array(Z)

    def slope(z):
        return make_jvp(softplus)(z)(np.ones(z.shape))[1]

    np.testing.assert_allclose(slope(z), p(z), rtol=1e-14, atol=0)
    np.testing.assert_allclose(
        make_jvp(slope)(z)(np.ones(z.shape))[1], p(z) * p(-z), rtol=1e-14
    )
    model = sp.LogLogistic.fit([1.0, 2.0, 3.0, 5.0, 8.0])
    parametric._REVERSE_ONLY.clear()
    for on in ("sf", "ff", "hf", "Hf", "df"):
        model.cb([1.0, 4.0], on=on)
    assert not parametric._REVERSE_ONLY


def _logistic(name, x, mu, sigma):
    """The exact gradient and second derivatives of each function in ``(mu,
    sigma)`` for ``z = (x - mu) / sigma``."""
    z = (x - mu) / sigma
    # In z: the first and second derivatives
    of = {
        "log_sf": (-p(z), -p(z) * p(-z)),
        "Hf": (p(z), p(z) * p(-z)),
        "log_ff": (p(-z), -p(z) * p(-z)),
        "log_df": (p(-z) - p(z), -2 * p(z) * p(-z)),
    }[name]
    d = np.array([-1.0, -z]) / sigma
    dd = np.array([[0.0, 1.0], [1.0, 2.0 * z]]) / sigma**2
    slope, curved = of[0] * d, of[1] * np.outer(d, d) + of[0] * dd
    if name == "log_df":
        slope = slope - np.array([0.0, 1.0]) / sigma
        curved = curved + np.diag([0.0, 1.0]) / sigma**2
    return slope, curved


NAMES = ["log_sf", "Hf", "log_ff", "log_df"]
AWAY = [0.0, 1e-9, -1e-9, 1e-3, -1e-3, 3.0, -3.0, 60.0, -60.0]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("away", AWAY)
def test_logistic(name, away):
    at = np.array([3.0, 0.75])
    x = 3.0 + away

    def f(theta):
        return anp.sum(getattr(sp.Logistic, name)(np.array([x]), *theta))

    slope, curved = _logistic(name, x, *at)
    np.testing.assert_allclose(grad(f)(at), slope, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(hessian(f)(at), curved, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("away", AWAY)
def test_loglogistic(name, away):
    # log T is logistic: mu = log(alpha), sigma = 1 / beta. Here in
    # (log(alpha), 1 / beta), so that the chain is the Logistic's; alpha = 1
    # is a middle that exp keeps to the last digit.
    at = np.array([0.0, 0.75])
    x = np.exp(away * 0.75)

    def f(theta):
        law = getattr(sp.LogLogistic, name)
        return anp.sum(law(np.array([x]), anp.exp(theta[0]), 1 / theta[1]))

    slope, curved = _logistic(name, np.log(x), *at)
    np.testing.assert_allclose(grad(f)(at), slope, rtol=1e-9, atol=1e-13)
    np.testing.assert_allclose(hessian(f)(at), curved, rtol=1e-9, atol=1e-13)


def test_a_fit_that_ends_with_its_middle_at_an_age():
    # alpha = 1.0, the age of two units: a real peak, which was called
    # "unverified" as the curvature there seemed to be below 0
    x, tl = [1, 1, 4, 6, 3], [0, 0, 2, 0, 0]
    Z = [[1, 0], [-1, 0], [1, 1], [-1, 1], [0, 1]]
    model = sp.PO(sp.LogLogistic).fit(x, Z, tl=tl, penalizer=0.0)
    assert model.maximum == "not proven"
    assert -model.neg_ll() == pytest.approx(-3.476683665751, abs=1e-9)
    np.testing.assert_allclose(
        model.params, [1.0, 8.52056875, -0.73064473, 12.33242798], rtol=1e-6
    )
