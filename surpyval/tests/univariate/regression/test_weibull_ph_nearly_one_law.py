"""WeibullPH of lifetimes nearly on one Weibull law.

Such lifetimes are likeliest at a shape of thousands, where the baseline's
cumulative hazard overflows and ``e^(beta'Z)`` underflows. Their product was
taken for infinite or no number, and the fits ended, unverified, at a shape of
some hundreds and up to 70 below the best in log-likelihood. WeibullAFT is the
same model with its coefficients on the age, and nothing in it overflows."""

import numpy as np
import pytest
from autograd import grad, hessian

import surpyval as sp


def _lifetimes(seed, spread):
    """Eleven items of two kinds that fail within about the share ``spread``
    of the age 3 or 5, four of them seen running before that."""
    r = np.random.default_rng([61, seed])
    z = np.array([0.0, 1.0] * 5 + [1.0])
    x = np.where(z == 1, 5.0, 3.0) * (1 + spread * r.normal(size=11))
    c = np.array([0] * 7 + [1] * 4)
    x = np.where(c == 1, x * r.uniform(0.5, 0.95, 11), x)
    return x, z[:, None], c


def _log_likelihood(x, Z, c, shape, log_scale, coefficient):
    """``log h`` of those that failed less ``H`` of all, in logs."""
    log_H = shape * (np.log(x) - log_scale) + coefficient * Z[:, 0]
    log_h = np.log(shape / x) + log_H
    return np.sum(np.where(c == 0, log_h, 0.0) - np.exp(log_H))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("spread", [1e-2, 1e-3, 1e-4, 1e-5])
def test_the_fit_is_that_of_the_accelerated_model(seed, spread):
    x, Z, c = _lifetimes(seed, spread)
    model = sp.WeibullPH.fit(x, Z, c=c)
    same = sp.WeibullAFT.fit(x, Z, c=c)
    assert model.maximum == same.maximum == "verified"
    alpha, beta, coefficient = model.params
    assert 0.3 / spread < beta < 3 / spread
    assert model.neg_ll() == pytest.approx(same.neg_ll(), abs=1e-6)
    np.testing.assert_allclose(
        [alpha, beta, coefficient / beta], same.params, rtol=1e-5
    )
    own = _log_likelihood(x, Z, c, beta, np.log(alpha), coefficient)
    assert -model.neg_ll() == pytest.approx(own, abs=1e-6)


@pytest.mark.parametrize("spread", [1e-3, 1e-5])
def test_its_predictions_are_those_of_the_accelerated_model(spread):
    x, Z, c = _lifetimes(1, spread)
    model = sp.WeibullPH.fit(x, Z, c=c)
    same = sp.WeibullAFT.fit(x, Z, c=c)
    for age, z in ((3.0, [[0.0]]), (5.0, [[1.0]])):
        t = age * (1 + spread * np.array([-3.0, -1.0, 0.0, 0.5]))
        for name in ("sf", "ff", "df", "hf", "Hf"):
            got, wanted = getattr(model, name)(t, z), getattr(same, name)(t, z)
            np.testing.assert_allclose(got, wanted, rtol=1e-3, err_msg=name)
        p = np.array([0.1, 0.5, 0.9])
        np.testing.assert_allclose(model.qf(p, z), same.qf(p, z), rtol=1e-7)
        drawn = model.random(50, z, random_state=1)[0]
        wanted = same.random(50, z, random_state=1)[0]
        np.testing.assert_allclose(drawn, wanted, rtol=1e-7)


@pytest.mark.parametrize("shape", [600.0, 5e3, 1e6])
def test_the_likelihood_and_its_slopes_are_finite(shape):
    # Each row by itself, so that none hides behind another: the baseline's
    # H0 is e^(shape / 2) and e^(-shape / 2), and running items far below
    x = np.array([5.0, 5.0 * (1 + 1 / shape), 3.0, 1.0, 0.5])
    Z = np.array([[0.5], [0.5], [-0.5], [0.5], [-0.5]])
    log_scale = np.log(15.0) / 2
    params = np.array([np.exp(log_scale), shape, -shape * np.log(5 / 3)])
    log_H = shape * (np.log(x) - log_scale) + Z[:, 0] * params[2]
    for k in range(len(x)):
        row = x[k : k + 1], Z[k : k + 1]

        def log_sf(p):
            return sp.WeibullPH.log_sf(*row, *p)[0]

        def log_df(p):
            return sp.WeibullPH.log_df(*row, *p)[0]

        H = np.exp(log_H[k])
        log_h = np.log(shape / x[k]) + log_H[k]
        assert log_sf(params) == pytest.approx(-H, rel=1e-6, abs=1e-300)
        assert log_df(params) == pytest.approx(log_h - H, rel=1e-6)
        slope = [-H * -shape / params[0], -H * np.log(x[k] / params[0])]
        np.testing.assert_allclose(
            grad(log_sf)(params), [*slope, -H * Z[k, 0]], rtol=1e-6
        )
        assert np.all(np.isfinite(hessian(log_sf)(params)))
        assert np.all(np.isfinite(hessian(log_df)(params)))


def test_ages_of_no_hazard_and_of_an_endless_one():
    # (an age of 0, where a shape below 1 has an infinite hazard, and none)
    Z = np.array([[1.0]] * 3)
    x = np.array([0.0, 1.0, np.inf])
    H = sp.WeibullPH.Hf(x, Z, 1.0, 0.5, 0.0)
    np.testing.assert_array_equal(H, [0.0, 1.0, np.inf])
    h = sp.WeibullPH.hf(x[:2], Z[:2], 1.0, 0.5, 0.0)
    assert h[0] == np.inf and h[1] == 0.5


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("spread", [1e-2, 1e-4, 1e-5])
def test_the_gumbel_is_the_weibull_on_the_log_of_the_age(seed, spread):
    x, Z, c = _lifetimes(seed, spread)
    weibull = sp.WeibullPH.fit(x, Z, c=c)
    model = sp.GumbelPH.fit(np.log(x), Z, c=c)
    assert model.maximum == "verified"
    mu, sigma, coefficient = model.params
    # (each is proven within 1e-6 of the best log-likelihood: up to 1.4e-3
    # standard errors, which are no more than the shape itself)
    np.testing.assert_allclose(
        [np.exp(mu), 1 / sigma, coefficient], weibull.params, rtol=1.5e-3
    )
    # (a density of log x is x times that of x)
    log_x = np.sum(np.log(x[c == 0]))
    assert -model.neg_ll() == pytest.approx(
        -weibull.neg_ll() + log_x, abs=1e-6
    )
    own = _log_likelihood(x, Z, c, 1 / sigma, mu, coefficient)
    assert -model.neg_ll() == pytest.approx(own + log_x, abs=1e-6)
    # and its predictions, at the parameters that are the same
    at = weibull.params
    same = (np.log(at[0]), 1 / at[1], at[2])
    t = 5.0 * (1 + spread * np.array([-2.0, 0.0, 0.5]))
    ones = np.ones((3, 1))
    np.testing.assert_allclose(
        sp.GumbelPH.sf(np.log(t), ones, *same),
        sp.WeibullPH.sf(t, ones, *at),
        rtol=1e-8,
    )
    drawn = sp.GumbelPH.random(50, [[1.0]], *same, random_state=1)[0]
    wanted = sp.WeibullPH.random(50, [[1.0]], *at, random_state=1)[0]
    np.testing.assert_allclose(drawn, np.log(wanted), rtol=1e-9)
