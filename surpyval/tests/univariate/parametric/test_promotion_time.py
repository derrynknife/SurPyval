"""``PromotionTime(F0)``: the one-sample promotion-time distribution,
``S(t) = exp(-theta F0(t))``, and the regression's ``distribution_at``."""

import json

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp

LAWS = {
    "Weibull": [10.0, 2.0],
    "Gamma": [2.0, 0.3],
    "LogNormal": [2.0, 0.8],
    "LogLogistic": [10.0, 2.0],
    "Rayleigh": [8.0],
    "InverseGaussian": [10.0, 12.0],
    "BirnbaumSaunders": [0.8, 10.0],
    "GeneralizedGamma": [2.0, 0.8, 0.5],
    "ExpoWeibull": [10.0, 2.0, 1.5],
}
THETA = 0.7


def _sample(name, seed=20261225, n=300, end=80.0):
    law = sp.PromotionTime(getattr(sp, name))
    x = law.random(n, *LAWS[name], THETA, random_state=seed)
    return law, np.minimum(x, end), (x > end).astype(int)


@pytest.mark.parametrize("name", LAWS)
def test_functions(name):
    base, p = getattr(sp, name), LAWS[name]
    model = sp.PromotionTime(base).from_params([*p, THETA])
    t = np.array([0.0, 0.5, 3.0, 12.0, 60.0, np.inf])
    H = THETA * base.ff(t, *p)
    np.testing.assert_allclose(model.Hf(t), H, rtol=1e-14)
    np.testing.assert_allclose(model.sf(t), np.exp(-H), rtol=1e-14)
    np.testing.assert_allclose(model.ff(t), -np.expm1(-H), rtol=1e-14)
    inside = t[1:-1]
    f = THETA * base.df(inside, *p) * np.exp(-H[1:-1])
    np.testing.assert_allclose(model.df(inside), f, rtol=1e-13)
    np.testing.assert_allclose(
        model.dist.log_df(inside, *model.params), np.log(f), rtol=1e-12
    )
    # the quantiles, and none past the share that fails
    fails = -np.expm1(-THETA)
    u = fails * np.array([0.01, 0.4, 0.9])
    np.testing.assert_allclose(model.ff(model.qf(u)), u, rtol=1e-9)
    np.testing.assert_allclose(
        model.dist.isf(1 - u, *model.params), model.qf(u), rtol=1e-9
    )
    assert np.all(np.isinf(model.qf([fails + 1e-9, 0.9, 1.0])))
    with pytest.warns(UserWarning, match="outside"):
        assert np.isnan(model.dist.qf(-0.1, *model.params))
    assert np.isinf(model.mean()) and np.isinf(model.moment(2))
    # saved and read back by name
    restored = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(restored.sf(t), model.sf(t))


def test_the_far_lower_tail_keeps_its_digits():
    # F0(1e-12) = 1e-36 for a shape of 3: 1 - exp(-H) would be 0
    law = sp.PromotionTime(sp.Weibull)
    np.testing.assert_allclose(
        law.log_ff(np.array([1e-12]), 1.0, 3.0, THETA),
        np.log(THETA) + 3 * np.log(1e-12),
        rtol=1e-13,
    )


@pytest.mark.parametrize("name", LAWS)
def test_fit_is_the_regressions_without_covariates(name):
    law, x, c = _sample(name)
    model = law.fit(x, c=c)
    none = np.zeros((x.size, 0))
    other = sp.PromotionTimeCure(getattr(sp, name)).fit(
        x, none, c=c, covariates={}
    )
    np.testing.assert_allclose(model.neg_ll(), other.neg_ll(), atol=1e-6)
    t = np.array([2.0, 10.0, 50.0])
    np.testing.assert_allclose(
        model.sf(t), other.sf(t, none[:3]), rtol=0, atol=1e-4
    )


def test_fit_is_the_maximum_of_an_independent_likelihood():
    law, x, c = _sample("Weibull")

    def neg_ll(v):
        alpha, beta, theta = np.exp(v)
        u = (x / alpha) ** beta
        f = np.log(theta * beta / x) + np.log(u) - u
        return -np.sum(np.where(c == 0, f, 0.0) + theta * np.expm1(-u))

    best = minimize(
        neg_ll,
        [2.0, 0.0, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000},
    )
    model = law.fit(x, c=c)
    np.testing.assert_allclose(model.neg_ll(), best.fun, atol=1e-8)
    np.testing.assert_allclose(model.params, np.exp(best.x), rtol=1e-5)


def test_no_other_laws_proof_is_taken_for_it():
    # On this sample an InverseGaussian has no maximum, which is a
    # statement about that law: its promotion-time form was refused with it
    law, x, c = _sample("InverseGaussian", seed=3, n=400)
    with pytest.raises(ValueError, match="infinite mean"):
        sp.InverseGaussian.fit(x, c=c)
    model = law.fit(x, c=c)
    np.testing.assert_allclose(model.theta, THETA, atol=0.2)


def test_it_is_not_the_limited_failure_curve():
    # The same F0, and a survival that levels off in both: another shape
    _, x, c = _sample("Weibull")
    model = sp.PromotionTime(sp.Weibull).fit(x, c=c)
    a, b, theta = model.params
    t = np.array([1e-6, 1e-5]) * a
    # early, the same shape and so a scale of its own ...
    share = -np.expm1(-theta)
    scale = a * (share / theta) ** (1 / b)
    np.testing.assert_allclose(
        model.ff(t), share * sp.Weibull.ff(t, scale, b), rtol=1e-6
    )
    # ... with which the late failures are not a Weibull's
    late = np.array([2.0]) * a
    left = (model.sf(late) - (1 - share)) / share
    assert abs(left / sp.Weibull.sf(late, scale, b) - 1) > 0.05


def test_an_exponential_f0_is_a_gompertz():
    with pytest.raises(ValueError, match="Gompertz"):
        sp.PromotionTime(sp.Exponential)
    rng = np.random.default_rng(20261225)
    z = rng.binomial(1, 0.5, 300).astype(float)
    k = rng.poisson(0.7 * np.exp(0.5 * z))
    life = np.array(
        [rng.exponential(10.0, j).min() if j else np.inf for j in k]
    )
    x, c = np.minimum(life, 60.0), (life > 60).astype(int)
    model = sp.ExponentialPromotionTimeCure.fit(x, z, c=c)
    at = model.distribution_at([1.0])
    assert at.dist is sp.Gompertz
    t = np.array([0.0, 1.0, 10.0, 100.0])
    np.testing.assert_allclose(at.sf(t), model.sf(t, [1.0]), rtol=1e-12)
    # and the one-sample fits are the same fit
    none = np.zeros((x.size, 0))
    one = sp.ExponentialPromotionTimeCure.fit(x, none, c=c, covariates={})
    gompertz = sp.Gompertz.fit(x, c=c)
    shape, rate = gompertz.params
    np.testing.assert_allclose(one.neg_ll(), gompertz.neg_ll(), atol=1e-7)
    np.testing.assert_allclose(one.params, [-shape, -rate / shape], rtol=1e-4)


def test_refusals():
    with pytest.raises(ValueError, match="takes the distribution F0"):
        sp.PromotionTime(sp.Normal)
    with pytest.raises(ValueError, match="takes the distribution F0"):
        sp.PromotionTime("Weibull")
    with pytest.raises(ValueError, match="takes the distribution F0"):
        sp.PromotionTime(sp.PromotionTime(sp.Weibull))
