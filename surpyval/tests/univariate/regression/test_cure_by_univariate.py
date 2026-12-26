"""Mixture-cure fits proven by what is proven of a distribution with a limited
share, and those whose best share is 1 (``distributional._by_univariate``)."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.regression.distributional import _by_univariate
from surpyval.utils.no_maximum import NoFiniteMaximumError


def _lives(seed, n=60, cured=0.35, follow_up=16.0):
    rng = np.random.default_rng(seed)
    Z = (rng.random(n) < 0.5).astype(float)
    t = rng.weibull(2.0, n) * 6 * np.exp(0.4 * Z)
    t = np.where(rng.random(n) < cured, np.inf, t)
    return np.minimum(t, follow_up), (t > follow_up).astype(int), Z[:, None]


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "LogLogistic", "Exponential", "Gamma"]
)
@pytest.mark.parametrize("censored", ["running", "any"])
def test_a_cure_model_without_covariates_is_the_limited_share(name, censored):
    if name == "Gamma" and censored == "any":
        pytest.skip("not proven")
    x, c, Z = _lives(3)
    if censored == "any":
        c = np.where((c == 0) & (np.arange(x.size) % 5 == 0), -1, c)
    dist = getattr(surv, name)
    plain = dist.fit(x, c=c, lfp=True)
    model = surv.MixtureCure(dist, covariates={}).fit(x, Z, c=c)
    assert plain.maximum == model.maximum == "verified"
    assert model.maximum_gap <= 1e-6
    np.testing.assert_allclose(
        model.params, [*plain.params, plain.lfp_p], rtol=1e-3
    )
    assert model.log_likelihood == pytest.approx(
        plain.log_likelihood, abs=2e-6
    )


def _bound(dist, covariates):
    """The fitter bound to its covariates, by a fit that it has."""
    x, c, Z = _lives(3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return surv.MixtureCure(dist, covariates=covariates).fit(x, Z, c=c)


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "Exponential", "Gamma"]
)
@pytest.mark.parametrize("follow_up", [40.0, 6.0])
def test_the_best_share_is_1(name, follow_up):
    dist = getattr(surv, name)
    life = {"LogNormal": "mu", "Gamma": "beta"}.get(
        name, dist.parameter_names[0]
    )
    bound = _bound(dist, {life: [0]}).model
    proven = 0
    for seed in range(8):
        x, c, Z = _lives(seed, 60, 0.0, follow_up)
        data = surv.SurpyvalData(x, c, group_and_sort=False)
        data.add_covariates(Z)
        k = len(dist.parameter_names)
        start = np.r_[dist.fit(x, c=c).params, 0.999, 0.0]
        found = _by_univariate.best_at_one(bound, data, {}, start)
        if found is None:
            continue
        proven += 1
        assert found.short_by <= 1e-6
        at_1 = np.insert(found.params, k, 1.0)
        with np.errstate(all="ignore"):
            top = -float(bound.neg_ll(data, *at_1))

        # No share below 1 is better, with the life at its best
        def neg_ll(u, x=x, data=data, found=found):
            params = found.params + u[:-1] * (1 + np.abs(found.params))
            share = 1.0 / (1.0 + np.exp(-u[-1]))
            with np.errstate(all="ignore"):
                value = float(bound.neg_ll(data, *np.insert(params, k, share)))
            return value if np.isfinite(value) else 1e10

        for logit in (0.5, 4.0):
            start = np.r_[np.zeros(k + 1), logit]
            other = minimize(neg_ll, start, method="Nelder-Mead")
            assert -other.fun <= top + found.short_by + 1e-9
        # The fit finds no maximum there, as its share stays below 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = surv.MixtureCure(dist, covariates={life: [0]}).fit(
                    x, Z, c=c
                )
            except NoFiniteMaximumError:
                continue
        assert model.maximum == "no finite maximum"
        assert -model._neg_ll <= top + 1e-6
    # Some are (a Weibull's follow-up in each group is open)
    assert proven or (name, follow_up) == ("Weibull", 6.0)


def test_nothing_is_said_of_a_share_that_can_be_below_1():
    x, c, Z = _lives(3)
    model = _bound(surv.Weibull, {"alpha": [0]})
    data = surv.SurpyvalData(x, c, group_and_sort=False)
    data.add_covariates(Z)
    found = _by_univariate.best_at_one(model.model, data, {}, model.params)
    assert found is None
    # Nor of one with covariates, whose coefficients would be infinite
    other = _bound(surv.Weibull, {"alpha": [0], "lfp_p": [0]})
    x, c, Z = _lives(1, 40, 0.0, 40.0)
    data = surv.SurpyvalData(x, c, group_and_sort=False)
    data.add_covariates(Z)
    assert (
        _by_univariate.best_at_one(other.model, data, {}, other.params) is None
    )
