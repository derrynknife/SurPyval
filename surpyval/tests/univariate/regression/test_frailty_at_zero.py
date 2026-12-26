"""Groups that differ no more than chance: a frailty's ``theta`` is 0, the end
of its range, and the fit is the model without frailty. There is no Wald
interval on it (it was [0, 0] or [0, inf], with no warning), the others' take
it as known, and the likelihood-ratio one starts at 0."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval import CoxFrailty, CoxPH, WeibullFrailty, WeibullPH
from surpyval.univariate.regression.frailty import FrailtyFitter

FAMILIES = ["gamma", "lognormal", "inverse_gaussian", "positive_stable"]


def _data():
    # (the sample of ``test_frailty.py``'s own test at the boundary)
    rng = np.random.default_rng(2)
    z = rng.normal(size=300)
    x = 20 * (-np.log(rng.uniform(size=300)) / np.exp(0.8 * z)) ** (1 / 1.8)
    return x, z[:, None], np.repeat(np.arange(30), 10)


def _fit(fitter, maximum="not proven", **kwargs):
    x, Z, groups = _data()
    with pytest.warns(UserWarning, match="boundary 0.*method='lr'") as said:
        model = fitter.fit(x, Z, groups=groups, **kwargs)
    assert len(said) == 1
    assert model.theta == 0.0
    assert model.maximum == maximum
    return model


def _no_wald_on_theta(model):
    for m in (model, sp.from_dict(model.to_dict())):
        assert np.isnan(m.standard_errors()[-1])
        for bound, size in (("two-sided", 2), ("lower", 1), ("upper", 1)):
            with pytest.warns(RuntimeWarning, match="method='lr'") as said:
                out = m.param_cb("theta", bound=bound)
            assert len(said) == 1
            assert np.shape(out) == (size,) and np.isnan(out).all()
        assert "end of its range" in repr(m) and "theta = 0" in repr(m)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            row = m.summary().loc["frailty"].iloc[0]
        assert row["coef"] == 0.0 and row.iloc[2:].isna().all()


@pytest.mark.parametrize("family", FAMILIES)
def test_a_parametric_one_is_the_model_without(family):
    fitter = (
        WeibullFrailty
        if family == "gamma"
        else FrailtyFitter.create(sp.Weibull, family)
    )
    # (that no gamma frailty is better is proven)
    model = _fit(fitter, "verified" if family == "gamma" else "not proven")
    x, Z, _ = _data()
    without = WeibullPH.fit(x, Z)
    assert model.neg_ll() == pytest.approx(without.neg_ll(), abs=1e-7)
    assert model.standard_errors()[:-1] == pytest.approx(
        without.standard_errors(), rel=1e-4
    )
    assert set(model.frailties.values()) == {1.0}
    grid = np.array([5.0, 20.0, 40.0])
    z = np.zeros((3, 1))
    for name in ("sf", "ff", "df", "hf", "Hf"):
        want = getattr(without, name)(grid, z)
        assert getattr(model, name)(grid, z) == pytest.approx(want, rel=1e-4)
    _no_wald_on_theta(model)


@pytest.mark.parametrize(
    "family", ["gamma", "inverse_gaussian", "positive_stable"]
)
def test_a_cox_one_is_the_model_without(family):
    proven = "verified" if family == "gamma" else "not proven"
    model = _fit(CoxFrailty, proven, family=family)
    x, Z, _ = _data()
    without = CoxPH.fit(x, Z)
    assert model.standard_errors()[:-1] == pytest.approx(
        without.standard_errors(), rel=1e-4
    )
    _no_wald_on_theta(model)


def test_the_likelihood_ratio_interval_starts_at_0():
    model = _fit(WeibullFrailty, "verified")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = model.param_cb("theta", method="lr")
    assert low == 0.0
    # the marginal likelihood of a gamma frailty, written here
    x, Z, groups = _data()
    count = np.bincount(groups)

    def nll(p, theta):
        a, b, beta = np.exp(p[0]), np.exp(p[1]), p[2]
        eta = beta * Z[:, 0]
        H = np.bincount(groups, (x / a) ** b * np.exp(eta))
        ll = np.sum(np.log(b / a) + (b - 1) * np.log(x / a) + eta)
        for k, h in zip(count, H):
            ll += np.sum(np.log1p(theta * np.arange(k)))
            ll -= (k + 1 / theta) * np.log1p(theta * h)
        return -ll

    start = [*np.log(model.dist_params), model.beta[0]]
    tight = {"xatol": 1e-9, "fatol": 1e-10, "maxiter": 4000}
    held = minimize(
        nll, start, args=(high,), method="Nelder-Mead", options=tight
    )
    deviance = 2 * (held.fun - model.neg_ll())
    assert deviance == pytest.approx(chi2.ppf(0.95, 1), abs=1e-4)


def test_a_frailty_there_is_keeps_its_interval():
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(30), 6)
    u = rng.gamma(2.0, 0.5, 30)[groups]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = WeibullFrailty.fit(
            10 * (rng.exponential(size=180) / u) ** 0.5, groups=groups
        )
        low, high = model.param_cb("theta")
    assert 0 < low < model.theta < high < np.inf
    assert "end of its range" not in repr(model)


def test_a_theta_that_was_given_is_no_estimate():
    x, Z, groups = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = CoxFrailty.fit(x, Z, groups=groups, theta=0.0)
        assert np.isnan(model.param_cb("theta")).all()
    assert "end of its range" not in repr(model)
