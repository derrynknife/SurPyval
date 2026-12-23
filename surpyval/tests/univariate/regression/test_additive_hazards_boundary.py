"""An additive hazards fit whose maximum is on the boundary of its support
(the cumulative hazard 0 at an observation) ends at that maximum, in any
unit of time (#2043). It stopped wherever its derivative-free steps met the
boundary: 0.6 short in the log-likelihood on the conformance data in one
unit of time, and up to 15 on random data."""

import warnings

import numpy as np
import pytest
from autograd import jacobian
from scipy.optimize import minimize

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit, quietly
from surpyval.univariate.regression.additive_hazards import _boundary


def _data():
    data = fresh_conformance_fit("WeibullAH").data
    return (
        np.asarray(data.x, dtype=float),
        np.asarray(data.Z, dtype=float),
        np.asarray(data.c),
    )


@pytest.mark.parametrize("name", ["Gompertz", "Weibull", "LogNormal"])
def test_the_fit_does_not_depend_on_the_unit_of_time(name):
    x, Z, c = _data()
    row, found, median = Z[:1], [], []
    for unit in (1.0, 1 / 24, 365.0):
        with pytest.warns(UserWarning, match="boundary of the model's"):
            m = sp.AH(getattr(sp, name)).fit(x * unit, Z, c=c, center=True)
        assert m.maximum == "unverified"
        found.append(m.neg_ll() - np.sum(c == 0) * np.log(unit))
        median.append(float(np.ravel(m.qf(0.5, row))[0]) / unit)
    np.testing.assert_allclose(found, found[0], atol=1e-7, rtol=0)
    np.testing.assert_allclose(median, median[0], rtol=1e-4)


def _gompertz(x, Z, c):
    """The likelihood of ``h = r exp(s t) + b'(Z - mean)`` over
    ``(log r, s, b)`` and what must not be negative, written here."""
    centred = Z - Z.mean(axis=0)

    def parts(v):
        rate, shape = np.exp(v[0]), v[1]
        add = centred @ v[2:]
        h = rate * np.exp(shape * x) + add
        H = rate * np.expm1(shape * x) / shape + x * add
        return h, H

    def neg_ll(v):
        h, H = parts(v)
        if np.any(h[c == 0] <= 0):
            return 1e6
        return float(np.sum(H) - np.sum(np.log(h[c == 0])))

    return neg_ll, lambda v: np.concatenate(parts(v))


@pytest.mark.parametrize("seed", [None, 401])
def test_the_fit_is_the_maximum_on_the_boundary(seed):
    if seed is None:
        x, Z, c = _data()
    else:
        rng = np.random.default_rng(seed)
        Z = rng.uniform(0, 2, (60, 2))
        life = 10 * rng.weibull(2.0, 60) * np.exp(-Z @ [0.9, -0.6])
        x, c = np.round(life, 3) + 0.01, np.zeros(60, dtype=int)
    m = quietly(sp.AH(sp.Gompertz).fit, x, Z, c=c, center=True)
    neg_ll, inside = _gompertz(x, Z, c)
    # From several shapes, the covariates' effect at 0: inside the support
    best = np.inf
    for shape in (0.02, 0.1, 0.3, 0.6):
        rate = np.sum(c == 0) / np.sum(np.expm1(shape * x) / shape)
        res = minimize(
            neg_ll,
            np.array([np.log(rate), shape, *np.zeros(Z.shape[1])]),
            method="SLSQP",
            constraints={"type": "ineq", "fun": inside},
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if np.min(inside(res.x)) > -1e-8:
            best = min(best, res.fun)
    assert m.neg_ll() < best + 1e-4
    # and every observation is inside the support
    assert np.min(m.Hf(x, Z)) >= 0 and np.min(m.hf(x, Z)) >= 0


def test_a_fit_inside_the_support_never_comes_here(monkeypatch):
    def never(*args):
        raise AssertionError("not on the boundary")

    monkeypatch.setattr(
        "surpyval.univariate.regression.additive_hazards."
        "additive_hazards_fitter.along_the_limit",
        never,
    )
    rng = np.random.default_rng(1)
    Z = rng.binomial(1, 0.5, (100, 1)).astype(float)
    x = 10 * rng.weibull(2, 100) * np.exp(-0.5 * Z[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sp.WeibullAH.fit(x, Z).maximum == "verified"


@pytest.mark.parametrize("name", ["Weibull", "Gompertz", "Gamma", "LogNormal"])
def test_the_derivatives_of_the_limits(name):
    core = {"Weibull": [9.0, 1.7], "Gompertz": [0.1, 0.05]}.get(name)
    core = np.array(core or [2.0, 0.4])
    x = np.array([0.5, 3.0, 9.0, 20.0])
    dist = getattr(sp, name)
    for f in (dist.Hf, dist.hf):
        got = _boundary._in_the_parameters(f, x, core)
        want = np.asarray(jacobian(lambda b, f=f: f(x, *b))(core))
        np.testing.assert_allclose(got, want, rtol=1e-9)
