"""The robust covariance of weighted fits with rows that entered late, against
the sandwich of likelihoods written out here.

A likelihood with a treatment of its own for a window can lose the counts of
the split rows, by which the covariance takes its slopes: the estimate stays
right and every bound has no width.
"""

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import hessian, jacobian
from autograd.scipy.stats import norm

import surpyval as sp


# log survival and log hazard at x
def weibull(x, a, b):
    return -((x / a) ** b), anp.log(b / a) + (b - 1) * anp.log(x / a)


def exponential(x, rate):
    return -rate * x, anp.log(rate) + 0 * x


def rayleigh(x, s):
    return -(x**2) / (2 * s**2), anp.log(x) - 2 * anp.log(s)


def gumbel(x, m, s):
    z = (x - m) / s
    return -anp.exp(z), z - anp.log(s)


def gompertz(x, a, b):
    return -b / a * (anp.exp(a * x) - 1), anp.log(b) + a * x


def normal(x, m, s):
    z = (x - m) / s
    alive = norm.logcdf(-z)
    return alive, norm.logpdf(z) - anp.log(s) - alive


def lognormal(x, m, s):
    alive, hazard = normal(anp.log(x), m, s)
    return alive, hazard - anp.log(x)


def logistic(x, m, s):
    z = (x - m) / s
    alive = -anp.log1p(anp.exp(z))
    return alive, z - anp.log(s) + alive


def loglogistic(x, a, b):
    alive, hazard = logistic(anp.log(x), anp.log(a), 1 / b)
    return alive, hazard - anp.log(x)


ONE_SAMPLE = {
    "Weibull": weibull,
    "Exponential": exponential,
    "Rayleigh": rayleigh,
    "Gumbel": gumbel,
    "Gompertz": gompertz,
    "Normal": normal,
    "LogNormal": lognormal,
    "Logistic": logistic,
    "LogLogistic": loglogistic,
}


def _with_covariates(kind, base, k):
    def law(x, Z, *p):
        e = anp.dot(Z, anp.array(p[k:]))
        if kind == "AFT":
            alive, hazard = base(x * anp.exp(e), *p[:k])
            return alive, hazard + e
        alive, hazard = base(x, *p[:k])
        if kind == "PH":
            return alive * anp.exp(e), hazard + e
        below = anp.exp(alive) + anp.exp(-e) * (1 - anp.exp(alive))
        return alive - anp.log(below), hazard - anp.log(below) - e

    return law


def _log_likelihoods(law, d):
    """Of each row, by differences of the log survival, to go far out."""
    c, late = d["c"], np.isfinite(d["tl"])
    alive, hazard = law(d["x"])
    entry = anp.where(late, law(np.where(late, d["tl"], d["x"]))[0], 0.0)
    until = law(d["xr"])[0]

    def failed(drop, of):
        return anp.log(-anp.expm1(anp.where(of, drop, -1.0)))

    since = alive - entry
    return anp.select(
        [c == 0, c == 1, c == -1, c == 2],
        [
            hazard + since,
            since,
            failed(since, c == -1),
            since + failed(until - alive, c == 2),
        ],
    )


def _data(far):
    rng = np.random.default_rng(12)
    n = 80
    tl = np.where(rng.random(n) < 0.5, rng.uniform(0.3, 1.5, n), -np.inf)
    start = np.where(np.isfinite(tl), tl, 0.0)
    x = (start**1.6 + 2.5 * rng.exponential(size=n)) ** (1 / 1.6)
    c = rng.choice([0, 1, -1, 2], n, p=[0.6, 0.2, 0.1, 0.1])
    xr = np.where(c == 2, x + 0.2, x)
    Z = 0.5 * rng.normal(size=(n, 2))
    if far:
        # the log survival to the entry is in the tens of thousands
        tl[-4:] = [14.0, 15.0, 16.0, 15.5]
        steps = 16 * np.array([0.5, 1.5, 1.0, 40.0])
        x[-4:] = xr[-4:] = (tl[-4:] ** 4 + steps) ** 0.25
        c[-4:] = [0, 0, 1, -1]
        Z[-4:] *= 0.1
    w = rng.uniform(0.5, 2.0, n)
    return dict(x=x, xr=xr, c=c, tl=tl, w=w, Z=Z)


def _check(fitter, law, d, **more):
    x = [
        [a, b] if kind == 2 else a
        for a, b, kind in zip(d["x"], d["xr"], d["c"])
    ]
    model = fitter.fit(x, c=d["c"], tl=d["tl"], w=d["w"], **more)
    params = np.asarray(model.params, dtype=float)
    w = d["w"] * len(x) / d["w"].sum()

    def of_rows(p):
        return _log_likelihoods(lambda t: law(t, *p), d)

    scores = jacobian(of_rows)(params)
    bread = np.linalg.inv(-hessian(lambda p: anp.sum(w * of_rows(p)))(params))
    sandwich = bread @ (scores.T * w**2) @ scores @ bread
    wide = np.sqrt(np.diag(sandwich))
    # the same likelihood: the fit is at its peak
    assert np.all(np.abs(bread @ (w @ scores)) < 1e-3 * wide)
    np.testing.assert_allclose(
        np.sqrt(np.diag(model.covariance())), wide, rtol=1e-4
    )


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("name", ONE_SAMPLE)
def test_of_one_sample(name, far):
    _check(getattr(sp, name), ONE_SAMPLE[name], _data(far))


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
@pytest.mark.parametrize("name, k", [("Weibull", 2), ("LogNormal", 2)])
def test_of_a_regression(name, k, kind, far):
    d = _data(far)
    law = _with_covariates(kind, ONE_SAMPLE[name], k)
    _check(
        getattr(sp, name + kind),
        lambda x, *p: law(x, d["Z"], *p),
        d,
        Z=d["Z"],
    )
