"""Mixtures of one-parameter families proven to be the most likely of all
(``_mixture_proof``)."""

import json

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric import _mixture_proof as proof
from surpyval.univariate.parametric._mixture_proof import (
    mixing_gains,
    prove_mixture,
)

_LAWS = {
    "Exponential": lambda r: stats.expon(scale=1.0 / r),
    "Rayleigh": lambda s: stats.rayleigh(scale=s),
    "Geometric": stats.geom,
    "Poisson": stats.poisson,
}
_TWO = {
    "Exponential": (1.0, 0.05),
    "Rayleigh": (1.0, 9.0),
    "Geometric": (0.5, 0.04),
    "Poisson": (2.0, 15.0),
}


def _sample(name, rng, censored):
    n = int(rng.integers(12, 60))
    first = rng.random(n) < rng.uniform(0.3, 0.7)
    draws = [
        _LAWS[name](p).rvs(n, random_state=rng).astype(float)
        for p in _TWO[name]
    ]
    x, c = np.where(first, *draws), np.zeros(n, dtype=int)
    if censored:
        u = rng.random(n)
        c[u < 0.15], c[u > 0.9] = 1, -1
    return surv.SurpyvalData(x, c=c)


def _rows(name, data, params):
    """The likelihood of each kind of row under each member."""
    law = _LAWS[name](np.atleast_1d(params)[:, None])
    of = law.pmf if name in ("Geometric", "Poisson") else law.pdf
    return np.hstack(
        [of(data.x_o), law.sf(data.x_r), law.cdf(data.x_l)]
    ), np.concatenate([data.n_o, data.n_r, data.n_l])


def _log_likelihood(name, data, w, params):
    rows, n = _rows(name, data, params)
    return float(np.log(w @ rows) @ n)


CASES = [
    (name, censored)
    for name in _LAWS
    for censored in (False, True)
    if not (name == "Poisson" and censored)
]


@pytest.mark.parametrize("name, censored", CASES)
def test_no_mixture_of_three_is_above_a_proven_one(name, censored):
    rng = np.random.default_rng(12)
    dist, proven = getattr(surv, name), 0
    into = {
        "Exponential": np.exp,
        "Rayleigh": np.exp,
        "Poisson": np.exp,
        "Geometric": lambda u: 1.0 / (1.0 + np.exp(-u)),
    }[name]
    for _ in range(150):
        data = _sample(name, rng, censored)
        found = prove_mixture(dist, data, [0.5, 0.5], _TWO[name])
        if found is None:
            continue
        proven += 1
        best = _log_likelihood(name, data, found.w, found.params)
        if proven > 6:
            continue

        def neg_ll(v):
            w = np.exp(v[:3] - np.logaddexp.reduce(v[:3]))
            value = -_log_likelihood(name, data, w, into(v[3:]))
            # (far out, where the test's own laws overflow)
            return value if np.isfinite(value) else 1e10

        for start in rng.normal(size=(2, 6)):
            start[3:] = 1.5 * start[3:] - (1.0 if name == "Geometric" else 0)
            with np.errstate(all="ignore"):
                other = minimize(neg_ll, start, method="BFGS")
            assert -other.fun <= best + found.short_by + 1e-9
    assert proven >= 6


@pytest.mark.parametrize("name, censored", CASES)
def test_d_is_bounded_on_cells(name, censored):
    rng = np.random.default_rng(3)
    data = _sample(name, rng, censored)
    rows = proof._rows_of(getattr(surv, name), data)
    u = np.asarray(rows.back(np.array(_TWO[name])), dtype=float)
    terms = proof._terms_of(rows, np.log([0.4, 0.6]), u)
    # (from the family's own likelihood)
    at = np.linspace(-4.0, 2.0, 25)
    likes, n = _rows(name, data, rows.to(at))
    fitted = np.array([0.4, 0.6]) @ _rows(name, data, _TWO[name])[0]
    np.testing.assert_allclose(
        terms.at(at)[0], (likes / fitted) @ n - n.sum(), rtol=1e-8, atol=1e-8
    )
    step = 1e-4
    ahead, here, behind = (terms.at(at + s) for s in (step, 0.0, -step))
    np.testing.assert_allclose(
        here[1], (ahead[0] - behind[0]) / (2 * step), rtol=1e-4, atol=1e-4
    )
    bent = (ahead[1] - behind[1]) / (2 * step)
    for half in (1e-3, 0.1, 0.5):
        most = terms.bend(at - half, at + half)
        assert np.all(bent <= most + 1e-4 * (1.0 + np.abs(bent)))


def test_a_fit_says_that_it_is_proven():
    x = [1, 1.2, 1.9, 2.5, 3, 40, 55, 90, 160]
    model = surv.MixtureModel(surv.Exponential, 2).fit(x)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= 1e-6
    data = surv.SurpyvalData(x)
    assert model.log_likelihood == pytest.approx(
        _log_likelihood("Exponential", data, model.w, model.params[:, 0])
    )
    again = surv.from_dict(json.loads(json.dumps(model.to_dict())))
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap
    # A Weibull's can shrink onto a failure
    model = surv.MixtureModel(surv.Weibull, 2).fit(x)
    assert model.maximum == "local maximum" and model.maximum_gap is None


def test_data_that_no_mixture_fits_better():
    even = surv.SurpyvalData(np.linspace(8.0, 12.0, 20))
    one = surv.Exponential.fit(even)
    assert mixing_gains(surv.Exponential, even, one.params[0]) is False
    assert prove_mixture(surv.Exponential, even, [0.5, 0.5], [0.1, 0.2]) is (
        None
    )
    spread = surv.SurpyvalData([0.1, 0.2, 0.2, 10, 40])
    one = surv.Exponential.fit(spread)
    assert mixing_gains(surv.Exponential, spread, one.params[0]) is True


def test_what_is_not_covered():
    late = surv.SurpyvalData([2.0, 3, 4, 9], tl=[1, 0, 0, 1])
    data = surv.SurpyvalData([2.0, 3, 4, 9])
    args = ([0.5, 0.5], [1.0, 0.1])
    assert prove_mixture(surv.Exponential, late, *args) is None
    assert prove_mixture(surv.Weibull, data, *args) is None
    assert mixing_gains(surv.Weibull, data, 1.0) is None
    assert prove_mixture(surv.Exponential, data, [1.0, 0.0], args[1]) is None
