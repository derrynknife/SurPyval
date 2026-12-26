"""Accelerated life fits whose life is a line in the stress, under a law of the
log age: whether the fit is the maximum, against searches of a likelihood
written here."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as sp
from surpyval.life_models import GeneralLinear, Linear
from surpyval.univariate.regression.accelerated_life import _linear_life
from surpyval.utils.no_maximum import estimates_only

LAWS = {
    "Weibull": stats.gumbel_l,
    "Exponential": stats.gumbel_l,
    "LogNormal": stats.norm,
}


def _log_lik(name, x, Z, c, b, lives):
    """``b`` one over the spread of the log age, ``lives`` at the lowest and
    the highest stress."""
    w = (Z - Z.min()) / (Z.max() - Z.min())
    life = lives[0] + w * (lives[1] - lives[0])
    if np.any(life <= 0):
        return -np.inf
    law, z = LAWS[name], b * (np.log(x) - np.log(life))
    with np.errstate(all="ignore"):
        exact = law.logpdf(z) + np.log(b / x)
        other = np.where(c == 1, law.logsf(z), law.logcdf(z))
        out = float(np.sum(np.where(c == 0, exact, other)))
    return out if np.isfinite(out) else -np.inf


def _highest(name, x, Z, c, starts, rng):
    def nll(v):
        b = 1.0 if name == "Exponential" else np.exp(v[2])
        value = _log_lik(name, x, Z, c, b, np.exp(v[:2]))
        return -value if np.isfinite(value) else 1e10

    size = 2 if name == "Exponential" else 3
    middle = [np.log(x).mean()] * 2 + [0.0]
    return -min(
        minimize(
            nll,
            middle[:size] + 2 * rng.normal(size=size),
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 3000},
        ).fun
        for _ in range(starts)
    )


def _sample(rng, n):
    Z = rng.choice([1.0, 3.0, 4.0, 8.0], n)
    Z[:3] = 1.0, 4.0, 8.0
    x = np.exp(rng.normal(size=4) * 1.5)[
        np.searchsorted([1.0, 3.0, 4.0, 8.0], Z)
    ]
    x = (x * rng.weibull(1.5, n)).round(3) + 0.001
    c = np.zeros(n, int)
    if rng.random() < 0.5:
        c = rng.choice([0, 0, 0, 1, -1], n)
        c[:3] = 0
    return x, Z, c


@pytest.mark.parametrize("name", LAWS)
def test_the_ceiling_is_above_the_likelihood_over_the_whole_range(name):
    for seed in range(6):
        rng = np.random.default_rng([51, seed])
        x, Z, c = _sample(rng, 14)
        f = _linear_life.Line(f"{name}_", np.log(x), c, np.ones(14), Z)
        for low, high in ((0.0, 0.05), (0.2, 0.21), (0.3, 0.5), (1e-9, 1e-3)):
            for side in (0, 1):
                ends = np.array([low]), np.array([high])
                top, value, _ = f.over(np.array([side]), *ends)
                top, value = float(top[0]), float(value[0])
                assert top >= value - 1e-9
                for u in rng.uniform(low, high, 8):
                    t = 1 - u if side else u
                    b, *lives = _linear_life._point(f, t)
                    level = _log_lik(name, x, Z, c, b, lives) - f.constant
                    assert level <= top + 1e-9


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", LAWS)
def test_no_search_finds_more_than_a_proven_fit(name):
    proven = 0
    for seed in range(20):
        rng = np.random.default_rng([52, seed])
        x, Z, c = _sample(rng, int(rng.integers(8, 20)))
        try:
            model = sp.AcceleratedLife(getattr(sp, name), Linear).fit(
                x, Z, c=c
            )
        except ValueError:
            continue
        if model.maximum != "verified":
            continue
        proven += 1
        assert model.maximum_gap <= 1e-6
        best = _highest(name, x, Z, c, 6, rng)
        assert best <= -model._neg_ll + 2e-6, seed
    assert proven >= 12


def test_the_higher_of_two_peaks():
    # Exponential lives of mean 0.048, 33.34, 0.8 and 0.252 at four stresses:
    # a rising line and a falling one are both peaks, 31.7 apart
    x = np.repeat([0.048, 33.34, 0.8, 0.252], [2, 9, 3, 9])
    Z = np.repeat([1.0, 3.0, 4.0, 8.0], [2, 9, 3, 9])
    fitter = sp.AcceleratedLife(sp.Exponential, Linear)
    best = _highest("Exponential", x, Z, 0 * x, 20, np.random.default_rng(1))
    found = []
    for init in (None, [1.0, 60.0, -7.0], [1.0, 0.01, 0.5]):
        model = fitter.fit(x, Z, init=init)
        assert model.maximum == "verified"
        np.testing.assert_allclose(-model._neg_ll, best, atol=1e-5)
        found.append(model.params)
    np.testing.assert_allclose(found[1], found[0], rtol=1e-4)
    np.testing.assert_allclose(found[2], found[0], rtol=1e-4)


def test_what_is_covered():
    rng = np.random.default_rng(53)
    x, Z, c = _sample(rng, 40)
    one = sp.AcceleratedLife(sp.Weibull, GeneralLinear).fit(x, Z, c=c)
    line = sp.AcceleratedLife(sp.Weibull, Linear).fit(x, Z, c=c)
    assert one.maximum == line.maximum == "verified"
    np.testing.assert_allclose(one._neg_ll, line._neg_ll, atol=1e-6)
    # Several stresses, a parameter held, and late entry: nothing is claimed
    both = np.column_stack([Z, rng.random(40)])
    fits = [
        sp.AcceleratedLife(sp.Weibull, GeneralLinear).fit(x, both, c=c),
        sp.AcceleratedLife(sp.Weibull, Linear).fit(
            x, Z, c=c, fixed={"beta": 1.2}
        ),
        sp.AcceleratedLife(sp.Weibull, Linear).fit(x, Z, tl=x / 3),
    ]
    assert all(fit.maximum_gap is None for fit in fits)


def test_the_gap_has_the_weights_as_given():
    rng = np.random.default_rng(54)
    x, Z, _ = _sample(rng, 40)
    w = rng.uniform(50.0, 200.0, 40)
    model = sp.AcceleratedLife(sp.Weibull, Linear).fit(x, Z, w=w)
    assert model.maximum == "verified"
    np.testing.assert_allclose(model.maximum_gap, 1e-6 * w.mean())


def test_a_higher_peak_is_taken_quietly_and_by_the_refits_too():
    # The first search ends 1.3 lower, at a life that rises with the stress
    x = [11.47, 0.53, 1.05, 1.03, 1.3, 2.26, 11.12, 14.91, 17.49, 0.11]
    c = [0, 1, 0, 1, 1, 0, 0, 1, 0, 0]
    Z = np.array([1.0, 2, 2, 3, 3, 3, 3, 4, 4, 5])[:, None]
    for law in (sp.Weibull, sp.Exponential):
        fitter = sp.AcceleratedLife(law, Linear)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = fitter.fit(x, Z, c=c)
        assert model.maximum == "verified" and model.params[-1] < 0
        with estimates_only():
            again = fitter.fit(x, Z, c=c)
        np.testing.assert_allclose(again.params, model.params, rtol=1e-9)
