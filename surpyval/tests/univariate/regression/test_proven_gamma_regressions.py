"""Gamma regressions on censored lives proven to be the maximum: by planes
where the failures are at least half of the rows, and by the ceiling over the
shape (``parametric.fitters.gamma_proof``) where they are fewer. Against
likelihoods written by hand; seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest
from scipy import special
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric.fitters.gamma_proof import (
    Lives,
    regression_gap,
)
from surpyval.univariate.regression import Eyring, Power
from surpyval.utils.maximum_proof import PROVEN_WITHIN

SIZE = 80
#: The last age at which a unit can be looked at: most fail, or few do
LAST = {"most": 90.0, "some": 25.0, "few": 12.0}


def drawn(last, seed):
    """Lives, whose mean falls with the first covariate, some running and
    some found failed; and which failed at once."""
    rng = np.random.default_rng([20261226, 7, seed])
    Z = np.c_[rng.normal(size=SIZE), rng.integers(1, 4, SIZE)]
    x = rng.gamma(2.5, 10 * np.exp(-0.5 * Z[:, 0]) / Z[:, 1] ** 0.5)
    q = rng.uniform(4, LAST[last], SIZE)
    c = np.where(x > q, 1, 0)
    c[(rng.random(SIZE) < 0.2) & (c == 0)] = -1
    return np.minimum(x, q), c, Z, rng.random(SIZE) < 0.15


def of_life(x, c, shape, rate):
    """The log-likelihood of each unit, by scipy's incomplete gammas."""
    z = rate * x
    exact = shape * np.log(z) - z - np.log(x) - special.gammaln(shape)
    with np.errstate(divide="ignore"):
        after = np.log(special.gammaincc(shape, z))
        before = np.log(special.gammainc(shape, z))
    return np.where(c == 0, exact, np.where(c == 1, after, before))


def fits(name, x, c, Z, dead):
    """A fit, and the log-likelihood by hand of its model with the shape and
    the rest of the parameters in ``p`` (the log of the shape first)."""
    if name == "GammaAFT":
        model = sp.GammaAFT.fit(x, Z, c=c)
        X = np.c_[np.ones(SIZE), Z]
        start = [np.log(model.params[1]), *model.params[2:]]
    elif name == "Distributional":
        model = sp.GammaDistributional.fit(x, Z, c=c, covariates={"beta": [0]})
        X = np.c_[np.ones(SIZE), Z[:, 0]]
        start = [np.log(model.params[1]), model.params[2]]
    elif name == "ZeroInflated":
        c = np.where(c == -1, 0, c)
        x, c = np.where(dead, 0.0, x), np.where(dead, 0, c)
        model = sp.ZeroInflated(sp.Gamma).fit(x, Z[:, :1], c=c)
        X = np.c_[np.ones(SIZE), Z[:, 0]]
        _, rate, f0, by_life, by_share = model.params
        start = [np.log(rate), by_life, special.logit(f0), by_share]
    else:
        life = {"Power": Power, "Eyring": Eyring}[name]
        model = sp.AcceleratedLife(sp.Gamma, life).fit(x, Z[:, 1:], c=c)
        X = np.c_[np.ones(SIZE), np.log(Z[:, 1])]
        if name == "Eyring":
            X = np.c_[np.ones(SIZE), 1 / Z[:, 1]]
        # (from any rate: the search is of three parameters)
        start = [0.0, 0.0]

    def by_hand(p):
        shape, b = np.exp(p[0]), np.asarray(p[1:])
        eta = X @ b[: X.shape[1]]
        if name == "Eyring":
            eta = eta + np.log(Z[:, 1])
        with np.errstate(all="ignore"):
            if name != "ZeroInflated":
                return float(np.sum(of_life(x, c, shape, np.exp(eta))))
            share = X @ b[X.shape[1] :]
            terms = special.log_expit(np.where(dead, share, -share))
            lives = of_life(np.where(dead, 1.0, x), c, shape, np.exp(eta))
            return float(np.sum(terms + np.where(dead, 0.0, lives)))

    return model, by_hand, np.array([np.log(model.params[0]), *start])


NAMES = ["GammaAFT", "Distributional", "ZeroInflated", "Power", "Eyring"]


@pytest.mark.parametrize("last", LAST)
@pytest.mark.parametrize("name", NAMES)
def test_verified_and_no_search_finds_more(name, last):
    x, c, Z, dead = drawn(last, NAMES.index(name))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, by_hand, start = fits(name, x, c, Z, dead)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    best = -model.neg_ll()
    rng = np.random.default_rng([20261226, 8])
    highest = -np.inf
    for i in range(6):
        begin = start + (i > 0) * rng.normal(size=start.size)

        def lower(p):
            value = by_hand(p)
            return -value if np.isfinite(value) else 1e10

        found = minimize(
            lower,
            begin,
            method="Nelder-Mead",
            options=dict(maxiter=4000, xatol=1e-7, fatol=1e-10),
        )
        highest = max(highest, -found.fun)
    assert highest <= best + model.maximum_gap + 1e-8
    # (it is the same likelihood)
    assert highest == pytest.approx(best, abs=1e-5)


def test_the_proof_is_of_the_likelihood_that_was_fitted():
    x, c, Z, _ = drawn("few", 9)
    data = sp.SurpyvalData(x, c, group_and_sort=False)
    model = sp.GammaAFT.fit(x, Z, c=c)
    shape, rate, *coefs = model.params
    design = np.c_[np.ones(SIZE), Z]
    lives = Lives(shape, design, np.r_[np.log(rate / shape), coefs])
    ll = -model.neg_ll()
    assert regression_gap(data, lives, ll) == pytest.approx(
        model.maximum_gap, rel=1e-3
    )
    assert regression_gap(data, lives, ll + 1e-3) is None
    off = lives._replace(c=lives.c + [0, 0, 0.02])
    for at in (ll, float(np.sum(of_life(x, c, shape, np.exp(0))))):
        assert regression_gap(data, off, at) is None
    # Out of work, and with no failure at a known age, nothing is claimed
    assert regression_gap(data, lives, ll, 100) is None
    none = sp.SurpyvalData(x, np.where(c == 0, -1, c), group_and_sort=False)
    assert regression_gap(none, lives, ll) is None


@pytest.mark.parametrize("last, word", [("most", "verified"), ("few", None)])
def test_a_coefficient_held(last, word):
    """Held at a value it is a line through the coordinates where the
    likelihood is concave; with few failures nothing is proven of it."""
    x, c, Z, _ = drawn(last, 10)
    model = sp.GammaAFT.fit(x, Z, c=c, fixed={"coef_1": 0.2})
    assert model.maximum == (word or "not proven")
    assert (model.maximum_gap is None) == (word is None)
