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
from surpyval.univariate.parametric.fitters import gamma_proof
from surpyval.univariate.parametric.fitters.gamma_proof import (
    Lives,
    Rows,
    _evaluate,
    _root,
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
    # Out of work nothing is claimed
    assert regression_gap(data, lives, ll, 100) is None


@pytest.mark.parametrize("last", ["most", "few"])
def test_a_coefficient_held(last):
    """Held at a value it is a line through the coordinates where the
    likelihood is concave, and known in every row under the ceiling."""
    x, c, Z, _ = drawn(last, 10)
    model = sp.GammaAFT.fit(x, Z, c=c, fixed={"coef_1": 0.2})
    assert model.maximum == "verified"
    assert model.params[3] == 0.2
    shape, rate, b, _ = model.params
    best = np.sum(of_life(x, c, shape, rate * np.exp(Z @ [b, 0.2])))
    assert best == pytest.approx(-model.neg_ll(), abs=1e-7)

    def lower(p):
        rates = np.exp(p[1] + Z @ [p[2], 0.2])
        return -np.sum(of_life(x, c, np.exp(p[0]), rates))

    start = np.array([np.log(shape), np.log(rate), b])
    found = minimize(lower, start + 0.2, method="Nelder-Mead", tol=1e-10)
    assert -found.fun <= best + model.maximum_gap + 1e-8


# -- what a reader found ------------------------------------------------------


def least_bend(kind, k, first, last):
    """The size of the second derivative of a row's log-likelihood: the mean
    less the variance of a Gamma known to be in the row's range."""
    mp = pytest.importorskip("mpmath").mp
    ends = {
        "running": (first, mp.inf),
        "found failed": (0, first),
        "interval": (first, last),
    }[kind]
    chance, m1, m2 = (mp.gammainc(k + i, *ends) for i in range(3))
    mean = m1 / chance
    return mean - (m2 / chance - mean**2)


@pytest.mark.parametrize("kind", ["running", "found failed", "interval"])
def test_the_second_derivatives_near_a_point(kind, monkeypatch):
    """While no ``v`` moves by more than ``move`` the size of each row's
    second derivative is at least the one that the rise is worked out from,
    and that is close to it for a small ``move``."""
    mp = pytest.importorskip("mpmath").mp
    rng = np.random.default_rng([20261226, 11, len(kind)])
    lines, none = np.zeros((0, 2)), np.zeros(0)
    X, n = np.eye(2), np.ones(2)
    shares = []
    for i in range(40):
        k = np.exp(rng.uniform(np.log(0.1), np.log(60)))
        y = rng.normal(0, min(k**-0.5, 1.0), 2)
        width = np.exp(rng.uniform(-4, 0.5, 2))
        move = [1e-6, 1e-3, 0.03, 0.5][i % 4]
        monkeypatch.setattr(
            gamma_proof, "_far_enough", lambda *_: np.array([move])
        )
        empty = [none, none, lines]
        rows = {
            "running": [*empty, y, n, X, *empty, none, *empty],
            "found failed": [*empty, *empty, y, n, X, none, *empty],
            "interval": [*empty, *empty, *empty, y, y + width, n, X],
        }[kind]
        at = _evaluate(Rows(*rows), np.array([k]), np.zeros((1, 2)))
        for j in range(2):
            least = at.own[0, j, j]
            with mp.workdps(60):
                sizes = [
                    float(
                        least_bend(
                            kind,
                            mp.mpf(k),
                            k * mp.exp(mp.mpf(y[j]) + off),
                            k * mp.exp(mp.mpf(y[j] + width[j]) + off),
                        )
                    )
                    for off in (-move, 0, move)
                ]
            assert 0 <= least <= min(sizes)
            if move == 1e-6:
                shares.append(least / min(sizes))
    assert np.median(shares) > 0.999


@pytest.mark.parametrize("design", ["collinear", "one arm", "none known"])
def test_failures_that_do_not_span_the_coefficients(design):
    """The failures at known ages say nothing of one coefficient: the other
    rows have to bound it."""
    rng = np.random.default_rng([20261226, 12])
    size = 60
    arm = (np.arange(size) % 2).astype(float)
    Z = np.c_[arm, rng.normal(size=size)]
    x = rng.gamma(2.0, 5 * np.exp(0.4 * arm - 0.3 * Z[:, 1]))
    q = rng.uniform(2, 14, size)
    c = np.where(x > q, 1, np.where(rng.random(size) < 0.6, -1, 0))
    y = np.minimum(x, q)
    if design == "one arm":
        c[(arm == 1) & (c == 0)] = -1
    if design == "none known":
        y, c = q, np.where(x > q, 1, -1)
    if design == "collinear":
        Z[c == 0, 1] = 1 - 2 * Z[c == 0, 0]
    known = np.c_[np.ones(size), Z][c == 0]
    assert np.linalg.matrix_rank(known) < 3
    model = sp.GammaAFT.fit(y, Z, c=c)
    assert model.maximum == "verified"
    best = -model.neg_ll()

    def lower(p):
        value = np.sum(of_life(y, c, np.exp(p[0]), np.exp(p[1] + Z @ p[2:])))
        return -value if np.isfinite(value) else 1e10

    start = np.r_[np.log(model.params[:2]), model.params[2:]]
    for _ in range(4):
        begin = start + rng.normal(0, 0.5, 4)
        found = minimize(lower, begin, method="Nelder-Mead", tol=1e-9)
        assert -found.fun <= best + model.maximum_gap + 1e-8


def test_a_singular_matrix_is_not_told_apart_by_rounding():
    rng = np.random.default_rng([20261226, 13])
    for _ in range(50):
        a = rng.normal(size=20)
        X = np.c_[np.ones(20), a, 1 - 2 * a]
        assert _root((X.T * rng.gamma(1, 1, 20)) @ X) is None
        root = _root((X[:, :2].T * rng.gamma(1, 1, 20)) @ X[:, :2])
        assert root is not None
