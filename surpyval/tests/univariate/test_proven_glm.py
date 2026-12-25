"""``BinomialRegression`` and ``DiscreteTimeRegression`` are "verified":
their log-likelihood is concave in the coefficients, for every link, so the
fit is proven to be its maximum to within 1e-6 (``utils.maximum_proof``),
and a fit that is not says "not proven".
"""

import numpy as np
import pytest

import surpyval as sp
from surpyval import BinomialRegression, DiscreteTimeRegression
from surpyval.univariate.trials_maximum import binomial_shortfall, is_proven
from surpyval.utils.maximum_proof import PROVEN_WITHIN

mp = pytest.importorskip("mpmath")

LINKS = ("logit", "probit", "cloglog")

#: The logs of the probabilities of a failure and of a success, to as many
#: digits as asked
LOGS = {
    "logit": (lambda e: -mp.log1p(mp.exp(-e)), lambda e: -mp.log1p(mp.exp(e))),
    "probit": (
        lambda e: mp.log(mp.erfc(-e / mp.sqrt(2)) / 2),
        lambda e: mp.log(mp.erfc(e / mp.sqrt(2)) / 2),
    ),
    "cloglog": (
        lambda e: mp.log(-mp.expm1(-mp.exp(e))),
        lambda e: -mp.exp(e),
    ),
}


def _sample(seed, link, trials):
    """Failures out of demands at two covariates, one a code."""
    rng = np.random.default_rng([20261225, 11, seed])
    n = int(rng.integers(12, 60))
    X = np.c_[np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)]
    eta = X @ np.array([-1.0, 0.5, 0.4])
    p = {
        "logit": lambda e: 1 / (1 + np.exp(-e)),
        "probit": lambda e: 0.5 * (1 + np.tanh(0.8 * e)),
        "cloglog": lambda e: -np.expm1(-np.exp(e)),
    }[link](eta)
    m = rng.integers(1, trials + 1, n)
    return rng.binomial(m, p).astype(float), m.astype(float), X


def _log_likelihood(y, m, X, link, b):
    failed, passed = LOGS[link]
    total = mp.mpf(0)
    for yi, mi, row in zip(y, m, X):
        eta = mp.fsum(mp.mpf(float(v)) * c for v, c in zip(row, b))
        total += mp.mpf(yi) * failed(eta) + mp.mpf(mi - yi) * passed(eta)
    return total


@pytest.mark.parametrize("trials", [1, 30])
@pytest.mark.parametrize("link", LINKS)
def test_no_second_search_finds_a_value_above_the_ceiling(link, trials):
    """Newton's method in 40 digits, from the fit and from 0."""
    y, m, X = _sample(0, link, trials)
    model = BinomialRegression.fit(y, m, X[:, 1:], link=link)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    with mp.workdps(40):

        def fun(*b):
            return _log_likelihood(y, m, X, link, b)

        reported = fun(*map(mp.mpf, map(float, model.params)))
        k = X.shape[1]
        b = [mp.mpf(0)] * k
        units = [[int(i == j) for j in range(k)] for i in range(k)]
        for _ in range(12):
            g = mp.matrix([mp.diff(fun, tuple(b), u) for u in units])
            H = mp.matrix(k, k)
            for i in range(k):
                for j in range(k):
                    order = tuple(np.add(units[i], units[j]).tolist())
                    H[i, j] = mp.diff(fun, tuple(b), order)
            step = mp.lu_solve(H, -g)
            b = [v + s for v, s in zip(b, step)]
        best = fun(*b)
        assert max(abs(v) for v in g) < 1e-15
        assert -1e-12 < best - reported <= model.maximum_gap


@pytest.mark.parametrize("link", LINKS)
def test_every_ordinary_fit_is_proven(link):
    for seed in range(20):
        y, m, X = _sample(seed, link, 20)
        model = BinomialRegression.fit(y, m, X[:, 1:], link=link)
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN


@pytest.mark.parametrize("link", LINKS)
def test_a_fit_stopped_short_is_not_proven(link):
    y, m, X = _sample(1, link, 20)
    model = BinomialRegression.fit(y, m, X[:, 1:], link=link)
    b = np.array(model._bs, dtype=float)
    gap = binomial_shortfall(y, m, model._X, link, b)
    assert gap == model.maximum_gap and is_proven(gap)
    b[0] += 0.01
    assert not is_proven(binomial_shortfall(y, m, model._X, link, b))


@pytest.mark.parametrize("link", ["logit", "cloglog"])
@pytest.mark.parametrize("baseline", ["free", "constant", "log"])
def test_a_discrete_time_fit_is_proven(baseline, link):
    rng = np.random.default_rng([20261225, 12])
    x = rng.geometric(0.2, 60)
    c = (x > 8).astype(int)
    z = rng.normal(size=60)
    model = DiscreteTimeRegression.fit(
        np.minimum(x, 8), z, c, link=link, baseline=baseline
    )
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    saved = sp.from_dict(model.to_dict())
    assert (saved.maximum, saved.maximum_gap) == (
        "verified",
        model.maximum_gap,
    )
