"""Newton's method where the Fisher scoring of a regression on trials does
not converge (``surpyval.univariate.trial_newton``)."""

import numpy as np
import pytest

from surpyval import BinomialRegression, DiscreteTimeRegression


@pytest.mark.parametrize("link", ["cloglog", "probit"])
def test_rows_of_many_trials_beside_small_ones_are_fitted(link):
    """Data with a maximum on which Fisher scoring did not converge in 200
    steps: the slope there, from 50-digit chances, is 0."""
    mpmath = pytest.importorskip("mpmath")

    y = [400000, 3, 2, 0, 2, 4, 4, 1]
    m = [400000, 3, 4, 1, 2, 4, 4, 1]
    Z = np.array([2, 0, 0, 1, 1, 0, 1, 1, 1, 1, 2, 0, 1, 0, 2, 2.0])
    Z = Z.reshape(-1, 2)
    model = BinomialRegression.fit(y, m, Z, link=link)
    with mpmath.workdps(50):

        def ll(b):
            total = mpmath.mpf(0)
            for yi, mi, z in zip(y, m, Z):
                eta = b[0] + b[1] * z[0] + b[2] * z[1]
                if link == "probit":
                    p, q = mpmath.ncdf(eta), mpmath.ncdf(-eta)
                else:
                    q = mpmath.exp(-mpmath.exp(eta))
                    p = -mpmath.expm1(-mpmath.exp(eta))
                total += yi * mpmath.log(p) + (mi - yi) * mpmath.log(q)
            return total

        at = [mpmath.mpf(float(v)) for v in model.params]
        h = mpmath.mpf(10) ** -12
        for j in range(3):
            up, down = list(at), list(at)
            up[j] += h
            down[j] -= h
            assert abs((ll(up) - ll(down)) / (2 * h)) < 1e-6


def test_a_fit_that_fisher_scoring_does_not_reach():
    """Seven lives with a maximum on which Fisher scoring went to and fro
    for 200 steps, and the fit refused. The likelihood written out here, by
    another optimiser, finds nothing higher."""
    from scipy.optimize import minimize

    x, c = [4, 2, 1, 4, 4, 1, 4], [0, 1, 0, 0, 0, 1, 1]
    n, tl = [2, 2, 1, 1, 3, 2, 1], [0, 0, 0, 1, 3, 0, 0]
    Z = np.array([[2, 1], [1, 0], [1, 2], [1, 0], [1, 0], [1, 0], [1, 1]])
    model = DiscreteTimeRegression.fit(x, Z, c, n, tl)

    def neg_ll(b):
        # (counts 2 and 3 have no failure, and a hazard of 0)
        alpha, total = {1: b[0], 4: b[1]}, 0.0
        for xi, ci, ni, ti, z in zip(x, c, n, tl, Z):
            for k in range(ti + 1, xi + 1):
                if k in alpha:
                    s = np.exp(alpha[k] + z @ b[2:])
                    failed = k == xi and ci == 0
                    total += ni * (np.log(-np.expm1(-s)) if failed else -s)
        return -total

    assert model.neg_ll() == pytest.approx(neg_ll(model.params), abs=1e-10)
    with np.errstate(all="ignore"):
        for start in (np.zeros(4), model.params + 0.3):
            found = minimize(
                neg_ll,
                start,
                method="Nelder-Mead",
                options={
                    "maxiter": 20000,
                    "maxfev": 20000,
                    "xatol": 1e-9,
                    "fatol": 1e-12,
                },
            )
            assert found.fun >= model.neg_ll() - 1e-9


def test_a_search_that_stops_far_out_is_not_believed():
    """Rows of 100,000 and 3,000,000 demands beside single ones: Fisher
    scoring ran to a coefficient of 1.7e14, where its information is 0, and
    stopped there as converged. The two rows at 0 fix the chance there at
    100,000 in 3,100,000, all but exactly."""
    model = BinomialRegression.fit(
        [100_000, 0, 1, 0],
        [100_000, 3, 1, 3_000_000],
        [0, 1, 2, 0],
        link="cloglog",
    )
    assert model.maximum == "verified"
    assert model.params[1] == pytest.approx(1.99601, abs=1e-4)
    assert model.failure_probability(0.0) == pytest.approx(1 / 31, rel=1e-5)

    # and the coefficient from the other two rows alone, by its equation
    from scipy.optimize import brentq

    a = np.log(-np.log1p(-1 / 31))

    def slope(b):
        s1, s2 = np.exp(a + b), np.exp(a + 2 * b)
        return -3 * s1 + 2 * s2 / np.expm1(s2)

    assert model.params[1] == pytest.approx(brentq(slope, 0, 4), abs=1e-4)
