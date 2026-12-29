"""A Gamma fitted to censored lives that hardly differ (by 3 in 10,000 and
less), so with a shape of 1e7 and more.

Across ``alpha / beta`` its likelihood falls 1e7 times faster than along it.
The first search stops at the top, where the likelihood's last digits end,
with a gradient still too large to pass for one. The searches after it
stopped short, called that a success, and theirs was the answer: up to 0.8
below in log-likelihood, with a shape up to 40% off.
"""

import warnings
from types import SimpleNamespace

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import grad, hessian
from scipy.optimize import OptimizeResult, minimize
from scipy.special import gammainc, gammaincc

from surpyval import Gamma, Uniform
from surpyval.univariate.parametric.fitters.mle import (
    _verified_beside,
    _where_none_verified,
)
from surpyval.utils.no_maximum import PASSED_CHECKS


def _neg_ll(mean, log_shape, x, c):
    """From the mean and the shape: with ``d = x / mean - 1``, the log
    density is ``shape (log(1 + d) - d) + log(shape / 2 pi) / 2 - log x`` less
    Stirling's ``1 / (12 shape)``."""
    shape, d = np.exp(log_shape), (x - mean) / mean
    density = shape * (np.log1p(d) - d) - 1 / (12 * shape)
    density += 0.5 * np.log(shape / (2 * np.pi)) - np.log(x)
    z = shape * x / mean
    with np.errstate(divide="ignore"):
        below, above = np.log(gammainc(shape, z)), np.log(gammaincc(shape, z))
    return -np.sum(np.where(c == 0, density, np.where(c == 1, above, below)))


def _best(x, c):
    middle, spread = x.mean(), x.std()
    start = 2 * np.log(middle / spread)
    options = {"xatol": 1e-8, "fatol": 1e-12, "maxiter": 2000}
    return min(
        minimize(
            lambda u: _neg_ll(middle + spread * u[0], start + u[1], x, c),
            u0,
            method="Nelder-Mead",
            options=options,
        ).fun
        for u0 in ([0, 0], [0.3, -0.5], [-0.3, -0.5])
    )


def _sample(spread, seed):
    rng = np.random.default_rng([20261225, 12, seed])
    n, side = [10, 40][seed % 2], [-1, 1][seed // 2 % 2]
    x, c = 5 * (1 + spread * rng.standard_normal(n)), np.zeros(n, int)
    censored = rng.random(n) < 0.25
    c[censored] = side
    x[censored] *= 1 - 0.8 * side * spread * rng.random(censored.sum())
    return x, c


@pytest.mark.parametrize(
    "spread, seed",
    # (the fourth, fifth and last stopped 0.09, 0.01 and 0.4 short)
    [(1e-3, 2), (1e-3, 4), (3e-4, 2), (3e-4, 8), (3e-4, 10), (1e-4, 4)],
)
def test_the_best_point_is_returned(spread, seed):
    x, c = _sample(spread, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = Gamma.fit(x, c=c)
    alpha, beta = model.params
    found = _neg_ll(alpha / beta, np.log(alpha), x, c)
    assert found < _best(x, c) + 2e-6
    if spread >= 3e-4:
        assert model.maximum in PASSED_CHECKS
        assert not caught
    # (At 1e-4 the second derivatives of the censored rows, which are
    # differences, are rounding, and what is said of the maximum rests on
    # them.)


def test_a_weighted_uniform_has_its_ends_at_the_data():
    """Its best member is on an edge, where its Wald bound has nothing to be
    made of. The ends are the first and the last failure whatever the
    weights are, and are not searched for (#2523)."""
    x, w = np.linspace(1, 9, 12), np.linspace(0.5, 2, 12)
    model = Uniform.fit(x, w=w)
    np.testing.assert_array_equal(model.params, [1, 9])
    assert model.optimizer == "closed-form"


@pytest.mark.parametrize(
    "gain, limits, answer",
    [
        # As likely a limit, and a gain of no account or not
        (5e-6, {(0, 1.0): 100.0}, 0.0),
        (0.05, {(0, 1.0): 100.0}, 12.0),
        # A limit that is less likely, none on these data, and a family that
        # declares none: there can be a maximum, and the best point is nearer
        (5e-6, {(0, 1.0): 100.1}, 12.0),
        (5e-6, {}, 12.0),
        (5e-6, None, 12.0),
    ],
)
def test_the_first_success_is_left_unless_a_limit_is_as_likely(
    gain, limits, answer
):
    """On the way to a limit, as ``u`` grows, the best point is the furthest
    out, wherever that is."""

    def fun(u):
        return gain * anp.exp(-u[0]) + 100.0

    first, best = (
        OptimizeResult(x=np.array([u]), fun=float(fun([u])), success=ok)
        for u, ok in ((0.0, True), (12.0, False))
    )
    dist = SimpleNamespace(support=(0, np.inf))
    if limits is not None:
        dist._lr_limit_nlls = lambda neg_ll, params, data: limits
    same = {"inv_trans": lambda u: u, "const": lambda u: u, "fixed_idx": []}
    model = SimpleNamespace(
        dist=dist,
        hr=1.0,
        offset=False,
        lfp=False,
        zi=False,
        fitting_info=same,
        surv_data=SimpleNamespace(t=np.array([[0.0, np.inf]])),
    )
    derivatives = grad(fun), hessian(fun)
    found, method, verified = _where_none_verified(
        model,
        fun,
        derivatives,
        (best, "BFGS"),
        (first, "TNC"),
        (),
        np.ones(1),
        1.0,
    )
    assert found.x[0] == answer and not verified and found.success
    assert method == ("TNC" if answer == 0.0 else "BFGS")


# The step to the top itself
# --------------------------


def _beside(fun, x):
    x = np.asarray(x, dtype=float)
    res = OptimizeResult(x=x, fun=float(fun(x)), success=False)
    jac, hess = grad(fun), hessian(fun)
    return _verified_beside(fun, (jac, hess), res, (), np.ones(len(x)), 1.0)


def _valley(u):
    return 5e8 * (u[0] - u[1]) ** 2 + (u[0] + u[1] - 1.0) ** 2


def test_a_search_at_the_top_is_taken_to_it():
    off = np.array([0.5 + 1e-10, 0.5 - 1e-10])
    assert np.max(np.abs(grad(_valley)(off))) > 0.1
    found = _beside(_valley, off)
    np.testing.assert_allclose(found.x, 0.5, atol=1e-12)
    assert found.fun == _valley(found.x)


@pytest.mark.parametrize(
    "fun, x",
    [
        # some way from the top
        (_valley, [0.4, 0.4]),
        # towards a limit, which is not reached: a step is a whole unit
        (lambda u: anp.exp(-u[0]) + (u[1] - 1.0) ** 2, [3.0, 1.0]),
        (lambda u: anp.exp(-u[0]) + (u[1] - 1.0) ** 2, [12.0, 1.0]),
        # and a saddle
        (lambda u: u[0] ** 2 - u[1] ** 2, [1e-5, 1e-5]),
    ],
)
def test_no_other_point_is(fun, x):
    assert _beside(fun, x) is None
