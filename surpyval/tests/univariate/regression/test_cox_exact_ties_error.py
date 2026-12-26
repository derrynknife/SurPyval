"""The bound on the integration's error in ``CoxPH``'s exact ties, on which
"verified" rests (Theorem 10 of ``docs/proofs/semiparametric.rst``)."""

import warnings
from unittest import mock

import numpy as np
import pytest

from surpyval import CoxPH
from surpyval.univariate.regression.proportional_hazards import (
    cox_likelihood,
    cox_ph,
)

SCORES = [[1.0, 1.0], [0.01, 3.0], [1e-6, 1.0, 1e4], [0.2] * 8, [5.0] * 30]


def integrands(c, w):
    """The log of the integrand, and it times each death's quantity."""
    x = np.asarray(c) * np.exp(w)[:, None]
    g = np.sum(np.log(-np.expm1(-x)), axis=1) - np.exp(w) + w
    q = np.where(x < 700, x / np.expm1(np.minimum(x, 700.0)), 0.0)
    return g, q


@pytest.mark.parametrize("c", SCORES)
@pytest.mark.parametrize("step", [0.7, 1.1, 1.6, 2.4, 4.0])
def test_a_step_too_large_is_within_its_bound(c, step):
    fine = np.arange(-80, 8, 0.01)
    g, q = integrands(c, fine)
    whole = 0.01 * np.exp(g).sum()
    parts = 0.01 * np.exp(g) @ q
    share = cox_likelihood.trapezoid_error(len(c), step)
    worst = 0.0
    for start in np.linspace(0, step, 7)[:-1]:
        nodes = np.arange(-80 + start, 8, step)
        g, q = integrands(c, nodes)
        off = abs(step * np.exp(g).sum() - whole)
        off_parts = np.abs(step * np.exp(g) @ q - parts)
        worst = max(worst, off / whole, off_parts.max() / whole)
        # the means, with the ends cut off as well
        inside = slice(*(np.flatnonzero(g > g.max() - 6)[[0, -1]] + [-1, 2]))
        g, q, nodes = g[inside], q[inside], nodes[inside]
        weight = np.exp(g - g.max())
        bound = cox_likelihood._exact_mean_error(
            len(c), nodes, g, weight.sum()
        )
        mean = weight @ q / weight.sum()
        assert np.abs(mean - parts / whole).max() <= bound
    # (a step of 0.01 is right to rounding)
    assert worst <= share + 1e-13


def data():
    rng = np.random.default_rng(20270204)
    Z = rng.normal(size=(40, 2))
    x = np.ceil(5 * rng.exponential(np.exp(-Z @ [0.5, -0.5])))
    return x, Z


def test_a_step_too_large_is_not_proven():
    x, Z = data()
    fitted = CoxPH.fit(x, Z, tie_method="exact")
    assert fitted.maximum == "verified"
    with mock.patch.object(cox_likelihood, "_EXACT_NODES", 30):
        with pytest.warns(UserWarning):
            coarse = CoxPH.fit(x, Z, tie_method="exact")
        with mock.patch.object(cox_ph, "_slopes_allow", lambda p: np.inf):
            unasked = CoxPH.fit(x, Z, tie_method="exact")
    assert coarse.maximum != "verified"
    assert coarse.maximum_gap is None
    # only the bound says so
    assert unasked.maximum == "verified"


def test_the_bound_changes_no_number():
    x, Z = data()
    # (a column that is aliased, so that the slopes are of some of them)
    Z = np.c_[Z[:, 0], 2 * Z[:, 0], Z[:, 1]]
    asked = []

    def allow(p):
        asked.append(p)
        return np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = CoxPH.fit(x, Z, tie_method="exact")
        with mock.patch.object(cox_ph, "_slopes_allow", allow):
            free = CoxPH.fit(x, Z, tie_method="exact")
    assert asked == [2]
    assert fitted.maximum == "verified"
    assert fitted.maximum_gap == free.maximum_gap
    np.testing.assert_array_equal(fitted.beta, free.beta)
    np.testing.assert_array_equal(
        fitted.standard_errors(), free.standard_errors()
    )
