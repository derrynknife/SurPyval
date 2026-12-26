"""A search that failed on a slope says nothing of what is ahead: the judge of
the searches goes on from there, and what it arrives at decides."""

import warnings

import numpy as np
import pytest
from autograd import numpy as anp
from scipy.optimize import OptimizeResult

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton as skeleton


def _beside_a_ridge(top):
    """A ridge, far less steep along ``x[0]`` than it is across, that
    ends in a maximum at ``top`` or, with none, rises towards a limit."""

    def fun(x):
        across = 1e6 * (x[1] - anp.tanh(x[0])) ** 2
        if top is None:
            return across + 40.0 / (1.0 + anp.exp(0.2 * x[0]))
        return across + 1e-2 * (x[0] - top) ** 2

    return fun


@pytest.mark.parametrize("top", [20.0, None])
def test_the_climb_follows_a_ridge(top):
    fun = _beside_a_ridge(top)
    start = np.array([1.0, 0.5])
    res = OptimizeResult(x=start, fun=float(fun(start)), success=False)
    far = skeleton._climbed(fun, res, lambda x: x[0] > 31.0)
    assert far.fun < res.fun
    if top is None:
        assert far.x[0] > 31.0
    else:
        assert far.x == pytest.approx([20.0, np.tanh(20.0)], abs=1e-3)
    # the search's own answer is left as it was
    assert res.x is start


def test_a_climb_that_cannot_rise_returns_what_it_was_given():
    fun = _beside_a_ridge(2.0)
    best = np.array([2.0, np.tanh(2.0)])
    res = OptimizeResult(x=best, fun=float(fun(best)), success=True)
    assert skeleton._climbed(fun, res, lambda x: False) is res


def test_further_out():
    before, after = np.array([-2.0, 1.0, 0.0]), np.array([-5.0, -3.0, 1.5])
    unit, log = np.array([1.0, 1.0, 0.5]), np.zeros(3, dtype=bool)
    # away from 0, in units: 3, back by 4, and 3 from 0
    assert skeleton._further_out(before, after, unit, log) == 3.0
    assert (
        skeleton._further_out(before[1:2], after[1:2], unit[1:2], log[:1]) == 0
    )
    # one of 600 units, which has gone on by half of itself
    large = np.array([-600.0]), np.array([-900.0]), unit[:1], log[:1]
    assert skeleton._further_out(*large) == pytest.approx(30.0)
    # one with one bound: in e-folds, either way
    out = skeleton._further_out(
        np.array([np.expm1(5.0)]), np.array([-4.0]), unit[:1], ~log[:1]
    )
    assert out == pytest.approx(9.0)


def test_a_climb_that_stalls_is_polished():
    """A spline fit to late entries: the search stopped 0.1 below the
    maximum, with the splines' coefficients at 1e-4, and the climb from
    there 0.0998 below it; it was "no finite maximum" in the first."""
    r = np.random.default_rng([20261226, 90, 2])
    n = int(r.integers(12, 50))
    z = r.integers(0, 2, n).astype(float)
    x = 10 * r.weibull(r.uniform(0.7, 3), n) * np.exp(-0.4 * z) + 0.01
    c = (r.uniform(0, 1, n) < 0.3).astype(int)
    Z = np.column_stack([z, r.normal(size=n)])
    tl = x * r.uniform(0.3, 0.95, n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.RoystonParmarPH.fit(x, Z, c=c, tl=tl)
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(64.6023923780242, abs=1e-6)
