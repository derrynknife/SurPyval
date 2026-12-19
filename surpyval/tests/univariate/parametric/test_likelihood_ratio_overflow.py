"""A likelihood, its gradient, a function or a model's support computed in
Python floats raises ``OverflowError`` far out (``math.exp``, float
``**``: a joint model's ``sigma ** 2``), where numpy gives inf. The
likelihood-ratio searches read such a point as having no value there, as
a nan, on every path they evaluate it on, and never raise: a bound is
finite, an honest edge, or warned (the maintainer's rule, ``DECISIONS.md``
17 Dec 2026). #1879's CI run raised from a joint model's 95% bound on the
survival, through the probes of a settled answer (``settles``,
``stationary``, ``_witness``, ``_onto_boundary_along``).

The region is a Normal sample's, over ``mu`` and ``sigma``; each callable
raises at every point whose deviance is above ``trap`` times the critical
value, and the bound on ``mu + sigma`` is checked against the same
search with nothing raising.
"""

import collections
import math
import warnings

import numpy as np
import pytest
from scipy.stats import chi2

from surpyval._likelihood_ratio import search
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate.regression._likelihood_ratio import (
    LikelihoodRegion,
    RegionProblem,
)

_Y = np.array([4.1, 5.3, 2.2, 6.8, 5.0, 3.9, 4.4, 7.1, 5.6, 4.8])
_N = len(_Y)
_MU, _S = float(_Y.mean()), float(_Y.std())

#: The search's paths that evaluate the likelihood, the function, the
#: gradient or the support at points it probes.
_PATHS = (
    "settle",
    "settles",
    "stationary",
    "_witness",
    "_crawl",
    "_narrower",
    "_restore",
    "_onto_boundary_along",
    "extreme_far",
    "direct",
)


def _plain(theta):
    mu, s = theta
    return float(_N * np.log(s) + np.sum((_Y - mu) ** 2) / (2 * s * s))


_NLL_HAT = _plain([_MU, _S])


class _Trap:
    """Raises ``OverflowError`` (``math.exp`` of a large number) at
    every point whose deviance is above ``trap * crit``, counting each
    raise by what raised and the search's paths it was met on."""

    def __init__(self, trap, crit, monkeypatch=None):
        self.limit = trap * crit
        self.met = collections.Counter()
        self.stack = []
        if monkeypatch is not None:
            for name in _PATHS:
                f = getattr(search._PsiBoundSearch, name)

                def on(self_, *a, _f=f, _name=name, **k):
                    self.stack.append(_name)
                    try:
                        return _f(self_, *a, **k)
                    finally:
                        self.stack.pop()

                monkeypatch.setattr(search._PsiBoundSearch, name, on)

    def __call__(self, theta, what):
        if 2.0 * (_plain(theta) - _NLL_HAT) > self.limit:
            for path in set(self.stack):
                self.met[(what, path)] += 1
            self.met[(what, None)] += 1
            math.exp(1e3)

    def paths(self):
        return {path for _, path in self.met if path is not None}


def _region(trap, support=False):
    """The Normal sample's region with its likelihood, gradient and
    (``support``: ``mu <= 6``) support raising beyond ``trap``; the
    function ``mu + sigma``."""

    def neg_ll(theta):
        trap(theta, "nll")
        return _plain(theta)

    def neg_ll_grad(theta):
        trap(theta, "grad")
        mu, s = theta
        r = _Y - mu
        return np.array([-np.sum(r) / s**2, _N / s - np.sum(r**2) / s**3])

    def psi(theta):
        trap(theta, "psi")
        return float(theta[0] + theta[1])

    cls = LikelihoodRegion
    if support:

        class Problem(RegionProblem):
            def support(self):
                def on(theta):
                    trap(theta, "support")
                    return np.array([6.0 - theta[0]])

                return on

        class Region(LikelihoodRegion):
            _problem_class = Problem

        cls = Region
    region = cls(
        neg_ll,
        [_MU, _S],
        ["mu", "sigma"],
        [(None, None), (0, None)],
        set(),
        np.diag([_S**2 / _N, _S**2 / (2 * _N)]),
        neg_ll_grad=neg_ll_grad,
    )
    return region, psi


def _bounds(alpha, trap, support, monkeypatch=None):
    crit = float(chi2.ppf(1 - alpha, 1))
    t = _Trap(trap, crit, monkeypatch)
    region, psi = _region(t, support)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = profile_bounds(region, psi, alpha, "two-sided")
    return got, [w for w in caught if w.category is RuntimeWarning], t


@pytest.mark.parametrize("support", [False, True])
@pytest.mark.parametrize("alpha", [0.05, 1e-6])
def test_overflow_beyond_the_region_gives_the_same_bound(
    alpha, support, monkeypatch
):
    # raising just beyond the boundary, where the probes of a settled
    # answer step: the bound is the one found with nothing raising
    reference, _, _ = _bounds(alpha, np.inf, support)
    got, warned, trap = _bounds(alpha, 1.001, support, monkeypatch)
    assert not warned
    assert trap.met, "nothing raised: the test does not test the guard"
    np.testing.assert_allclose(got, reference, rtol=1e-7)


@pytest.mark.parametrize("support", [False, True])
@pytest.mark.parametrize("alpha", [0.05, 1e-6])
def test_overflow_everywhere_outside_the_region_never_raises(
    alpha, support, monkeypatch
):
    # raising at every point outside the region: the searches cannot see
    # past the boundary, so a bound is finite and either the one found
    # with nothing raising or warned
    reference, _, _ = _bounds(alpha, np.inf, support)
    got, warned, trap = _bounds(alpha, 1.0, support, monkeypatch)
    assert trap.met
    assert np.all(np.isfinite(got))
    if not warned:
        np.testing.assert_allclose(got, reference, rtol=1e-7)


def test_overflow_is_met_on_every_path_the_probes_take(monkeypatch):
    # the cases above, together, meet an overflow on each of the search's
    # paths that evaluate a point it probes, and on the likelihood, the
    # function and the support (the gradient is asked for only where the
    # likelihood is finite: ``nll_grad_u``; its guard is checked below;
    # ``settles`` checks a traced answer, which a region without a trace
    # does not have: it calls ``settle`` and ``stationary``, met here)
    met = set()
    paths = set()
    for alpha in (0.05, 1e-6):
        for trap in (1.0, 1.001):
            for support in (False, True):
                with monkeypatch.context() as m:
                    _, _, t = _bounds(alpha, trap, support, m)
                met |= {what for what, _ in t.met}
                paths |= t.paths()
    assert {"nll", "psi", "support"} <= met
    assert set(_PATHS) - {"settles"} <= paths


def test_the_likelihood_overflowing_is_nan_to_the_searches():
    t = _Trap(1.0, 1.0)
    region, _ = _region(t)
    far = np.array([_MU, 1e3 * _S])
    assert np.isnan(region._lr_neg_ll(far))
    assert np.isnan(region._lr_raw_neg_ll(far))
    assert region._lr_neg_ll(np.array([_MU, _S])) == pytest.approx(_NLL_HAT)


def test_the_gradient_overflowing_is_none_to_the_searches():
    t = _Trap(1.0, 1.0)
    region, _ = _region(t)
    coords, _ = region._lr_coords()
    far = np.array([_MU, 1e3 * _S])
    assert search.lr_gradient_in(region, far, [0, 1], coords) is None
    near = search.lr_gradient_in(region, np.array([_MU, _S]), [0, 1], coords)
    assert near is not None and np.all(np.isfinite(near))


def test_the_support_overflowing_is_off_it_to_the_searches():
    t = _Trap(1.0, 1.0)
    region, _ = _region(t, support=True)
    support = region._lr_support()
    far = support(np.array([_MU, 1e3 * _S]))
    assert far.shape == (1,) and np.isnan(far).all()
    assert support(np.array([_MU, _S]))[0] == pytest.approx(6.0 - _MU)


@pytest.mark.parametrize("alpha", [0.05, 1e-6])
def test_a_function_overflowing_inside_the_region_is_short_and_warned(alpha):
    # The function raises OverflowError on the outer half of the region
    # (deviance above half the critical value), the likelihood does not:
    # there the function has no value, so the bound is short of the
    # region's extreme and says so; it is never beyond it, as a value
    # read in place of the overflow (0, or any number) would make it.
    crit = float(chi2.ppf(1 - alpha, 1))

    def psi(theta):
        if 2.0 * (_plain(theta) - _NLL_HAT) > 0.5 * crit:
            math.exp(1e3)
        return float(theta[0] + theta[1])

    def region():
        return LikelihoodRegion(
            _plain,
            [_MU, _S],
            ["mu", "sigma"],
            [(None, None), (0, None)],
            set(),
            np.diag([_S**2 / _N, _S**2 / (2 * _N)]),
        )

    reference = profile_bounds(
        region(), lambda theta: float(theta[0] + theta[1]), alpha, "two-sided"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = profile_bounds(region(), psi, alpha, "two-sided")
    assert any("did not converge" in str(w.message) for w in caught)
    assert reference[0] * (1 - 1e-9) <= got[0] < got[1]
    assert got[1] <= reference[1] * (1 + 1e-9)
