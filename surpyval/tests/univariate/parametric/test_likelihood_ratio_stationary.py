"""The checks a likelihood-ratio search's answer is held to (#1864,
#1891), each tested directly rather than through the witness probes that
back them up.

``_PsiBoundSearch.stationary`` with ``confirm=False`` is the Karush-
Kuhn-Tucker test alone: at a point of the region's boundary, the
gradient of the function is a non-negative multiple of the deviance's.
``walk_profile`` is the last resort of a side, the profile of the
function walked out from the farthest point known; where it finds a root
it solves the point of the region there, so that the root is settled and
checked as every answer is.

The region is a Normal sample's, over ``mu`` and ``sigma``, and the
function ``mu``, whose extreme over the region is the profile interval
of ``mu`` in closed form: ``ybar +- s sqrt(exp(c / n) - 1)``, reached at
``sigma**2 = s**2 + (mu - ybar)**2`` (Meeker and Escobar 1998 §8.3.2).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import chi2

from surpyval._likelihood_ratio import search
from surpyval.univariate.regression._likelihood_ratio import (
    LikelihoodRegion,
)

_Y = np.array([4.1, 5.3, 2.2, 6.8, 5.0, 3.9, 4.4, 7.1, 5.6, 4.8])
_N = len(_Y)
_MU, _S = float(_Y.mean()), float(_Y.std())
_CRIT = float(chi2.ppf(0.95, 1))
_HALF = _S * np.sqrt(np.expm1(_CRIT / _N))


def _neg_ll(theta):
    mu, s = theta
    return float(_N * np.log(s) + np.sum((_Y - mu) ** 2) / (2 * s * s))


def _search():
    region = LikelihoodRegion(
        _neg_ll,
        [_MU, _S],
        ["mu", "sigma"],
        [(None, None), (0, None)],
        set(),
        np.diag([_S**2 / _N, _S**2 / (2 * _N)]),
    )
    return search._PsiBoundSearch(
        region,
        lambda theta: float(theta[0]),
        [0, 1],
        _CRIT,
        (-search._FLOAT_MAX, search._FLOAT_MAX),
        [(None, None), (None, None)],
    )


def _on_boundary(s, mu):
    """The point of the region's boundary at ``mu`` with ``sigma`` above
    its profile's, in the search's coordinates (``log sigma``)."""
    low = np.log(np.sqrt(_S**2 + (mu - _MU) ** 2))

    def dev(v):
        return 2.0 * (_neg_ll([mu, np.exp(v)]) - s.nll_hat) - _CRIT

    return np.array([mu, brentq(dev, low, np.log(10 * _S), xtol=1e-14)])


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_the_extreme_is_a_kkt_point(direction):
    s = _search()
    mu = _MU + direction * _HALF
    x = np.array(
        [mu, s.free_coords[1].to_u(np.sqrt(_S**2 + _HALF**2))], dtype=float
    )
    assert s.dev_u(x) == pytest.approx(_CRIT, rel=1e-12)
    assert s.stationary(direction, x, confirm=False)
    # (and the probes beside it find nothing further out)
    assert s.stationary(direction, x)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
@pytest.mark.parametrize("share", [0.5, 0.9, 0.99])
def test_a_boundary_point_where_the_function_still_rises_is_not(
    direction, share
):
    # on the boundary, but above the profile's sigma: mu still rises (or
    # falls) along the boundary, so its gradient (1, 0) is not along the
    # deviance's, which has a sigma part. The KKT test alone must say so
    # (forcing it to pass makes this fail; the probes are not asked).
    s = _search()
    x = _on_boundary(s, _MU + direction * share * _HALF)
    assert s.dev_u(x) == pytest.approx(_CRIT, abs=1e-9)
    assert not s.stationary(direction, x, confirm=False)
    # (nor is it the other side's extreme: the gradient points away)
    assert not s.stationary(-direction, x, confirm=False)


def test_an_interior_point_is_not_a_kkt_point():
    # no constraint active, a function with a gradient: not stationary
    s = _search()
    x = np.array([_MU + 0.5 * _HALF, s.u_hat[1]])
    assert s.dev_u(x) < _CRIT - 1e-3
    assert not s.stationary(1.0, x, confirm=False)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_a_walk_root_is_settled_at_its_point_of_the_region(direction):
    # the profile walk's root, solved for its point of the region, which
    # is kept among the points known (so that it is checked as every
    # answer is), and the bound is that point's value, the closed form
    s = _search()
    s.run(False, False, [], None)
    before = len(s.known)
    value = s.walk_profile(direction)
    assert value == pytest.approx(_MU + direction * _HALF, rel=1e-9)
    assert len(s.known) == before + 1
    at, u = s.known[-1]
    assert at == value
    assert s.dev_u(u) <= _CRIT + search._LR_NOISE
    assert value not in s.unsettled


def test_an_unsettled_narrower_answer_is_checked_by_the_outer_search(
    monkeypatch,
):
    # The narrower region's search (``_narrower``) runs with its warnings
    # off; its answer is only a point of this region that the outer
    # search goes on from, settles and checks itself, so an inner search
    # that stopped short cannot end the outer one silently. Here the
    # inner search reports a point well inside the region, not
    # stationary, and says it did not converge: the outer bound is still
    # the region's extreme (the closed form), checked, or it warns.
    s = _search()
    s.run(False, False, [], None)
    start = _on_boundary(s, _MU + 0.5 * _HALF)
    s.settled_at = start
    bound = float(start[0])
    inner = np.array([_MU + 0.6 * _HALF, s.u_hat[1]])
    asked = []
    run = search._PsiBoundSearch.run

    def stopped_short(self, want_lower, want_upper, seeds, trace):
        if self.__dict__.get("_narrower_of") is None:
            return run(self, want_lower, want_upper, seeds, trace)
        asked.append(True)
        self.settled_at = None
        self.known = [(float(inner[0]), inner)]
        self.unsettled_sides.add(1.0)
        return np.nan, float(inner[0])

    monkeypatch.setattr(search._PsiBoundSearch, "run", stopped_short)
    value = s.stationary_side(1.0, bound)
    assert asked
    if 1.0 not in s.unsettled_sides:
        assert value == pytest.approx(_MU + _HALF, rel=1e-7)
    assert value >= bound


def test_a_least_squares_stopped_at_its_cap_checks_nothing(monkeypatch):
    # ``nnls`` raises RuntimeError at its iteration cap: the KKT test
    # then does not hold (the point is not shown stationary), and the
    # probes go on along the whole gradient; nothing raises, and the
    # public bound is the closed form or warns.
    from surpyval._likelihood_ratio.profile import profile_bounds

    def capped(A, b, **kw):
        raise RuntimeError("Maximum number of iterations reached.")

    monkeypatch.setattr(search, "nnls", capped)
    s = _search()
    x = np.array(
        [_MU + _HALF, s.free_coords[1].to_u(np.sqrt(_S**2 + _HALF**2))]
    )
    assert not s.stationary(1.0, x, confirm=False)
    assert s._witness(1.0, x) is None
    region = s.model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = profile_bounds(region, lambda th: float(th[0]), 0.05, "upper")
    warned = any("did not converge" in str(w.message) for w in caught)
    assert warned or got[0] == pytest.approx(_MU + _HALF, rel=1e-7)


@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("bound", ["two-sided", "upper"])
def test_an_interior_stationary_point_on_an_edge_is_checked(alpha_ci, bound):
    # An Exponential[offset]'s df(13) upper bound: the offset on its edge
    # (the first failure, x_min) and lambda inside the region at
    # 1/(13 - x_min), where df is at its maximum over lambda. The value
    # is exact, 1/(e (13 - x_min)), and the stationarity check must see
    # psi flat along lambda to the probes' resolution (its gradient is
    # 1e-8, an optimiser's tolerance), not warn that the search did not
    # converge (the review of #1895).
    from surpyval.tests._helpers import fresh_conformance_fit

    model = fresh_conformance_fit("Exponential[offset]")
    x_min = float(np.min(model.data["x"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cb = model.cb(
            [13.0], on="df", method="lr", alpha_ci=alpha_ci, bound=bound
        )
    upper = float(np.ravel(cb)[-1])
    edge = 1.0 / (np.e * (13.0 - x_min))
    # (the point at the edge has a deviance of 0.898: at 0.2 one-sided,
    # critical value 0.708, the region does not reach it)
    if search.critical_value(alpha_ci, bound) > 0.9:
        assert upper == pytest.approx(edge, rel=1e-9)
    else:
        assert upper < edge


class _Limit:
    """A stand-in for a limit of the family's likelihood (``LimitFit``):
    its own searches answer ``[nan, nan]`` and say whether their upper
    side settled."""

    def __init__(self, unsettled):
        from types import SimpleNamespace

        self.unsettled = unsettled
        self.__dict__["_lr_limit_function"] = lambda psi: psi
        # (as a ``LimitFit``: no better likelihood than the fit, settled)
        self.model = SimpleNamespace(_neg_ll=np.inf, shortfall=None)
        self.path = (0, 1.0)
        self.sides = ()

    def _free(self):
        return [0]

    def _lr_region(self, free, crit):
        return ()

    def _cb_lr_psi_bounds(self, *args, unsettled=None, **kwargs):
        if self.unsettled:
            unsettled.add(1.0)
        return [np.nan, np.nan]


def _widened(monkeypatch, members_unsettled, limit_unsettled, gain):
    """The Normal region's two-sided 95% bounds on ``mu`` through the
    public front door, ``profile_bounds``, with a limit of the likelihood
    that moves the upper bound out by ``gain``; the members' upper side
    unsettled or not, the limit's own search unsettled or not. Whether
    it warned."""
    from surpyval._likelihood_ratio.profile import profile_bounds

    s = _search()
    region = s.model
    limit = _Limit(limit_unsettled)
    monkeypatch.setattr(region, "_lr_limit_fits", lambda: [limit])

    def widen(found, crit, bound, theirs):
        theirs(limit, crit)
        out = np.array(found, dtype=float)
        out[0, 1] += gain
        return out

    monkeypatch.setattr(region, "_lr_widen", widen)
    members = region._cb_lr_psi_bounds

    def searched(*args, unsettled=None, **kwargs):
        out = members(*args, unsettled=unsettled, **kwargs)
        if members_unsettled:
            unsettled.add(1.0)
        return out

    monkeypatch.setattr(region, "_cb_lr_psi_bounds", searched)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        profile_bounds(
            region, lambda theta: float(theta[0]), 0.05, "two-sided"
        )
    return any("did not converge" in str(w.message) for w in caught)


def test_a_side_the_limit_moves_keeps_the_members_unsettled_flag(monkeypatch):
    # The members' search did not settle its upper side, and the limit
    # moved that side out by more than the probes' resolution: the
    # members may still reach further than the limit, so the side is
    # unsettled and the bound warns (``profile._widen``).
    assert _widened(monkeypatch, True, False, 0.5)


def test_a_side_the_limit_settles_is_settled(monkeypatch):
    # The members' unsettled answer ran out onto the limit's checked bound
    # (to the probes' resolution): the limit is the extreme, checked.
    assert not _widened(monkeypatch, True, False, 1e-12)


def test_a_side_the_limits_own_search_leaves_unsettled_warns(monkeypatch):
    assert _widened(monkeypatch, False, True, 0.5)
    assert not _widened(monkeypatch, False, False, 0.5)
