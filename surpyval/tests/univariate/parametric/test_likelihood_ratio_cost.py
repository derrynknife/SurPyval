"""The cost of likelihood-ratio bounds (#519).

A Weibull's band at 20 times on 1000 units took 20 s. Each evaluation of
the likelihood went mostly on guards that cannot change its value on
data inside the support (``ParametricSearches._lr_lean_data``), and each time's
bound was searched for from the estimate and from the tips of the
parameters' walks. A two-parameter region's boundary is now traced once
(``ParametricSearches._lr_trace``) and each search starts from its most extreme
traced point; the answer is taken when it is at least as far out as
every traced point, and otherwise the searches run as before.
"""

import functools
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtri as z

import surpyval as sp
import surpyval.univariate.parametric._likelihood_ratio as likelihood_ratio
from surpyval._likelihood_ratio import search as search_module
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval.tests._helpers import neg_ll_at
from surpyval.tests.conformance.registry import CASE_BY_NAME
from surpyval.univariate.parametric._likelihood_ratio import ParametricSearches


@pytest.fixture(autouse=True)
def todays_searches_alone(monkeypatch):
    """What is tested here are the walks and the region's searches, which the
    quick search (``quick``) is asked before."""
    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_quick", False)


CRIT_95 = z(0.975) ** 2


def _fitted(name):
    case = CASE_BY_NAME[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
    model._ensure_surv_data()
    return model


@pytest.mark.parametrize(
    "fitter", ["Weibull", "LogNormal", "Gamma", "Gumbel", "ExpoWeibull"]
)
def test_the_lean_likelihood_is_the_full_one_to_the_bit(fitter):
    # Every kind of observation: failures, right, left and interval
    # censored, and truncated windows.
    rng = np.random.default_rng(1)
    x = 5 + 3 * rng.weibull(2.0, 60)
    c = rng.choice([0, 1, -1], 60)
    xi = np.column_stack([x[:10], x[:10] + 1.0])
    with warnings.catch_warnings():
        # (an ExpoWeibull's three parameters on 60 points)
        warnings.simplefilter("ignore")
        model = getattr(sp, fitter).fit(
            xl=np.r_[x[10:], xi[:, 0]],
            xr=np.r_[x[10:], xi[:, 1]],
            c=np.r_[c[10:], np.full(10, 2)],
            tl=np.r_[np.zeros(50), np.full(10, 1.0)],
        )
    model._ensure_surv_data()
    assert model._lr_searches()._lr_lean_data() is not None
    for _ in range(20):
        theta = np.asarray(model.params) * np.exp(
            0.2 * rng.normal(size=len(model.params))
        )
        assert model._lr_searches()._lr_raw_neg_ll(theta) == neg_ll_at(
            model, theta
        )


def _windows_weibull():
    # Interval-censored, left-truncated and right-truncated rows
    x = np.array([1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 9.5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(
            xl=x, xr=x + 1.0, c=np.full(8, 2), tl=0.5, tr=np.full(8, 15.0)
        )
    model._ensure_surv_data()
    return model


def test_602_windows_skip_the_guarded_functions(monkeypatch):
    # Interval and truncated windows went through the distribution's
    # wrapped ff and log_sf (``_array_inputs``, ``_support_guarded``):
    # a Weibull on six interval-censored units took 243 us an
    # evaluation, against 43 us on 1000 exact ones. The windows' data
    # part is kept and the functions are called unwrapped, as the
    # exact and censored terms are.
    model = _windows_weibull()
    lean = model._lr_searches()._lr_lean_data()
    assert lean is not None and lean[3] is not None and lean[4] is not None
    calls = []
    dist_type = type(model.dist)
    for name in ("ff", "log_sf", "log_ff"):
        wrapped = getattr(dist_type, name)

        @functools.wraps(wrapped)
        def counted(self, x, *params, wrapped=wrapped):
            calls.append(1)
            return wrapped(self, x, *params)

        monkeypatch.setattr(dist_type, name, counted)
    theta = np.asarray(model.params) * 1.01
    model._lr_searches()._lr_raw_neg_ll(theta)
    assert calls == []


@pytest.mark.parametrize(
    "scale",
    # Near the estimate; windows in the upper tail (F(l) > 1/2, from
    # log_sf); in the lower tail (F(r) below the smallest normal float,
    # from log_ff); and windows of no probability at all
    [1.0, 0.05, 1e3, 1e40],
)
def test_602_the_lean_windows_are_the_full_ones_to_the_bit(scale):
    model = _windows_weibull()
    alpha, beta = model.params
    for theta in ([alpha * scale, beta], [alpha * scale, 4.0 * beta]):
        theta = np.asarray(theta, dtype=float)
        lean = model._lr_searches()._lr_raw_neg_ll(theta)
        full = neg_ll_at(model, theta)
        assert lean == full or (np.isnan(lean) and np.isnan(full))


def test_a_support_set_by_the_parameters_takes_the_full_path():
    # The Uniform's support is its parameters: no lean likelihood.
    model = sp.Uniform.fit(np.array([1.0, 2.0, 3.5, 4.0, 6.0]))
    model._ensure_surv_data()
    assert model._lr_searches()._lr_lean_data() is None


def test_a_band_takes_fewer_evaluations(monkeypatch):
    # The registry's Weibull, ten times: 14,461 likelihood evaluations for
    # the band before, 5,968 with the traced region (and the parameters'
    # own walks, 2,675, as before).
    model = _fitted("Weibull")
    for name in model.parameter_names:
        model.param_cb(name, method="lr")
    calls = []
    raw = ParametricSearches._lr_raw_neg_ll

    def counted(self, theta):
        calls.append(1)
        return raw(self, theta)

    monkeypatch.setattr(ParametricSearches, "_lr_raw_neg_ll", counted)
    model.cb(np.linspace(2.0, 15.0, 10), method="lr")
    assert len(calls) < 8000


@pytest.mark.usefixtures("searched_for")
def test_a_likelihood_is_evaluated_once_per_point(monkeypatch):
    # The searches ask for the same point again (SLSQP's function and
    # gradient calls, a search's result checked after it): a quarter of
    # a band's likelihood evaluations, each O(n), were repeats. The
    # likelihoods are kept, so the band is the same to the bit.
    model = _fitted("Weibull")
    times = np.linspace(2.0, 15.0, 10)
    seen = []
    lean = likelihood_ratio._lean_neg_ll

    def recorded(dist, data, theta):
        seen.append(np.asarray(theta, dtype=float).tobytes())
        return lean(dist, data, theta)

    monkeypatch.setattr(likelihood_ratio, "_lean_neg_ll", recorded)
    band = model.cb(times, method="lr")
    assert len(seen) > 1000
    assert len(set(seen)) == len(seen)
    # The same band from a model that keeps no likelihoods

    class KeepsNothing(dict):
        def __setitem__(self, key, value):
            pass

    fresh = _fitted("Weibull")
    fresh._lr_searches().__dict__["_lr_nll_memo"] = (
        fresh.surv_data,
        KeepsNothing(),
    )
    np.testing.assert_array_equal(fresh.cb(times, method="lr"), band)


def test_a_bound_is_the_extreme_on_the_region_boundary():
    # The LogNormal's hazard at 0.5, far below its data: log hf there
    # falls steeply across the region, and the old search stopped where
    # the deviance was up to 1e-6 past crit, 4e-8 of the bound beyond the
    # region (and a search from a traced start, 1.2e-6). The bound is the
    # minimum of the hazard over the region's boundary, found here along
    # rays in the Wald metric.
    model = _fitted("LogNormal")
    lower = model.cb(np.array([0.5]), on="hf", method="lr")[0, 0]
    theta_hat = np.asarray(model.params, dtype=float)
    nll_hat = neg_ll_at(model, theta_hat)
    L = np.linalg.cholesky(np.asarray(model.hess_inv, dtype=float))

    def boundary(angle):
        d = L @ np.array([np.cos(angle), np.sin(angle)])

        def excess(r):
            nll = neg_ll_at(model, theta_hat + r * d)
            return 2.0 * (nll - nll_hat) - CRIT_95

        hi = 2.0
        while excess(hi) < 0:
            hi *= 2.0
        r = brentq(excess, 0.0, hi, xtol=1e-15, rtol=1e-15)
        return theta_hat + r * d

    def log_hf(angle):
        hf = model.dist.hf(np.array([0.5]), *boundary(angle))
        return float(np.log(hf[0]))

    angles = np.linspace(0.0, 2.0 * np.pi, 181)
    k = int(np.argmin([log_hf(a) for a in angles]))
    best = minimize_scalar(
        log_hf, bracket=(angles[k - 1], angles[k], angles[k + 1]), tol=1e-12
    )
    assert lower == pytest.approx(np.exp(best.fun), rel=1e-9, abs=0)


# ---------------------------------------------------------------------------
# #587: a band's times share what each search learns
# ---------------------------------------------------------------------------
ISSUE_587_X = [[1, 2], [2, 3], [3, 5], 4, [4, 6], [5, 8]]


def _evaluations(model, call, monkeypatch):
    """The likelihoods ``call(model)`` evaluates."""
    seen = []
    lean = likelihood_ratio._lean_neg_ll

    def counted(dist, data, theta):
        seen.append(1)
        return lean(dist, data, theta)

    with monkeypatch.context() as patch:
        patch.setattr(likelihood_ratio, "_lean_neg_ll", counted)
        call(model)
    return len(seen)


def _small_weibull():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Weibull.fit(ISSUE_587_X)


def test_587_a_band_time_takes_a_quarter_of_the_evaluations(monkeypatch):
    # A probability plot's band (the Weibull on six interval-censored
    # units of #477): each time's two sides took 854 likelihood
    # evaluations beyond those of the region, most of them in the check
    # beyond each answer, which SLSQP started at the answer and crawled
    # from to the target. It now starts beside the answer, the searches
    # run in the coordinates scaled by the Wald standard errors: 222 (a
    # time then started from its neighbour's answer, which #1771 removed,
    # so that a bound depends only on its own time).
    times = np.linspace(1.0, 12.0, 41)
    one = _evaluations(
        _small_weibull(), lambda m: m.cb(times[:1], method="lr"), monkeypatch
    )
    band = _evaluations(
        _small_weibull(), lambda m: m.cb(times, method="lr"), monkeypatch
    )
    per_time = (band - one) / (len(times) - 1)
    assert per_time < 400


@pytest.mark.usefixtures("searched_for")
def test_587_the_region_is_found_once_per_level(monkeypatch):
    # Every band, quantile and mean bound at a level searches the same
    # likelihood region; it was traced again for each call.
    model = _fitted("Weibull")
    traced = []
    trace = ParametricSearches._lr_trace

    def counted(self, *args):
        traced.append(1)
        return trace(self, *args)

    monkeypatch.setattr(ParametricSearches, "_lr_trace", counted)
    model.cb(np.array([4.0, 8.0]), method="lr")
    model.cb(np.array([13.0]), on="hf", method="lr")
    model.quantile_cb([0.1, 0.5], method="lr")
    model.mean_cb(method="lr")
    assert len(traced) == 1
    # Another level is another region
    model.cb(np.array([4.0]), method="lr", alpha_ci=0.1)
    assert len(traced) == 2


def test_587_a_band_is_each_time_alone():
    # Each time's search starts from its own region's points alone, never
    # from another time's answer (#1771), so each bound is the one the
    # time gives alone, bit for bit, whatever the order asked for.
    times = np.array([9.0, 2.0, 5.5])
    band = _small_weibull().cb(times, on="ff", method="lr")
    order = np.argsort(times)
    reordered = _small_weibull().cb(times[order], on="ff", method="lr")
    np.testing.assert_array_equal(band[order], reordered)
    for i, t in enumerate(times):
        alone = _small_weibull().cb(np.array([t]), on="ff", method="lr")
        np.testing.assert_array_equal(band[i], alone[0])


def test_587_a_band_bound_is_the_extreme_on_the_region_boundary():
    # The scaled search from the trace, on the small sample whose region
    # is far from an ellipse: each bound is the extreme of F over the
    # region's boundary, found here along rays in the Wald metric.
    model = _small_weibull()
    times = np.array([4.5, 6.25])
    band = model.cb(times, on="ff", method="lr")
    model._ensure_surv_data()
    theta_hat = np.asarray(model.params, dtype=float)
    nll_hat = neg_ll_at(model, theta_hat)
    log_hat = np.log(theta_hat)
    cov = np.asarray(model.hess_inv) / np.outer(theta_hat, theta_hat)
    L = np.linalg.cholesky(cov)

    def boundary(angle):
        d = L @ np.array([np.cos(angle), np.sin(angle)])

        def excess(r):
            nll = neg_ll_at(model, np.exp(log_hat + r * d))
            return 2.0 * (nll - nll_hat) - CRIT_95

        hi = 2.0
        while excess(hi) < 0:
            hi *= 2.0
        r = brentq(excess, 0.0, hi, xtol=1e-15, rtol=1e-15)
        return np.exp(log_hat + r * d)

    angles = np.linspace(0.0, 2.0 * np.pi, 181)
    for t, (lower, upper) in zip(times, band):

        def ff(angle, t=t):
            return float(model.dist.ff(np.array([t]), *boundary(angle))[0])

        for sign, bound in ((1.0, lower), (-1.0, upper)):
            values = [sign * ff(a) for a in angles]
            k = int(np.argmin(values))
            best = minimize_scalar(
                lambda a: sign * ff(a),
                bracket=(angles[k - 1], angles[k], angles[k + 1]),
                tol=1e-12,
            )
            assert bound == pytest.approx(sign * best.fun, rel=1e-9, abs=0)


# ---------------------------------------------------------------------------
# #609: an extreme found again is not checked again
# ---------------------------------------------------------------------------
def test_609_an_answer_found_again_is_not_checked_again(monkeypatch):
    # Each side's searches from the estimate, the walks' tips and the
    # edge valleys mostly end on one extreme, and each answer was checked
    # (a constrained search a hair beyond it, from two starts): two thirds
    # of a NegativeBinomial band's likelihood evaluations. An answer
    # within that hair of one that has checked out is the same extreme.
    model = _fitted("Weibull")
    free = [0, 1]
    region = model._lr_searches()._lr_region(free, CRIT_95)

    def psi(theta):
        return float(np.log(model.dist.sf(np.array([8.0]), *theta)[0]))

    search = search_module._PsiBoundSearch(
        model._lr_searches(), psi, free, CRIT_95, (-700.0, 700.0), region[0]
    )
    lower, _ = search.run(True, False, region[1], region[2])
    # (the answer, before it is taken onto the boundary along a ray)
    done = search.checked[-1.0]
    assert done == pytest.approx(lower, rel=1e-9, abs=0)
    at = next(u for p, u in search.reached if p == done)
    solves = []
    solve = search_module._PsiBoundSearch.solve

    def counted(self, *args, **kwargs):
        solves.append(1)
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(search_module._PsiBoundSearch, "solve", counted)
    assert search.checks_out(-1.0, at) == done
    assert solves == []
    # One further from it than the hair (the estimate) is checked
    assert search.checks_out(-1.0, search.u_hat) is None
    assert solves == [1]


def test_609_a_valley_at_its_limit_is_probed_once(monkeypatch):
    # A NegativeBinomial's r runs to infinity along a valley whose profile
    # deviance has reached its limit (the Poisson's) by the deepest point
    # of the walk: the slice through the point before it was searched as
    # well, a fifth of the registry's bounds' time (98 s, now 80 s), for
    # answers equal to 1e-14. An ExpoWeibull's valleys, still changing
    # there, are probed as before.
    model = _fitted("NegativeBinomial")
    faces = []
    extreme_far = search_module._PsiBoundSearch.extreme_far

    def counted(self, direction, start, level, *args, face=None, **kw):
        if face is not None:
            # (the side of the bound, and the parameter held)
            faces.append((direction, face[0]))
        return extreme_far(
            self, direction, start, level, *args, face=face, **kw
        )

    monkeypatch.setattr(search_module._PsiBoundSearch, "extreme_far", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = model.cb(5.0, method="lr")
    assert lo < model.sf(5.0) < hi
    assert faces
    # One slice a face and side of the bound, not two
    assert len(faces) == len(set(faces))


# ---------------------------------------------------------------------------
# Edge valleys: checks that stop once they find the region going further,
# and walks that share their steps across levels
# ---------------------------------------------------------------------------
def _weibull_sf8_search():
    model = _fitted("Weibull")
    free = [0, 1]
    region = model._lr_searches()._lr_region(free, CRIT_95)

    def psi(theta):
        return float(np.log(model.dist.sf(np.array([8.0]), *theta)[0]))

    search = search_module._PsiBoundSearch(
        model._lr_searches(), psi, free, CRIT_95, (-700.0, 700.0), region[0]
    )
    search.run(True, False, region[1], region[2])
    return model, search


def test_a_check_stops_where_the_region_goes_further(monkeypatch):
    # A check that an answer is the extreme solves for the least deviance
    # with psi a hair beyond it, from the estimate and from beside the
    # answer. Where the first start finds a point of the region there,
    # the answer is not the extreme, whatever the second finds: from
    # beside a slice's extreme far down a NegativeBinomial's valley the
    # second took 0.3 to 0.9 s, most of that band's time, for nothing.
    model, search = _weibull_sf8_search()
    at = next(u for p, u in search.reached if p == search.checked[-1.0])
    search.checked.clear()
    starts = []
    start = model._lr_searches()._lr_start

    def counted(x0, box):
        starts.append(1)
        return start(x0, box)

    monkeypatch.setattr(model._lr_searches(), "_lr_start", counted)
    # The extreme: both starts, neither inside the region
    assert search.checks_out(-1.0, at) is not None
    assert len(starts) == 2
    # The estimate is not: the first start finds the region beyond it
    starts.clear()
    assert search.checks_out(-1.0, search.u_hat) is None
    assert len(starts) == 1
    assert search.beyond is not None


def _profile_calls(model, call, monkeypatch):
    """The profile likelihoods ``call(model)`` solves, and its result."""
    calls = []
    profile = ParametricSearches._profile_neg_ll

    def counted(self, *args, **kwargs):
        calls.append(1)
        return profile(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ParametricSearches, "_profile_neg_ll", counted)
        out = call(model)
    return len(calls), out


@pytest.mark.usefixtures("searched_for")
def test_walks_at_two_levels_share_their_steps(monkeypatch):
    # A walk out to a parameter's bound takes the same steps at every
    # level, from the same path, until it brackets its crossing: the 99%
    # walks solved again every point the 95% walks had. Those are taken
    # as they were solved, so the 99% bounds are the ones a fresh model
    # gives, to the bit, from fewer profile likelihoods.
    def at_99(m):
        return m.param_cb("beta", alpha_ci=0.01, method="lr")

    fresh, alone = _profile_calls(_fitted("Weibull"), at_99, monkeypatch)
    model = _fitted("Weibull")
    model.param_cb("beta", method="lr")
    after, got = _profile_calls(model, at_99, monkeypatch)
    np.testing.assert_array_equal(got, alone)
    assert after < fresh


# ---------------------------------------------------------------------------
# The cost of each search at each level: guards for moving the searches
# behind one engine. The exact gradient once made the 95% bounds of a
# joint frailty model faster and its 99% ones three times slower, and no
# test saw it (the change was taken back out before 0.31). Each fixture
# below is searched at 99%, 95% and 80%, two-sided and one-sided, on a
# fresh fit (as a user's call is). The steps of each call's search, its
# profile solves (``_PROFILES``), are held within half as many again as
# recorded, level by level: tight enough to catch a search that takes
# three times as many steps. The likelihoods the calls ask for
# (``_BUDGETS``, recorded 2 Dec 2026) are held within half as many again
# over the nine levels together, not level by level (#1867): inside a
# profile solve, L-BFGS-B started at (or within rounding of) the
# minimum, which a continuation start often is, stops after 3
# likelihoods where its three-point gradient there rounds below gtol and
# after 9 to 63 where it does not, so the count of a solve follows the
# last bits of the likelihood (libm, BLAS, numpy's SIMD). The
# zero-inflated Exponential, whose f0 and rate are orthogonal, starts
# every f0 solve at the rate's minimum: its 80% upper bound asked for
# 574 likelihoods on x86-64 Linux and 981 on arm64 (the same 31 solves,
# the same bounds), and 717 to 1293 when about a tenth of the
# likelihoods were moved by one ulp; its profile solves did not change,
# nor did any fixture's, under six to ten such perturbations each. Over
# the nine levels (240 to 720 solves) the largest total was 1.25 times
# the smallest under the same perturbations (the zero-inflated fixture;
# at most 1.09 for the others), and every total on arm64 was within 1.29
# times its recorded sum. The work inside those likelihoods is held the
# same way, by counts and not by seconds, over the nine levels
# (``_WORK``): how many were evaluated on the full path rather than the
# lean one, whose zeros on a plain distribution catch the lean path lost
# (#519), and the rows of data their terms were evaluated on, which
# catch a likelihood doing more each call. The seconds the calls took
# were held within two and a half times their recorded values until
# #1701: that failed under load (xdist workers, a shared runner), and a
# test that depends on the machine's load is not deterministic. Not held
# by any count: the cost of one row, a formula grown dearer, which only
# a clock sees. Change a budget only with the search it measures, and
# with the before and after in the change.
# ---------------------------------------------------------------------------
_RNG = np.random.default_rng(3)
_X = np.round(10 * _RNG.weibull(2.0, 25), 3)
_C = (_X > 14).astype(int)
_X = np.minimum(_X, 14)
_Z = np.round(_RNG.normal(size=(40, 1)), 3)
_XR = np.round(np.exp(1 + 0.5 * _Z[:, 0]) * _RNG.weibull(1.5, 40), 3)
_Y = np.round(_RNG.normal(3.0, 2.0, 30), 3)

_LEVELS = [
    (alpha, bound)
    for alpha in (0.01, 0.05, 0.2)
    for bound in ("two-sided", "lower", "upper")
]


def _normal_region(gradient):
    """A ``LikelihoodRegion`` on the normal likelihood of ``_Y`` in its
    mean and standard deviation, with or without its exact gradient."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    n = _Y.size

    def neg_ll(theta):
        mu, s = theta
        return float(
            n * np.log(s)
            + np.sum((_Y - mu) ** 2) / (2 * s * s)
            + 0.5 * n * np.log(2 * np.pi)
        )

    def neg_ll_grad(theta):
        mu, s = theta
        return np.array(
            [-np.sum(_Y - mu) / s**2, n / s - np.sum((_Y - mu) ** 2) / s**3]
        )

    mu = _Y.mean()
    s = np.sqrt(np.mean((_Y - mu) ** 2))
    return LikelihoodRegion(
        neg_ll,
        [mu, s],
        ["mu", "sigma"],
        [(None, None), (0, None)],
        set(),
        np.diag([s * s / n, s * s / (2 * n)]),
        neg_ll_grad=neg_ll_grad if gradient else None,
    )


def _region_interval(region):
    from surpyval.univariate.regression._likelihood_ratio import (
        profile_bounds,
    )

    def call(alpha, bound):
        return [
            profile_bounds(region, name, alpha, bound)
            for name in ("mu", "sigma")
        ]

    return call


def _param_cb(model, names):
    def call(alpha, bound):
        return [
            model.param_cb(name, alpha_ci=alpha, bound=bound, method="lr")
            for name in names
        ]

    return call


#: Each fixture: what it covers, and a function giving a fresh fit's
#: call at ``(alpha, bound)``.
_FIXTURES = {
    # The plain parametric walk out along a profile (``_lr_param_side``)
    "weibull-param": lambda: _param_cb(sp.Weibull.fit(x=_X, c=_C), ["beta"]),
    # The plain parametric band: the extreme of sf over the region
    # (``_PsiBoundSearch``)
    "weibull-cb": lambda: functools.partial(
        _cb_at, sp.Weibull.fit(x=_X, c=_C)
    ),
    # A regression's searches (``LikelihoodRatioSearches._lr_param_side``)
    "weibull-ph-param": lambda: _param_cb(
        sp.WeibullPH.fit(x=_XR, Z=_Z), ["alpha", "beta", "coef_0"]
    ),
    # A likelihood given as a function, with and without its gradient
    "normal-region": lambda: _region_interval(_normal_region(False)),
    "normal-region-gradient": lambda: _region_interval(_normal_region(True)),
    # The searches over every fitted parameter of a zero-inflated model
    # (``ExtendedLikelihoodRatio``), the edge of f0 among them
    "exponential-zi-param": lambda: _param_cb(
        sp.Exponential.fit(x=np.r_[0.0, 0.0, _X], c=np.r_[0, 0, _C], zi=True),
        ["failure_rate", "f0"],
    ),
}


def _cb_at(model, alpha, bound):
    return [model.cb(8.0, alpha_ci=alpha, bound=bound, method="lr")]


#: The profile solves (``_profile_neg_ll``) each call made, in the order
#: of ``_LEVELS``, recorded on 17 Dec 2026 (#1867): the walks' steps,
#: their crossings' solves and the checks; the same on arm64 and under
#: last-bit perturbations of the likelihood.
_PROFILES = {
    "exponential-zi-param": [57, 29, 31, 60, 27, 25, 46, 31, 32],
    "normal-region": [59, 38, 39, 73, 31, 32, 56, 38, 37],
    "normal-region-gradient": [59, 38, 39, 73, 31, 32, 56, 38, 37],
    "weibull-cb": [71, 83, 83, 87, 75, 75, 61, 89, 89],
    "weibull-param": [38, 23, 22, 43, 19, 17, 30, 22, 23],
    "weibull-ph-param": [107, 69, 68, 128, 59, 56, 98, 66, 66],
}
#: The likelihoods and exact gradients each call asked for, in the
#: order of ``_LEVELS`` (99%, 95%, 80%; two-sided, lower, upper),
#: recorded on 2 Dec 2026 (held over the nine levels together);
#: the regions' (``normal-region``, ``normal-region-gradient``,
#: ``weibull-ph-param``) on 10 Dec 2026, when their parameters' sides
#: moved to the one side search, the profile walked out to its first
#: crossing (#1629): two to four times the likelihoods of the Wald
#: probes and region search they used before.
_BUDGETS = {
    "exponential-zi-param": [
        (1660, 0),
        (751, 0),
        (574, 0),
        (1342, 0),
        (676, 0),
        (538, 0),
        (1144, 0),
        (1018, 0),
        (655, 0),
    ],
    "normal-region": [
        (1077, 0),
        (720, 0),
        (756, 0),
        (1389, 0),
        (549, 0),
        (564, 0),
        (963, 0),
        (705, 0),
        (654, 0),
    ],
    "normal-region-gradient": [
        (713, 349),
        (483, 237),
        (499, 245),
        (921, 453),
        (365, 178),
        (377, 184),
        (629, 307),
        (445, 218),
        (443, 217),
    ],
    "weibull-cb": [
        (3712, 0),
        (4331, 0),
        (4344, 0),
        (4158, 0),
        (3552, 0),
        (3542, 0),
        (3140, 0),
        (3795, 0),
        (3805, 0),
    ],
    "weibull-param": [
        (1351, 0),
        (823, 0),
        (775, 0),
        (1384, 0),
        (595, 0),
        (637, 0),
        (1012, 0),
        (691, 0),
        (559, 0),
    ],
    "weibull-ph-param": [
        (6417, 0),
        (4023, 0),
        (4208, 0),
        (7357, 0),
        (3023, 0),
        (3238, 0),
        (5672, 0),
        (3488, 0),
        (3723, 0),
    ],
}
#: The work inside the likelihoods each call evaluated, in the order of
#: ``_LEVELS``, recorded on 11 Dec 2026 (#1701): ``(full, rows)``, the
#: likelihoods evaluated on the full path rather than the lean one
#: (``_lr_full_neg_ll``), and the rows of data their terms were evaluated
#: on (``_counted_call``), the band's function of the parameters among
#: them. A plain distribution's searches take the lean path only
#: (``_lr_lean_data``), so its zeros stay zeros: losing the lean path
#: made a Weibull band of 1000 units take 20 s (#519). A zero-inflated
#: model, a regression and a likelihood given as a function have no lean
#: path, so there ``full`` is the likelihoods not kept from before (a
#: partial guard on the memo, ``_lr_raw_neg_ll``). The rows hold the
#: work each likelihood does on either path: an extra term, data not
#: merged, a regression evaluating more rows a call. A likelihood given
#: as a function (the regions) is the test's own, with no rows counted.
_WORK = {
    "exponential-zi-param": [
        (1117, 25792),
        (592, 13717),
        (442, 10267),
        (985, 22756),
        (559, 12958),
        (427, 9922),
        (877, 20272),
        (760, 17581),
        (505, 11716),
    ],
    "normal-region": [
        (917, 0),
        (638, 0),
        (668, 0),
        (1232, 0),
        (485, 0),
        (494, 0),
        (848, 0),
        (605, 0),
        (572, 0),
    ],
    "normal-region-gradient": [
        (301, 0),
        (214, 0),
        (220, 0),
        (407, 0),
        (161, 0),
        (165, 0),
        (275, 0),
        (193, 0),
        (194, 0),
    ],
    "weibull-cb": [
        (0, 72321),
        (0, 84060),
        (0, 84381),
        (0, 81239),
        (0, 69967),
        (0, 70048),
        (0, 59499),
        (0, 76340),
        (0, 76565),
    ],
    "weibull-param": [
        (0, 27784),
        (0, 16951),
        (0, 15847),
        (0, 28934),
        (0, 12489),
        (0, 12581),
        (0, 20148),
        (0, 14766),
        (0, 12627),
    ],
    "weibull-ph-param": [
        (6163, 246520),
        (3982, 159280),
        (4015, 160600),
        (7059, 282360),
        (2997, 119880),
        (3090, 123600),
        (5358, 214320),
        (3442, 137680),
        (3577, 143080),
    ],
}


def _term_functions():
    """``(class, name)`` of every function a likelihood's terms are
    evaluated with on its full path: a distribution's guarded functions
    (``_support_guarded``) and a regression's hazard identities. The lean
    path takes its own from ``_unguarded``."""
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )
    from surpyval.univariate.regression._fit_skeleton import (
        HazardIdentitiesMixin,
    )

    def classes(cls):
        yield cls
        for sub in cls.__subclasses__():
            yield from classes(sub)

    seen = set()
    for cls in classes(ParametricFitter):
        for name, fn in vars(cls).items():
            if getattr(fn, "_support_guarded", False):
                seen.add((cls, name))
    terms = ("log_df", "log_sf", "log_ff", "df", "sf", "ff")
    for cls in classes(HazardIdentitiesMixin):
        seen.update((cls, name) for name in terms if name in vars(cls))
    return sorted(seen, key=lambda pair: (pair[0].__qualname__, pair[1]))


def _counted_call(make, alpha, bound, monkeypatch):
    """A fresh fit's call at ``(alpha, bound)`` and the work its searches
    asked for: the likelihoods and exact gradients (every request,
    whether or not it was kept from before), those evaluated on the full
    path rather than the lean one (``_lr_full_neg_ll``), and the rows of
    data their terms were evaluated on (the size of ``x`` in each call of
    a term function, ``_term_functions`` and the lean path's
    ``_unguarded``)."""
    import surpyval.univariate.parametric._likelihood_ratio as lean_module
    from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    asked = {"nll": 0, "grad": 0, "full": 0, "rows": 0, "profiles": 0}

    def counted(kind, fn):
        @functools.wraps(fn)
        def call(self, *args, **kwargs):
            asked[kind] += 1
            return fn(self, *args, **kwargs)

        return call

    def rows_of(fn):
        @functools.wraps(fn)
        def call(self, x, *args, **kwargs):
            asked["rows"] += int(np.size(x))
            return fn(self, x, *args, **kwargs)

        for flag in ("_support_guarded", "_inside"):
            if hasattr(fn, flag):
                setattr(call, flag, getattr(fn, flag))
        return call

    unguarded = lean_module._unguarded

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call = make()
        with monkeypatch.context() as patch:
            for owner, name, kind in (
                (LikelihoodRatioSearches, "_lr_raw_neg_ll", "nll"),
                (LikelihoodRatioSearches, "_lr_neg_ll_gradient", "grad"),
                (LikelihoodRegion, "_lr_neg_ll_gradient", "grad"),
                (LikelihoodRatioSearches, "_lr_full_neg_ll", "full"),
                (LikelihoodRatioSearches, "_profile_neg_ll", "profiles"),
            ):
                patch.setattr(owner, name, counted(kind, vars(owner)[name]))
            for owner, name in _term_functions():
                patch.setattr(owner, name, rows_of(vars(owner)[name]))
            patch.setattr(
                lean_module,
                "_unguarded",
                lambda dist, name: rows_of(unguarded(dist, name)),
            )
            out = call(alpha, bound)
    return out, asked


@pytest.mark.usefixtures("searched_for")
@pytest.mark.parametrize("fixture", sorted(_FIXTURES))
def test_each_level_searches_within_its_budget(fixture, monkeypatch):
    kinds = ("nll", "grad", "full", "rows")
    over, total = [], dict.fromkeys(kinds, 0)
    for level, (alpha, bound) in enumerate(_LEVELS):
        out, asked = _counted_call(
            _FIXTURES[fixture], alpha, bound, monkeypatch
        )
        assert np.isfinite(np.concatenate([np.ravel(v) for v in out])).all()
        recorded = _PROFILES[fixture][level]
        if asked["profiles"] > 1.5 * recorded:
            over.append(
                (alpha, bound, "profiles", asked["profiles"], recorded)
            )
        for kind in kinds:
            total[kind] += asked[kind]
    budget = [
        sum(column)
        for column in zip(
            *(b + w for b, w in zip(_BUDGETS[fixture], _WORK[fixture]))
        )
    ]
    for kind, recorded in zip(kinds, budget):
        if total[kind] > 1.5 * recorded:
            over.append(("every level", kind, total[kind], recorded))
    assert not over, f"more work than budgeted: {over}"


def test_the_budget_catches_a_lost_lean_path(monkeypatch):
    # The guard is tested itself: with the lean path gone (the cost of
    # #519), a plain Weibull's searches evaluate every likelihood on the
    # full path, past its budget of none.
    from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches

    monkeypatch.setattr(
        LikelihoodRatioSearches, "_lr_lean_data", lambda self: None
    )
    _, asked = _counted_call(
        _FIXTURES["weibull-param"], 0.05, "two-sided", monkeypatch
    )
    level = _LEVELS.index((0.05, "two-sided"))
    assert asked["full"] > 1.5 * _WORK["weibull-param"][level][0]


def test_no_end_is_looked_for_where_the_likelihood_is_rounding(monkeypatch):
    # Zeros beside lives entered late (#2043): sigma has no upper end, and
    # its deviance levels off at 3.728, for 3.841. The walk on the lower of
    # two fits went on to a sigma of 2e7 and a mu of -5e14, and looked for a
    # root among the last digits: 83,000 likelihoods, most of a minute
    from surpyval.univariate.parametric._likelihood_ratio_extended import (
        ExtendedProblem,
    )

    x = [13.67, 6.19, 12.46, 8.21, 11.2, 25.79, 5.04, 7.63, 5.58, 21.95]
    x += [16.66, 33.9, 15.57, 0, 0]
    tl = [4.73] * 13 + [-np.inf] * 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # (the share is given: without it these data are refused, as nothing
        # speaks against a share of 1)
        model = sp.LogNormal.fit(x, tl=tl, zi=True, fixed={"f0": 0.9})
    count = [0]
    neg_ll = ExtendedProblem.full_neg_ll

    def counted(self, theta):
        count[0] += 1
        return neg_ll(self, theta)

    monkeypatch.setattr(ExtendedProblem, "full_neg_ll", counted)
    with pytest.warns(RuntimeWarning, match="has no upper end"):
        found = model.param_cb("sigma", method="lr", alpha_ci=0.05)
    assert found[0] == pytest.approx(0.447714, rel=1e-5)
    assert found[1] == np.inf
    assert count[0] < 30_000
