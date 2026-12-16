"""Likelihood-ratio bounds where the profile levels off or follows a
valley (#421).

The NegativeBinomial and ExpoWeibull fits of the conformance registry
have profile likelihoods that the old searches did not follow: their
nuisance parameters run off along curved valleys (a NegativeBinomial
``p`` of ``1 - lambda / r`` as ``r`` grows; an ExpoWeibull ``beta``
running off to infinity with ``alpha`` at the largest observation), and
some profiles level off below the critical value, where the bound is the
edge of the parameter's space.
"""

import itertools
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.special import ndtri as z
from scipy.stats import poisson

import surpyval as surv
from surpyval._likelihood_ratio import engine, search
from surpyval.tests._helpers import (
    fresh_conformance_fit,
    neg_ll_at,
    no_warnings,
)
from surpyval.tests.conformance.registry import CASE_BY_NAME

CRIT_95 = z(0.975) ** 2
CRIT_80 = z(0.9) ** 2


@pytest.fixture(scope="module")
def nb():
    case = CASE_BY_NAME["NegativeBinomial"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


@pytest.fixture(scope="module")
def ew():
    case = CASE_BY_NAME["ExpoWeibull"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


def _deviance(model, theta):
    return 2.0 * (neg_ll_at(model, theta) - neg_ll_at(model, model.params))


def _brute_profile(model, name, value, points=7):
    """The profile deviance at ``name = value`` by many restarts: a grid
    of starts, 6 units either side of the fit on the log (logit) scale
    of each other parameter, each run by Nelder-Mead to convergence."""
    idx = model.dist.param_map[name]
    free = [j for j in range(len(model.params)) if j != idx]
    to_u = [
        (logit, expit) if model.dist.bounds[j] == (0, 1) else (np.log, np.exp)
        for j in free
    ]
    u_hat = np.array([f(model.params[j]) for j, (f, _) in zip(free, to_u)])

    def dev(u):
        theta = np.array(model.params, float)
        theta[idx] = value
        theta[free] = [g(v) for v, (_, g) in zip(u, to_u)]
        with np.errstate(all="ignore"):
            d = _deviance(model, theta)
        return d if np.isfinite(d) else 1e10

    best = np.inf
    grid = np.linspace(-6, 6, points)
    for shift in itertools.product(grid, repeat=len(free)):
        res = minimize(
            dev,
            u_hat + np.array(shift),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxfev": 3000},
        )
        best = min(best, res.fun)
    return best


# ---------------------------------------------------------------------------
# NegativeBinomial: r -> infinity is the shifted Poisson
# ---------------------------------------------------------------------------
def test_nb_profile_of_r_levels_off_at_the_shifted_poisson(nb):
    # As r -> inf with the mean held, the NegativeBinomial on {1, 2, ...}
    # tends to 1 + Poisson. Its best fit, computed here from scipy's
    # Poisson, has deviance 2.345 from the NegativeBinomial's: between
    # the 80% and the 95% critical values.
    d = nb.data
    x, c, n = (np.asarray(d[k], float) for k in ("x", "c", "n"))

    def nll(lam):
        y = x - 1.0
        ll = np.where(c == 0, poisson.logpmf(y, lam), poisson.logsf(y, lam))
        return -np.sum(n * ll)

    res = minimize_scalar(nll, bounds=(0.1, 20), method="bounded")
    nll_hat = neg_ll_at(nb, nb.params)
    limit = 2 * (res.fun - nll_hat)
    assert limit == pytest.approx(2.34507, abs=1e-4)
    assert CRIT_80 < limit < CRIT_95
    # The profile itself reaches it (it was 2.43 of rounding at 1e16).
    assert 2 * (
        nb._lr_searches()._profile_neg_ll(0, 1e8) - nll_hat
    ) == pytest.approx(limit, abs=1e-5)


def test_nb_upper_bound_on_r_is_infinite_where_the_limit_is_inside(nb):
    # 95% and 99%: the limit is inside the region, so no r is excluded.
    # These were 1.7e16 and 1.9e16, rounding noise.
    for alpha in (0.05, 0.01):
        lo, hi = nb.param_cb("r", alpha_ci=alpha, method="lr")
        assert np.isfinite(lo) and 0 < lo < nb.params[0]
        assert hi == np.inf
    # 80%: the critical value is below the limit, so the bound is where
    # the profile crosses it (checked by restarts).
    lo, hi = nb.param_cb("r", alpha_ci=0.2, method="lr")
    assert hi == pytest.approx(36.1983, rel=1e-4)
    assert _brute_profile(nb, "r", hi) == pytest.approx(CRIT_80, abs=1e-4)


def test_nb_upper_bound_on_p_is_one_at_95(nb):
    # p -> 1 is the same Poisson limit: the edge (was 0.99999686).
    lo, hi = nb.param_cb("p", method="lr")
    assert hi == 1.0
    assert _brute_profile(nb, "p", lo) == pytest.approx(CRIT_95, abs=1e-4)


def test_nb_bands_reach_the_poisson_valley(nb):
    # The band's extremes lie far out along the valley (r ~ 1e8): the
    # df(5) upper bound was 0.1909 and the sf(8) lower one 0.00918.
    df = nb.cb(5.0, on="df", method="lr")
    sf = nb.cb(8.0, on="sf", method="lr")
    assert df[1] == pytest.approx(0.194406, rel=1e-4)
    assert sf[0] == pytest.approx(0.0058723, rel=1e-4)
    # Each is attained at a point of the region: r large, p near 1.
    r = 1.4086584e8
    theta = [r, 0.999999973]
    assert _deviance(nb, theta) <= CRIT_95 + 1e-3
    assert nb.dist.df(np.array([5.0]), *theta)[0] > 0.1941


# The NegativeBinomial's 95% region, slice by slice: at each r, the
# stretch of p inside it, and over that stretch the extreme of the
# function. The region runs off to r -> inf along a valley whose limit is
# the shifted Poisson, whose own stretch of its mean is taken in scipy's
# Poisson. Slices are taken out to log r = 18: further out p can no longer
# be told from 1 finely enough to follow the valley (1 - p is 1.5e-8 of
# it there), and the Poisson is closer.
_NB_LOG_R_TOP = 18.0


def _nb_stretch(nb, log_r, crit):
    """The interval of logit(p) inside the region at r = exp(log_r), or
    ``None``."""

    def excess(lp):
        with np.errstate(all="ignore"):
            d = _deviance(nb, [np.exp(log_r), expit(lp)])
        return (d if np.isfinite(d) else 1e10) - crit

    grid = np.linspace(log_r - 8.0, log_r + 6.0, 57)
    values = [excess(v) for v in grid]
    k = int(np.argmin(values))
    res = minimize_scalar(
        excess,
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-12},
    )
    if not res.fun < 0:
        return None
    lo = brentq(excess, grid[0], res.x, xtol=1e-15, rtol=1e-15)
    hi = brentq(excess, res.x, grid[-1], xtol=1e-15, rtol=1e-15)
    return lo, hi


def _extreme_on(g, lo, hi, sign):
    """The largest of ``sign * g`` over ``[lo, hi]``: its ends, and its
    interior maximum."""
    res = minimize_scalar(
        lambda v: -sign * g(v),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return max(sign * g(lo), sign * g(hi), -res.fun)


@pytest.fixture(scope="module")
def nb_slices(nb):
    """The stretches of the 95% region on a grid of log r, from the
    lower bound on r to _NB_LOG_R_TOP, and the Poisson limit's stretch of
    log(mean)."""
    lo_r = float(nb.param_cb("r", method="lr")[0])
    grid = np.linspace(np.log(lo_r) + 1e-9, _NB_LOG_R_TOP, 37)
    slices = {}
    for v in grid:
        stretch = _nb_stretch(nb, v, CRIT_95)
        if stretch is not None:
            slices[float(v)] = stretch
    d = nb.data
    x, c, n = (np.asarray(d[k], float) for k in ("x", "c", "n"))
    nll_hat = neg_ll_at(nb, nb.params)

    def excess(log_lam):
        lam = np.exp(log_lam)
        ll = np.where(
            c == 0, poisson.logpmf(x - 1.0, lam), poisson.logsf(x - 1.0, lam)
        )
        return 2.0 * (-np.sum(n * ll) - nll_hat) - CRIT_95

    centre = minimize_scalar(excess, bounds=(0.0, 3.0), method="bounded").x
    limit = (
        brentq(excess, -2.0, centre, xtol=1e-15, rtol=1e-15),
        brentq(excess, centre, 4.0, xtol=1e-15, rtol=1e-15),
    )
    return slices, limit


# (the function on the NegativeBinomial's parameters, and on the
# Poisson limit's mean, of T = 1 + Y with Y Poisson)
_NB_FUNCTIONS = {
    "sf": (
        lambda nb, x, r, p: nb.dist.sf(np.array([x]), r, p)[0],
        lambda x, lam: poisson.sf(x - 1.0, lam),
    ),
    "df": (
        lambda nb, x, r, p: nb.dist.df(np.array([x]), r, p)[0],
        lambda x, lam: poisson.pmf(x - 1.0, lam),
    ),
}


@pytest.mark.parametrize(
    "on, x, side, rtol",
    [
        ("sf", 2.0, 0, 1e-12),
        ("sf", 2.0, 1, 1e-12),
        ("sf", 5.0, 0, 1e-12),
        ("sf", 5.0, 1, 1e-12),
        ("sf", 8.0, 1, 1e-12),
        ("df", 5.0, 0, 1e-12),
        # At the Poisson limit, approached only as r -> inf
        ("df", 5.0, 1, 1e-10),
        # also, but where the searches follow the valley only as far as
        # 1 - p can be told apart in doubles: 3e-9 short of the limit
        # (6e-8 on x86-64 Linux and 1.2e-7 on arm64 while the step back
        # onto the boundary went along the gradient alone)
        ("sf", 8.0, 0, 1e-7),
    ],
)
def test_nb_band_is_the_extreme_of_its_region_by_brute_force(
    nb, nb_slices, on, x, side, rtol
):
    # The extreme over every slice of the region (on a grid of log r,
    # refined about the best) and over the Poisson limit, against the
    # band. The searches took a point up to 1e-6 of deviance outside the
    # region, or as far inside, as on its boundary: the bands agreed with
    # these extremes to 1e-10 to 1e-12, and the sf(8) lower bound, at the
    # limit, was 3e-8 beyond it. Taken onto the boundary these agreed to
    # 1e-13 inside the region and 1e-11 at the limit on x86-64 Linux, but
    # the sf(2) upper bound was 2e-12 short on arm64: the searches stop
    # on the boundary up to 1e-6 along it from the extreme, as rounding
    # falls. Taken along the boundary to the extreme as well, these agree
    # to 3e-14 inside the region (1e-11 at the df(5) limit, 3e-9 at the
    # sf(8) one).
    slices, limit = nb_slices
    f, f_limit = _NB_FUNCTIONS[on]
    sign = 1.0 if side else -1.0

    def on_slice(log_r):
        stretch = slices.get(log_r) or _nb_stretch(nb, log_r, CRIT_95)
        if stretch is None:
            return -np.inf

        def g(lp):
            return f(nb, x, np.exp(log_r), expit(lp))

        return _extreme_on(g, *stretch, sign)

    grid = list(slices)
    values = [on_slice(v) for v in grid]
    k = int(np.argmax(values))
    res = minimize_scalar(
        lambda v: -on_slice(v),
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-10},
    )
    best = max(values[k], -res.fun)
    at_limit = _extreme_on(lambda v: f_limit(x, np.exp(v)), *limit, sign)
    extreme = sign * max(best, at_limit)
    band = nb.cb(x, on=on, method="lr")
    assert band[side] == pytest.approx(extreme, rel=rtol, abs=0)


# ---------------------------------------------------------------------------
# ExpoWeibull: valleys to alpha -> 0 and to beta -> infinity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, value, want",
    [
        # beta -> 0 with alpha -> 0 and mu -> inf: the profile the old
        # search put at 6.82 is 3.53
        ("beta", 0.1, 3.5307),
        # mu -> 0 with beta -> inf and alpha at max(x): 42.4 before
        ("mu", 1e-4, 0.28776),
        ("alpha", 1e-6, 3.19328),
    ],
)
def test_ew_profile_follows_its_valleys(ew, name, value, want):
    # A walk to the point, each step started from the one before, as
    # param_cb solves it; the value is that of 49 restarts of
    # Nelder-Mead over a grid of starts (_brute_profile), recorded.
    idx = ew.dist.param_map[name]
    coord = ew._lr_searches()._lr_coords()[0][idx]
    path = search._LRPath()
    nll_hat = neg_ll_at(ew, ew.params)
    for w in np.linspace(coord.to_u(ew.params[idx]), coord.to_u(value), 25):
        nll = ew._lr_searches()._profile_neg_ll(
            idx, coord.from_u(w), path=path
        )
    assert 2 * (nll - nll_hat) == pytest.approx(want, abs=1e-3)


def test_ew_bounds_are_nested_across_levels(ew):
    # beta's upper bound was 367.5 at 95% but 372.0 at 80%; its profile
    # never reaches 1.64 (it peaks at 1.43 near beta = 20 and falls to
    # 0.27 as beta -> inf), so both are inf, and at 50% it is 4.906.
    ends = [
        ew.param_cb("beta", alpha_ci=a, method="lr") for a in (0.05, 0.2, 0.5)
    ]
    for wide, narrow in zip(ends[:-1], ends[1:]):
        assert wide[0] <= narrow[0] and narrow[1] <= wide[1]
    assert ends[0][1] == ends[1][1] == np.inf
    assert ends[2][1] == pytest.approx(4.90591, rel=1e-4)
    # mu's 80% lower bound was 0.0078, where its profile goes on falling
    # to 0.29 at 1e-4 (the same valley): 0.
    assert ew.param_cb("mu", alpha_ci=0.1, bound="lower", method="lr") == 0


def test_ew_alpha_lower_bound_is_far_down_its_valley(ew):
    # The profile of alpha rises slowly as alpha -> 0 (3.19 at 1e-6) and
    # crosses 3.84 at 5e-28: not 0, nor the 1.6e-8 the old search found.
    lo = ew.param_cb("alpha", bound="lower", alpha_ci=0.025, method="lr")
    assert 1e-29 < lo[0] < 1e-26
    assert _brute_profile(ew, "alpha", lo[0], points=5) == pytest.approx(
        CRIT_95, abs=2e-3
    )


def test_ew_band_reaches_the_power_function_valley(ew):
    # As beta -> inf with beta * mu = c and alpha at max(x), the model is
    # a power function; with c = 1.78 its deviance is 1.638 < 1.642, and
    # sf(13) there is 0.3797. The 80% band's upper bound was 0.3155.
    theta = [17.0, 1e4, 1.78e-4]
    assert _deviance(ew, theta) <= CRIT_80
    at = ew.dist.sf(np.array([13.0]), *theta)[0]
    assert at == pytest.approx(0.37967, abs=1e-4)
    upper = ew.cb(13.0, alpha_ci=0.2, method="lr")[1]
    assert upper >= at


def test_ew_99_band_contains_the_95_band(ew):
    # The 99% hf(13) lower bound was 0.1046, above the 95% one of 0.1017,
    # and the 99% qf(0.95) upper bound 36.44, below the 95% one of 40.37:
    # the searches stopped on local extremes of the long, curved region
    # (alpha -> 0, beta -> 0, mu -> inf), and none of the walks' points
    # they could start from lay in the far extreme's basin (#535). The
    # 95% extreme is a point of the 99% region, so the 99% bound must
    # reach past it.
    theta = [4.06915818e-04, 2.00959888e-01, 1.20416620e03]
    assert _deviance(ew, theta) <= CRIT_95
    at = ew.dist.hf(np.array([13.0]), *theta)[0]
    assert at == pytest.approx(0.101709, rel=1e-5)

    # One-sided at alpha / 2: the ends of the two-sided 95% and 99% bands.
    def end(f, a, x, **kw):
        return float(np.ravel(f(x, alpha_ci=a, method="lr", **kw))[0])

    lo = {
        a: end(ew.cb, a, 13.0, on="hf", bound="lower") for a in (0.025, 0.005)
    }
    hi = {
        a: end(ew.quantile_cb, a, 0.95, bound="upper") for a in (0.025, 0.005)
    }
    assert lo[0.025] == pytest.approx(at, rel=1e-4)
    assert hi[0.025] == pytest.approx(40.367, rel=1e-4)
    assert lo[0.005] < lo[0.025] and hi[0.005] > hi[0.025]
    # At 99% the region holds the members near the Frechet limit (mu ->
    # inf with alpha and beta falling; its deviance 4.2166 is below the
    # critical value), and the hazard's extreme is theirs: 0.0706724065,
    # the least hf(13) over the Frechet's own region at 6.635 less its
    # deviance (an independent constrained search over its two
    # parameters), beyond the 0.07077 the members reach on alpha's edge
    # (alpha = 2.2e-308), which was the bound before the limit was a
    # LimitFit (#1771).
    assert lo[0.005] == pytest.approx(0.0706724065, rel=1e-8)


# ---------------------------------------------------------------------------
# #601: bounds far down the ExpoWeibull's valleys, whatever the CPU
# ---------------------------------------------------------------------------
# The bounds below were found by searches that ran out of iterations on
# the region's long, flat valleys (beta -> inf with alpha at the largest
# observation; alpha -> 0), stopped inside the region, and depended on
# the BLAS thread count and CPU. Each is checked against the extreme
# found independently: with F(x) = P held, mu is solved for, and the
# least deviance is a one-dimensional search, in alpha with beta far down
# its valley (log beta = 40, where the deviance has reached its limit to
# 1e-10), or in beta with alpha at the end of its coordinate. The bound
# is that extreme to 1e-6 of it (the searches' tolerance: the extremality
# check looks 1e-6 beyond on the function's scale, and the valley narrows
# as 1 / beta), and beyond it only where the deviance there is within the
# slack the searches allow (1e-6). These run alike with one BLAS thread
# or several, and on the AVX2 path.
LOG_TINY = float(np.log(np.finfo(float).tiny))
CRIT_90 = z(0.95) ** 2
CRIT_99 = z(0.995) ** 2


def _ew_mu(log_alpha, log_beta, x, prob):
    """mu with F(x) = prob at alpha, beta: (1 - exp(-z))^mu = prob."""
    with np.errstate(all="ignore"):
        log_z = np.exp(log_beta) * (np.log(x) - log_alpha)
        if log_z < -30:
            # 1 - exp(-z) = z (1 - z / 2 + ...)
            log_g = log_z - 0.5 * np.exp(log_z)
        else:
            log_g = np.log(-np.expm1(-np.exp(log_z)))
            if log_g == 0.0:
                # 1 - exp(-z) rounds to 1: log(1 - e) = -e
                log_g = -np.exp(-np.exp(log_z))
        return np.log(prob) / log_g


def _ew_level_deviance(ew, x, prob, log_alpha=None, log_beta=None):
    """The least deviance with F(x) = prob, one of log alpha and log
    beta held and the other searched over a grid and refined."""
    grid = (
        np.linspace(2.0, 3.5, 61)
        if log_alpha is None
        else np.linspace(-12.0, 8.0, 81)
    )

    def dev(v):
        la, lb = (v, log_beta) if log_alpha is None else (log_alpha, v)
        mu = _ew_mu(la, lb, x, prob)
        if not (np.isfinite(mu) and mu > 0):
            return 1e10
        d = _deviance(ew, [np.exp(la), np.exp(lb), mu])
        return d if np.isfinite(d) else 1e10

    values = [dev(v) for v in grid]
    k = int(np.argmin(values))
    res = minimize_scalar(
        dev,
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return min(values[k], res.fun)


def _ew_check(ew, bound, direction, crit, x_of, **held):
    """``bound`` against the extreme of the region's level F(x) = P,
    ``x_of(v) = (x, P)``, as the root near it of the least deviance less
    ``crit``: as far out as that root, to the searches' tolerance, and
    no further than the deviance's slack (``_LR_NOISE``) allows. Returns
    the extreme."""

    def excess(v):
        return _ew_level_deviance(ew, *x_of(v), **held) - crit

    # bracketed from the bound outwards
    near, far = bound * (1 - direction * 1e-3), bound * (1 + direction * 1e-3)
    while excess(far) < 0 and abs(far / bound - 1) < 0.5:
        near, far = far, bound + 2 * (far - bound)
    extreme = brentq(excess, near, far, xtol=1e-14, rtol=1e-14)
    # Short of it by no more than a search stopping in a valley that
    # flattens out to beta -> inf reaches: 4e-6 of qf(0.05) (a deviance
    # 1.3e-5 below the critical value) on one CI runner, 2e-7 locally,
    # against the 54% (0.849 for 0.552) of #601
    assert direction * (bound - extreme) >= -1e-5 * abs(extreme)
    if direction * (bound - extreme) > 0:
        assert excess(bound) <= 2 * search._LR_NOISE
    return extreme


def test_601_band_bound_is_the_extreme_down_the_valley(ew):
    # The 95% sf(8) upper bound was 0.7758 with multi-threaded BLAS or
    # the AVX2 path, 0.79698 with one thread: its extreme is approached
    # as beta -> inf, where the profile deviance falls to its limit.
    upper = ew.cb(8.0, method="lr")[1]

    def level(s):
        return 8.0, 1.0 - s

    extreme = _ew_check(ew, upper, 1.0, CRIT_95, level, log_beta=40.0)
    # (log beta = 30 is already there)
    assert _ew_check(
        ew, upper, 1.0, CRIT_95, level, log_beta=30.0
    ) == pytest.approx(extreme, rel=1e-12)


def test_601_quantile_bounds_are_the_extremes_down_the_valley(ew):
    # The 95% qf(0.2) band was [2.72, 7.63], and the one-sided 95%
    # qf(0.05) and qf(0.2) lower bounds 0.849 and 3.24: the searches
    # stopped on the near side of the region, and its extremes lie far
    # down the valley to beta -> inf.
    band = np.ravel(ew.quantile_cb(0.2, method="lr"))
    lower = ew.quantile_cb([0.05, 0.2], bound="lower", method="lr")
    for bound, prob, crit, direction in (
        (band[0], 0.2, CRIT_95, -1.0),
        (band[1], 0.2, CRIT_95, 1.0),
        (lower[0], 0.05, CRIT_90, -1.0),
        (lower[1], 0.2, CRIT_90, -1.0),
    ):
        _ew_check(
            ew,
            bound,
            direction,
            crit,
            lambda q, prob=prob: (q, prob),
            log_beta=40.0,
        )


def test_601_99_quantile_bound_is_the_extreme_on_alphas_face(ew):
    # The 99% qf(0.95) upper bound varied from 80.6 to 86.2 with the BLAS
    # thread count and CPU: the members' extreme is on the face of the
    # search box where alpha is at the end of its coordinate (2.2e-308),
    # and the region's slices nearer it reach less far (log alpha =
    # -600: 86.83). The bound reaches past that face, to the members near
    # the Frechet limit: 88.3184408, the most qf(0.95) over the
    # Frechet's own region at the critical value less its deviance (an
    # independent search over its two parameters, #1771).
    upper = ew.quantile_cb(0.95, alpha_ci=0.005, bound="upper", method="lr")
    assert float(upper) == pytest.approx(88.3184408, rel=1e-8)

    def excess(q, log_alpha):
        return _ew_level_deviance(ew, q, 0.95, log_alpha=log_alpha) - CRIT_99

    face = brentq(lambda q: excess(q, LOG_TINY), 85.0, 88.0)
    nearer = brentq(lambda q: excess(q, -600.0), 85.0, 88.0)
    assert nearer < face * (1 - 1e-3)
    assert face < float(upper)
    # and the 99% bound contains the 95% one
    assert upper > ew.quantile_cb(
        0.95, alpha_ci=0.025, bound="upper", method="lr"
    )


def test_601_unsettled_bound_warns_once_at_the_caller(monkeypatch):
    # A bound whose search was still moving out when its continuations
    # ran out is the most extreme point found, with one warning saying
    # so (principle: warn, don't refuse).
    model = fresh_conformance_fit("Weibull")
    expected = model.cb([4.0, 8.0], method="lr")
    model = fresh_conformance_fit("Weibull")
    far = search._PsiBoundSearch.extreme_far

    def unsettled(self, *args, **kwargs):
        x = far(self, *args, **kwargs)
        self.converged = False
        return x

    monkeypatch.setattr(search._PsiBoundSearch, "extreme_far", unsettled)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.cb([4.0, 8.0], method="lr")
    messages = [w for w in caught if "did not converge" in str(w.message)]
    assert len(messages) == 1
    assert messages[0].filename == __file__
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, expected, rtol=1e-9)


# ---------------------------------------------------------------------------
# Both
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "family, name, alpha", [("nb", "r", 0.05), ("ew", "mu", 0.2)]
)
def test_lr_bounds_raise_no_raw_warnings(family, name, alpha, request):
    # The NegativeBinomial's r bounds leaked 7000 numpy warnings ("divide
    # by zero encountered in log1p"), the ExpoWeibull's mu bounds 60
    # (principle 22).
    model = request.getfixturevalue(family)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.param_cb(name, alpha_ci=alpha, method="lr")
        model.cb([4.0, 8.0], on="hf", alpha_ci=alpha, method="lr")
    assert [str(w.message) for w in caught] == []


# ---------------------------------------------------------------------------
# The walk's levelling-off test (_lr_walk)
# ---------------------------------------------------------------------------
def _walk(deviance, crit, end=709.78):
    return search._lr_walk(deviance, 0.0, 0.5, 1.0, crit, end)


def test_walk_reads_a_converging_profile_as_unbounded():
    # A profile tending to 2.345 is unbounded at 3.84 and crosses 1.64.
    def deviance(w):
        return 2.345 * (1 - np.exp(-w))

    assert _walk(deviance, CRIT_95) == ("edge", 709.78)
    status, w = _walk(deviance, CRIT_80)
    assert status == "root"
    assert deviance(w) == pytest.approx(CRIT_80, abs=1e-8)


@pytest.mark.parametrize(
    "deviance",
    [
        lambda w: (w / 50.0) ** 2,  # quadratic, with a large scale
        lambda w: 0.024 * w,  # rising slowly, at a steady rate
        lambda w: 3.0 + 0.9 * (1 - np.exp(-w / 200.0)),  # slow approach
    ],
)
def test_walk_finds_a_crossing_however_slowly_the_profile_rises(deviance):
    status, w = _walk(deviance, CRIT_95)
    assert status == "root"
    assert deviance(w) == pytest.approx(CRIT_95, abs=1e-8)


def _noisy_beyond(smooth, w_noise):
    """``smooth`` up to ``w_noise``, and beyond it the profile searches'
    noise: up to 3 above it, changing in the ninth digit of ``w``. The
    noise is a fixed function of ``w`` (exact in floating point), so the
    tests do not depend on any platform's rounding."""

    def deviance(w):
        if w <= w_noise:
            return smooth(w)
        return smooth(w) + 3.0 * ((w * 1e9) % 1.0)

    return deviance


def test_walk_into_noise_on_a_converged_profile_stops_at_its_limit():
    # A Gamma offset's profile in log(alpha) tends to the Normal's
    # deviance, 0.854, as 1 / alpha; past alpha of about 1e8 the searches
    # could not solve it, and a crossing of 1.64 was found in the noise,
    # wherever the platform put it (2e11, 7e11, 1.6e12 or infinity). The
    # walk reads no levelling off (#1690): its crossings in the noise are
    # not solved, and it returns the last point it walked below crit
    # ("steps"), for the side search to decide at the edge; given the
    # limit, it stops on reaching it, before the noise.
    deviance = _noisy_beyond(lambda w: 0.854 * (1 - np.exp(-w)), 9.0)
    status, w = _walk(deviance, CRIT_80)
    assert status == "steps" and np.isfinite(w)
    limited = search._lr_walk(
        deviance, 0.0, 0.5, 1.0, CRIT_80, 709.78, limit=0.854
    )
    assert limited == ("limit", 709.78)
    # Below the limit, the crossing is in the smooth part and found
    status, w = _walk(deviance, 0.5)
    assert status == "root"
    assert deviance(w) == pytest.approx(0.5, abs=1e-8)


def test_walk_into_noise_on_a_rising_profile_is_steps():
    # Still rising where the noise starts (as log(w), without a limit):
    # neither a bound nor the edge can be told from the walk, whose
    # crossings in the noise are not solved: it returns the last point it
    # walked below crit ("steps"; the side search decides at the edge,
    # else the side is open, with a warning).
    deviance = _noisy_beyond(lambda w: 0.4 * np.log1p(w), 20.0)
    status, w = _walk(deviance, CRIT_95)
    assert status == "steps" and np.isfinite(w)


def _walk_far(deviance, crit, end=np.finfo(float).max):
    return search._lr_walk(deviance, 0.0, 1.5, 1.0, crit, end, max_steps=60)


def test_walk_on_a_plateau_goes_on_to_its_last_step():
    # A joint frailty model's alpha: the deviance rises to 2.96 and stays
    # there to 1e-10 (noise of either sign), out to 1e10 and beyond. The
    # walk reads no levelling off (#1690): it is still below crit after its
    # last step ("steps"), and the side search decides at the edge.
    def deviance(w):
        return 2.962 * (1 - np.exp(-((w / 8.0) ** 2))) + 1e-10 * np.sin(w)

    for crit in (CRIT_95, CRIT_99):
        status, w = _walk_far(deviance, crit)
        assert status == "steps"
        assert np.isfinite(w) and deviance(w) < crit


def test_walk_goes_on_past_a_shoulder():
    # That model's terminal shape: the deviance rises ever more slowly to
    # about 5.1, then turns up (6.64 at 21.2, 13.7 at 30): the walk goes
    # on and finds the crossing.
    def deviance(w):
        return 5.1 * (1 - np.exp(-w / 2.0)) + max(w - 15.0, 0.0) ** 2 / 20.0

    status, w = _walk_far(deviance, CRIT_99, end=709.78)
    assert status == "root"
    assert deviance(w) == pytest.approx(CRIT_99, abs=1e-8)


def test_walk_stops_after_its_steps():
    # Rising as log(w) without a limit, slower than the steps grow: it
    # stops after its steps, at the last point walked, still below crit.
    status, w = _walk_far(lambda w: 0.01 * np.log1p(w), CRIT_95)
    assert status == "steps" and np.isfinite(w)


# ---------------------------------------------------------------------------
# #421: likelihood-ratio bands.
# ---------------------------------------------------------------------------


# -- #421: likelihood-ratio bands ------------------------------------------
def test_lr_band_does_not_stall_on_the_far_side_of_the_estimate():
    # A density at x peaks in the scale, and the warm-started search for
    # the lower df bound stopped on that peak: Rayleigh's 99% df band at
    # 14.6 was [0.0502, 0.0504], above the estimate 0.0359.
    model = fresh_conformance_fit("Rayleigh")
    x = np.array([3.2, 8.0, 14.6])
    df = model.df(x)
    for alpha in (0.01, 0.05, 0.2):
        cb = no_warnings(model.cb, x, on="df", alpha_ci=alpha, method="lr")
        assert np.all(cb[:, 0] <= df) and np.all(df <= cb[:, 1]), cb


def test_lr_band_of_one_parameter_is_the_extreme_over_its_interval():
    # With one free parameter the likelihood region is the profile
    # interval, and the band is the extreme of the function over it. The
    # search found one end or the other: Geometric's df(5) lower bound
    # was 0.0740 in a sweep over [2, 5, 8] and 0.0652 queried alone.
    model = fresh_conformance_fit("Geometric")
    x = np.array([2.0, 5.0, 8.0])
    for alpha in (0.05, 0.2):
        band = model.cb(x, on="df", alpha_ci=alpha, method="lr")
        lo, hi = model.param_cb("p", alpha_ci=alpha, method="lr")
        grid = np.linspace(lo, hi, 2001)
        want = np.array(
            [
                [f.min(), f.max()]
                for f in (surv.Geometric.df(k, grid) for k in x)
            ]
        )
        np.testing.assert_allclose(band, want, rtol=1e-5)
        for k in range(x.size):
            np.testing.assert_allclose(
                model.cb(x[k], on="df", alpha_ci=alpha, method="lr"),
                band[k],
                rtol=1e-8,
            )


def test_lr_band_of_the_uniform_follows_the_support_edge():
    # The likelihood is 0 once a > min(x) or b < max(x), a cliff the
    # constrained search could not follow: the 95% Hf band at 14.6 was
    # [1.533, 1.821], its lower end the 80% band's and its upper end the
    # estimate. The searches now keep a and b beyond the data's
    # extremes. A brute-force grid over (a, b) of the likelihood region
    # of the (exact, #460) fixture gives [1.337, 1.949] (95%) and
    # [1.578, 1.876] (80%).
    model = fresh_conformance_fit("Uniform")
    x = np.array([3.2, 8.0, 14.6])
    wide = no_warnings(model.cb, x, on="Hf", alpha_ci=0.05, method="lr")
    narrow = no_warnings(model.cb, x, on="Hf", alpha_ci=0.2, method="lr")
    np.testing.assert_allclose(wide[2], [1.337, 1.949], rtol=5e-3)
    np.testing.assert_allclose(narrow[2], [1.578, 1.876], rtol=5e-3)
    Hf = model.Hf(x)
    assert np.all(wide[:, 0] < narrow[:, 0]) and np.all(narrow[:, 0] < Hf)
    assert np.all(Hf < narrow[:, 1]) and np.all(narrow[:, 1] < wide[:, 1])
    # The profile bound on a ends at the smallest observation.
    lo, hi = model.param_cb("a", method="lr")
    assert lo < hi == model.params[0] == 2.411


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2])
def test_lr_band_of_the_uniform_is_the_extreme_of_its_triangle(alpha):
    # On exact data the likelihood is (b - a)^-n for a <= min(x) = m and
    # b >= max(x) = M, so the region is the triangle {a <= m, b >= M,
    # b - a <= W}, W = (M - m) exp(crit / 2n). The sf is a ratio of
    # functions linear in a and b, and the hazard and density depend on
    # b - x and b - a alone, so each extreme is at one of its three
    # corners. The bands stopped inside it by up to 3e-9; taken onto the
    # region's boundary they are its extremes to rounding at 95% and
    # 80%, and at 99% to the 1e-11 the parameters' bounds, which make the
    # searches' box, are solved to.
    model = fresh_conformance_fit("Uniform")
    d = CASE_BY_NAME["Uniform"].data()
    assert np.all(d["c"] == 0)
    n = int(np.sum(d["n"]))
    m, M = float(np.min(d["x"])), float(np.max(d["x"]))
    crit = z(1.0 - alpha / 2.0) ** 2
    W = (M - m) * np.exp(crit / (2.0 * n))
    corners = [(m, M), (m, m + W), (M - W, M)]
    x = np.array([3.2, 8.0, 14.6])
    for on in ("sf", "Hf", "hf", "df"):
        band = no_warnings(model.cb, x, on=on, alpha_ci=alpha, method="lr")
        f = getattr(model.dist, on)
        at = np.array(
            [[f(np.array([t]), a, b)[0] for a, b in corners] for t in x]
        )
        exact = np.column_stack([at.min(axis=1), at.max(axis=1)])
        np.testing.assert_allclose(band, exact, rtol=1e-10, atol=0)
    lo_a = model.param_cb("a", alpha_ci=alpha, method="lr")[0]
    hi_b = model.param_cb("b", alpha_ci=alpha, method="lr")[1]
    assert lo_a == pytest.approx(M - W, rel=1e-9, abs=0)
    assert hi_b == pytest.approx(m + W, rel=1e-9, abs=0)


# ---------------------------------------------------------------------------
# The band does not collapse onto the estimate; unsolved
# searches are nan with a warning; bounds after a restore.
# ---------------------------------------------------------------------------


W, E, G = surv.Weibull, surv.Exponential, surv.Geometric


def test_lr_band_does_not_collapse_onto_the_estimate():
    np.random.seed(1000)
    model = G.fit(G.random(30, 0.3))
    lower, upper = model.cb([2.0], method="lr")[0]
    estimate = float(model.sf(2.0))
    assert lower < estimate - 0.05 < estimate < upper
    # The band's lower sf is the sf at the parameter's upper LR bound
    p_hi = model.param_cb("p", method="lr")[1]
    assert lower == pytest.approx((1 - p_hi) ** 2, rel=1e-3)


def test_lr_band_is_nan_with_a_warning_when_every_search_fails(monkeypatch):
    np.random.seed(1)
    model = W.fit(W.random(30, 10, 3))

    class Failed:
        success = False
        x = np.array([np.nan, np.nan])
        fun = np.nan

    # Every search fails: the profiles' (the searches') and the band's
    # (``_PsiBoundSearch``)
    for module in (engine, search):
        monkeypatch.setattr(module, "minimize", lambda *a, **k: Failed())
    with pytest.warns(RuntimeWarning, match="could not be found"):
        band = model.cb([5.0, 10.0], method="lr")
    assert np.isnan(band).all()


def test_lr_param_bound_is_nan_with_a_warning_when_unsolved(monkeypatch):
    np.random.seed(1)
    model = W.fit(W.random(30, 10, 3))
    monkeypatch.setattr(
        model._lr_searches(),
        "_profile_neg_ll",
        lambda idx, v, path=None: np.nan,
    )
    with pytest.warns(RuntimeWarning, match="could not be found"):
        bound = model.param_cb("beta", method="lr")
    assert np.isnan(bound).all()


def test_lr_bounds_after_restoring_with_the_data():
    np.random.seed(1)
    model = W.fit(W.random(30, 10, 3))
    restored = surv.from_dict(model.to_dict(with_data=True))
    assert np.allclose(
        restored.cb([5.0, 10.0], method="lr"),
        model.cb([5.0, 10.0], method="lr"),
    )
    assert np.allclose(
        restored.param_cb("beta", method="lr"),
        model.param_cb("beta", method="lr"),
    )


def test_652_lr_hf_band_far_in_the_tail_contains_the_estimate():
    # The sf, ff and Hf bands are one band on the logit of sf, which has
    # no room past sf = 1e-308: the Hf band was [inf, inf] around Hf(1e6)
    # = 85302. There it is found on the scale of log Hf, the same extreme
    # of the same region.
    rng = np.random.default_rng(9)
    t = 500 * rng.weibull(1.8, 25)
    cen = rng.uniform(200, 900, 25)
    model = surv.Weibull.fit(np.minimum(t, cen), (t > cen).astype(int))
    x = np.array([300.0, 1e4, 1e6])
    band = no_warnings(model.cb, x, on="Hf", method="lr")
    Hf = model.Hf(x)
    assert np.all(band[:, 0] < Hf) and np.all(Hf < band[:, 1])
    assert np.all(np.isfinite(band))
    sf = model.cb([300.0], on="sf", method="lr")
    np.testing.assert_allclose(band[0], -np.log(sf[0, ::-1]), rtol=1e-10)
    upper = no_warnings(model.cb, x, on="Hf", method="lr", bound="upper")
    assert np.all(Hf < upper) and np.all(upper < band[:, 1])
    lower = no_warnings(model.cb, x, on="Hf", method="lr", bound="lower")
    assert np.all(band[:, 0] < lower) and np.all(lower < Hf)


# ---------------------------------------------------------------------------
# A one-sided bound beyond one half
# ---------------------------------------------------------------------------
def _fresh(name):
    case = CASE_BY_NAME[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


_BEYOND_HALF = [
    # (case, the call at (alpha_ci, bound), the estimate it bounds)
    (
        "Weibull",
        lambda m, a, b: m.param_cb("alpha", a, b, method="lr"),
        lambda m: m.params[0],
    ),
    (
        "Weibull",
        lambda m, a, b: m.cb(5.0, alpha_ci=a, bound=b, method="lr"),
        lambda m: m.sf(5.0),
    ),
    (
        "Weibull",
        lambda m, a, b: m.quantile_cb(0.1, alpha_ci=a, bound=b, method="lr"),
        lambda m: m.qf(0.1),
    ),
    (
        "Weibull[lfp]",
        lambda m, a, b: m.param_cb("lfp_p", a, b, method="lr"),
        lambda m: m.lfp_p,
    ),
    (
        "WeibullPH",
        lambda m, a, b: m.param_cb("alpha", a, b, method="lr"),
        lambda m: m.params[0],
    ),
    (
        "WeibullPH",
        lambda m, a, b: m.cb(5.0, m_Z(m), alpha_ci=a, bound=b, method="lr"),
        lambda m: m.sf(5.0, m_Z(m)),
    ),
    (
        # (its upper quantile is infinite where units may never fail)
        "WeibullMixtureCure",
        lambda m, a, b: m.quantile_cb(
            [0.1, 0.5], np.zeros((1, 2)), alpha_ci=a, bound=b, method="lr"
        ),
        lambda m: m.qf(0.1, np.zeros((1, 2))),
    ),
    (
        # (a LikelihoodRegion's: ``profile_bounds``)
        "ProportionalOdds",
        lambda m, a, b: m.param_cb("coef_1", a, b, method="lr"),
        lambda m: m.params[1],
    ),
    (
        "WeibullEquivalence",
        lambda m, a, b: m.param_cb("k", a, b, method="lr"),
        lambda m: m.k,
    ),
]


def m_Z(model):
    return np.zeros((1, model._n_covariates()))


@pytest.mark.parametrize("case, call, estimate", _BEYOND_HALF)
def test_one_sided_beyond_one_half_is_the_far_side(case, call, estimate):
    # A one-sided bound at alpha_ci above one half is on the far side of
    # the estimate, where the signed root of the deviance reaches
    # z(1 - alpha_ci) < 0, as the Wald bounds have it: the lower bound at
    # 0.6 is the upper at 0.4. Squaring z(1 - alpha_ci) lost the sign:
    # a Weibull's lower bound on alpha at 0.6 was its lower bound at 0.4,
    # below the estimate.
    for alpha in (0.6, 0.9):
        for side, other in (("lower", "upper"), ("upper", "lower")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                far = np.ravel(call(_fresh(case), alpha, side))
                near = np.ravel(call(_fresh(case), 1.0 - alpha, other))
            np.testing.assert_array_equal(far, near)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _fresh(case)
        hat = float(np.ravel(estimate(model))[0])
        lower = float(np.ravel(call(model, 0.6, "lower"))[0])
        upper = float(np.ravel(call(model, 0.6, "upper"))[0])
    # On the far side: the lower bound at 0.6 at or above the estimate,
    # and the upper at or below it
    assert upper <= hat <= lower


# ---------------------------------------------------------------------------
# The critical value at a tiny level
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "alpha", [0.2, 0.05, 0.01, 1e-10, 1e-15, 1e-16, 1e-30, 1e-300]
)
def test_the_critical_value_keeps_its_digits_at_a_tiny_level(alpha):
    # z(1 - tail) ** 2 lost the tail's digits as it shrank: 64.22 for
    # 64.43 at alpha_ci = 1e-15 two-sided, and inf from 1e-16. It is
    # z(tail) ** 2, checked against the chi-squared quantile (scipy's
    # chdtri, by the incomplete gamma function, not by ndtri).
    from scipy.special import chdtri

    two = search.critical_value(alpha, "two-sided")
    one = search.critical_value(alpha, "lower")
    assert two == pytest.approx(chdtri(1, alpha), rel=1e-13)
    assert one == pytest.approx(chdtri(1, 2 * alpha), rel=1e-13)
    assert search.critical_value(alpha, "upper") == one


@pytest.mark.parametrize("alpha", [0.6, 0.9, 1 - 1e-10])
def test_a_one_sided_critical_value_above_one_half_is_its_complements(alpha):
    # signed_side turns a one-sided bound beyond one half over; its
    # critical value is the one at 1 - alpha_ci, from the smaller tail.
    from scipy.special import chdtri

    got = search.critical_value(alpha, "lower")
    assert got == search.critical_value(1 - alpha, "lower")
    assert got == pytest.approx(chdtri(1, 2 * (1 - alpha)), rel=1e-13)


# The chi-squared (one degree of freedom) upper quantile at the binary
# value of each level, to 25 digits: erfc(sqrt(c / 2)) = alpha solved with
# mpmath at 60 digits. Constants, so they hold on every platform.
_CHI2_1_UPPER = {
    1e-6: 23.92812697693482893571254,
    1e-10: 41.82145636476129413469316,
    1e-12: 50.84412791181815558513354,
    1e-14: 59.89608837898837760273203,
    1e-15: 64.43046352012365839143834,
    1e-16: 68.9694609585165746218381,
    1e-30: 132.7998927050142172744022,
    1e-300: 1373.872631222394137093309,
}


@pytest.mark.parametrize("alpha", sorted(_CHI2_1_UPPER, reverse=True))
def test_the_critical_value_is_the_exact_quantile_at_an_extreme_level(alpha):
    # z(1 - tail) ** 2 was 3.9e-9 relative low at 1e-10, 3.4e-6 low at
    # 1e-12, 2.6e-5 high at 1e-14, 64.22 at 1e-15 and inf from 1e-16. The
    # tail's own quantile is within a few ulps of the exact value. A
    # one-sided bound at alpha / 2 has the same tail, so the same value
    # (the 50:50 chi-bar-square's upper quantile at alpha / 2).
    exact = _CHI2_1_UPPER[alpha]
    two = search.critical_value(alpha, "two-sided")
    assert two == pytest.approx(exact, rel=4e-15, abs=0)
    assert search.critical_value(alpha / 2, "lower") == two
    assert search.critical_value(alpha / 2, "upper") == two


@pytest.mark.parametrize("alpha", [1e-12, 1e-15])
def test_a_bound_at_a_tiny_level_is_the_closed_form_one(alpha):
    # An Exponential's profile deviance in its rate is closed form,
    # 2 [d log(lam_hat / lam) - d + lam T]: its likelihood-ratio interval
    # is where that reaches the chi-squared quantile. At 1e-15 the old
    # critical value (64.22 for 64.43) put the ends 1.1% and 0.2% inside.
    x = np.array([0.4, 1.1, 1.7, 2.2, 3.0, 3.6, 4.9, 6.1, 7.4, 9.8])
    model = surv.Exponential.fit(x)
    d, total = x.size, x.sum()
    lam_hat = d / total
    crit = _CHI2_1_UPPER[alpha]

    def excess(lam):
        return 2 * (d * np.log(lam_hat / lam) - d + lam * total) - crit

    lower = brentq(excess, lam_hat * 1e-6, lam_hat, xtol=1e-16, rtol=1e-15)
    upper = brentq(excess, lam_hat, lam_hat * 1e3, xtol=1e-16, rtol=1e-15)
    got = model.param_cb("failure_rate", alpha_ci=alpha, method="lr")
    np.testing.assert_allclose(got, [lower, upper], rtol=1e-8)


def _limit_and_crit(searches, alpha_ci, bound):
    """A model's first limit fit (``LimitFit``; an ExpoWeibull's power
    law, its Frechet second), its searches, and the critical value its
    region has within the model's at ``alpha_ci``."""
    fit = searches._lr_limit_fits()[0]
    theirs = fit.model._lr_searches()
    crit = search.critical_value(alpha_ci, bound)
    d = 2.0 * (theirs._lr_reference_nll() - searches._lr_reference_nll())
    assert 0.0 < d < crit
    return fit, theirs, crit - d


def test_an_offset_band_reaches_the_limit_model():
    # An offset LogNormal tends to the Normal as its offset runs to minus
    # infinity (sigma -> 0, mu -> infinity), and members as near it as any
    # are in the region where its deviance is below the critical value.
    # The band's search followed the valley there and stopped where it
    # stalled: the 99% Hf(6) upper bound was 0.2039, or 0.1016 with a
    # change of one ulp in the critical value. It is the Normal's own
    # bound over its part of the region, and so is the Hf(13) lower one.
    model = _fresh("LogNormal[offset]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        band = model.cb(
            [6.0, 13.0], on="Hf", alpha_ci=0.01, bound="two-sided", method="lr"
        )
    searches = model._lr_extended()
    fit, theirs, crit = _limit_and_crit(searches, 0.01, "two-sided")
    assert fit.model.dist.name == "Normal"
    limit_band = theirs._cb_lr_at(
        np.array([6.0, 13.0]), "Hf", crit, "two-sided"
    )
    assert band[0, 1] == limit_band[0, 1]
    assert band[1, 0] == limit_band[1, 0]
    # The Normal's extreme, found directly, is the bound; members of the
    # family down the valley to it have its deviance and value in the
    # limit.
    m, s = _normal_extreme(theirs, 6.0, crit)
    assert np.isclose(float(surv.Normal.Hf(6.0, m, s)), band[0, 1], rtol=1e-6)
    depth = 1e7
    phi = np.array(
        [m - depth * np.exp(0.5 * (s / depth) ** 2), np.log(depth), s / depth]
    )
    deviance = 2.0 * (searches._lr_neg_ll(phi) - searches._lr_reference_nll())
    assert abs(deviance - search.critical_value(0.01, "two-sided")) < 1e-4
    hf = float(np.ravel(model.dist.Hf(np.array([6.0 - phi[0]]), *phi[1:]))[0])
    assert abs(hf - band[0, 1]) < 1e-6 * band[0, 1]


def _normal_extreme(searches, x, crit):
    """Where a Normal's Hf(x) is largest over its region at ``crit``,
    found directly (SLSQP on mu and log sigma)."""
    nll_hat = searches._lr_reference_nll()

    def theta(v):
        return np.array([v[0], np.exp(v[1])])

    res = minimize(
        lambda v: -float(np.log(surv.Normal.Hf(x, *theta(v)))),
        [searches.params[0], np.log(searches.params[1])],
        method="SLSQP",
        constraints=[
            {
                "type": "ineq",
                "fun": lambda v: crit
                - 2.0 * (searches._lr_neg_ll(theta(v)) - nll_hat),
            }
        ],
        options={"ftol": 1e-14, "maxiter": 500},
    )
    return theta(res.x)


def test_an_offset_parameter_runs_to_the_limit_with_the_offset():
    # Where the offset's interval runs to minus infinity (the Normal in
    # the region), mu runs to infinity and sigma to 0 on the way to the
    # Normal: their sides are those edges. Their walks lost the valley
    # and read a crossing that was not there (mu's 80% upper bound 7.29).
    model = _fresh("LogNormal[offset]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gamma = model.param_cb("gamma", alpha_ci=0.2, method="lr")
        mu = model.param_cb("mu", alpha_ci=0.2, method="lr")
        sigma = model.param_cb("sigma", alpha_ci=0.2, method="lr")
    assert gamma[0] == -np.inf
    assert mu[1] == np.inf
    assert sigma[0] == 0.0


def test_an_expo_weibull_bound_reaches_its_power_law_limit():
    # As beta grows with mu falling, the ExpoWeibull tends to the power
    # law (x/alpha)**(beta mu) up to alpha, the four-parameter Beta with
    # a = 0 and its second shape 1. The 95% qf(0.2) upper bound is that
    # limit's: the searches found 7.94364 and 7.94366 down the valley,
    # each short of it by where they stopped.
    model = _fresh("ExpoWeibull")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = model.quantile_cb([0.2], alpha_ci=0.05, method="lr")
    searches = model._lr_searches()
    fit, theirs, crit = _limit_and_crit(searches, 0.05, "two-sided")
    assert fit.model.dist.name == "Beta4"
    np.testing.assert_array_equal(fit.model.params[1:3], [1.0, 0.0])
    fns = fit.model._lr_plain_fns("qf", [0.2])
    limit = theirs._summary_cb_lr_at(fns, crit, "two-sided", "qf")
    assert found[0, 1] == limit[0, 1]


def _normal_like(name):
    """Data a family's offset limit fits: a Normal's for the LogNormal,
    the Gamma and the generalised families, the smallest extreme value's
    for the Weibull and a Logistic's for the LogLogistic."""
    rng = np.random.default_rng(12345)
    if name == "Weibull":
        return 50.0 - 5.0 * rng.gumbel(size=40)
    if name == "LogLogistic":
        return rng.logistic(50.0, 3.0, 40)
    return rng.normal(50.0, 5.0, 40)


def _member(name, limit, depth):
    """The member of the family ``depth`` along the valley to ``limit``
    (matched to its location and scale), as ``(gamma, *core)``."""
    a, b = limit.params[:2]
    if name in ("LogNormal", "GeneralizedGamma", "GeneralizedF"):
        # The shifted lognormal (GeneralizedGamma Q -> 0; GeneralizedF
        # Q -> 0 and P -> 0)
        core = [np.log(depth) - 0.5 * (b / depth) ** 2, b / depth]
        shapes = {"GeneralizedGamma": [1e-12], "GeneralizedF": [1e-12, 1e-10]}
        core += shapes.get(name, [])
        return np.array([a - depth, *core])
    if name == "Gamma":
        # shape depth**2, rate depth / sd
        return np.array([a - depth * b, depth**2, depth / b])
    if name == "Weibull":
        # shape depth, scale depth * the Gumbel's scale
        return np.array([a - depth * b, depth * b, depth])
    # LogLogistic: scale depth, shape depth / the Logistic's scale
    return np.array([a - depth, depth, depth / b])


@pytest.mark.parametrize(
    "name", ["LogNormal", "Gamma", "Weibull", "LogLogistic"]
)
def test_each_offset_family_limit_sides_run_along_the_valley(name):
    # Each family's limit sides (``_offset_limit_sides``) are checked
    # against the valley itself: the members matched to the limit's fit,
    # deeper and deeper, have deviances rising to the limit's own, d,
    # below the 95% critical value, and on each listed side the parameter
    # runs that way (a Gamma's rate up: it is sqrt(shape) / sd). The
    # searches put those sides at the edge, and the others where the
    # profile crosses.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(surv, name).fit(_normal_like(name), offset=True)
        searches = model._lr_extended()
        (fit,) = searches._lr_limit_fits()
        nll_hat = searches._lr_reference_nll()
        d = 2.0 * (fit.model._lr_searches()._lr_reference_nll() - nll_hat)
        assert 0.0 < d < CRIT_95
        assert fit.path == (0, -1.0)
        depths = [1e2, 1e3, 1e4, 1e5]
        members = [_member(name, fit.model, depth) for depth in depths]
        deviances = [
            2.0 * (searches._lr_neg_ll(phi) - nll_hat) for phi in members
        ]
        assert np.all(np.diff(deviances) > 0)
        assert abs(deviances[-1] - d) < 1e-2 * d
        for idx, direction in fit.sides:
            assert np.all(direction * np.diff([p[idx] for p in members]) > 0)
        names = ["gamma", *model.dist.parameter_names]
        bounds = [model.param_cb(n, alpha_ci=0.05, method="lr") for n in names]
    edge = {0: 0.0, 1: np.inf}
    listed = {(0, 0)} | {
        (idx, int(direction > 0)) for idx, direction in fit.sides
    }
    for idx, interval in enumerate(bounds):
        for side in (0, 1):
            value = interval[side]
            if idx == 0 and side == 0:
                assert value == -np.inf
            elif (idx, side) in listed:
                assert value == edge[side]
            else:
                assert np.isfinite(value) and value != edge[side]


def test_an_offset_gamma_rate_crosses_below_and_runs_to_the_normal_above():
    # The rate's lower bound is a crossing of its profile, not the edge:
    # the rate runs up, not down, to the Normal. With the side the wrong
    # way the 95% interval on beta was [0, inf]; it is [0.178, inf].
    x = _normal_like("Gamma")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Gamma.fit(x, offset=True)
        lower, upper = model.param_cb("beta", alpha_ci=0.05, method="lr")
    assert upper == np.inf
    searches = model._lr_extended()
    nll_hat = searches._lr_reference_nll()
    # The profile there: the least nll over the offset and the shape
    # (the shape on the log scale), from the fit's
    start = [model.gamma, np.log(model.params[0])]
    for beta, below in ((lower, None), (0.2, True), (0.15, False)):
        res = minimize(
            lambda v: searches._lr_neg_ll(
                np.array([v[0], np.exp(v[1]), beta])
            ),
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
        )
        deviance = 2.0 * (res.fun - nll_hat)
        if below is None:
            assert abs(deviance - CRIT_95) < 1e-4
        else:
            assert (deviance < CRIT_95) == below


def test_a_limit_beyond_the_level_is_not_taken():
    # The Normal an offset LogNormal tends to is d = 0.70 from the
    # supremum here: at a level whose critical value is below d, the
    # limit is not in the region and changes nothing, and mu has an
    # upper bound again.
    x = _normal_like("LogNormal")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.LogNormal.fit(x, offset=True)
        searches = model._lr_extended()
        (fit,) = searches._lr_limit_fits()
        d = 2.0 * (
            fit.model._lr_searches()._lr_reference_nll()
            - searches._lr_reference_nll()
        )
        crit = search.critical_value(0.5, "two-sided")
        assert crit < d
        assert searches._lr_limit_deviance(fit, crit) is None
        t = np.array([45.0, 55.0])
        band = model.cb(t, on="sf", alpha_ci=0.5, method="lr")
        members = searches._cb_lr_at(t, "sf", crit, "two-sided")
        mu = model.param_cb("mu", alpha_ci=0.5, method="lr")
    np.testing.assert_array_equal(band, members)
    assert np.all(np.isfinite(mu))


@pytest.mark.parametrize("name", ["GeneralizedGamma", "GeneralizedF"])
def test_a_generalised_family_offset_limit_is_the_normal_without_sides(name):
    # The shifted lognormal is a member of the GeneralizedGamma (Q -> 0)
    # and of the GeneralizedF, so the Normal it tends to is in the
    # closure of either family: a candidate, with no parameter sides
    # (the family's other limits as the offset runs off are not listed).
    # Members along the lognormal's valley rise to the Normal's deviance,
    # below the 99% critical value (4.51 against 6.63 for the
    # GeneralizedGamma), so the limit is in the region: the
    # GeneralizedGamma's offset's lower side is the edge, -inf, and the
    # limit is taken. (Its profile search along that valley used to stop
    # where it met a zero likelihood, the side read nan and the limit was
    # not taken, #1697.) The GeneralizedF's lower side is not found on
    # these data (nan; #1697 does not reach it), so its limit, 5.52, is
    # not taken. Walked to its first crossing, which it does not reach
    # before the Normal's deviance (#1690), it is -inf too, and the limit
    # is taken -- where the fit stopped as it does locally. The offset
    # GeneralizedF fit has no finite maximum (it stops with a warning at
    # Q about 99, P about 8500), and where it stops differs by platform:
    # on one Linux 3.13 runner in four (16 Dec 2026) the offset's lower
    # side came out finite and the limit was not taken. So for the
    # GeneralizedF only the limit's candidacy is asserted, not that it is
    # taken (the maintainer's decision of 16 Dec 2026; a known limitation
    # in the changelog).
    x = _normal_like(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(surv, name).fit(x, offset=True)
        searches = model._lr_extended()
        (fit,) = searches._lr_limit_fits()
        nll_hat = searches._lr_reference_nll()
        d = 2.0 * (fit.model._lr_searches()._lr_reference_nll() - nll_hat)
        deviances = [
            2.0
            * (searches._lr_neg_ll(_member(name, fit.model, depth)) - nll_hat)
            for depth in (1e2, 1e3, 1e4, 1e5)
        ]
        crit = search.critical_value(0.01, "two-sided")
        taken = searches._lr_limit_deviance(fit, crit)
        offset = model.param_cb("gamma", alpha_ci=0.01, method="lr")
    assert fit.model.dist.name == "Normal"
    assert fit.sides == () and fit.path == (0, -1.0)
    assert np.all(np.diff(deviances) > 0)
    assert abs(deviances[-1] - d) < 1e-2 * d
    assert d < crit
    if name == "GeneralizedF":
        return
    assert taken == d
    assert offset[0] == -np.inf


def test_expo_weibull_limit_sides_run_along_the_valley():
    # The ExpoWeibull's power law is reached with beta running up (its
    # path) and mu down (its side), alpha just above the largest time:
    # members along that valley come to the limit's deviance, below the
    # 95% critical value, and the searches put beta's upper side and
    # mu's lower side at the edge.
    model = _fresh("ExpoWeibull")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        searches = model._lr_searches()
        # the power law; the Frechet (mu's upper side) is the second
        fit, frechet = searches._lr_limit_fits()
        assert fit.path == (1, 1.0) and fit.sides == ((2, -1.0),)
        assert frechet.path == (2, 1.0)
        p, _, _, b = fit.model.params
        nll_hat = searches._lr_reference_nll()
        d = 2.0 * (fit.model._lr_searches()._lr_reference_nll() - nll_hat)
        assert 0.0 < d < CRIT_95
        members = [
            np.array([b * (1.0 + np.log(B) / B), B, p / B])
            for B in (1e3, 1e4, 1e5, 1e6)
        ]
        deviances = [
            2.0 * (searches._lr_neg_ll(theta) - nll_hat) for theta in members
        ]
        beta = model.param_cb("beta", alpha_ci=0.05, method="lr")
        mu = model.param_cb("mu", alpha_ci=0.05, method="lr")
    assert np.all(np.diff(np.abs(np.array(deviances) - d)) < 0)
    assert abs(deviances[-1] - d) < 1e-2 * d
    assert np.all(np.diff([theta[2] for theta in members]) < 0)
    assert beta[1] == np.inf and mu[0] == 0.0
    assert np.isfinite(beta[0]) and np.isfinite(mu[1])


def test_a_band_stays_in_the_piece_of_the_region_with_the_estimate():
    # The searches run in the box of the parameters' intervals, which
    # holds the piece of the region that holds the estimate. An offset
    # Gamma's region has a second piece at its offset's corner (the
    # offset on the first failure, a shape below 1: the likelihood there
    # is unbounded), and the walk of the rate down to 0 found its profile
    # minimum there, outside the offset's interval. The search for the
    # extreme from that walk's deepest point ended in that piece: the
    # 80% one-sided qf(0.5) upper bound was 29.43, where the piece that
    # holds the estimate reaches 14.57 (its profile deviance's first
    # crossing of the critical value, by lr_reference).
    model = _fresh("Gamma[offset]")
    kept = []
    run = search._PsiBoundSearch.run

    def keep(self, *args, **kwargs):
        out = run(self, *args, **kwargs)
        kept.append(self)
        return out

    with warnings.catch_warnings(), pytest.MonkeyPatch.context() as mp:
        warnings.simplefilter("ignore")
        mp.setattr(search._PsiBoundSearch, "run", keep)
        upper = model.quantile_cb(
            [0.5], alpha_ci=0.2, bound="upper", method="lr"
        )
    assert 14.5 < upper[0] < 14.6
    (found,) = kept
    for _, u in found.known + found.reached:
        np.testing.assert_array_equal(
            u, model._lr_extended()._lr_start(u, found.box)
        )


# -- the Wald covariance the searches read ------------------------------------


def _weibull_fit():
    x = np.random.default_rng(1574).weibull(1.8, 30) * 20.0
    return surv.Weibull.fit(x)


_LR_CALLS = {
    "param_cb": lambda m: m.param_cb("beta", alpha_ci=0.1, method="lr"),
    "cb": lambda m: m.cb([10.0, 20.0], on="sf", alpha_ci=0.1, method="lr"),
    "likelihood_contour": lambda m: m.likelihood_contour(alpha_ci=0.1),
}


@pytest.mark.parametrize("call", sorted(_LR_CALLS))
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda h: np.diag(h), id="1-D"),
        pytest.param(lambda h: float(h[0, 0]), id="scalar"),
        pytest.param(lambda h: np.stack([h, h]), id="3-D"),
        pytest.param(lambda h: np.eye(3), id="wrong-size"),
    ],
)
def test_a_malformed_covariance_is_refused(call, bad):
    # The searches read the covariance in one place (``_lr_wald_cov``),
    # which refuses anything but a matrix with a row for each parameter:
    # it fell back to no scale (the contour's rays evenly spaced in the
    # search coordinates) or raised an IndexError deep in a search.
    model = _weibull_fit()
    model.hess_inv = bad(np.asarray(model.hess_inv, dtype=float))
    with pytest.raises(ValueError, match=r"'hess_inv'.*\(2, 2\) matrix"):
        _LR_CALLS[call](model)


@pytest.mark.parametrize("call", sorted(_LR_CALLS))
def test_a_covariance_given_as_lists_is_the_matrix(call):
    model = _weibull_fit()
    want = _LR_CALLS[call](model)
    listed = _weibull_fit()
    listed.hess_inv = np.asarray(listed.hess_inv, dtype=float).tolist()
    got = _LR_CALLS[call](listed)
    if call == "likelihood_contour":
        want, got = want.points, got.points
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


class _TwoPieces:
    """A toy likelihood of two parameters whose region at ``crit = 1`` has
    two pieces: one about the estimate (0, 0), one about (5, 0)."""

    params = np.array([0.0, 0.0])

    @staticmethod
    def _lr_neg_ll(theta):
        x, y = theta
        return min(x**2 + y**2, (x - 5.0) ** 2 + y**2)

    @staticmethod
    def _lr_start(u, box):
        lo = [b[0] for b in box]
        hi = [b[1] for b in box]
        return np.clip(u, lo, hi)


def _toy_search(box=((-10.0, 10.0), (-10.0, 10.0)), support=None):
    from surpyval._likelihood_ratio.search import _LRCoord, _PsiBoundSearch

    s = _PsiBoundSearch.__new__(_PsiBoundSearch)
    s.model = _TwoPieces()
    s.psi_of = lambda theta: float(theta[0])
    s.free = [0, 1]
    s.crit = 1.0
    s.theta_hat = np.array([0.0, 0.0])
    s.nll_hat = 0.0
    s.free_coords = [_LRCoord(None, None), _LRCoord(None, None)]
    s.u_hat = np.array([0.0, 0.0])
    s.box = [tuple(b) for b in box]
    s.support = support
    s.nll_seen = {}
    s.psi_kept = {}
    s.known = []
    s.unsettled = set()
    s.unsettled_sides = set()
    s.settled_at = None
    return s


def _seen(s, *points):
    for p in points:
        u = np.array(p, dtype=float)
        s.nll_seen[u.tobytes()] = (u, s.model._lr_neg_ll(u))
        s.psi_kept[u.tobytes()] = float(u[0])


def test_a_point_inside_from_another_piece_is_not_taken():
    # (5, 0) is in the region (deviance 0) and in the box, but the line
    # from the estimate to it leaves the region: the other piece. The
    # most extreme point of the estimate's own piece, (0.6, 0) at a
    # deviance of 0.72, is taken.
    s = _toy_search()
    _seen(s, (5.0, 0.0), (0.45, 0.1), (0.2, 0.0), (0.6, 0.0))
    psi, u = s.inside_extreme(1.0, 0.3)
    assert psi == 0.6 and s.joined(u, s.crit)
    assert not s.joined(np.array([5.0, 0.0]), s.crit)


def test_a_point_inside_is_taken_only_in_the_region_box_and_support():
    # (0.6, 0) has a deviance of 0.72 and is inside the region, (0.75, 0)
    # of 1.125 and is not; the box, and then the support, refuse (0.6, 0).
    s = _toy_search(box=((-10.0, 0.55), (-10.0, 10.0)))
    _seen(s, (0.75, 0.0), (0.6, 0.0), (0.5, 0.0))
    assert s.inside_extreme(1.0, 0.3)[0] == 0.5
    s = _toy_search(support=lambda theta: np.array([0.52 - theta[0]]))
    _seen(s, (0.6, 0.0), (0.5, 0.0))
    assert s.inside_extreme(1.0, 0.3)[0] == 0.5
    # Within the checks' hair of the answer: not taken
    s = _toy_search()
    _seen(s, (0.3 + 1e-7, 0.0))
    assert s.inside_extreme(1.0, 0.3) is None


def test_points_of_one_refused_extreme_are_tried_once():
    # A search's steps along the other piece's boundary leave many points
    # within the checks' hair of one another, more than the tries allowed;
    # the line test refuses the first, and the rest are passed over, so
    # the estimate's own piece's point is still reached.
    from surpyval._likelihood_ratio.search import _LR_JOIN_TRIES

    s = _toy_search()
    others = [(5.0 + 1e-8 * k, 0.0) for k in range(2 * _LR_JOIN_TRIES)]
    _seen(s, *others, (0.6, 0.0))
    psi, _ = s.inside_extreme(1.0, 0.3)
    assert psi == 0.6


def test_a_failed_or_infinite_side_takes_no_point_inside():
    s = _toy_search()
    _seen(s, (0.6, 0.0))
    assert s.inside_extreme(1.0, np.nan) is None
    assert s.inside_extreme(1.0, np.inf) is None
    s._solve_side = lambda direction: np.nan
    assert np.isnan(s.solve_side(1.0))


def test_a_side_settles_from_the_answer_and_from_the_point_inside():
    # The further of the two settled answers is kept: here the answer's
    # (0.65) beyond the point inside's (0.6), as a boundary walked further
    # from the answer than from the point (WeibullZeroInflated's mean).
    s = _toy_search()
    _seen(s, (0.6, 0.0))
    s._solve_side = lambda direction: 0.3
    settled = {0.3: 0.65, 0.6: 0.6}
    s.settle = lambda direction, answer: settled[answer]
    assert s.solve_side(1.0) == 0.65
    settled = {0.3: 0.3, 0.6: 0.7}
    assert s.solve_side(1.0) == 0.7
    # settled from the point inside but not out to the boundary (its
    # deviance 0.72 against 1): the side is unsettled, and warns
    assert s.unsettled_sides == {1.0}
