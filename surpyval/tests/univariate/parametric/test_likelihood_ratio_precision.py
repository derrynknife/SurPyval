"""The likelihood-ratio searches' check of a far root at 50 digits (#1690
step 2, ``surpyval._likelihood_ratio.precision``).

A root the walk finds far out (a parameter at it more than 1e8 times from
its estimate, or a denormal) is kept only where the profile deviance at
50 digits is the critical value: the maintainer's references are an
ExpoWeibull ``mu`` root at 5.07e13, which stands, and a NegativeBinomial
``r`` root at 5.7e15, which does not. mpmath is optional
(``surpyval[precision]``): the tests that need its result skip without
it (``needs_mpmath``), and the ones at the end run with it hidden.
"""

import sys
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._likelihood_ratio import precision, search
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.recurrent.software._likelihood_ratio import (
    littlewood_verrall_region,
)
from surpyval.tests._helpers import PAST_TESTED, fresh_conformance_fit
from surpyval.univariate.regression._likelihood_ratio import LikelihoodRegion

CRIT_95 = 3.841458820694124

needs_mpmath = pytest.mark.skipif(
    not precision.available(),
    reason="mpmath is not installed (pip install surpyval[precision])",
)


@pytest.fixture
def no_mpmath(monkeypatch):
    """mpmath hidden, as where it is not installed: importing it fails."""
    monkeypatch.setitem(sys.modules, "mpmath", None)


@pytest.mark.parametrize(
    "name",
    [
        "ExpoWeibull",
        "NegativeBinomial",
        "GeneralizedF",
        "Weibull",
        "Gamma",
        "LogNormal",
        "Weibull[offset]",
        "Gamma[offset]",
        "LogNormal[offset]",
    ],
)
@needs_mpmath
def test_the_likelihood_at_50_digits_is_the_doubles_at_the_fit(name):
    # Each family's own functions at 50 digits, assembled over the data's
    # rows (``parametric_neg_ll``), give the likelihood the searches use,
    # for the plain searches and an offset model's own (offset searched)
    model = fresh_conformance_fit(name)
    searches = [model._lr_searches()]
    if model.offset:
        searches.append(model._lr_extended())
    for s in searches:
        neg_ll = s._lr_problem().mp_neg_ll()
        assert neg_ll is not None
        theta = np.asarray(s.params, dtype=float)
        got = float(neg_ll([precision.mpmath.mpf(v) for v in theta]))
        assert got == pytest.approx(s._lr_raw_neg_ll(theta), rel=1e-13)


@needs_mpmath
def test_the_littlewood_verrall_likelihood_at_50_digits():
    model = fresh_conformance_fit("LittlewoodVerrall")
    region = littlewood_verrall_region(model)
    got = float(
        region.mp_neg_ll([precision.mpmath.mpf(v) for v in model.params])
    )
    assert got == pytest.approx(region.neg_ll(model.params), rel=1e-13)


def test_a_root_is_far_beyond_a_factor_of_1e8_or_at_a_denormal():
    hat = [2.0, 0.5, 0.0]
    assert not precision.is_far([2e7, 1e-8, 5.0], hat)
    assert precision.is_far([3e8, 0.5, 0.0], hat)
    # (falling towards 0 is not far for that alone: a frailty variance
    # at its edge; a denormal is)
    assert not precision.is_far([2.0, 4e-20, 0.0], hat)
    assert precision.is_far([2.0, 0.5, 2e8], hat)
    assert precision.is_far([2.0, 5e-324, 0.0], hat)


def test_a_root_at_the_bottom_of_the_doubles_is_far():
    # A search held at the end of its coordinate stops a hair above the
    # smallest normal double: 2.2300e-308 was taken for a place it came to.
    hat = [2.0, 0.5, 0.0]
    tiny, lowest = np.finfo(float).tiny, precision.LOWEST
    for low in (tiny, 1.0023 * tiny, np.nextafter(lowest, 0.0)):
        assert precision.is_far([2.0, low, 0.0], hat)
        assert precision.is_far([2.0, 0.5, -low], hat)
    for high in (lowest, np.nextafter(lowest, 1.0)):
        assert not precision.is_far([2.0, high, 0.0], hat)
        assert not precision.is_far([2.0, 0.5, -high], hat)
    # (one that rests there because its best value is 0 is not far, and says
    # nothing of the others)
    at_rest = [2.0, 0.5, tiny]
    assert not precision.is_far(at_rest, hat, lambda j: j == 2)
    assert precision.is_far([2.0, tiny, tiny], hat, lambda j: j == 2)
    assert precision.is_far([3e8, 0.5, tiny], hat, lambda j: j == 2)


@needs_mpmath
def test_the_expo_weibull_mu_root_at_5e13_stands():
    # The Frechet law's 4.2166 is above 3.84: the profile crosses on the
    # way to it, at 5.07e13, and at 50 digits the deviance there is the
    # critical value, to within the walk's own tolerance on a root,
    # _LR_RESOLVED (1e-3): checked here at the bound found.
    #
    # Where the root lies is as well determined as that allows, and no
    # better. At 50 digits the profile's slope there is dD/d(log mu) =
    # 0.01168, so a deviance within 1e-3 of crit places mu to within
    # 1e-3 / 0.01168 = 8.6% (relative); the doubles' deviance, 1e-8 below
    # crit at both, places it to about 1e-6. numpy 2.5 / scipy 1.18 give
    # 5.07351348e13, numpy 2.4 / scipy 1.17 5.07351406e13 (on Python 3.11
    # and 3.13 alike): 1.1e-7 apart, and at 50 digits D - crit is
    # -1.21e-8 and -1.08e-8, both crossings. A pin of the location to
    # 1e-8 asked more than the profile's conditioning gives (#1690).
    from scipy.stats import chi2

    from surpyval._likelihood_ratio.search import _LR_RESOLVED, _LRPath

    model = fresh_conformance_fit("ExpoWeibull")
    upper = model.param_cb("mu", alpha_ci=0.05, method="lr")[1]
    searches = model._lr_searches()
    # (a root rejected at 50 digits would leave the side open, infinite)
    assert upper == pytest.approx(5.0735e13, rel=_LR_RESOLVED / 0.01168)
    # The profile at the bound at 50 digits, its nuisances from a path of
    # the searches' own solves out to it
    coords, _ = searches._lr_coords()
    hat = np.asarray(searches.params, dtype=float)
    path = _LRPath()
    for mu in np.geomspace(hat[2], upper, 16):
        searches._profile_neg_ll(2, float(mu), path=path)
    theta = hat.copy()
    theta[2] = upper
    theta[:2] = [coords[j].from_u(v) for j, v in zip((0, 1), path.u[-1])]
    neg_ll, _ = searches._lr_mp_neg_ll()
    d = precision.deviance_at(neg_ll, theta, hat, [0, 1], coords)
    assert abs(d - chi2.isf(0.05, 1)) <= _LR_RESOLVED
    # and the check of a far root keeps it: a genuine root is not rejected
    assert precision.is_far(theta, hat)
    kept, d50 = precision.check_root(
        neg_ll, theta, hat, [0, 1], coords, chi2.isf(0.05, 1), _LR_RESOLVED
    )
    assert kept and d50 == pytest.approx(d, abs=1e-12)


#: The ExpoWeibull ``beta`` lower bound at 1e-10, one-sided: its critical
#: value, chi2.isf(2e-10, 1).
CRIT_BETA = 40.466657914936384

#: The point the walk read a crossing at, by the doubles: ``beta`` =
#: 0.0052, ``alpha`` stuck at the smallest denormal, 5e-324 (its value at
#: 50 digits is near e^-1107), and ``mu`` where the doubles' solve left
#: it (1.25e21). The check at 50 digits polishes the nuisances from here;
#: from ``mu`` anywhere in 1e19 to 1e40 it finds the same minimum.
BETA_ROOT = (5e-324, 0.0052, 1.25e21)


def _expo_weibull_beta_check():
    """The ExpoWeibull fit's searches, and the arguments the check of a
    far root takes for the ``beta`` root the doubles lost (``BETA_ROOT``):
    the likelihood at 50 digits, the point, the estimate, the free
    (nuisance) parameters ``alpha`` and ``mu``, and the coordinates."""
    model = fresh_conformance_fit("ExpoWeibull")
    s = model._lr_searches()
    coords, _ = s._lr_coords()
    neg_ll, _ = s._lr_mp_neg_ll()
    hat = np.asarray(s.params, dtype=float)
    return model, s, (neg_ll, np.array(BETA_ROOT), hat, [0, 2], coords)


@needs_mpmath
def test_an_expo_weibull_beta_lower_bound_at_1e_10_is_the_edge():
    # Along the valley to the Frechet law (beta to 0) the profile tends to
    # the Frechet's 4.2166, below the critical value 40.47: no beta is
    # excluded, and the bound is the edge, 0, by its limit (not an open
    # side, so no warning). Where the walk meets the crossing the doubles
    # read at beta = 0.0052 (``BETA_ROOT``), the check at 50 digits
    # rejects it (below); where the platform's last bits take the walk
    # past it another way (to the limit, or with no crossing read), the
    # side is the same edge. Either way a positive bound, or an open side,
    # is the defect this guards against.
    model = fresh_conformance_fit("ExpoWeibull")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", PAST_TESTED)
        lower = model.param_cb(
            "beta", alpha_ci=1e-10, bound="lower", method="lr"
        )
    assert lower[0] == 0.0


@needs_mpmath
def test_an_expo_weibull_beta_root_the_doubles_lost_is_rejected():
    # Along the valley to the Frechet law alpha is near exp(-1 / beta),
    # e^-1107 at beta = 0.0052, below the doubles' 5e-324: a walk, its
    # alpha stuck there, read 40.47 and a crossing. At 50 digits the
    # profile there is 4.17905 (4.17903 at the walk's 0.0052029; it tends
    # to the Frechet's 4.2166), so the root is not kept. Checked at that
    # point directly, not through whichever path a walk takes.
    from surpyval._likelihood_ratio.search import _LR_RESOLVED

    _, _, args = _expo_weibull_beta_check()
    neg_ll, theta, hat, free, coords = args
    # (far: alpha a denormal, so the check runs)
    assert precision.is_far(theta, hat)
    kept, d50 = precision.check_root(*args, CRIT_BETA, _LR_RESOLVED)
    assert not kept
    assert d50 == pytest.approx(4.17905, abs=1e-5)


@needs_mpmath
def test_the_searches_do_not_keep_the_expo_weibull_beta_root():
    # The searches' own check of a walk's root (``_lr_check_root``), given
    # a walk that carried the doubles' point at the root: not a root
    # ("steps" back to the last point below crit; a lower branch found by
    # the confirmation would not be one either)
    from surpyval._likelihood_ratio.search import _LRPath

    _, s, (_, theta, _, _, coords) = _expo_weibull_beta_check()
    w = coords[1].to_u(theta[1])
    path = _LRPath()
    path.add(w, np.array([coords[0].to_u(theta[0]), coords[2].to_u(theta[2])]))
    last = coords[1].to_u(0.006)
    status, at = s._lr_check_root(
        1, coords[1], path, w, CRIT_BETA, last, ("beta", "test")
    )
    assert status in ("steps", "branch")
    if status == "steps":
        assert at == last


@needs_mpmath
def test_the_negative_binomial_r_root_at_5e15_is_rejected():
    # The walk that read 3.84 at r = 5.7e15, p 1 less 5.6e-16, which no
    # double holds: at 50 digits the profile there is the shifted
    # Poisson's 2.3450655, the limit it tends to. (The walk now stops on
    # reaching that limit, step 1; this is the check by itself.)
    model = fresh_conformance_fit("NegativeBinomial")
    s = model._lr_searches()
    coords, _ = s._lr_coords()
    kept, d50 = precision.check_root(
        s._lr_problem().mp_neg_ll(),
        [5.7e15, 1.0 - 5.6e-16],
        model.params,
        [1],
        coords,
        CRIT_95,
        1e-3,
    )
    assert not kept
    assert d50 == pytest.approx(2.3450655, abs=1e-6)


def test_a_root_near_the_estimate_is_not_checked():
    model = fresh_conformance_fit("NegativeBinomial")
    s = model._lr_searches()
    coords, _ = s._lr_coords()
    kept, d50 = precision.check_root(
        s._lr_problem().mp_neg_ll(),
        [2.0 * model.params[0], model.params[1]],
        model.params,
        [1],
        coords,
        CRIT_95,
        1e-3,
    )
    assert kept and np.isnan(d50)


def test_a_far_root_no_likelihood_at_50_digits_can_check_is_not_kept():
    # Only where proven: a far root of a model without a likelihood at 50
    # digits is not reported as a bound (its side is open, with a warning)
    model = fresh_conformance_fit("NegativeBinomial")
    coords, _ = model._lr_searches()._lr_coords()
    kept, d50 = precision.check_root(
        None, [5.7e15, 1.0 - 5.6e-16], model.params, [1], coords, CRIT_95, 1e-3
    )
    assert not kept and np.isnan(d50)
    # (a root near the estimate is kept unchecked, as for any model)
    kept, _ = precision.check_root(
        None,
        [2.0 * model.params[0], model.params[1]],
        model.params,
        [1],
        coords,
        CRIT_95,
        1e-3,
    )
    assert kept


def test_a_walk_stops_where_a_crossing_could_not_be_shown():
    # A model with no likelihood at 50 digits: beyond the far threshold
    # a crossing could not be checked, so the walk stops there (a
    # JointFrailty's flat alpha walked 80 steps to 5e16, and its side
    # search sought a crossing out to 1.8e308: 389 s for four bounds)
    from surpyval._likelihood_ratio.search import _lr_walk

    seen = []

    def deviance(w):
        seen.append(w)
        return 2.96 * (1.0 - np.exp(-abs(w)))

    status, w = _lr_walk(
        deviance, 0.0, 1.0, 1.0, 3.84, 1e308, far=lambda v: v > 1e8
    )
    assert status == "steps"
    assert 1e8 < w < 1.6e8 * 1.6
    assert len(seen) < 45


@pytest.mark.parametrize(
    "censor, window",
    [(1, {"tl": 2.0}), (-1, {"tl": 2.0}), (2, {"tl": 2.0})]
    + [(1, {"tr": 60.0}), (-1, {"tr": 60.0})],
)
@needs_mpmath
def test_censored_rows_under_truncation_at_50_digits(censor, window):
    # A row censored on the side its window is truncated on: P(tl < X <= x)
    # for a left-censored row truncated on the left, P(x < X <= tr) for a
    # right-censored one truncated on the right, each divided by the
    # window's probability (the package's own likelihood, and the textbook
    # one). The 50-digit likelihood had F(x) and S(x) there: 108.81 against
    # 109.58 for six left-censored rows of 40.
    rng = np.random.default_rng(3)
    x = rng.weibull(1.5, 40) * 10 + 0.5
    c = np.zeros(40, int)
    c[:6] = censor
    if censor == 2:
        x = [[v, v + 3.0] if i < 6 else v for i, v in enumerate(x + 2)]
    elif "tl" in window:
        x = x + 2
    model = sp.Weibull.fit(x, c=c, **window)
    s = model._lr_searches()
    theta = np.asarray(s.params, dtype=float)
    got = float(
        s._lr_problem().mp_neg_ll()([precision.mpmath.mpf(v) for v in theta])
    )
    assert got == pytest.approx(s._lr_raw_neg_ll(theta), rel=1e-13)
    if censor == -1 and "tl" in window:
        # by hand: the left-censored rows' P(2 < X <= x), the window S(2)
        a, b = model.params
        d = model.surv_data
        F = lambda t: -np.expm1(-((t / a) ** b))  # noqa: E731
        xs = np.asarray(d.x, float).reshape(len(d.c), -1)[:, 0]
        hand = -sum(
            n
            * (
                np.log(F(v) - F(2.0))
                if ci == -1
                else np.log(b / a) + (b - 1) * np.log(v / a) - (v / a) ** b
            )
            - n * np.log1p(-F(2.0))
            for v, ci, n in zip(xs, d.c, d.n)
        )
        assert got == pytest.approx(hand, rel=1e-12)


@needs_mpmath
def test_a_window_in_the_far_lower_tail_keeps_its_digits():
    # An interval [1, 2] where a Weibull of scale 1000 and shape 40 puts
    # 1e-120 of its mass: S(1) - S(2) is 1 - 1 at 50 digits, and the
    # likelihood read infinite; from the lower tail it is the doubles'.
    from surpyval.utils.surpyval_data import SurpyvalData

    d = SurpyvalData([[1.0, 2.0], 900.0, 1100.0], [2, 0, 0])
    f = precision.parametric_neg_ll(sp.Weibull, d)
    mp = precision.mpmath
    with mp.workdps(50):
        got = float(f([mp.mpf(1000), mp.mpf(40)]))
    want = float(sp.Weibull._neg_ll_func(d, 1000.0, 40.0, 0.0, 0.0, 1.0))
    assert np.isfinite(got)
    assert got == pytest.approx(want, rel=1e-13)


def _half_steep_region():
    # A region whose likelihood at 50 digits is half as steep in log a as
    # the doubles' (standing for a profile the doubles lost far out): the
    # walk's crossing at a = 3.25e8 is far, and at 50 digits the deviance
    # there is 1.92, not 3.84
    mp = precision.mpmath

    def neg_ll(th):
        a, b = th
        if a <= 0:
            return np.inf
        u = np.log(a)
        return 0.5 * (u / 10.0) ** 2 + 0.5 * (b - 0.1 * u) ** 2 + 5.0

    def mp_neg_ll(th):
        a, b = th
        u = mp.log(a)
        return (u / 10) ** 2 / 4 + (b - u / 10) ** 2 / 2 + 5

    region = LikelihoodRegion(
        neg_ll,
        [1.0, 0.0],
        ["a", "b"],
        [(0, None), (None, None)],
        set(),
        np.array([[100.0, 10.0], [10.0, 2.0]]),
    )
    region.mp_neg_ll = mp_neg_ll
    return region


@needs_mpmath
def test_a_root_not_kept_is_not_found_again_by_the_side_search():
    # Rejected, the side was out of steps a hair inside the root, and the
    # side search solved the same doubles' crossing again and returned it,
    # with no warning. It is open, with a warning naming the root.
    region = _half_steep_region()
    with pytest.warns(RuntimeWarning) as caught:
        # (two-sided 95%: crit 3.84, the crossing far; one-sided, at 2.71,
        # it is at 1.4e7, near enough to stand unchecked)
        got = profile_bounds(region, "a", 0.05, "two-sided")
    assert got[1] == np.inf
    ((at, d50, has_mp),) = region.__dict__["_lr_rejected"].values()
    assert has_mp and at == pytest.approx(3.25e8, rel=1e-3)
    # the profile at 50 digits, by hand: ln(a)^2 / 400 above the fit at
    # b's minimum, a deviance of ln(a)^2 / 200 (the doubles' is twice it)
    assert d50 == pytest.approx(np.log(at) ** 2 / 200, rel=1e-6)
    message = " ".join(str(w.message) for w in caught)
    assert "At 50 digits the deviance there is 1.92" in message
    assert "below the critical value: the profile has not crossed" in message
    assert "method='wald' or method='bootstrap'" in message


@needs_mpmath
def test_the_end_solved_once_does_not_change_the_band_starts():
    # The deviance at the end of the coordinate is solved once a side and
    # kept for every level: on a copy of the walk's path, so the band's
    # start points do not depend on the level asked first.
    def make():
        def neg_ll(th):
            a, b = th
            if a <= 0:
                return np.inf
            u = np.log(a)
            return (
                1.4 * (1 - np.exp(-u * u / 50.0))
                + 0.5 * (b - 0.01 * np.tanh(u)) ** 2
                + 5.0
            )

        return LikelihoodRegion(
            neg_ll,
            [1.0, 0.0],
            ["a", "b"],
            [(0, None), (None, None)],
            set(),
            np.array([[50 / 2.8, 0.0], [0.0, 1.0]]),
        )

    c95, c99 = 3.841458820694124, 6.6348966010212145
    points = []
    for order in ((c95, c99), (c99, c95)):
        region = make()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for crit in order:
                region._lr_param_side(0, crit, 1.0)
        kept = region.__dict__["_lr_points"]
        points.append(
            {k[1]: sorted(float(p[0]) for p in v) for k, v in kept.items()}
        )
    assert points[0] == points[1]


@needs_mpmath
def test_a_profile_newton_cannot_minimise_is_not_solved():
    # No minimum over the nuisance (the likelihood falls without bound
    # along it): the polish stalls, and the deviance at 50 digits is nan,
    # so nothing shows the root, which is not kept
    mp = precision.mpmath
    coords = [search._LRCoord(None, None), search._LRCoord(None, None)]

    def neg_ll(th):
        return (th[0] - 1) ** 2 - mp.mpf(1e-3) * th[1]

    d = precision.deviance_at(neg_ll, [2.0, 0.0], [1.0, 0.0], [1], coords)
    assert np.isnan(d)


@needs_mpmath
def test_the_expo_weibull_beta_profile_at_50_digits_is_independent():
    # The deviance at 50 digits at the rejected beta root (0.0052,
    # ``BETA_ROOT``) against a profile of the test's own: the ExpoWeibull
    # likelihood written along the valley to the Frechet law (alpha =
    # (beta / k)^(1 / beta) through ell, mu = e^(k / beta + c)), minimised
    # by Nelder-Mead in (log k, c)
    from scipy.optimize import minimize

    model, s, (neg_ll_50, theta, hat, free, coords) = (
        _expo_weibull_beta_check()
    )
    at = float(theta[1])
    d50 = precision.deviance_at(neg_ll_50, theta, hat, free, coords)
    mp = precision.mpmath
    d = model.surv_data
    xs = [float(v) for v in np.asarray(d.x, float).reshape(len(d.c), -1)[:, 0]]

    def neg_ll(log_k, c, b):
        # z = (x / alpha)^b = (k / b) x^b; log q = log1p(-e^-z); mu = e^(k/b+c)
        with mp.workdps(50):
            k = mp.exp(log_k)
            b = mp.mpf(b)
            lmu = k / b + c
            total = mp.mpf(0)
            for xi, ci, ni in zip(xs, d.c, d.n):
                lz = mp.log(k / b) + b * mp.log(xi)
                z = mp.exp(lz)
                lq = mp.log1p(-mp.exp(-z))
                if ci == 0:
                    total += ni * (
                        lmu
                        + mp.log(b)
                        - mp.log(xi)
                        + lz
                        - z
                        + (mp.exp(lmu) - 1) * lq
                    )
                else:
                    total += ni * mp.log(-mp.expm1(mp.exp(lmu) * lq))
            return float(-total)

    f_hat = s._lr_reference_nll()
    best = min(
        minimize(
            lambda z: neg_ll(z[0], z[1], at),
            [np.log(k0), c0],
            method="Nelder-Mead",
            options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 4000},
        ).fun
        for k0 in (0.5, 1.66, 4.0)
        for c0 in (-3.0, 0.0, 3.0)
    )
    assert d50 == pytest.approx(2 * (best - f_hat), abs=1e-4)


# mpmath is optional (the maintainer, 12 Dec 2026): without it a far root
# is treated as for a model with no likelihood at 50 digits (not kept,
# the side open, with a warning saying to install it); a near root never
# needs it.


def test_without_mpmath_the_check_says_to_install_it(no_mpmath):
    assert not precision.available()
    with pytest.raises(
        ImportError, match=r"pip install surpyval\[precision\]"
    ):
        precision.mpmath.mpf(1)


def test_without_mpmath_a_far_root_that_stands_is_open(no_mpmath):
    # With mpmath the mu root at 5.07e13 stands (above); without it the
    # walk stops at its first far point, as for a model with no
    # likelihood at 50 digits, and the side is open
    model = fresh_conformance_fit("ExpoWeibull")
    with pytest.warns(RuntimeWarning) as caught:
        bounds = model.param_cb("mu", alpha_ci=0.05, method="lr")
    assert bounds[1] == np.inf
    message = " ".join(str(w.message) for w in caught)
    assert "no upper end short of the edge" in message
    assert "mpmath, which checks a crossing further out" in message
    assert "is not installed" in message
    assert "pip install surpyval[precision]" in message
    assert "method='wald' or method='bootstrap'" in message


def test_without_mpmath_a_far_root_is_not_kept(no_mpmath):
    # The half-steep region's far root, rejected at 50 digits with
    # mpmath (1.92 for 3.84, above), is not kept without it either, and
    # the warning says why and what to do
    region = _half_steep_region()
    with pytest.warns(RuntimeWarning) as caught:
        got = profile_bounds(region, "a", 0.05, "two-sided")
    assert got[1] == np.inf
    ((at, d50, has_mp),) = region.__dict__["_lr_rejected"].values()
    assert not has_mp and np.isnan(d50)
    assert at == pytest.approx(3.25e8, rel=1e-3)
    message = " ".join(str(w.message) for w in caught)
    assert "could not be checked at 50 digits because mpmath is not" in (
        message.replace("\n", " ")
    )
    assert "pip install surpyval[precision]" in message
    assert "method='wald' or method='bootstrap'" in message


@pytest.mark.parametrize("name", ["Weibull", "Gamma"])
def test_a_bound_with_no_far_root_does_not_need_mpmath(name, monkeypatch):
    # The same bounds, to the bit, with mpmath and without it
    model = fresh_conformance_fit(name)
    first = model.dist.parameter_names[0]
    with_mp = model.param_cb(first, alpha_ci=0.05, method="lr")
    monkeypatch.setitem(sys.modules, "mpmath", None)
    without = fresh_conformance_fit(name).param_cb(
        first, alpha_ci=0.05, method="lr"
    )
    assert np.all(np.isfinite(with_mp))
    np.testing.assert_array_equal(without, with_mp)


@needs_mpmath
@pytest.mark.parametrize("censor", [-1, 0, 1])
@pytest.mark.parametrize("tl", [0.0, -3.0])
def test_a_window_below_zero_cuts_an_offset_support(censor, tl):
    # With an offset of -8 the support starts at -8, so a left truncation
    # at 0 or -3 cuts it: every row is divided by S(tl). The window was
    # skipped for tl <= 0, comparing the time before the shift with 0.
    # The reference is the Weibull's closed form, by hand.
    from surpyval.utils.surpyval_data import SurpyvalData

    alpha, beta, shift = 10.0, 1.5, -8.0
    x = np.array([1.0, 2.5, 4.0, 6.0, 9.0])
    c = np.array([censor, censor, 0, 0, 0])
    d = SurpyvalData(x, c, tl=tl)
    f = precision.parametric_neg_ll(sp.Weibull, d)
    mp = precision.mpmath
    with mp.workdps(50):
        got = float(f([mp.mpf(alpha), mp.mpf(beta)], shift))

    def H(t):
        return ((t - shift) / alpha) ** beta

    want = 0.0
    for v, ci in zip(x, c):
        z = (v - shift) / alpha
        if ci == 0:
            ll = np.log(beta / alpha) + (beta - 1) * np.log(z) - z**beta
        elif ci == 1:
            ll = -H(v)
        else:
            # P(tl < X <= v)
            ll = np.log(np.exp(-H(tl)) - np.exp(-H(v)))
        want -= ll + H(tl)
    assert got == pytest.approx(want, rel=1e-12)


def test_an_mpmath_that_fails_to_import_is_not_available(monkeypatch):
    # Installed but broken: the check is not run, as without it, and no
    # ImportError reaches the user
    import builtins

    real = builtins.__import__

    def broken(name, *args, **kwargs):
        if name == "mpmath":
            raise RuntimeError("a broken mpmath")
        return real(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "mpmath", raising=False)
    monkeypatch.setattr(builtins, "__import__", broken)
    assert not precision.available()


def test_introspection_does_not_need_mpmath(no_mpmath):
    # doctest's collection (inspect.unwrap) looks up dunders on every
    # module attribute: without mpmath they are absent, not an ImportError
    import doctest
    import inspect

    assert not hasattr(precision.mpmath, "__wrapped__")
    assert inspect.unwrap(precision.mpmath) is precision.mpmath
    doctest.DocTestFinder().find(precision)


@needs_mpmath
def test_a_root_steeper_at_50_digits_is_open_and_says_the_crossing_is_before():
    # A profile level at 2 out to log a = 60 and then rising, twice as
    # steeply at 50 digits as in the doubles (standing for a profile the
    # doubles lost far out). The doubles cross 3.84 at
    # u = 60 + sqrt((crit - 2) / 2); there the deviance at 50 digits is
    # 2 + 4 (crit - 2) / 2 = 2 crit - 2, by hand. Above the critical value,
    # the crossing lies before that point, where the doubles do not
    # resolve it: the side is open, and the warning says so.
    rise = 60.0

    def neg_ll(th):
        a, b = th
        if a <= 0:
            return np.inf
        u = np.log(a)
        return 1 - np.exp(-u * u / 2) + max(u - rise, 0.0) ** 2 + b * b / 2 + 5

    def mp_neg_ll(th):
        mp = precision.mpmath
        a, b = th
        u = mp.log(a)
        return (
            1 - mp.exp(-u * u / 2) + 2 * max(u - rise, 0) ** 2 + b * b / 2 + 5
        )

    region = LikelihoodRegion(
        neg_ll,
        [1.0, 0.0],
        ["a", "b"],
        [(0, None), (None, None)],
        set(),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
    )
    region.mp_neg_ll = mp_neg_ll
    with pytest.warns(RuntimeWarning) as caught:
        got = profile_bounds(region, "a", 0.05, "two-sided")
    assert got[1] == np.inf
    ((at, d50, has_mp),) = region.__dict__["_lr_rejected"].values()
    assert has_mp
    assert np.log(at) == pytest.approx(
        rise + np.sqrt((CRIT_95 - 2) / 2), abs=1e-3
    )
    assert d50 == pytest.approx(2 * CRIT_95 - 2, abs=1e-2)
    message = " ".join(str(w.message) for w in caught)
    assert "above the critical value: the profile crosses before" in message
    assert "could not be solved at the edge" not in message
    assert "method='wald' or method='bootstrap'" in message


# A crossing is confirmed from every point the walk carried
# (``_lr_confirm_root``): a profile with two branches, the walk on the
# higher. In ``b`` the likelihood has two wells, far apart: about ``b`` =
# -5, ``a^2`` above the fit (a deviance of ``2 a^2``, crossing 3.84 at
# ``a`` = 1.386), and about ``b`` = 10, ``1 + a^2 / 100`` above it (a
# deviance of ``2 + a^2 / 50``, below 3.84 out to ``a`` = 9.59).


def _two_branches():
    def neg_ll(th):
        a, b = th
        g1 = (b + 5.0) ** 2 / 2 + a * a
        g2 = (b - 10.0) ** 2 / 2 + 1.0 + a * a / 100
        low = min(g1, g2)
        return 5.0 + low - np.log(np.exp(low - g1) + np.exp(low - g2))

    region = LikelihoodRegion(
        neg_ll,
        [0.0, -5.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    coord = region._lr_coords()[0][0]
    return region, coord


def _carried(coord, points):
    path = search._LRPath()
    for a, b in points:
        path.add(coord.to_u(a), np.array([b]))
    return path


def test_a_crossing_on_the_higher_branch_finds_the_lower():
    region, coord = _two_branches()
    a = np.sqrt(CRIT_95 / 2)
    # the walk carried a point on each branch; its root is on the higher
    path = _carried(coord, [(0.5, -5.0), (1.0, 10.0), (a, -5.0)])
    outcome, d, low = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "branch"
    # the lower branch there, by hand: 2 (1 + a^2 / 100)
    assert d == pytest.approx(2 * (1 + a * a / 100), abs=1e-6)
    assert low[0][0] == pytest.approx(10.0, abs=1e-4)


def test_a_crossing_with_no_lower_branch_carried_is_kept():
    region, coord = _two_branches()
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(0.5, -5.0), (1.0, -5.0), (a, -5.0)])
    outcome, d, low = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "kept" and np.isnan(d) and low is None


def test_a_lower_branch_reached_only_through_the_guard_is_passed_over():
    # The likelihood reports its guard binding past b = 5 (standing for a
    # frailty integral it cannot resolve there), where the lower branch
    # lies: the carried start that reaches it ends in the guard, says
    # nothing of the profile at the crossing, and is passed over, so the
    # crossing is kept (the known limit's class: a lower branch reached
    # only through the guard is not found)
    region, coord = _two_branches()
    plain = region.neg_ll
    hits = [0]

    def guarded(th):
        if th[1] > 5.0:
            hits[0] += 1
        return plain(th)

    region.neg_ll = guarded
    region.guard_count = lambda: hits[0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(0.5, -5.0), (1.0, 10.0), (a, -5.0)])
    outcome, d, low = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "kept" and np.isnan(d) and low is None


def _hidden_branch(shift=0.0, var=0.09, spread=100.0):
    # A walk that jumps branches (from an independent review): a higher
    # branch about b = -5 + a with D = 1 + a^2 (crossing 3.84 at 1.686), and
    # a narrow lower one about b = m(a) with D = a^2 / 50, whose first
    # crossing is sqrt(50 crit) = 13.859, by hand. The lower branch's
    # minimum moves fast between 0.78 and 1.686, where the walk loses it.
    hi = np.sqrt(CRIT_95 - 1.0)

    def m(a):
        a = abs(a)
        if a <= 0.3:
            return 0.2 * a / 0.3
        if a <= 0.78:
            return 0.2 + 0.2 * (a - 0.3) / 0.48
        if a <= hi:
            return 0.4 + 50 * (a - 0.78) * (hi - a)
        return 0.4

    def neg_ll(th):
        a, b = th[0] - shift, th[1]
        upper = (b + 5.0 - a) ** 2 / 200 + 0.5 + a * a / 2
        lower = (b - m(a)) ** 2 * (1.25 + 2 * a * a) / 0.18 + a * a / spread
        return 5.0 + min(upper, lower)

    return LikelihoodRegion(
        neg_ll,
        [shift, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[var, 0.0], [0.0, 0.07]]),
    )


def test_a_lower_branch_below_the_engines_resolution_is_found():
    # (a coordinator's review) The lower branch at a^2 / 1e4: its deviance
    # at the higher branch's crossing is 5.7e-4, under _LR_RESOLVED; its
    # first crossing is sqrt(5000 crit) = 138.59, by hand
    region = _hidden_branch(spread=1e4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = region._lr_param_side(0, CRIT_95, 1.0)
    assert got == pytest.approx(np.sqrt(5000 * CRIT_95), rel=1e-6)


def test_a_solve_at_the_searches_wall_is_not_a_branch():
    # A start whose search ends at the wall's sentinel, below the fit's own
    # deviance by more than half the noise (an offset at the first
    # failure, -1e-6): not a branch, and the crossing is kept
    region, coord = _two_branches()
    nll_hat = region._lr_reference_nll()
    a = np.sqrt(CRIT_95 / 2)

    def at_the_wall(idx, value, path=None, only=None):
        path.add(coord.to_u(a), np.asarray(only[0]), nll_hat - 0.5e-6)
        return nll_hat - 0.5e-6

    region._profile_neg_ll = at_the_wall
    path = _carried(coord, [(0.5, -5.0), (a, -5.0)])
    outcome, _, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "kept"


@pytest.mark.parametrize(
    "shift, var, alpha",
    [
        (0.0, 0.2, 0.05),  # a wider first step
        (0.0, 0.09, 0.01),  # another level
        (1e4, 0.09, 0.05),  # a location far from 0, on its own scale
    ],
)
def test_a_branch_jump_is_found_wherever_and_at_whatever_level(
    shift, var, alpha
):
    # (an independent review: the starts were the root's neighbourhood
    # and the higher branch's steps, nearest first, or within one gap of
    # 1e-3 of the parameter's size; they are now spread over the other
    # parameters)
    from scipy.stats import chi2

    crit = chi2.isf(alpha, 1)
    region = _hidden_branch(shift, var)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = region._lr_param_side(0, crit, 1.0)
    assert got - shift == pytest.approx(np.sqrt(50 * crit), rel=1e-6)


@pytest.mark.parametrize("var", [0.5, 1.0])
def test_a_lower_branch_the_walk_never_carried_is_not_found(var):
    # KNOWN LIMIT, pinned as it is (not a defect fixed here): the check
    # finds only a branch the walk carried. With a first step this wide
    # the walk never solves a point on the lower branch (D = a^2 / 50,
    # first crossing sqrt(50 crit) = 13.859), so every carried point is on
    # the higher one, and its crossing, sqrt(crit - 1) = 1.6857 by hand, is
    # kept, as with any local method. The changelog's known limitations
    # say how a user checks it (the profile plot, a wider start).
    region = _hidden_branch(0.0, var)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = region._lr_param_side(0, CRIT_95, 1.0)
    assert got == pytest.approx(np.sqrt(CRIT_95 - 1.0), rel=1e-6)


def test_a_root_where_the_guard_binds_is_not_confirmed():
    # The likelihood is not computed past b = 50 (nan, its guard bound):
    # the root's own point is there, its search finds no value, and the
    # guard at it leaves the crossing unconfirmed. (A guard at another
    # carried point does not: ``..._off_the_valley_...``)
    hits = [0]

    def neg_ll(th):
        a, b = th
        if b > 50:
            hits[0] += 1
            return np.nan
        return 5.0 + a * a + (b + 5.0) ** 2 / 2

    region = LikelihoodRegion(
        neg_ll,
        [0.0, -5.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    region.guard_count = lambda: hits[0]
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(1.0, -5.0), (a, 100.0)])
    outcome, _, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "guard"


def test_a_lower_branch_point_beside_the_root_is_a_start():
    # A point the walk carried 5e-4 from the root, on a level branch
    # (D = 0.1, by hand) where the root's is D = 2 a^2: one start apart
    # from the root's own, however near
    def neg_ll(th):
        a, b = th
        return 5.0 + min(
            a * a + (b + 5.0) ** 2 / 2, 0.05 + 50 * (b - 3.0) ** 2
        )

    region = LikelihoodRegion(
        neg_ll,
        [0.0, -5.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(
        coord, [(0.5, -5.0), (1.0, -5.0), (a - 5e-4, 3.0), (a, -5.0)]
    )
    outcome, d, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "branch" and d == pytest.approx(0.1, abs=1e-6)


def test_a_walk_that_jumps_to_a_higher_branch_goes_on_from_the_lower():
    region = _hidden_branch()
    seen = []
    confirm = region._lr_confirm_root

    def spy(*args):
        out = confirm(*args)
        seen.append(out[0])
        return out

    region._lr_confirm_root = spy
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = region._lr_param_side(0, CRIT_95, 1.0)
    # the crossing on the higher branch at 1.686 is not kept; the walk
    # goes on from the lower branch to its first crossing
    assert seen[0] == "branch" and seen[-1] == "kept"
    assert got == pytest.approx(np.sqrt(50 * CRIT_95), rel=1e-6)


def test_a_guard_met_only_on_the_way_does_not_unconfirm_a_crossing():
    # One branch, D = 2 a^2 (crossing at sqrt(crit / 2), by hand); the
    # likelihood's guard binds only past |b| = 50, where a search's trial
    # steps from a poor start go and come back. Judged where the search
    # ended, the crossing stands.
    hits = [0]

    def neg_ll(th):
        a, b = th
        if abs(b) > 50:
            hits[0] += 1
        return 5.0 + a * a + (b + 5.0) ** 2 / 2

    region = LikelihoodRegion(
        neg_ll,
        [0.0, -5.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    region.guard_count = lambda: hits[0]
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    # (two neighbours 1e-6 apart, 1e-3 apart in b: their line starts at
    # b = 181)
    path = _carried(
        coord,
        [
            (0.5, -5.0),
            (1.0, -5.0),
            (1.2, -5.0),
            (1.2 + 1e-6, -4.999),
            (a, -5.0),
        ],
    )
    outcome, _, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "kept"


def test_a_guard_off_the_valley_does_not_unconfirm_a_crossing():
    # (an independent review) One branch, the valley b = -a, D = 2 a^2
    # (crossing sqrt(crit / 2), by hand); the likelihood is not computed
    # where a + b > 0.5, never on the valley. A carried point taken to
    # the crossing lands there, and its search finds no value: that says
    # nothing of the profile, and the crossing stands.
    hits = [0]

    def neg_ll(th):
        a, b = th
        if a + b > 0.5:
            hits[0] += 1
            return np.nan
        return 5.0 + a * a + (b + a) ** 2 / 2

    region = LikelihoodRegion(
        neg_ll,
        [0.0, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    region.guard_count = lambda: hits[0]
    got = region._lr_param_side(0, CRIT_95, 1.0)
    assert got == pytest.approx(np.sqrt(CRIT_95 / 2), rel=1e-6)


@pytest.mark.parametrize(
    "inside",
    [lambda a, b: 500.0, lambda a, b: 400.0 + (b - 3.0) ** 2],
    ids=["constant", "a well"],
)
def test_a_start_ending_in_a_finite_guard_is_passed_over(inside):
    # (an independent review) Where the guard binds the likelihood is
    # finite (a frailty integral returns its value from too few nodes). A
    # carried start, from another value of the parameter, whose search ends
    # there says nothing of the profile at the crossing: it is passed over,
    # and the root's own clean search keeps the crossing (sqrt(crit / 2),
    # D = 2 a^2 on the valley b = -a, by hand). (End to end, a walk on this
    # likelihood does not reach the crossing, on v0.32 as now: its search
    # from the fit's nuisances starts on the flat region beside the valley)
    hits = [0]

    def neg_ll(th):
        a, b = th
        if a + b > 0.5:
            hits[0] += 1
            return inside(a, b)
        return 5.0 + a * a + (b + a) ** 2 / 2

    region = LikelihoodRegion(
        neg_ll,
        [0.0, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    region.guard_count = lambda: hits[0]
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(0.5, -0.5), (1.0, 3.0), (a, -a)])
    outcome, _, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "kept"


def _two_wells(second, limit=None):
    # D = 2 a^2 about b = -5 (crossing sqrt(crit / 2)), and a second well
    # about b = 10 given by ``second(a, b)``; ``limit``, a data-set limit on
    # b (as an offset's first failure is one), declared to the searches
    def neg_ll(th):
        a, b = th
        return 5.0 + min(a * a + (b + 5.0) ** 2 / 2, second(a, b))

    region = LikelihoodRegion(
        neg_ll,
        [0.0, -5.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    if limit is not None:
        region._lr_limits = lambda: [(-np.inf, np.inf), (-np.inf, limit)]
    return region


def test_a_lower_solve_on_a_data_limit_is_a_branch():
    # The second well lies beyond the data's limit b <= 3; held there, a
    # search into it ends on the limit, at a finite likelihood: a value of
    # the profile (its minimum over the parameters the data allow), D =
    # 2 (0.5 + a^2 / 200 + 0.49) = 1.9992 at the crossing, by hand. (The
    # wall at an offset's first failure is told apart by its deviance,
    # below the fit's: ``..._at_the_searches_wall_...``.)
    region = _two_wells(
        lambda a, b: 0.5 + a * a / 200 + (b - 10.0) ** 2 / 100, limit=3.0
    )
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(0.5, -5.0), (1.0, 2.99), (a, -5.0)])
    outcome, d, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "branch"
    assert d == pytest.approx(2 * (0.5 + a * a / 200 + 0.49), abs=1e-6)


def test_a_lower_solve_at_the_fits_level_is_a_branch():
    # The second well as high as the fit, flat in a: a second maximum, the
    # profile 0 at the crossing, so the higher well's crossing is not the
    # profile's. A branch at D = 0 (the wall is only below the fit's level)
    region = _two_wells(lambda a, b: (b - 10.0) ** 2 / 2)
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(0.5, -5.0), (1.0, 10.0), (a, -5.0)])
    outcome, d, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "branch" and d == pytest.approx(0.0, abs=1e-6)


def test_a_lower_solve_above_the_fits_level_is_a_branch():
    # The control: the same well 0.25 above the fit (D = 0.5, by hand) is a
    # branch
    region = _two_wells(lambda a, b: 0.25 + (b - 10.0) ** 2 / 2)
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(0.5, -5.0), (1.0, 10.0), (a, -5.0)])
    outcome, d, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "branch" and d == pytest.approx(0.5, abs=1e-6)


def test_a_branch_below_the_fits_deviance_short_of_a_supremum_is_one():
    # A fit short of its family's supremum (its own deviance 0.5 from it):
    # a lower solve at D = 0.25 (by hand), between the supremum and the
    # fit, is a branch; only below the supremum's level by more than half
    # the noise is the searches' wall
    region = _two_wells(lambda a, b: 0.125 + (b - 10.0) ** 2 / 2)
    region._lr_reference_deviance = lambda: 0.5
    coord = region._lr_coords()[0][0]
    a = np.sqrt(CRIT_95 / 2)
    path = _carried(coord, [(0.5, -5.0), (1.0, 10.0), (a, -5.0)])
    outcome, d, _ = region._lr_confirm_root(
        0, coord, path, coord.to_u(a), CRIT_95
    )
    assert outcome == "branch" and d == pytest.approx(0.25, abs=1e-6)


@pytest.mark.parametrize(
    "inside",
    [
        # just above the fitted maximum: read as the profile rising above
        # it, and the side the edge
        lambda a, b: 5.0 - 0.4e-6 + (b - 3.0) ** 2 / 2,
        # below crit: read as a level profile, carried on to a = 3
        lambda a, b: 5.05 + (b - 3.0) ** 2 / 2,
    ],
    ids=["above the maximum", "below crit"],
)
def test_a_minimum_where_the_guard_binds_decides_nothing(inside):
    # One valley, b = 0, D = 2 a^2 (a crossing at sqrt(crit / 2), by hand);
    # from a = 0.6 to 3 the likelihood reports its guard binding (standing
    # for a frailty integral it cannot resolve) and reads a lower minimum
    # off the valley: no crossing there, no edge, and no level profile to
    # walk on along. The bound is not found, and says so, where it was
    # the edge (inf) before.
    hits = [0]

    def neg_ll(th):
        a, b = th
        if 0.6 <= a < 3.0:
            hits[0] += 1
            return inside(a, b)
        return 5.0 + a * a + b * b / 2

    region = LikelihoodRegion(
        neg_ll,
        [0.0, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    region.guard_count = lambda: hits[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = profile_bounds(region, "a", 0.05, "upper")
    assert np.isnan(got[0])
    messages = [str(w.message) for w in caught]
    assert len(messages) == 1 and "could not be found" in messages[0]
    assert "rose above the fitted maximum" not in messages[0]


def _level_then_branch(a_scale="identity"):
    # (#1690's review) A walked valley b = a whose profile levels off (the
    # walk's mark, ``_lr_levels_off``) and crosses at 31.10; a lower
    # branch, narrow about b = 0, the estimate's b, at D = 1 from a near
    # 21, crossing at 61.31 (by hand); and a decoy well at D = 50 between
    # it and the walked points. Only a start at the estimate's b reaches
    # the lower branch.
    def c1(a):
        return (
            np.tanh(a)
            - 0.25 * np.tanh(a / 6) ** 2
            + 0.5 * max(0.0, a - 30.0) ** 2
        )

    def h(a):
        return (
            0.5
            + 40.0 / (1.0 + np.exp(np.clip((a - 18.0) * 2, -700, 700)))
            + 0.5 * max(0.0, a - 60.0) ** 2
        )

    def neg_ll(th):
        a, b = th
        gs = np.array(
            [
                (b - a) ** 2 / 2 + c1(a),
                b * b / 2e-6 + h(a),
                (b - 0.3) ** 2 / 0.08 + 25.0,
            ]
        )
        low = gs.min()
        return 5.0 + low - np.log(np.sum(np.exp(low - gs)))

    return LikelihoodRegion(
        neg_ll,
        [0.0, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )


def test_a_lower_branch_only_the_estimate_reaches_past_the_mark():
    # Past the walk's mark its points are solved from its own points alone;
    # the crossing's check takes the estimate's start too, finds the lower
    # branch there, and the walk goes on to its crossing
    got = profile_bounds(_level_then_branch(), "a", 0.05, "upper")
    assert got[0] == pytest.approx(61.306, abs=1e-3)


def _log_level_region():
    # (#1690's review) On a log coordinate, where the walk marks the profile
    # level depends on crit: 6.99 at 3.84, 11.29 at 1.64
    def c1(a):
        return 0.6 * (1 - np.exp(-a / 0.7)) + 2.0 * max(0.0, a - 12.0) ** 2

    def h(a):
        return (
            0.25
            + 40.0 / (1.0 + np.exp(np.clip((a - 9.0) * 8, -700, 700)))
            + 2.0 * max(0.0, a - 15.0) ** 2
        )

    def neg_ll(th):
        a, b = np.log(th[0]), th[1]
        gs = np.array(
            [
                (b - a) ** 2 / 2 + c1(a),
                b * b / 2e-6 + h(a),
                (b - 0.3) ** 2 / 0.08 + 25.0,
            ]
        )
        low = gs.min()
        return 5.0 + low - np.log(np.sum(np.exp(low - gs)))

    return LikelihoodRegion(
        neg_ll,
        [1.0, 0.0],
        ["a", "b"],
        [(0, None), (None, None)],
        set(),
        np.array([[0.01, 0.0], [0.0, 1.0]]),
    )


def test_a_bound_does_not_depend_on_the_level_asked_before_it():
    # A point solved past the mark (without the estimate's start) at one
    # level is not reused at a level whose walk marks later: each level's
    # bound is its own, in whatever order the levels are asked
    alone = {}
    for level in (0.025, 0.1):
        alone[level] = profile_bounds(
            _log_level_region(), "a", level, "upper"
        )[0]
    for order in ((0.025, 0.1), (0.1, 0.025)):
        region = _log_level_region()
        for level in order:
            got = profile_bounds(region, "a", level, "upper")[0]
            assert got == pytest.approx(alone[level], rel=1e-9)


@pytest.mark.parametrize(
    "inside",
    [
        lambda a: 5.0 - 0.4e-6,
        lambda a: 5.05,
    ],
    ids=["above the maximum", "below crit"],
)
def test_a_guarded_point_with_nothing_else_free_decides_nothing(inside):
    # The guarded band of the test above, with b held: the profile is the
    # likelihood at the point, which no path keeps, and is checked there
    hits = [0]

    def neg_ll(th):
        a, b = th
        if 0.6 <= a < 3.0:
            hits[0] += 1
            return inside(a)
        return 5.0 + a * a + b * b / 2

    region = LikelihoodRegion(
        neg_ll,
        [0.0, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        {1},
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    region.guard_count = lambda: hits[0]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        got = profile_bounds(region, "a", 0.05, "upper")
    assert np.isnan(got[0])


def _drifting_level_region():
    # The log-coordinate region above with the narrow branch's centre
    # drifting with a (a coordinator's review): two levels mark the
    # profile level at different points, and share points past both
    def c1(a):
        return 0.6 * (1 - np.exp(-a / 0.7)) + 2.0 * max(0.0, a - 12.0) ** 2

    def h(a):
        return (
            0.25
            + 40.0 / (1.0 + np.exp(np.clip((a - 9.0) * 8, -700, 700)))
            + 2.0 * max(0.0, a - 15.0) ** 2
        )

    def neg_ll(th):
        a, b = np.log(th[0]), th[1]
        c = 0.008 * (a - 11.0)
        gs = np.array(
            [
                (b - a) ** 2 / 2 + c1(a),
                (b - c) ** 2 / 2e-6 + h(a),
                (b - 0.3) ** 2 / 0.08 + 25.0,
            ]
        )
        low = gs.min()
        return 5.0 + low - np.log(np.sum(np.exp(low - gs)))

    return LikelihoodRegion(
        neg_ll,
        [1.0, 0.0],
        ["a", "b"],
        [(0, None), (None, None)],
        set(),
        np.array([[0.01, 0.0], [0.0, 1.0]]),
    )


def test_a_bound_is_its_own_whatever_the_marks_of_other_levels():
    # The cache of solved points is keyed by where the walk marked the
    # profile level, not only whether a point is past it: 0.1 read 12.33
    # after 0.025, and 0.025 read 15.91 after 0.1, where alone they read
    # 15.53 and 12.81. (12.81 is not the profile's first crossing, 15.91:
    # a known limit, a lower branch no start reaches at the crossing)
    alone = {}
    for level in (0.025, 0.1):
        alone[level] = profile_bounds(
            _drifting_level_region(), "a", level, "upper"
        )[0]
    for order in ((0.025, 0.1), (0.1, 0.025)):
        region = _drifting_level_region()
        for level in order:
            got = profile_bounds(region, "a", level, "upper")[0]
            assert got == pytest.approx(alone[level], rel=1e-9)


@pytest.mark.parametrize(
    "inside, top",
    [
        (lambda a: 5.0 + 0.3 * a * a, np.inf),
        (lambda a: 5.0 + 0.3 * a * a, 50.0),
        (lambda a: 5.05, np.inf),
    ],
    ids=["rising, to the end", "rising, to 50", "level"],
)
def test_a_guarded_band_beyond_the_walk_with_nothing_else_free(inside, top):
    # (a coordinator's review) b held, the guard binding from a = 0.9: the
    # side search beyond the walk solved a crossing in the band (2.1235),
    # or read the end as below crit, with no warning. The band decides
    # nothing: the side is open, and says so
    hits = [0]

    def neg_ll(th):
        a, b = th
        if 0.9 <= a < top:
            hits[0] += 1
            return inside(a)
        return 5.0 + a * a + b * b / 2

    region = LikelihoodRegion(
        neg_ll,
        [0.0, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        {1},
        np.array([[0.5, 0.0], [0.0, 1.0]]),
    )
    region.guard_count = lambda: hits[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = profile_bounds(region, "a", 0.05, "upper")
    assert not (np.isfinite(got[0]) and 0.9 <= got[0] < top)
    assert len(caught) == 1


@pytest.mark.parametrize("well, want", [(0.05, np.inf), (2.0, 1.1630871536)])
def test_a_lower_guarded_minimum_below_crit_leaves_the_point_unsettled(
    well, want
):
    # (a coordinator's review) A valley b = 6a, D = 2 a^2 + ... rising to
    # its crossing at 1.16309, and a well at b = -1 where the guard binds,
    # its deviance 2 * well. Below crit (0.05: D 0.1) the well, lower
    # than the valley, may be the profile: the point is not settled, and
    # the side is open with a warning. Above crit (2.0: D 4) it is no
    # crossing either way, and the valley's crossing stands
    hits = [0]

    def neg_ll(th):
        a, b = th
        if b < -0.5:
            hits[0] += 1
        gs = np.array([(b - 6 * a) ** 2 / 2 + a * a, 8 * (b + 1) ** 2 + well])
        low = gs.min()
        return 5.0 + low - 0.01 * np.log(np.sum(np.exp((low - gs) / 0.01)))

    region = LikelihoodRegion(
        neg_ll,
        [0.0, 0.0],
        ["a", "b"],
        [(None, None), (None, None)],
        set(),
        np.diag([0.05, 1.0]),
    )
    region.guard_count = lambda: hits[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = profile_bounds(region, "a", 0.05, "upper")
    assert got[0] == pytest.approx(want, rel=1e-8)
    assert len(caught) == (1 if np.isinf(want) else 0)


@needs_mpmath
def test_a_level_ridge_is_followed_to_what_it_tends_to():
    """A minimum that is a limit, come to as the first parameter falls to 0
    with one over the second (#2533): Newton's method creeps along the curve,
    and the end was not shown. Not where the ridge goes on falling."""
    mp = precision.mpmath
    coords = [
        search._LRCoord(None, None),
        search._LRCoord(0, None),
        search._LRCoord(None, None),
    ]

    def ridge(slope):
        def neg_ll(th):
            m, s, q = th
            beside = (mp.log(s * q) - m) ** 2
            return m**2 + 50 * beside + 1 / q**2 - slope * mp.log(q)

        return neg_ll

    at = [1.5, 1e-4, 4.6e4]
    fit = [0.0, 1.0, 1.0]
    d = precision.deviance_at(ridge(0), at, fit, [1, 2], coords)
    assert d == pytest.approx(2 * (1.5**2 - 1.0), abs=1e-6)
    d = precision.deviance_at(ridge(1e-5), at, fit, [1, 2], coords)
    assert np.isnan(d)


@needs_mpmath
def test_a_generalised_f_end_on_a_level_ridge_stands():
    """The upper end of ``mu`` on twenty lives, where ``sigma`` falls to 0 as
    ``1 / Q`` and ``P`` runs off as ``Q ** 2``: 0.36 gave it, and 0.37 said
    that there was none that could be shown (#2533)."""
    x = [2.85] * 4 + [3.13, 3.24, 3.31, 3.37, 3.63, 3.77, 4.23, 4.43, 4.54]
    x += [5.01, 5.23, 5.75, 5.91, 6.04, 6.66, 8.98]
    data = sp.SurpyvalData(x, c=[-1] * 4 + [0] * 16)
    fit = [1.442801801101674, 0.39978961689339, 0.30535387559286, 2.332297e-4]
    end = [1.9023105818080097, 3.04778231e-05, 20157.53333, 172593997.95]
    coords = [search._LRCoord(lo, None) for lo in (None, 0, None, 0)]
    kept, deviance = precision.check_root(
        precision.parametric_neg_ll(sp.GeneralizedF, data),
        end,
        fit,
        [1, 2, 3],
        coords,
        3.841458820694124,
        search._LR_RESOLVED,
    )
    assert kept
    assert deviance == pytest.approx(3.8414125, abs=1e-5)


def test_an_end_on_a_face_is_not_taken_before_the_search_from_the_estimate():
    """A GeneralizedGamma's region, with late entry, has two lower ends of the
    median: 3.38 at a ``sigma`` next to 0, and 2.560 at a ``Q`` of 2.46. In
    some units of time the search took the first, found from a walk towards
    ``sigma`` of 0, without one from the estimate (#2547). (Two points of that
    walk are the seeds here; the walks themselves take minutes.)"""
    x = [2.1, 3.4, 4.0, 4.6, 5.2, 5.9, 6.3, 7.7, 8.8, 11.0]
    model = sp.GeneralizedGamma.fit(x, c=[0] * 8 + [1] * 2, tl=1)
    crit = 3.841458820694124

    def log_median_of(theta):
        return float(np.log(np.ravel(model.dist.qf(0.5, *theta))[0]))

    walk = [
        np.array([0.747, -3.006, -23.946]),
        np.array([0.742, -4.725, -131.679]),
    ]
    region = search._PsiBoundSearch(
        model._lr_searches(),
        log_median_of,
        [0, 1, 2],
        crit,
        (-np.inf, np.inf),
        [(0.569, 2.677), (np.log(np.finfo(float).tiny), 0.1357), (-1e5, None)],
    )
    with np.errstate(all="ignore"):
        lower, _ = region.run(True, False, [[], [], walk, [], [], []], None)
    assert np.exp(lower) == pytest.approx(2.56018, abs=1e-4)

    # A member with that median, by its own likelihood
    Q, sigma = 2.46253, 0.88539
    mu = np.log(2.56018) - log_median_of([0.0, sigma, Q])
    at = model._lr_searches()._lr_neg_ll(np.array([mu, sigma, Q]))
    assert 2 * (at - model.neg_ll()) == pytest.approx(crit, abs=1e-3)
