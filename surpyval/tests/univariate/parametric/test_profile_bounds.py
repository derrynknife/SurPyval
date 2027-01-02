"""The profile-likelihood front door (``profile_bounds``) and its edges,
checked on closed forms (#1629), and the warnings of the searches it
unified (#1573, #1581).

The bound at ``alpha_ci`` on ``psi`` is ``{psi : 2[l(theta_hat) - sup{l
: psi(theta) = psi}] <= c}`` (Cox and Hinkley 1974 §9.3; Meeker and
Escobar 1998 §8.3; Pawitan 2001 §3.4).
"""

import warnings

import numpy as np
import pytest
from scipy.special import lambertw
from scipy.stats import chi2

import surpyval as sp
from surpyval._likelihood_ratio import engine, search
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval._likelihood_ratio.search import _LRCoord, critical_value
from surpyval.tests._helpers import (
    PAST_TESTED,
    fresh_conformance_fit,
    lift_weibull_ah_lr_gap,
)
from surpyval.univariate._lr_one_half import EstimateAtOneHalf
from surpyval.univariate.regression._likelihood_ratio import (
    LikelihoodRegion,
)
from surpyval.utils.no_maximum import fit_anyway

#: Exponential data: ``d`` failures in total time on test ``T``.
_X = np.array([0.4, 1.1, 1.9, 2.3, 3.8, 5.0, 6.2, 9.7])
_C = np.array([0, 0, 0, 0, 1, 0, 1, 0])


def _exponential_interval(d, T, crit):
    """The Exponential's likelihood-ratio interval in closed form. With
    ``r = lambda / lambda_hat`` the deviance is ``2 d (r - 1 - log r)``,
    which is ``crit`` at ``r = -W_k(-exp(-(1 + crit / (2 d))))``, ``W_0``
    the lower root and ``W_{-1}`` the upper."""
    lam_hat = d / T
    arg = -np.exp(-(1.0 + crit / (2.0 * d)))
    return [lam_hat * -float(np.real(lambertw(arg, k))) for k in (0, -1)]


def _exponential_region():
    d, T = float(np.sum(_C == 0)), float(np.sum(_X))

    def neg_ll(theta):
        return float(theta[0] * T - d * np.log(theta[0]))

    return (
        LikelihoodRegion(
            neg_ll,
            [d / T],
            ["failure_rate"],
            [(0, None)],
            set(),
            np.array([[d / T**2]]),
        ),
        d,
        T,
    )


@pytest.mark.parametrize("alpha", [0.2, 0.05, 1e-6])
def test_exponential_profile_is_the_closed_form(alpha):
    # One parameter: the profile is the likelihood itself.
    region, d, T = _exponential_region()
    want = _exponential_interval(d, T, chi2.ppf(1 - alpha, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = profile_bounds(region, "failure_rate", alpha, "two-sided")
    np.testing.assert_allclose(got, want, rtol=1e-8)


def test_exponential_fit_agrees_with_the_front_door():
    # The plain parametric param_cb walks the same side search.
    model = sp.Exponential.fit(x=_X, c=_C)
    region, d, T = _exponential_region()
    got = model.param_cb("failure_rate", alpha_ci=0.05, method="lr")
    want = _exponential_interval(d, T, chi2.ppf(0.95, 1))
    np.testing.assert_allclose(got, want, rtol=1e-8)


def test_one_side_is_at_z_squared():
    # One-sided at alpha: z(1 - alpha) ** 2.
    region, d, T = _exponential_region()
    crit = critical_value(0.05, "upper")
    got = profile_bounds(region, "failure_rate", 0.05, "upper")
    np.testing.assert_allclose(
        got, [_exponential_interval(d, T, crit)[1]], rtol=1e-8
    )


@pytest.mark.parametrize("n", [5, 20, 200])
def test_binomial_with_no_successes(n):
    # x = 0 of n: the deviance is 2 n (-log(1 - p)), 0 at p = 0. The lower
    # bound is the edge of the space, 0 (the deviance is below the
    # critical value up to it), with no warning; the upper the root,
    # 1 - exp(-c / (2 n)).
    def neg_ll(theta):
        return float(-n * np.log1p(-theta[0]))

    region = LikelihoodRegion(neg_ll, [0.0], ["p"], [(0, 1)], set(), None)
    crit = chi2.ppf(0.95, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = profile_bounds(region, "p", 0.05, "two-sided")
    assert got[0] == 0.0
    np.testing.assert_allclose(got[1], 1 - np.exp(-crit / (2 * n)), rtol=1e-8)


def _normal_region():
    y = np.array([4.1, 5.3, 2.2, 6.8, 5.0, 3.9, 4.4, 7.1, 5.6, 4.8])
    n = len(y)

    def neg_ll(theta):
        mu, s = theta
        return float(n * np.log(s) + np.sum((y - mu) ** 2) / (2 * s * s))

    mu, s = y.mean(), y.std()
    region = LikelihoodRegion(
        neg_ll,
        [mu, s],
        ["mu", "sigma"],
        [(None, None), (0, None)],
        set(),
        np.diag([s * s / n, s * s / (2 * n)]),
    )
    return region, n, mu, s


def test_normal_mean_profile_is_the_closed_form():
    # The profile of mu over sigma: n log(1 + (mu - ybar)^2 / s^2), which
    # is crit at ybar +- s sqrt(exp(crit / n) - 1).
    region, n, mu, s = _normal_region()
    crit = chi2.ppf(0.95, 1)
    half = s * np.sqrt(np.expm1(crit / n))
    got = profile_bounds(region, "mu", 0.05, "two-sided")
    np.testing.assert_allclose(got, [mu - half, mu + half], rtol=1e-8)


def test_a_function_bound_is_the_extreme_over_the_region():
    # psi(theta) = mu: its extreme over the region is the profile
    # interval of mu (Meeker and Escobar §8.3.2).
    region, n, mu, s = _normal_region()
    crit = chi2.ppf(0.95, 1)
    half = s * np.sqrt(np.expm1(crit / n))
    got = profile_bounds(region, lambda theta: theta[0], 0.05, "two-sided")
    np.testing.assert_allclose(got, [mu - half, mu + half], rtol=1e-6)


def test_a_held_parameter_is_its_value_or_nan():
    region, *_ = _normal_region()
    region._held_idx = {1}
    held = profile_bounds(region, "sigma", 0.05, "two-sided", ["sigma"])
    assert held.tolist() == [region.params[1]] * 2
    assert np.isnan(profile_bounds(region, "sigma", 0.05, "lower")).all()


def test_1581_frailty_bound_reaches_the_first_crossing():
    # WeibullFrailty's alpha at 1e-10: the profile has a local minimum
    # with the frailty variance on its edge, which the bound followed to
    # 55.45, and a lower one off it; the first crossing of the profile
    # (the least over both) is about 58.6 (#1581).
    model = fresh_conformance_fit("WeibullFrailty")
    upper = model.param_cb("alpha", alpha_ci=1e-10, method="lr")[1]
    assert 58.5 < upper < 58.7


def test_1573_no_warning_where_the_limit_settles_the_side(monkeypatch):
    # Every side of the members' search is made to report that it did not
    # converge. LogNormal[offset]'s df band at 18 has sides the Normal it
    # tends to replaces (``_lr_widen``): those are the limit's exact bound,
    # and only the sides still the members' are warned of (#1573).
    psi_bounds = engine.LikelihoodRatioSearches._cb_lr_psi_bounds

    def unsettled(self, *args, **kwargs):
        out = psi_bounds(self, *args, **kwargs)
        if kwargs.get("unsettled") is not None:
            kwargs["unsettled"].update(
                s for s, v in zip((-1.0, 1.0), out) if not np.isnan(v)
            )
        return out

    monkeypatch.setattr(
        engine.LikelihoodRatioSearches, "_cb_lr_psi_bounds", unsettled
    )
    model = fresh_conformance_fit("LogNormal[offset]")
    t = np.array([6.0, 9.0, 13.0, 18.0])
    crit = critical_value(0.01, "two-sided")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        members = model._lr_extended()._cb_lr_at(
            t, "df", crit, "two-sided", []
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        band = model.cb(t, on="df", alpha_ci=0.01, method="lr")
    replaced = ~np.isclose(members, band, rtol=0, atol=0)
    # (the test needs a side the limit replaces, and one it does not)
    assert replaced.any() and not replaced.all()
    still = sorted(float(x) for x, r in zip(t, replaced) if not r.all())
    messages = [str(w.message) for w in caught if "converge" in str(w.message)]
    assert len(messages) == 1
    assert f"at t = {still}" in messages[0]


def test_a_crossing_beyond_the_walks_steps_is_solved():
    # A deviance rising as 0.01 log(1 + b^2) is still below crit after
    # the walk's steps, and crosses it at b = +-sqrt(expm1(crit / 0.01)),
    # 2.6e83, which is a double: the bound is that crossing, not the edge.
    # The crossing is far (#1690 step 2), so it stands where the
    # likelihood at 50 digits (the same function in mpmath) agrees.
    from surpyval._likelihood_ratio.precision import mpmath

    def neg_ll(theta):
        return float(0.005 * np.log1p(theta[0] ** 2))

    region = LikelihoodRegion(
        neg_ll, [0.0], ["b"], [(None, None)], set(), np.array([[100.0]])
    )
    region.mp_neg_ll = lambda theta: 0.005 * mpmath.log1p(theta[0] ** 2)
    crit = chi2.ppf(0.95, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = profile_bounds(region, "b", 0.05, "two-sided")
    edge = np.sqrt(np.expm1(crit / 0.01))
    np.testing.assert_allclose(got, [-edge, edge], rtol=1e-6)


def test_a_far_crossing_no_likelihood_at_50_digits_checks_is_open():
    # The same deviance with no likelihood at 50 digits: its crossing, at
    # 2.6e83, is beyond where double precision resolves the parameter,
    # and nothing can check it, so it is not reported as a bound (#1690
    # step 2): the side is open, with a warning that says so and what to
    # use instead.
    def neg_ll(theta):
        return float(0.005 * np.log1p(theta[0] ** 2))

    region = LikelihoodRegion(
        neg_ll, [0.0], ["b"], [(None, None)], set(), np.array([[100.0]])
    )
    with pytest.warns(RuntimeWarning) as caught:
        got = profile_bounds(region, "b", 0.05, "upper")
    assert got.tolist() == [np.inf]
    (message,) = [str(w.message) for w in caught]
    assert message.startswith(
        "The likelihood-ratio interval on 'b' has no upper end short of the "
        "edge of the parameter's space"
    )
    assert "The walk stopped there: along this profile b reaches" in message
    assert "double precision no longer resolves the profile" in message
    assert "no likelihood at 50 digits to check a crossing further" in message
    assert "method='wald' or method='bootstrap' gives a finite bound" in (
        message
    )


def test_a_side_not_solvable_at_the_edge_is_open_with_a_warning():
    # The same deviance, but a likelihood that cannot be evaluated beyond
    # |b| = 1e20: still below crit after the walk's last step, and not
    # solved at the edge. The bound is open (the edge), with a warning
    # naming the deviance reached and where.
    def neg_ll(theta):
        if abs(theta[0]) > 1e20:
            return np.nan
        return float(0.005 * np.log1p(theta[0] ** 2))

    region = LikelihoodRegion(
        neg_ll, [0.0], ["b"], [(None, None)], set(), np.array([[100.0]])
    )
    with pytest.warns(RuntimeWarning) as caught:
        got = profile_bounds(region, "b", 0.05, "upper")
    assert got.tolist() == [np.inf]
    (message,) = [str(w.message) for w in caught]
    assert message.startswith(
        "The likelihood-ratio interval on 'b' has no upper end short of the "
        "edge of the parameter's space: its profile deviance is still below "
        "the critical value 2.706 after the walk's last step ("
    )
    assert "could not be solved at the edge" in message


def test_a_level_profile_is_the_edge_silently():
    # A deviance levelling off at 1.17 (below crit) as |b| grows: the
    # walk's levelling off shows it stays below crit to the edge, and the
    # bound is the edge, with no warning.
    def neg_ll(theta):
        return float(0.5853 * (1 - np.exp(-theta[0] ** 2)))

    region = LikelihoodRegion(
        neg_ll, [0.0], ["b"], [(None, None)], set(), np.array([[1.0]])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = profile_bounds(region, "b", 0.05, "two-sided")
    assert got.tolist() == [-np.inf, np.inf]


def test_an_edge_solved_below_crit_is_silent():
    # A frailty variance estimated at 0, whose profile deviance at 0 is
    # below the critical value: the lower bound is 0, with no warning
    # (as the Binomial's p of 0 above).
    model = fresh_conformance_fit("WeibullFrailty")
    assert model.params[-1] < 1e-15
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("theta", alpha_ci=0.05, method="lr")
    assert got[0] == 0.0 and got[1] > 0


def test_a_level_stretch_whose_scale_runs_past_the_doubles_is_open(
    monkeypatch,
):
    # WeibullAH's shape at 1e-10: its profile deviance is level at 16.19
    # as the shape falls, its scale running to infinity with it (the
    # baseline hazard vanishing). The doubles pin the scale at their
    # largest, 1.8e308, below 0.5, and the profile solved there rose to
    # a crossing at 0.00129 (two-sided) that the true profile does not
    # have (test_a_weibull_ah_level_stretch_is_level_to_its_edge). With
    # a nuisance more than 1e8 times its estimate the walk stops (#1690
    # rule (1)), and the model gives no likelihood at 50 digits to check
    # further: the side is open, with the far-stop warning. (The limit
    # the side runs to, the baseline vanishing, is #1784: declared, it
    # would make the side the edge, 0, without a warning.) A test of the
    # walk: WeibullAH refuses method='lr' to users.
    lift_weibull_ah_lr_gap(monkeypatch)
    model = fresh_conformance_fit("WeibullAH")
    for bound, crit in (("two-sided", "41.82"), ("lower", "40.47")):
        with pytest.warns(RuntimeWarning) as caught:
            got = model.param_cb(
                "beta", alpha_ci=1e-10, bound=bound, method="lr"
            )
        assert got[0] == 0.0
        message = " ".join(str(w.message) for w in caught)
        assert f"below the critical value {crit}" in message
        # (the walk stopped where the scale left the doubles' range)
        assert "The walk stopped there: along this profile alpha" in message
        assert "method='wald' or method='bootstrap'" in message


def test_a_weibull_ah_level_stretch_is_level_to_its_edge():
    # The profile of WeibullAH's shape, solved by a search of the test's
    # own on the fitter's likelihood written so that its scale cannot
    # overflow: (x / alpha)**beta = exp(beta log x - ell), ell = beta log
    # alpha. Continued from the estimate down the valley, its deviance is
    # level at the value it reaches by beta = 0.01 down to 0.0006, below
    # 1e-10's critical value: there is no crossing at 0.00129 (the scale
    # there is e^29000, far past the doubles' 1.8e308).
    from scipy.optimize import minimize

    model = fresh_conformance_fit("WeibullAH")
    data = model.data
    x = np.asarray(data.x, float).ravel()
    c = np.asarray(data.c).ravel()
    n = np.asarray(data.n, float).ravel()
    Z = np.asarray(data.Z, float)
    alpha, beta, *coef = model.params

    def neg_ll(ell, b, cf):
        H0 = np.exp(b * np.log(x) - ell)
        lin = Z @ cf
        h, H = b / x * H0 + lin, H0 + x * lin
        if np.any(H < 0) or np.any(h[c == 0] <= 0):
            return 1e300
        return -(np.sum(n * np.where(c == 0, np.log(h), 0.0)) - n @ H)

    u = np.array([beta * np.log(alpha), *coef])
    f_hat = neg_ll(u[0], beta, u[1:])
    # (the fitter's own likelihood at the fit, to every digit)
    assert f_hat == pytest.approx(
        float(sp.WeibullAH.neg_ll(data, *model.params)), rel=1e-13
    )
    level = {}
    for b in np.geomspace(beta, 0.0006, 90):

        def g(z, b=b):
            return neg_ll(z[0], b, z[1:])

        opts = {"xatol": 1e-12, "fatol": 1e-12, "maxiter": 20000}
        res = minimize(g, u, method="Nelder-Mead", options=opts)
        res = minimize(g, res.x, method="Nelder-Mead", options=opts)
        u = res.x
        level[b] = 2 * (res.fun - f_hat)
    late = [d for b, d in level.items() if b < 0.01]
    assert max(late) - min(late) < 1e-6
    assert max(late) < chi2.ppf(1 - 1e-10, 1)
    # the deviance the walk reads level, 16.19, is this plateau
    assert late[-1] == pytest.approx(16.19, abs=0.01)


def test_a_last_point_on_the_edge_is_the_edge():
    # The walk's last point below crit is the end of the coordinate
    # itself, where the deviance solved off the path is above crit (a
    # Gamma[offset]'s offset at its first failure): a search can only
    # overstate a profile deviance, so the walk's reading below crit
    # stands, and the side is the edge, settled (no warning).
    coord = _LRCoord(0.0, None)
    w_end = coord.ends[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = engine.LikelihoodRatioSearches._lr_beyond_steps(
            coord, lambda w: 10.0, w_end, w_end, 1.0, 3.84, False
        )
    assert got == (np.inf, True)


def test_a_known_edge_deviance_above_crit_is_crossed():
    # Where the family knows the deviance at the edge (its limit there)
    # and it is above crit, the crossing between the last point and the
    # edge is solved, though the likelihood evaluated at the end of the
    # coordinate reads round-off (0) there: deviance w^2 / 1e4 crosses
    # 3.84 at sqrt(38400).
    coord = _LRCoord(None, None)
    w_end = coord.ends[1]

    def deviance(w):
        return 0.0 if w == w_end else w * w / 1e4

    beyond = engine.LikelihoodRatioSearches._lr_beyond_steps
    assert beyond(coord, deviance, 10.0, w_end, 1.0, 3.84, False) == (
        np.inf,
        True,
    )
    got, settled = beyond(coord, deviance, 10.0, w_end, 1.0, 3.84, False, 50.0)
    assert settled
    assert got == pytest.approx(np.sqrt(38400.0), rel=1e-10)


@pytest.mark.parametrize("w", [-1.0, -3.0, -5.4e14, -512090847015888.5])
def test_a_side_above_crit_all_the_way_out_ends(w):
    # Solved again past the walk, the deviance can be above crit at every
    # point (a LogNormal's mu on left-truncated lives): there is no point
    # below it to find by halving the distance to the end, and halfway
    # between two neighbouring doubles can be the nearer one for ever
    # (#2078). The side is the edge, in doubt.
    coord = _LRCoord(None, None)
    asked = []

    def deviance(v):
        asked.append(v)
        assert len(asked) < 200
        return np.inf

    beyond = engine.LikelihoodRatioSearches._lr_beyond_steps
    got = beyond(coord, deviance, w, coord.ends[0], -1.0, 1.6, True)
    assert got == (-np.inf, False)


@pytest.mark.usefixtures("searched_for")
def test_a_ray_with_no_deviance_on_the_way_has_no_crossing():
    # nan between the estimate and a point above crit: brentq refuses it,
    # and the bounds on a function raised its error (#2078).
    def excess(u):
        return np.nan if 0.5 < u[0] < 1.5 else u[0] ** 2 - 2.0

    crossing = engine.LikelihoodRatioSearches._lr_crossing
    assert crossing(excess, np.zeros(1), np.ones(1), 2.0) is None

    x = [35.43, 64.24, 57.94, 87.25, 48.02, 67.89, 76.33, 87.25, 36.55, 26.59]
    c = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    tl = [32.24, 39.47, 56.52, 48.36, 41.82, 35.33, 53.45, 48.91, 32.45, 20.17]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():  # (refused otherwise: there is no maximum)
            model = sp.LogNormal.fit(x, c=c, tl=tl)
        got = model.cb([57.94], alpha_ci=0.2, bound="upper", method="lr")
    # (the largest sf over the region: the likelihood written out with
    # scipy.stats, on a grid and then polished)
    assert got[0] == pytest.approx(0.0503014, rel=1e-4)


def test_a_side_levelling_off_to_a_limit_is_the_edge():
    # An offset LogNormal's offset levels off on its way to -inf, where
    # the family tends to the Normal, whose deviance is below the critical
    # value: the deviance at that edge is the limit's, not the likelihood
    # evaluated at -1e308, which has lost its digits and reads round-off
    # as a crossing at -2.6e12. The offset's lower side is -inf, and with
    # it mu's upper side is inf, with no warning. Mu's lower side runs the
    # other way, towards the first failure, where the likelihood grows
    # without bound along a path (Hill 1963): its profile rises above the
    # fitted maximum on the way, and the side is -inf, with the warning
    # that says so (the maintainer's ruling on #1690, 11 Dec 2026).
    model = fresh_conformance_fit("LogNormal[offset]")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.param_cb("mu", alpha_ci=1e-10, method="lr")
    said = [str(w.message) for w in caught]
    messages = [m for m in said if PAST_TESTED not in m]
    assert len(messages) == 1
    assert "lower bound on 'mu'" in messages[0]
    assert "rose above the fitted maximum" in messages[0]
    assert "fixed={'gamma'" in messages[0]
    # (the offset's upper side, the first failure, where its profile rises
    # above the fitted maximum, says so too)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        offset = model.param_cb("gamma", alpha_ci=1e-10, method="lr")
    said = [str(w.message) for w in caught]
    messages = [m for m in said if PAST_TESTED not in m]
    assert len(messages) == 1 and "upper bound on 'gamma'" in messages[0]
    assert got.tolist() == [-np.inf, np.inf]
    assert offset[0] == -np.inf


@pytest.mark.parametrize("q_hat", [3e-16, 1e-10, 1e-5])
@pytest.mark.parametrize("q_cross", [0.01, 0.1406, 2.0])
@pytest.mark.parametrize("power", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("step", [1.0, 0.05])
def test_a_walk_from_a_small_estimate_finds_its_crossing(
    q_hat, q_cross, power, step
):
    # A deviance c (q^k - q_hat^k), rising from an estimate near the
    # finite end of q's log coordinate: its first steps move it by less
    # than the noise (1e-14 from 3e-16; 4e-7, 7e-7, 1.5e-6 from 1e-5 by
    # steps of 0.05), which read as levelling off and gave the edge, inf.
    # It crosses crit where q^k - q_hat^k = crit / c.
    crit = critical_value(0.05, "two-sided")
    c = crit / (q_cross**power - q_hat**power)

    def deviance(w):
        return c * (np.exp(power * w) - q_hat**power)

    status, w = search._lr_walk(
        deviance,
        np.log(q_hat),
        step,
        1.0,
        crit,
        np.log(np.finfo(float).max),
    )
    assert status == "root"
    assert np.exp(w) == pytest.approx(q_cross, rel=1e-6)


def test_a_probability_walked_up_from_its_finite_end_finds_its_crossing():
    # A probability of 1e-16 on its logit coordinate, walking up towards
    # 1 (a finite edge): its first steps barely move it, and read as
    # levelling off before (the edge, 1). The deviance crit q / 0.1406
    # crosses at 0.1406.
    from scipy.special import expit, logit

    crit = critical_value(0.05, "two-sided")

    def deviance(w):
        return crit * expit(w) / 0.1406

    status, w = search._lr_walk(deviance, logit(1e-16), 1.0, 1.0, crit, 36.04)
    assert status == "root"
    assert expit(w) == pytest.approx(0.1406, rel=1e-8)


@pytest.mark.parametrize("dip", [1e-9, 1e-7, 4e-7])
def test_a_profile_dipping_below_the_fit_finds_its_crossing(dip):
    # The profile beats a fit stuck on its edge by a little, within the
    # noise (its nuisance parameters re-optimised), then stays level for
    # the walk's first steps: the dip is the fit's own shortfall, not the
    # profile approaching a limit, and is no evidence of levelling off.
    # The deviance -dip + c (q - q_hat) crosses crit at q_hat + (crit +
    # dip) / c. (A dip beyond the noise is a profile above the fitted
    # maximum, the searches' wall: the next test.)
    crit = critical_value(0.05, "two-sided")
    q_hat, c = 1e-16, crit / 0.1406

    def deviance(w):
        return -dip + c * (np.exp(w) - q_hat)

    status, w = search._lr_walk(
        deviance,
        np.log(q_hat),
        1.0,
        1.0,
        crit,
        np.log(np.finfo(float).max),
    )
    assert status == "root"
    assert np.exp(w) == pytest.approx(q_hat + (crit + dip) / c, rel=1e-8)


def test_a_walk_level_to_the_bit_at_first_finds_its_crossing():
    # A deviance exactly 0 for the walk's first steps (q below 2e-9),
    # then rising: level readings that have not moved from the estimate's
    # say nothing about the profile beyond: the walk goes on.
    crit = critical_value(0.05, "two-sided")

    def deviance(w):
        return 0.0 if w < -20.0 else crit * np.exp(w) / 0.1406

    status, w = search._lr_walk(
        deviance,
        np.log(3e-16),
        1.0,
        1.0,
        crit,
        np.log(np.finfo(float).max),
    )
    assert status == "root"
    assert np.exp(w) == pytest.approx(0.1406, rel=1e-8)


def _renewal_q_bounds(q_hat=None):
    # #1687: a Kijima-II GeneralizedRenewal's q is 2.8e-16, on the finite
    # end of its coordinate; with no Wald standard error the walk steps
    # from there. The region is built with q at ``q_hat`` (the fit's own
    # where None): the bound must not depend on q's last bits.
    from surpyval.recurrent import GeneralizedRenewal
    from surpyval.tests.conformance.registry_fixtures import recurrent_data

    d = recurrent_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedRenewal.fit(d["x"], i=d["i"], c=d["c"], kijima="ii")
    mle = np.asarray(model._mle, dtype=float).copy()
    if q_hat is not None:
        mle[0] = q_hat
    region = LikelihoodRegion(
        lambda p: float(model._neg_ll(np.asarray(p, dtype=float))),
        mle,
        list(model._parameter_names()),
        model._parameter_bounds(),
        set(),
        None,
    )
    return profile_bounds(region, "q", 0.05, "two-sided")


@pytest.mark.parametrize("q_hat", [0.0, 1e-16, 1e-12, 1e-9])
def test_a_restoration_factor_on_its_edge_has_its_first_crossing(q_hat):
    # #1687: at q = 0 exactly the estimate is on its edge (a held
    # coordinate, whose unit is the distance at which the deviance rises
    # by 1); its first step without a Wald standard error took 30 of them
    # and stepped over the profile's hump (3.84 at 0.1406, 8.21 at 0.5,
    # 2.25 at 100). At 1e-16 and 1e-9 the walk read its flat first steps
    # as levelling off. Each gave [0, inf]; the first crossing is 0.1406.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _renewal_q_bounds(q_hat)
    np.testing.assert_allclose(got, [0.0, 0.14065382], rtol=1e-6)


def _gamma_offset_upper():
    # #1417: a Gamma offset model's offset levels off below crit towards
    # its first failure, 7.411, where the likelihood is unbounded and the
    # crossing beyond cannot be solved: the edge stands.
    from surpyval.tests.univariate.parametric import (
        test_likelihood_ratio_extra_parameters as extra,
    )

    model = extra._small_gamma_offset()
    return model.param_cb("gamma", alpha_ci=0.2, method="lr")


@pytest.mark.parametrize(
    "bounds, expected",
    [
        # The profile deviance (solved apart) is 1.42 at 0.05, 3.84 at
        # 0.1406, 8.21 at 0.5: the first 95% crossing, not inf
        (_renewal_q_bounds, [0.0, 0.14065382]),
        (_gamma_offset_upper, [-np.inf, 7.411]),
    ],
    ids=["renewal-q-1687", "gamma-offset-1417"],
)
def test_an_edge_estimate_walks_to_its_crossing_or_its_edge(bounds, expected):
    # The walk does not read level steps as the profile's limit: the flat
    # first steps from q at its finite end are walked through to the
    # crossing, with no warning; and the Gamma offset's side, whose
    # deviance stays below crit up to the first failure and rises above
    # the fitted maximum there, where the likelihood is unbounded, is the
    # edge, with the warning that says so (the maintainer's ruling on
    # #1690, 11 Dec 2026).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = bounds()
    messages = [str(w.message) for w in caught]
    if bounds is _gamma_offset_upper:
        assert len(messages) == 1
        assert "upper bound on 'gamma'" in messages[0]
        assert "rose above the fitted maximum" in messages[0]
    else:
        assert messages == []
    np.testing.assert_allclose(got, expected, rtol=1e-6)


@pytest.mark.parametrize("dip", [1e-6, 1e-4, 1e-2])
def test_a_profile_above_the_fitted_maximum_is_the_edge(dip):
    # A profile below the fit's own deviance by more than the noise has
    # risen above the fitted maximum (the searches' wall, where they
    # refuse a likelihood above it): it has not crossed, and no value
    # beyond is excluded, so the side is the edge ("above"; the
    # maintainer's ruling on #1690, 11 Dec 2026). A crossing before the
    # wall is the first, and is the bound.
    crit = critical_value(0.05, "two-sided")

    def flat(w):
        return 0.3 * w if w < 2.0 else -dip

    status, w = search._lr_walk(flat, 0.0, 0.5, 1.0, crit, 700.0)
    assert status == "above"

    def hump(w):
        return 2.0 * w if w < 3.0 else -dip

    status, w = search._lr_walk(hump, 0.0, 0.5, 1.0, crit, 700.0)
    assert status == "root"
    assert w == pytest.approx(crit / 2.0, rel=1e-8)


def test_a_walk_stops_where_the_profile_reaches_its_limit():
    # A deviance tending to a limit of the family, 2.0, below crit, that
    # the arithmetic loses beyond w = 30 (a rise there, read as a
    # crossing): the walk stops at the edge once its last two points are
    # within 1e-3 of the limit, before the noise. Without the limit it
    # reads the noise as the bound.
    crit = critical_value(0.05, "two-sided")

    def deviance(w):
        return 2.0 * (1.0 - np.exp(-w)) + max(0.0, w - 30.0)

    status, _ = search._lr_walk(deviance, 0.0, 0.5, 1.0, crit, 700.0)
    assert status == "root"
    status, _ = search._lr_walk(
        deviance, 0.0, 0.5, 1.0, crit, 700.0, limit=2.0
    )
    assert status == "limit"


def test_a_crossing_before_the_limit_is_the_bound():
    # A deviance rising above crit (to 4.6) and falling back to a limit of
    # 2.0 below it: the first crossing is the bound (ruling (a) on #1739,
    # the estimate's piece), not the edge the limit's deviance alone would
    # give. An ExpoWeibull's beta, whose profile rises to 1.32 and falls to
    # the power law's 0.2725, has its 80% one-sided upper bound at 6.173.
    crit = critical_value(0.05, "two-sided")

    def deviance(w):
        return 2.0 * (1.0 - np.exp(-2.0 * w)) + 8.0 * w * np.exp(-w)

    status, w = search._lr_walk(
        deviance, 0.0, 0.05, 1.0, crit, 700.0, limit=2.0
    )
    assert status == "root"
    assert deviance(w) == pytest.approx(crit, abs=1e-8)
    assert w < 1.0


def test_the_declared_limits_are_the_profiles_limits():
    # #1690: each side's limit, fitted to the data, is where its profile
    # levels (to 50 digits where the doubles lose it): the shifted
    # Poisson a NegativeBinomial tends to as r grows (2.3450655), the
    # Frechet law an ExpoWeibull tends to as mu grows (4.21656; the
    # profile 4.10 at mu = 1e45), and the positive stable frailty of
    # index 1/2 an inverse Gaussian frailty tends to as theta grows
    # (12.4723368 and 10.0954178, the profiles' levels from theta = 1e8).
    cases = [
        ("NegativeBinomial", (0, 1.0), 2.3450655),
        ("ExpoWeibull", (2, 1.0), 4.2165615),
        ("WeibullFrailty[inverse_gaussian]", (4, 1.0), 12.4723368),
        ("CrowAMSAA[frailty=inverse_gaussian]", (2, 1.0), 10.0954178),
    ]
    for name, side, expected in cases:
        model = fresh_conformance_fit(name)
        lr = getattr(model, "_lr_searches", None)
        if lr is not None:
            searches = lr()
        elif callable(getattr(model, "_lr_region", None)):
            searches = model._lr_region()
        else:
            model.param_cb(model.parameter_names[0], method="lr")
            searches = model._lr_region
        nll_hat = searches._lr_reference_nll()
        got = searches._lr_side_limit(side[0], side[1], nll_hat)
        assert got == pytest.approx(expected, abs=1e-6), name


def test_the_negative_binomials_limit_is_the_poisson_on_x_less_1():
    # #1690: the NegativeBinomial's limit as r grows, the shifted Poisson
    # (private, its LimitFit only): each function the Poisson's at x - 1,
    # its likelihood the Poisson's fitted to x - 1, and the profile's
    # deviance as r grows tending to it.
    from scipy.stats import poisson

    from surpyval import Poisson
    from surpyval.univariate.parametric.distributions.negative_binomial import (  # noqa: E501
        _ShiftedPoisson,
    )
    from surpyval.utils.surpyval_data import SurpyvalData

    x = np.arange(1.0, 15.0)
    for mu in (0.3, 3.2, 40.0):
        np.testing.assert_allclose(
            _ShiftedPoisson.sf(x, mu), poisson.sf(x - 1.0, mu), atol=1e-15
        )
        np.testing.assert_allclose(
            _ShiftedPoisson.df(x, mu), poisson.pmf(x - 1.0, mu), atol=1e-15
        )
    model = fresh_conformance_fit("NegativeBinomial")
    d = model.surv_data
    limit = _ShiftedPoisson._fit_from_surpyval_data(d)
    shifted = Poisson._fit_from_surpyval_data(
        SurpyvalData(d.x - 1.0, d.c, d.n, d.t - 1.0)
    )
    assert limit.params[0] == pytest.approx(shifted.params[0], rel=1e-9)
    assert limit._neg_ll == pytest.approx(shifted._neg_ll, abs=1e-12)
    searches = model._lr_searches()
    nll_hat = searches._lr_reference_nll()
    d_limit = 2.0 * (limit._neg_ll - nll_hat)
    gaps = [
        d_limit - 2.0 * (searches._profile_neg_ll(0, r) - nll_hat)
        for r in (1e4, 1e6, 1e8)
    ]
    assert 0.0 < gaps[2] < gaps[1] < gaps[0] < 1e-2
    assert gaps[2] < 1e-6


@pytest.mark.parametrize(
    "name, param, alpha_ci, bound, expected",
    [
        # The shifted Poisson's 2.345 is below 3.84: the edge, where the
        # walk read noise as a crossing at 5.7e15 (p 1 less 5.6e-16)
        ("NegativeBinomial", "r", 0.05, "two-sided", [0.97683846, np.inf]),
        # The Frechet's 4.2166 is above 3.84: the profile's genuine
        # crossing (to 40 digits); below 6.63, the edge
        ("ExpoWeibull", "mu", 0.05, "two-sided", [0.0, 5.07351348e13]),
        ("ExpoWeibull", "mu", 0.01, "two-sided", [0.0, np.inf]),
        # The hump's crossing before the power law (0.2725)
        ("ExpoWeibull", "beta", 0.2, "upper", [6.17299782]),
        # The positive stable's 12.47 is below 41.82: the edge, where the
        # walk read noise as a crossing at 5e149
        (
            "WeibullFrailty[inverse_gaussian]",
            "theta",
            1e-10,
            "two-sided",
            [0.0, np.inf],
        ),
        (
            "CrowAMSAA[frailty=inverse_gaussian]",
            "theta",
            1e-10,
            "two-sided",
            [0.0, np.inf],
        ),
        # The local branch's first crossing, before the profile leaves for
        # the corner at the first failure (alpha's 1.457, gamma's 7.211)
        ("Gamma[offset]", "beta", 0.2, "lower", [0.19512417]),
    ],
)
def test_a_side_running_to_a_limit_is_decided_by_it(
    name, param, alpha_ci, bound, expected
):
    model = fresh_conformance_fit(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", PAST_TESTED)
        got = model.param_cb(
            param, alpha_ci=alpha_ci, bound=bound, method="lr"
        )
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_an_offset_gammas_beta_lower_bound_nests_across_levels():
    # #1690: the offset Gamma's beta, whose profile leaves for the corner
    # at the first failure (the likelihood unbounded there) once the level
    # reaches it, and below that crosses on the estimate's branch (0.1951
    # at 80%, D 0.6625, 0.7086, 0.7591 at beta 0.20, 0.1951, 0.19): its
    # one-sided lower bounds nest, 0 where the corner is in the piece, up
    # to the estimate at one half. The offset's profile deviance is highest
    # at 1.328 on the way to the corner, so at 85% (1.074) the region ends
    # before it: 0.162758, by a grid search with beta held, not 0 (#2075).
    levels = [0.05, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    got = []
    for alpha_ci in levels:
        model = fresh_conformance_fit("Gamma[offset]")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got.append(
                model.param_cb(
                    "beta", alpha_ci=alpha_ci, bound="lower", method="lr"
                )[0]
            )
    assert np.all(np.diff(got) >= 0)
    np.testing.assert_allclose(
        got,
        [
            0.0,
            0.16275793,
            0.19512417,
            0.22621536,
            0.25841186,
            0.33277328,
            0.43614026,
        ],
        rtol=1e-6,
    )


def test_a_nuisance_held_on_its_edge_is_profiled_past_a_zero_likelihood(
    monkeypatch,
):
    # #1697: an ARI's rho is estimated at 1, on its edge. At alpha =
    # 0.9732 the profile's minimum is there too, with beta at 1.4522 and
    # a deviance of 0.783 (solved apart: L-BFGS-B on the natural scale
    # from 30 starts). The search's first step in log beta fell where the
    # likelihood is 0, and it stopped where it was, reading 3.84: the 95%
    # lower bound on alpha was 0.9732, short of its crossing at 0.63493.
    from surpyval.recurrent import ARI

    x = np.array([1, 3, 6, 9, 10, 1.4, 3, 6.7, 8.9, 11, 1, 2])
    c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    i = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARI.fit(x, i, c)
    region = LikelihoodRegion(
        lambda t: float(model._neg_ll(t)),
        model._mle,
        list(model.parameter_names),
        model._parameter_bounds(),
        set(),
        model.covariance(),
    )
    calls = []
    real = engine.minimize

    def recorded(*args, **kwargs):
        calls.append((kwargs.get("method"), kwargs.get("bounds")))
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "minimize", recorded)
    nll_hat = region._lr_reference_nll()
    path = search._LRPath()
    nll = region._profile_neg_ll(1, 0.97321111, path=path)
    assert 2.0 * (nll - nll_hat) == pytest.approx(0.78327, abs=1e-4)
    # The derivative-free search ran, within the gradient search's own
    # bounds (scipy >= 1.7 bounds Nelder-Mead), and its minimum is a point
    # of the space: rho on its held edge, 1 (the held coordinate is the
    # edge at and beyond its end, as for every search)
    bounds = {method: b for method, b in calls}
    assert bounds["Nelder-Mead"] == bounds["L-BFGS-B"]
    coords, _ = region._lr_coords()
    assert coords[0].from_u(path.u[-1][0]) == 1.0
    monkeypatch.undo()
    got = profile_bounds(region, "alpha", 0.05, "two-sided")
    np.testing.assert_allclose(got, [0.6349311068, 2.83801246], rtol=1e-6)


@pytest.mark.usefixtures("searched_for")
def test_a_profile_that_meets_no_zero_likelihood_is_searched_as_before(
    monkeypatch,
):
    # #1697's derivative-free search runs only where a gradient search has
    # met a zero likelihood: a Weibull's and a WeibullPH's intervals never
    # do, and are found by the gradient searches alone, as before.
    methods = []
    real = engine.minimize

    def counted(*args, **kwargs):
        methods.append(kwargs.get("method"))
        return real(*args, **kwargs)

    monkeypatch.setattr(engine, "minimize", counted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.Weibull.fit(_X, c=_C).param_cb("beta", method="lr")
        fresh_conformance_fit("WeibullPH").param_cb("coef_0", method="lr")
    assert "L-BFGS-B" in methods
    assert "Nelder-Mead" not in methods


@pytest.mark.parametrize(
    "fit, name",
    [
        (lambda: sp.Weibull.fit(np.r_[1:9, 9.5]), "alpha"),
        (lambda: sp.Weibull.fit(np.r_[1:9, 9.5]), "beta"),
        (lambda: fresh_conformance_fit("WeibullPH"), "coef_0"),
        (lambda: fresh_conformance_fit("WeibullFrailty"), "alpha"),
    ],
    ids=["Weibull-alpha", "Weibull-beta", "WeibullPH", "WeibullFrailty"],
)
@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_a_one_sided_bound_at_one_half_is_the_estimate(fit, name, bound):
    # #1698: at alpha_ci = 0.5 one-sided the critical value is
    # chi2_1(0) = 0, and the region {D <= 0} is the fit itself (at the
    # maximum): the bound is the estimate, with no warning. It was nan,
    # warning that the fit is not the maximum.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit()
    estimate = model.params[list(model.parameter_names).index(name)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb(name, alpha_ci=0.5, bound=bound, method="lr")
    assert got == pytest.approx([estimate], rel=1e-12)


_ONE_HALF_FITS = {
    "Weibull": lambda: sp.Weibull.fit(np.r_[1:9, 9.5]),
    "Exponential": lambda: sp.Exponential.fit(np.r_[1:9, 9.5]),
    "Geometric": lambda: fresh_conformance_fit("Geometric"),
    "Weibull[offset]": lambda: fresh_conformance_fit("Weibull[offset]"),
    "Weibull[lfp]": lambda: fresh_conformance_fit("Weibull[lfp]"),
    "Weibull[zi]": lambda: fresh_conformance_fit("Weibull[zi]"),
    "WeibullPH": lambda: fresh_conformance_fit("WeibullPH"),
}


@pytest.mark.parametrize("name", list(_ONE_HALF_FITS))
def test_a_functions_one_sided_bound_at_one_half_is_the_estimate(name):
    # #1998: the region at a critical value of 0 is the fit, so the bound on
    # a function is the function there, with no warning. On a distribution
    # every one of these raised "AttributeError: status" (the search ran
    # with each parameter held at its own interval, a point at this level);
    # on a regression they were the estimate to about 1e-5.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _ONE_HALF_FITS[name]()
        at = (np.array([[0.3, 0.1]]),) if name == "WeibullPH" else ()
        x = np.ravel(model.qf(0.4, *at))[0]
        calls = {
            on: (model.cb, (x, *at), {"on": on}, getattr(model, on)(x, *at))
            for on in ("sf", "ff", "Hf", "hf", "df")
        }
        calls["qf"] = (model.quantile_cb, (0.4, *at), {}, model.qf(0.4, *at))
        calls["mean"] = (model.mean_cb, at, {}, model.mean(*at))
        if name != "Geometric":  # (a discrete distribution has no rmst)
            rmst = model.rmst(x, *at)
            rmst = rmst["rmst"] if isinstance(rmst, dict) else rmst
            calls["rmst"] = (model.rmst_cb, (x, *at), {}, rmst)
        if name != "WeibullPH":
            calls["mrl"] = (model.mrl_cb, (x,), {}, model.mrl(x))
            calls["cs"] = (model.cs_cb, (1.0, x), {}, model.cs(1.0, x))
    for what, (method, args, options, estimate) in calls.items():
        for bound in ("lower", "upper"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                got = method(
                    *args, alpha_ci=0.5, bound=bound, method="lr", **options
                )
            np.testing.assert_allclose(
                np.ravel(got),
                np.ravel(estimate),
                rtol=1e-12,
                err_msg=f"{what}, {bound}",
            )


def test_a_band_at_one_half_where_the_fit_reads_off_its_own_region():
    # Taken to the search's coordinates and back, the estimate can read a
    # deviance a hair above 0, and the region's boundary, traced before the
    # bound is asked for, had no interval to be found in: these raised
    # "ValueError: xtol too small (0 <= 0)" (about one Weibull sample in
    # three, and both of the equivalent-time-scale fits).
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    rng = np.random.default_rng(0)
    samples = [np.round(rng.weibull(2.0, 40) * 10, 3) for _ in range(12)]
    calls = [(sp.Weibull.fit(x), (np.array([2.0, 9.0]),)) for x in samples]
    for name in ("GammaEquivalence", "ExponentialEquivalence"):
        case = CASE_BY_NAME[name]
        calls.append((fresh_conformance_fit(name), (case.x[1:3],)))
    for model, args in calls:
        for bound in ("lower", "upper"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                got = model.cb(*args, alpha_ci=0.5, bound=bound, method="lr")
            np.testing.assert_allclose(got, model.sf(*args), rtol=1e-12)
    # (whichever way the rounding falls on the machine at hand)
    for deviance in (-1e-13, 0.0, 1e-13):
        assert (
            EstimateAtOneHalf._lr_crossing(
                lambda u, value=deviance: value,
                np.zeros(2),
                np.array([1.0, 0.0]),
                0.0,
            )
            is None
        )
