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
from surpyval.tests._helpers import fresh_conformance_fit
from surpyval.univariate.regression._likelihood_ratio import (
    LikelihoodRegion,
)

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
    def neg_ll(theta):
        return float(0.005 * np.log1p(theta[0] ** 2))

    region = LikelihoodRegion(
        neg_ll, [0.0], ["b"], [(None, None)], set(), np.array([[100.0]])
    )
    crit = chi2.ppf(0.95, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = profile_bounds(region, "b", 0.05, "two-sided")
    edge = np.sqrt(np.expm1(crit / 0.01))
    np.testing.assert_allclose(got, [-edge, edge], rtol=1e-6)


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


def test_a_level_stretch_that_turns_up_is_crossed():
    # WeibullAH's shape at 1e-10: its profile deviance is flat at 16.2
    # from 0.5 down to 0.05 (the walk reads it as levelling off) and turns
    # up through the critical value between 0.002 and 0.001. The deviance
    # solved at the edge contradicts the levelling off, and the crossing
    # is solved, continued from the walk's path: two-sided (41.82) about
    # 0.00129, the bound dev's region search gave; one-sided (40.47)
    # about 0.00137, not the edge, 0. Solved from the estimate alone, the
    # minimiser loses the valley there and the deviance jumps from 4.4
    # below the critical value to above it.
    model = fresh_conformance_fit("WeibullAH")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        two = model.param_cb("beta", alpha_ci=1e-10, method="lr")[0]
        one = model.param_cb(
            "beta", alpha_ci=1e-10, bound="lower", method="lr"
        )[0]
    assert 0.00128 < two < 0.00130
    assert 0.00136 < one < 0.00138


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


def test_a_side_levelling_off_to_a_limit_is_the_edge():
    # An offset LogNormal's offset levels off on its way to -inf, where
    # the family tends to the Normal, whose deviance is below the critical
    # value: the deviance at that edge is the limit's, not the likelihood
    # evaluated at -1e308, which has lost its digits and reads round-off
    # as a crossing at -2.6e12. The offset's lower side is -inf, and with
    # it mu's upper side is inf, with no warning.
    model = fresh_conformance_fit("LogNormal[offset]")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = model.param_cb("mu", alpha_ci=1e-10, method="lr")
        offset = model.param_cb("gamma", alpha_ci=1e-10, method="lr")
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
        leaves_edge=True,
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

    status, w = search._lr_walk(
        deviance, logit(1e-16), 1.0, 1.0, crit, 36.04, leaves_edge=True
    )
    assert status == "root"
    assert expit(w) == pytest.approx(0.1406, rel=1e-8)


@pytest.mark.parametrize("dip", [1e-6, 1e-4, 1e-2])
def test_a_profile_dipping_below_the_fit_finds_its_crossing(dip):
    # The profile beats a fit stuck on its edge by a little (its nuisance
    # parameters re-optimised), then stays level for the walk's first
    # steps: the dip is the fit's own shortfall, not the profile
    # approaching a limit, and is no evidence of levelling off. The
    # deviance -dip + c (q - q_hat) crosses crit at q_hat + (crit + dip)
    # / c.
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
        leaves_edge=True,
    )
    assert status == "root"
    assert np.exp(w) == pytest.approx(q_hat + (crit + dip) / c, rel=1e-8)


def test_a_walk_level_to_the_bit_at_first_finds_its_crossing():
    # A deviance exactly 0 for the walk's first steps (q below 2e-9),
    # then rising: level readings that have not moved from the estimate's
    # are not a levelling off on the way to q's infinite edge
    # (_lr_slowed).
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
        leaves_edge=True,
    )
    assert status == "root"
    assert np.exp(w) == pytest.approx(0.1406, rel=1e-8)


def _renewal_q_bounds():
    # #1687: a Kijima-II GeneralizedRenewal's q is 2.8e-16, on the finite
    # end of its coordinate; with no Wald standard error the walk steps
    # from there.
    from surpyval.recurrent import GeneralizedRenewal
    from surpyval.tests.conformance.registry_fixtures import recurrent_data

    d = recurrent_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedRenewal.fit(d["x"], i=d["i"], c=d["c"], kijima="ii")
    region = LikelihoodRegion(
        lambda p: float(model._neg_ll(np.asarray(p, dtype=float))),
        np.asarray(model._mle, dtype=float),
        list(model._parameter_names()),
        model._parameter_bounds(),
        set(),
        None,
    )
    return profile_bounds(region, "q", 0.05, "two-sided")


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
def test_an_edge_estimate_walks_to_its_crossing_or_levels_off(
    bounds, expected
):
    # Levelling off towards an infinite edge needs the walk to show the
    # deviance slowing (_lr_slowed): the flat first steps from q at its
    # finite end are
    # walked through to the crossing, while the Gamma offset's profile,
    # which rose and then levelled off below crit, keeps its edge. Both
    # without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = bounds()
    np.testing.assert_allclose(got, expected, rtol=1e-6)
