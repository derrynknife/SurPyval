"""The check of a likelihood-ratio bound on a function after its search
(``surpyval._likelihood_ratio.check``).

Where its probes find a point of the likelihood-ratio region beyond the
bound by more than the searches' own tolerance, the search goes on from that
point (#2470), and the check is run again on what it comes to. A bound that
is still not confirmed warns, naming the level, the side and what to use
instead. Each short bound here is shown short by an independent calculation;
the bounds the check confirms stay silent. The warning is tested on bounds
whose search does not go on (``stays_where_it_stopped``).
"""

import functools
import re
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

import surpyval as surv
from surpyval._likelihood_ratio import check
from surpyval._likelihood_ratio.check import (
    Unchecked,
    check_side,
    parameter_side_confirmed,
    side_confirmed,
)
from surpyval._likelihood_ratio.search import _PsiBoundSearch, critical_value
from surpyval.tests._helpers import (
    PAST_TESTED,
    fresh_conformance_fit,
    lift_weibull_ah_lr_gap,
    search_from_the_estimate,
)
from surpyval.univariate.parametric._likelihood_ratio_extended import (
    FarFitSearch,
)
from surpyval.univariate.parametric.fitters import (
    _offset_bounds,
    _truncated_bounds,
    mle,
)
from surpyval.univariate.parametric.parametric import Parametric

_UNCONFIRMED = "is not confirmed as the region's extreme"


def _call(f):
    """The call's value and what it warned, less the warning on a level
    past 99%, which says nothing of the search."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(f(), dtype=float)
    said = [str(w.message) for w in caught]
    return out, [m for m in said if PAST_TESTED not in m]


def _unconfirmed(messages):
    return [m for m in messages if _UNCONFIRMED in m]


# -- a bound supplied to the check -----------------------------------------


def _weibull_search(alpha_ci=0.05):
    """A Weibull fit's search for its bounds on log sf(10), run."""
    model = surv.Weibull.fit(
        np.array([3.0, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18])
    )
    region = model._lr_searches()
    free = [0, 1]
    crit = critical_value(alpha_ci, "two-sided")
    box, seeds, trace = region._lr_region(free, crit)

    def psi(theta):
        return float(np.log(model.dist.sf(10.0, *theta)))

    search = region._psi_search_class(
        region, psi, free, crit, (-np.inf, np.inf), box
    )
    lower, upper = search.run(True, True, seeds, trace)
    return search, lower, upper


def test_the_check_confirms_a_bound_its_search_found():
    search, lower, upper = _weibull_search()
    assert check_side(search, -1.0, lower) is None
    assert check_side(search, 1.0, upper) is None


@pytest.mark.parametrize("fraction", [0.9, 0.99])
def test_the_check_finds_a_planted_short_bound(fraction):
    # A point of the region part of the way from the estimate to the upper
    # bound's point, supplied as the answer: the probes find a point of
    # the region beyond it, by about what it is short.
    search, _, upper = _weibull_search()
    x = search.settled_at
    assert search.psi_u(x) == upper
    planted = search.u_hat + fraction * (x - search.u_hat)
    answer = search.psi_u(planted)
    assert upper - answer > 1e-3
    witness = check_side(search, 1.0, answer, planted)
    assert witness is not None
    assert search.dev_u(witness) <= search.crit
    assert search.psi_u(witness) - answer > 1e-6


def test_a_bound_short_by_less_than_the_searches_tolerance_is_confirmed():
    # (the searches' tolerance, ``_lr_hair``: 1e-6 of psi beyond 1)
    search, _, upper = _weibull_search()
    x = search.settled_at
    planted = search.u_hat + (1 - 1e-6) * (x - search.u_hat)
    answer = search.psi_u(planted)
    assert 0 < upper - answer < 1e-6
    assert check_side(search, 1.0, answer, planted) is None


def test_the_check_leaves_the_search_state_as_it_was():
    search, _, upper = _weibull_search()
    planted = search.u_hat + 0.9 * (search.settled_at - search.u_hat)
    answer = search.psi_u(planted)
    before = search._side_state()
    assert check_side(search, 1.0, answer, planted) is not None
    after = search._side_state()
    assert after["psi_kept"].keys() == before["psi_kept"].keys()
    assert after["nll_seen"].keys() == before["nll_seen"].keys()
    assert len(after["known"]) == len(before["known"])


# -- bounds shown short by an independent calculation ------------------------


def _offset_exponential_extreme(model, crit, objective):
    """The extreme of ``objective(lambda, gamma)`` over the
    likelihood-ratio region of an Exponential[offset] fit, computed
    independently: the region's largest ``lambda`` at each offset
    ``gamma`` solved by ``brentq`` from the closed-form likelihood
    ``d log(lambda) - lambda sum n (x - gamma)``, and the objective
    maximised over ``gamma`` up to the first failure."""
    x = np.asarray(model.data["x"], dtype=float)
    c = np.asarray(model.data["c"])
    n = np.asarray(model.data["n"], dtype=float)
    d = float(np.sum(n[c == 0]))
    x_min = float(np.min(x))

    def exposure(g):
        return float(np.sum(n * (x - g)))

    def ll(lam, g):
        return d * np.log(lam) - lam * exposure(g)

    ll_hat = ll(d / exposure(x_min), x_min)

    def value(g):
        top = d / exposure(g)

        def excess(lam):
            return 2 * (ll_hat - ll(lam, g)) - crit

        if excess(top) > 0:
            return -np.inf
        lam = brentq(excess, top, 50 * top, xtol=1e-15, rtol=1e-15)
        return objective(lam, g)

    grid = x_min - np.linspace(0.0, 20.0, 4001)
    values = [value(g) for g in grid]
    k = int(np.argmax(values))
    lo, hi = grid[min(k + 1, len(grid) - 1)], grid[max(k - 1, 0)]
    res = minimize_scalar(
        lambda g: -value(g),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return max(-res.fun, values[k], value(x_min))


@pytest.fixture
def stays_where_it_stopped(monkeypatch):
    """A side's answer is the one its search stopped at, also where the
    check finds a point of the region beyond it."""
    monkeypatch.setattr(_PsiBoundSearch, "_gone_on", lambda *a: None)


@pytest.fixture
def first_search_alone(monkeypatch, stays_where_it_stopped):
    """An offset model's bounds as the shared search gives them, without
    the second search of a side that the check did not confirm; and of a
    fit whose offset is where its search stops, 1e-6 below the first
    failure, from which the shared search stops short. (From the first
    failure itself, where the fit now puts it, it does not:
    ``test_from_the_first_failure_itself_the_first_search_gets_there``.)"""
    monkeypatch.setattr(
        FarFitSearch, "_along_the_offset", lambda self, side, answer: answer
    )
    monkeypatch.setattr(
        mle, "_at_the_ends", lambda model, fun, search: (search, ())
    )
    monkeypatch.setattr(
        mle,
        "_prove_the_offset",
        lambda model, fun, search, on_an_end: (search, None, on_an_end),
    )


def test_from_the_first_failure_itself_the_first_search_gets_there(
    monkeypatch,
):
    """The two short bounds below, of the fit as it is: at the ends that
    the independent profile gives, with no second search."""
    monkeypatch.setattr(
        FarFitSearch, "_along_the_offset", lambda self, side, answer: answer
    )
    model = fresh_conformance_fit("Exponential[offset]")
    assert model.gamma == np.min(model.data["x"])
    out, messages = _call(
        lambda: model.cb([9.0], on="sf", alpha_ci=0.05, method="lr")
    )
    assert float(np.ravel(out)[0]) == pytest.approx(0.681673945539, rel=1e-8)
    assert not messages
    out, messages = _call(
        lambda: model.quantile_cb([0.5], alpha_ci=0.01, method="lr")
    )
    assert float(np.ravel(out)[0]) == pytest.approx(10.0274091005, rel=1e-8)
    assert not messages


def test_offset_exponential_sf_lower_at_95_percent(first_search_alone):
    # #1926: the search stopped at 0.68205467, on the face of the box where
    # the offset is at the first failure, and warned. It is now compared
    # with the search from the estimate (#2547), which comes to the end.
    model = fresh_conformance_fit("Exponential[offset]")

    def bound():
        return model.cb([9.0], on="sf", alpha_ci=0.05, method="lr")

    out, messages = _call(bound)
    reference = np.exp(
        -_offset_exponential_extreme(
            model, chi2.ppf(0.95, 1), lambda lam, g: lam * (9.0 - g)
        )
    )
    # (an mpmath profile, the review of #1879: 0.681673945539)
    assert reference == pytest.approx(0.681673945539, rel=1e-9)
    assert float(np.ravel(out)[0]) == pytest.approx(reference, rel=1e-8)
    assert not messages
    # not confirmed (planted), it says at what level and what to do
    with pytest.MonkeyPatch.context() as mp:
        _plant_unconfirmed(mp)
        model = fresh_conformance_fit("Exponential[offset]")
        _, messages = _call(bound)
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert (
        "alpha_ci=0.05 (one or both sides of the two-sided bound)" in found[0]
    )
    assert "method='bootstrap'" in found[0]
    assert "bound_check(9.0, on='sf', alpha_ci=0.05)" in found[0]


def test_offset_exponential_median_lower_at_99_percent_is_not_short_unsaid(
    first_search_alone,
):
    model = fresh_conformance_fit("Exponential[offset]")
    out, messages = _call(
        lambda: model.quantile_cb([0.5], alpha_ci=0.01, method="lr")
    )
    reference = -_offset_exponential_extreme(
        model, chi2.ppf(0.99, 1), lambda lam, g: -(g + np.log(2) / lam)
    )
    assert reference == pytest.approx(10.0274091005, rel=1e-9)
    lower = float(np.ravel(out)[0])
    found = _unconfirmed(messages)
    # (the search stops at 10.0420 to 10.0422 on a processor with AVX-512,
    # and comes to the end on one without)
    if lower - reference > 1e-2:
        assert len(found) == 1, messages
        assert "alpha_ci=0.01" in found[0]
    else:
        assert lower == pytest.approx(reference, rel=1e-8)
        assert not messages


def _median(lam, g):
    return g + np.log(2) / lam


@pytest.mark.parametrize(
    "ask, objective, value, alpha_ci, reaches",
    [
        (
            lambda m, a: m.cb([9.0], on="sf", alpha_ci=a, method="lr"),
            lambda lam, g: lam * (9.0 - g),
            lambda v: np.exp(-v),
            0.05,
            0.681673945539,
        ),
        (
            lambda m, a: m.quantile_cb([0.5], alpha_ci=a, method="lr"),
            lambda lam, g: -_median(lam, g),
            lambda v: -v,
            0.01,
            10.0274091005,
        ),
    ],
    ids=["sf", "median"],
)
def test_offset_exponential_bounds_reach_the_regions_end(
    ask, objective, value, alpha_ci, reaches
):
    # #1926: the fit's offset is at the first failure, where the log of the
    # distance to it, which the shared search moves, is without end. That
    # search stopped 5.6e-4 and 1.5e-3 short (the two tests above).
    model = fresh_conformance_fit("Exponential[offset]")
    out, messages = _call(lambda: ask(model, alpha_ci))
    extreme = _offset_exponential_extreme(
        model, chi2.ppf(1 - alpha_ci, 1), objective
    )
    assert value(extreme) == pytest.approx(reaches, rel=1e-9)
    assert float(np.ravel(out)[0]) == pytest.approx(reaches, rel=1e-8)
    assert not messages


def test_offset_exponential_density_at_its_interior_maximum_is_confirmed():
    # df(13) upper: the offset on its edge (the first failure) and lambda
    # at 1/(13 - x_min), where the density is at its maximum over lambda.
    # The value is exact and the check finds no point beyond it.
    model = fresh_conformance_fit("Exponential[offset]")
    x_min = float(np.min(model.data["x"]))
    edge = 1.0 / (np.e * (13.0 - x_min))
    for alpha_ci in (0.2, 0.05, 0.01):
        for bound in ("two-sided", "upper"):
            out, messages = _call(
                lambda: model.cb(
                    [13.0],
                    on="df",
                    method="lr",
                    alpha_ci=alpha_ci,
                    bound=bound,
                )
            )
            assert not messages, (alpha_ci, bound, messages)
            upper = float(np.ravel(out)[-1])
            if critical_value(alpha_ci, bound) > 0.9:
                assert upper == pytest.approx(edge, rel=1e-9)
            else:
                # (the point at the edge has a deviance of 0.898)
                assert upper < edge


def _change_point_expected_events_upper(model, crit):
    """The upper end of the profile-likelihood interval of the expected
    events in ``(60, 80]`` of the ``ChangePoint`` fixture, independently
    of the likelihood-ratio searches: the expected events are ``a`` times
    ``g(b, r) = G(80) - G(60)`` (the Goel-Okumoto mean on the change-point
    clock), so at a value ``v`` the profile is the model's negative
    log-likelihood at ``a = v / g`` minimised over ``(log b, r)`` by
    Nelder-Mead, walked out from the fit (each value's minimum the next
    one's start) and its first crossing of ``crit`` solved by ``brentq``."""
    p = np.asarray(model.params, dtype=float)
    nll_hat = float(model._neg_ll(p))
    dist = model.dist

    def g(b, r):
        q = np.array([1.0, b, r])
        return float(
            dist.cif(np.array([80.0]), *q)[0]
            - dist.cif(np.array([60.0]), *q)[0]
        )

    def profile(v, start):
        def nll(z):
            gg = g(np.exp(z[0]), z[1])
            if not gg > 0:
                return np.inf
            return float(model._neg_ll(np.array([v / gg, np.exp(z[0]), z[1]])))

        best = None
        for s in (
            start,
            [start[0] - 1.0, start[1]],
            [start[0] + 1.0, start[1]],
        ):
            res = minimize(
                nll,
                s,
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000},
            )
            if best is None or res.fun < best.fun:
                best = res
        return 2.0 * (best.fun - nll_hat), list(best.x)

    v_hat = p[0] * g(p[1], p[2])
    start = [np.log(p[1]), p[2]]
    starts, below = {}, v_hat
    for v in np.linspace(v_hat, 1.6, 13):
        d, start = profile(v, start)
        starts[v] = start
        if d >= crit:
            return brentq(
                lambda w: profile(w, starts[below])[0] - crit,
                below,
                v,
                xtol=1e-12,
            )
        below = v
    raise AssertionError("the profile did not cross crit by 1.6")


def test_change_point_expected_events_upper_at_99_percent():
    # #1922: 1.175126 at 0.01 up to 0.34, 21% short of the profile's first
    # crossing (1.4927655; an SLSQP search of 64 starts agrees, the review
    # of #1879). The bound is now that crossing, and does not warn.
    model = fresh_conformance_fit("ChangePoint")
    out, messages = _call(
        lambda: model.expected_events_cb(60, 80, method="lr", alpha_ci=0.01)
    )
    reference = _change_point_expected_events_upper(
        model, float(chi2.ppf(0.99, 1))
    )
    assert reference == pytest.approx(1.4927655, rel=1e-6)
    upper = float(np.ravel(out)[1])
    assert upper == pytest.approx(reference, rel=1e-6)
    assert not messages


def test_a_release_time_at_its_floor_is_confirmed():
    # The release time is never before the end of the test (40 for the
    # EffortClock fixture): its 80% one-sided lower bound is 40, and the
    # check finds no point of the region below it.
    model = fresh_conformance_fit("EffortClock")
    out, messages = _call(
        lambda: model.release_time_cb(
            5.0, 10.0, 180.0, method="lr", alpha_ci=0.2, bound="lower"
        )
    )
    assert not messages
    assert float(out) == pytest.approx(40.0, rel=1e-12)


@pytest.mark.parametrize("goes_on", [False, True])
def test_wiener_process_failure_probability_lower_at_95_percent(
    goes_on, request
):
    # The WienerProcess fixture's ff(120) lower bound at 95%, 4.0397e-12
    # where its search stops, is short of the region's extreme, shown by
    # tracing the boundary of
    # the two-parameter region independently: along rays from the
    # estimate in the Wald metric, each ray's crossing of the critical
    # value solved by brentq, and log Hf(120) minimised over the rays'
    # angle (a grid of 2001, then a bounded search). The search's own
    # scale is log Hf; the shortfall there is 6.4e-5 against a hair of
    # 2.6e-5. Finding it takes steps chained along the boundary from the
    # bound's point, in more than one direction. Gone on from the point
    # found, the search comes to the extreme, and nothing warns.
    from surpyval.degradation._process_bounds import region

    if not goes_on:
        request.getfixturevalue("stays_where_it_stopped")
    model = fresh_conformance_fit("WienerProcess")
    out, messages = _call(
        lambda: model.cb([120.0], on="ff", alpha_ci=0.05, method="lr")
    )
    lower = float(np.ravel(out)[0])
    found = _unconfirmed(messages)
    if goes_on:
        assert not messages
    else:
        assert lower == pytest.approx(4.03971156e-12, rel=1e-6)
        assert len(found) == 1, messages
        assert "alpha_ci=0.05" in found[0]

    r = region(model)
    p = np.asarray(r.params, dtype=float)
    nll_hat = r._lr_neg_ll(p)
    chol = np.linalg.cholesky(np.asarray(model.covariance(), dtype=float))
    crit = chi2.ppf(0.95, 1)

    def log_hf(theta):
        other = model._with_estimates(theta)
        return float(np.log(np.ravel(other.Hf([120.0]))[0]))

    def on_boundary(phi):
        d = chol @ np.array([np.cos(phi), np.sin(phi)])

        def excess(s):
            return 2 * (r._lr_neg_ll(p + s * d) - nll_hat) - crit

        hi = 1.0
        while excess(hi) < 0:
            hi *= 2.0
        s = brentq(excess, 0.0, hi, xtol=1e-14, rtol=1e-15)
        return p + s * (1 - 1e-12) * d

    grid = np.linspace(0.0, 2 * np.pi, 2001)
    values = [log_hf(on_boundary(phi)) for phi in grid]
    k = int(np.argmin(values))
    res = minimize_scalar(
        lambda phi: log_hf(on_boundary(phi)),
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]),
        method="bounded",
        options={"xatol": 1e-13},
    )
    reference = min(float(res.fun), values[k])
    searched = float(np.log(-np.log1p(-lower)))
    hair = 1e-6 * abs(reference)
    if goes_on:
        assert abs(searched - reference) < hair
    else:
        assert searched - reference > 2 * hair


# -- the side and the alternatives a warning names -----------------------


def _one_system_goel_okumoto():
    # One system observed to 60, nine failures: the limit's deviance is
    # 4.463, inside the region below about alpha_ci 0.035 two-sided.
    from surpyval.recurrent import GoelOkumoto

    x = [2.1, 5.9, 9.3, 12.7, 16.1, 19.9, 24.3, 30.4, 42.3, 60.0]
    return GoelOkumoto.fit(x, c=[0] * 9 + [1])


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.mtbf_cb(
            [30.0, 60.0], alpha_ci=0.005, bound="lower", method="lr"
        ),
        lambda m: m.next_failure_sf_cb(
            5.0, alpha_ci=0.005, bound="lower", method="lr"
        ),
    ],
    ids=["mtbf", "next_failure_sf"],
)
def test_a_mapped_bound_warns_of_the_side_asked_for(call):
    # A lower bound on the MTBF is the reciprocal of an upper bound on the
    # intensity, and on the mission reliability the map of an upper bound
    # on the failures expected: the warnings name the lower bound, the
    # side asked for, and on one system the only resampled bound the fit
    # offers, the parametric bootstrap (the case bootstrap over systems is
    # refused there, and recurrence models have no coverage_check).
    model = _one_system_goel_okumoto()
    _, messages = _call(lambda: call(model))
    assert messages
    for m in messages:
        assert "upper" not in m, m
        assert "(lower)" in m or "(the lower bound)" in m, m
        assert "method='parametric_bootstrap'" in m, m
        assert "method='bootstrap'" not in m, m
        assert "coverage_check" not in m, m
    with pytest.raises(ValueError):
        # (the case bootstrap is refused on one system)
        model.mtbf_cb(30.0, method="bootstrap", n_boot=10)


def test_a_warning_names_the_bootstrap_with_several_systems():
    model = fresh_conformance_fit("GoelOkumoto")
    _, messages = _call(
        lambda: model.mtbf_cb(
            [50.0], alpha_ci=1e-6, bound="lower", method="lr"
        )
    )
    assert messages
    for m in messages:
        assert "(lower)" in m or "(the lower bound)" in m, m
        assert "method='bootstrap'" in m, m


def test_a_one_sided_bound_on_sf_warns_of_its_own_side():
    # sf's lower bound is searched as the survival's lower end; the
    # warning names the lower bound (#1926)
    model = fresh_conformance_fit("Exponential[offset]")
    with pytest.MonkeyPatch.context() as mp:
        _plant_unconfirmed(mp)
        _, messages = _call(
            lambda: model.cb(
                [9.0], on="sf", alpha_ci=0.025, bound="lower", method="lr"
            )
        )
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert "alpha_ci=0.025 (the lower bound)" in found[0]


# -- no bound goes unchecked and unwarned --------------------------------


def _keep_no_points(mp):
    """The check without the points a search kept at its bounds. Whether a
    search keeps one depends on the processor's last digits: CoxLewis's
    call below kept five of its six, or three, on two processors."""
    point_of = check._point_of
    mp.setattr(
        check,
        "_point_of",
        lambda s, b, x: None if x is None else point_of(s, b, x),
    )


@pytest.fixture(scope="module")
def cox_lewis():
    """One fit for the two tests below, and so one walk of its parameters'
    profiles; each searches for its own bounds on the faults."""
    return fresh_conformance_fit("CoxLewis")


def test_a_bound_with_no_point_is_found_one_and_checked(cox_lewis):
    # CoxLewis's remaining faults at 80%: an upper bound can be a root of
    # the walk of the function's profile, with no point of the region the
    # search kept. The check finds the point of least deviance where the
    # function takes the bound's value, and confirms it (silent).
    seen = []
    real = check._point_on

    def point_on(search, direction, bound):
        x = real(search, direction, bound)
        seen.append(x)
        return x

    with pytest.MonkeyPatch.context() as mp:
        _keep_no_points(mp)
        mp.setattr(check, "_point_on", point_on)
        out, messages = _call(
            lambda: cox_lewis.remaining_faults_cb(
                [10.0, 30.0, 55.0], alpha_ci=0.2, method="lr"
            )
        )
    # (both sides at each of the three times)
    assert len(seen) == 6 and all(x is not None for x in seen)
    assert not _unconfirmed(messages), messages
    assert float(out[0, 1]) == pytest.approx(579.626316, rel=1e-8)


def test_a_bound_whose_point_cannot_be_found_warns(cox_lewis):
    # As above, with no point to be found: no bound is confirmed, and each
    # time's two warn, once; they are returned as they were.
    with pytest.MonkeyPatch.context() as mp:
        _keep_no_points(mp)
        mp.setattr(check, "_point_on", lambda s, d, b: None)
        out, messages = _call(
            lambda: cox_lewis.remaining_faults_cb(
                [10.0, 30.0, 55.0], alpha_ci=0.2, method="lr"
            )
        )
    assert len(_unconfirmed(messages)) == 3, messages
    assert float(out[0, 1]) == pytest.approx(579.626316, rel=1e-8)


@pytest.mark.usefixtures("searched_for")
def test_the_check_cannot_fail_a_call():
    # A check that raises (here, any error from the probes) leaves the
    # bound as it was, unconfirmed, with a warning.
    model = fresh_conformance_fit("Weibull")
    before = np.asarray(
        model.cb([10.0], on="sf", alpha_ci=0.05, method="lr"), dtype=float
    )

    def broken(*args, **kwargs):
        raise KeyError("a model's own failure")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "_beyond", broken)
        out, messages = _call(
            lambda: fresh_conformance_fit("Weibull").cb(
                [10.0], on="sf", alpha_ci=0.05, method="lr"
            )
        )
    np.testing.assert_array_equal(out, before)
    assert len(_unconfirmed(messages)) == 1, messages


def test_side_confirmed_is_false_where_the_check_cannot_run():
    search, _, upper = _weibull_search()
    # (a value no point of the region takes)
    with pytest.raises(Unchecked):
        check_side(search, 1.0, upper + 10.0)
    assert not side_confirmed(search, 1.0, upper + 10.0)
    assert side_confirmed(search, 1.0, upper)


# -- a parameter's profile bound -----------------------------------------


def _weibull_parameter_region():
    model = surv.Weibull.fit(
        np.array([3.0, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18])
    )
    return model, model._lr_searches()


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_a_parameter_bound_is_checked(direction):
    # The profile bound on alpha at 95% is confirmed; the same side
    # planted 10 hairs short (inside the region) is not.
    model, region = _weibull_parameter_region()
    crit = critical_value(0.05, "two-sided")
    value = region._lr_param_side(0, crit, direction)
    assert parameter_side_confirmed(region, 0, crit, direction, value)
    planted = value - direction * 10 * 1e-6 * max(1.0, abs(value))
    assert not parameter_side_confirmed(region, 0, crit, direction, planted)


@pytest.mark.usefixtures("searched_for")
def test_a_parameter_bound_not_confirmed_warns():
    model = fresh_conformance_fit("Weibull")
    _, messages = _call(lambda: model.param_cb("alpha", method="lr"))
    assert not messages
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "_beyond", lambda *a: np.zeros(2))
        model = fresh_conformance_fit("Weibull")
        out, messages = _call(
            lambda: model.param_cb(
                "alpha", alpha_ci=0.05, bound="upper", method="lr"
            )
        )
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert "on 'alpha' at alpha_ci=0.05 (the upper bound)" in found[0]
    assert "method='bootstrap'" in found[0]


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize(
    "fixture, name",
    [
        ("Weibull", "alpha"),
        ("Geometric", "p"),
        ("Gamma[lfp]", "beta"),
        ("WeibullPH", "coef_1"),
        ("WeibullPO", "coef_0"),
    ],
)
def test_a_parameters_bound_at_one_half_is_confirmed(fixture, name, bound):
    # At alpha_ci = 0.5 one-sided the critical value is 0: the region is
    # the fit itself, and the bound the estimate (#1698). Probed, the
    # Weibull's and the Geometric's gave no slope to step along and the
    # others' found points of the fit's own likelihood a few hairs out, so
    # each warned of a bound that is right.
    model = fresh_conformance_fit(fixture)
    estimate = model.params[list(model.parameter_names).index(name)]
    out, messages = _call(
        lambda: model.param_cb(name, alpha_ci=0.5, bound=bound, method="lr")
    )
    assert not messages
    assert out == pytest.approx([estimate], rel=1e-12)


@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_a_bound_short_of_the_fit_at_one_half_is_not_confirmed(direction):
    # The fit is the region's one point: a bound planted 10 hairs short of
    # the estimate has it as its witness.
    model, region = _weibull_parameter_region()
    crit = critical_value(0.5, "lower")
    assert crit == 0
    estimate = float(model.params[0])
    assert parameter_side_confirmed(region, 0, crit, direction, estimate)
    planted = estimate - direction * 10 * 1e-6 * max(1.0, abs(estimate))
    assert not parameter_side_confirmed(region, 0, crit, direction, planted)


def test_a_bound_taken_from_a_limit_is_checked(monkeypatch):
    # LogNormal[offset]'s Hf(4) upper bound at 95% is its limit's (the
    # Normal the family tends to as the offset runs off, ``_lr_widen``):
    # 0.0661621607 against the members' 0.0661394292. The limit's search
    # is checked as the members' is; where its check does not confirm the
    # side taken from it, the bound warns, and is as it was.
    shown = fresh_conformance_fit("LogNormal[offset]").cb(
        [4.0], on="Hf", alpha_ci=0.05, method="lr"
    )
    # (the search's bound, without the one that is shown to be it)
    monkeypatch.setattr(_offset_bounds, "offset_bounds", lambda _: None)
    model = fresh_conformance_fit("LogNormal[offset]")
    out, messages = _call(
        lambda: model.cb([4.0], on="Hf", alpha_ci=0.05, method="lr")
    )
    assert float(out[0, 1]) == pytest.approx(0.0661621607, rel=1e-8)
    np.testing.assert_allclose(shown, out, rtol=0, atol=1e-7 * np.ptp(out))
    assert not _unconfirmed(messages), messages
    real = check.side_confirmed

    def limit_unconfirmed(search, direction, bound):
        dist = search.model.model.dist.name
        return real(search, direction, bound) and dist == "LogNormal"

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "side_confirmed", limit_unconfirmed)
        model = fresh_conformance_fit("LogNormal[offset]")
        again, messages = _call(
            lambda: model.cb([4.0], on="Hf", alpha_ci=0.05, method="lr")
        )
    np.testing.assert_array_equal(again, out)
    assert len(_unconfirmed(messages)) == 1, messages


def test_the_check_finds_a_planted_short_bound_on_a_models_support():
    # An additive hazards model's region is cut off where its hazard
    # would be negative (its support). Each side of ExponentialAH's cb at
    # 95% is planted 2 and 10 hairs short, on the line from its point to
    # the estimate, as its search ends (the search is reused for the next
    # time), and the check must find a point of the region beyond each
    # plant: steps taken back into the region onto the support, where
    # they cross it.
    from surpyval._likelihood_ratio.search import _lr_hair, _PsiBoundSearch

    found = []
    real = _PsiBoundSearch._checked

    def plant(self, direction, bound):
        out = real(self, direction, bound)
        point = check._point_of(self, bound, None)
        if point is None or not np.isfinite(bound):
            return out
        state = self._side_state()
        for k in (2.0, 10.0):
            hair = k * _lr_hair(bound)

            def short(a):
                moved = point + a * (self.u_hat - point)
                return direction * (self.psi_u(moved) - bound) + hair

            a = brentq(short, 0.0, 1.0, xtol=1e-16)
            planted = point + a * (self.u_hat - point)
            answer = self.psi_u(planted)
            assert direction * (bound - answer) > 0.5 * hair
            assert check._in_region(self, planted)
            witness = check_side(self, direction, answer, planted)
            found.append(
                (direction, k, witness is not None)
                if witness is None
                else (direction, k, check._in_region(self, witness))
            )
        self._restore_side_state(state)
        return out

    model = fresh_conformance_fit("ExponentialAH")
    x = np.asarray(model.data.x, dtype=float)[:4]
    Z = np.asarray(model.data.Z, dtype=float)[:4]
    with pytest.MonkeyPatch.context() as mp:
        search_from_the_estimate(mp)
        mp.setattr(_PsiBoundSearch, "_checked", plant)
        _call(lambda: model.cb(x, Z, on="sf", alpha_ci=0.05, method="lr"))
    assert len(found) == 16
    assert all(ok for *_, ok in found), found


@pytest.mark.parametrize("direction", [-1.0, 1.0])
@pytest.mark.parametrize("k", [2.0, 10.0, 100.0])
def test_the_check_finds_a_planted_short_bound_at_a_corner(direction, k):
    # Exponential[offset]'s sf(12) at 95%: each side's point is at a
    # corner of the box, the offset at the first failure (its search
    # coordinate at 34, where the offset is within e^-34 of it) and the
    # rate at an end of its interval, where psi and the deviance both
    # move with the rate alone. A bound planted k hairs short, on the
    # line to the estimate, is inside the region by less than the
    # deviance the searches allow, and close to the box's face: the
    # check must still step out to a point beyond it.
    from scipy.special import logit

    from surpyval._likelihood_ratio.search import _LN_TINY, _lr_hair

    model = fresh_conformance_fit("Exponential[offset]")
    searches = model._lr_searches()
    searches._ensure_surv_data()
    region = searches._lr_extended()
    free = [0, 1]
    crit = critical_value(0.05, "two-sided")
    box, seeds, trace = region._lr_region(free, crit)

    def psi(theta):
        # (theta is [gamma, lambda]: the search's psi, logit sf(12))
        return float(logit(np.exp(-theta[1] * (12.0 - theta[0]))))

    assert psi(region.params) == pytest.approx(
        float(logit(model.sf(12.0))), rel=1e-12
    )

    search = region._psi_search_class(
        region, psi, free, crit, (_LN_TINY, -_LN_TINY), box
    )
    lower, upper = search.run(direction < 0, direction > 0, seeds, trace)
    bound = lower if direction < 0 else upper
    point = search.settled_at
    assert point is not None and search.psi_u(point) == bound
    hair = k * _lr_hair(bound)

    def short(a):
        moved = point + a * (search.u_hat - point)
        return direction * (search.psi_u(moved) - bound) + hair

    a = brentq(short, 0.0, 1.0, xtol=1e-16)
    planted = point + a * (search.u_hat - point)
    answer = search.psi_u(planted)
    assert check._in_region(search, planted)
    witness = check_side(search, direction, answer, planted)
    assert witness is not None
    assert check._in_region(search, witness)
    assert direction * (search.psi_u(witness) - answer) > _lr_hair(answer)


def test_a_probe_step_off_the_support_is_taken_back_onto_it():
    # A probe's step that crosses the edge of an additive hazards model's
    # support (a hazard below 0 at a failure, where the likelihood is not
    # defined) is taken back into the region onto it (``_restore``), not
    # dropped: from each side's point of ExponentialAH's cb at 95% within
    # one Wald standard error of the support's edge, a step to just past
    # the constraint nearest it (to first order, 1e-6 and 1e-2 of its
    # value beyond) is restored to a point of the region.
    from surpyval._likelihood_ratio.search import _PsiBoundSearch

    restored = []
    real = _PsiBoundSearch._checked

    def step_off(self, direction, bound):
        out = real(self, direction, bound)
        point = check._point_of(self, bound, None)
        if point is None or self.support is None:
            return out
        state = self._side_state()
        at, rows, reach = check._support_rows(self, point)
        k = int(np.argmin(at))
        if reach[k] <= 1.0:
            for past in (1e-6, 1e-2):
                size = float(rows[k] @ rows[k])
                y = point - rows[k] * ((1 + past) * at[k]) / size
                assert self.support(self.theta_of(y))[k] < 0
                assert not self.dev_u(y) <= self.crit
                back = check._restore(self, y)
                restored.append(
                    back is not None and check._in_region(self, back)
                )
        self._restore_side_state(state)
        return out

    model = fresh_conformance_fit("ExponentialAH")
    x = np.asarray(model.data.x, dtype=float)[:4]
    Z = np.asarray(model.data.Z, dtype=float)[:4]
    with pytest.MonkeyPatch.context() as mp:
        search_from_the_estimate(mp)
        mp.setattr(_PsiBoundSearch, "_checked", step_off)
        _call(lambda: model.cb(x, Z, on="sf", alpha_ci=0.05, method="lr"))
    assert len(restored) >= 2
    assert all(restored), restored


# -- round 3 of the review -------------------------------------------------


def _registry_call(
    name, method, fname, side, alpha_ci, per_cause=None, kwargs=None
):
    """The registry's call of ``method`` (on ``fname``, with its own
    ``kwargs`` but the method) on its fit of ``name``, forced to the
    likelihood ratio, with what it warned."""
    import dataclasses

    from surpyval.tests.conformance import test_options as options
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME[name]
    model = fresh_conformance_fit(name)
    own = dict(kwargs or {})
    for spec in case.bounds:
        if spec.method != method:
            continue
        if {k: v for k, v in spec.kwargs.items() if k != "method"} != own:
            continue
        if fname is not None and fname not in (spec.on or (spec.point,)):
            continue
        if per_cause is not None and spec.per_cause != per_cause:
            continue
        spec = dataclasses.replace(spec, kwargs={**own, "method": "lr"})
        event = case.events[0] if spec.per_cause else None
        return _call(
            lambda: options._call(
                case, spec, model, side, alpha_ci, fname, event, None
            )
        )
    raise AssertionError(f"no {method} on {fname} for {name}")


@pytest.mark.usefixtures("searched_for")
@pytest.mark.parametrize(
    "name, method, per_cause",
    [
        ("Weibull", "cb", None),
        ("MixtureModel", "cb", None),
        ("ExcessHazard", "cb", None),
        ("ParametricCompetingRisks", "cb", True),
        ("ParametricCompetingRisks[interval]", "cb", False),
        ("ParametricCompetingRisks[interval]", "cb", True),
        ("JointFrailty", "sf_cb", None),
    ],
)
def test_a_lower_bound_on_sf_warns_of_the_lower_bound(name, method, per_cause):
    # Each searches sf's lower bound as the upper bound of the function
    # it is a falling map of (Hf, the incidence); with the check planted
    # unconfirmed, every warning names the lower bound, the side asked.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "side_reason", lambda *a: "witness")
        _, messages = _registry_call(
            name,
            method,
            None if method == "sf_cb" else "sf",
            "lower",
            0.05,
            per_cause,
        )
    found = _unconfirmed(messages)
    assert found, messages
    for m in found:
        assert "(the lower bound)" in m, m
        assert "upper" not in m, m


@pytest.mark.usefixtures("searched_for")
def test_a_cause_fitted_alone_is_told_what_its_model_offers():
    # A ParametricCompetingRisks fitted a cause at a time bounds a cause's
    # sf through the cause's Parametric fit, which has coverage_check; the
    # competing-risks model has none, and its bootstrap runs.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "side_reason", lambda *a: "witness")
        _, messages = _registry_call(
            "ParametricCompetingRisks", "cb", "sf", "lower", 0.05, True
        )
    found = _unconfirmed(messages)
    assert found, messages
    for m in found:
        assert "coverage_check" not in m, m
        assert "Use method='bootstrap'." in m, m
    model = fresh_conformance_fit("ParametricCompetingRisks")
    assert not hasattr(model, "coverage_check")


def test_coverage_check_is_named_only_where_it_can_simulate_the_fit():
    # coverage_check refuses truncated data, so a truncated fit's warning
    # names the bootstrap alone. (Most of its bounds are not searched for:
    # the direct way is switched off.)
    from surpyval.univariate.parametric._coverage_check import refusal

    x = np.array([3.0, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18])
    model = surv.Weibull.fit(x, tl=np.full(x.size, 1.0))
    assert refusal(model) is not None
    assert model._lr_instead() == "Use method='bootstrap'"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_truncated_bounds, "truncated_bounds", lambda *_: None)
        mp.setattr(check, "side_reason", lambda *a: "witness")
        _, messages = _call(
            lambda: model.cb([10.0], on="sf", alpha_ci=0.05, method="lr")
        )
    found = _unconfirmed(messages)
    assert found and all("coverage_check" not in m for m in found)


@pytest.mark.usefixtures("stays_where_it_stopped")
def test_a_model_that_does_not_say_is_told_no_method_by_name():
    # A WienerProcess does not say what it offers: its warning names no
    # method, and says how to find those its bound method offers.
    model = fresh_conformance_fit("WienerProcess")
    _, messages = _call(
        lambda: model.cb([120.0], on="ff", alpha_ci=0.05, method="lr")
    )
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert "method=" not in found[0]
    assert check._INSTEAD in found[0]


@pytest.mark.usefixtures("stays_where_it_stopped")
def test_a_warning_says_what_was_found():
    # The check found a point further out where the likelihood is within
    # the region: said as found, with no claim that the bound is short;
    # where the check could not run, that is said instead.
    model = fresh_conformance_fit("WienerProcess")
    _, messages = _call(
        lambda: model.cb([120.0], on="ff", alpha_ci=0.05, method="lr")
    )
    found = _unconfirmed(messages)
    assert check.FOUND["witness"] in found[0]
    assert check.FOUND["unchecked"] not in found[0]
    assert "short" not in found[0]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "side_reason", lambda *a: "unchecked")
        _, messages = _call(
            lambda: fresh_conformance_fit("WienerProcess").cb(
                [120.0], on="ff", alpha_ci=0.05, method="lr"
            )
        )
    found = _unconfirmed(messages)
    assert check.FOUND["unchecked"] in found[0]
    assert check.FOUND["witness"] not in found[0]


def test_the_ends_of_a_one_parameter_band_are_checked():
    # An Exponential's band is the extreme of the function over its rate's
    # interval: where an end of that interval is not confirmed, a side of
    # the band taken there warns; the band is as it was.
    model = surv.Exponential.fit(
        np.array([3.0, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18])
    )
    before, messages = _call(
        lambda: model.cb([10.0], on="sf", alpha_ci=0.05, method="lr")
    )
    assert not _unconfirmed(messages), messages
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "parameter_side_reason", lambda *a, **k: "witness")
        import surpyval._likelihood_ratio.engine as engine

        mp.setattr(engine, "parameter_side_reason", lambda *a, **k: "witness")
        model = surv.Exponential.fit(
            np.array([3.0, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18])
        )
        out, messages = _call(
            lambda: model.cb([10.0], on="sf", alpha_ci=0.05, method="lr")
        )
    np.testing.assert_array_equal(out, before)
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    # (what the end's check found, alone)
    assert check.FOUND["witness"] in found[0]
    assert check.FOUND["search"] not in found[0]


def test_a_parameter_is_checked_from_its_profile_point():
    # The parameter's side is checked from the point of its profile at the
    # bound (the walk carried on), not found by the search for a point of
    # a function's bound (``_point_on``), which may find none (a
    # GeneralizedF at its generalised gamma edge).
    model, region = _weibull_parameter_region()
    crit = critical_value(0.05, "two-sided")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "_point_on", lambda *a: None)
        for direction in (-1.0, 1.0):
            value = region._lr_param_side(0, crit, direction)
            assert parameter_side_confirmed(region, 0, crit, direction, value)


@pytest.mark.parametrize(
    "fitter, owner",
    [
        ("GoelOkumoto", "GrowthNHPPFitter._limit_log_likelihoods"),
        ("EffortClock", "EffortClock._limit_log_likelihoods"),
        ("ChangePoint", "ChangePoint._limit_log_likelihood"),
    ],
)
def test_the_limit_rule_cannot_fail_a_call(fitter, owner):
    # An error in a fitter's limit likelihood leaves the call as it would
    # be without the rule: the bound as before, with a warning that the
    # limit's deviance could not be found.
    from surpyval.recurrent.parametric import clocks, software_growth

    holder = {
        "GrowthNHPPFitter": software_growth.GrowthNHPPFitter,
        "EffortClock": clocks.EffortClock,
        "ChangePoint": clocks.ChangePoint,
    }[owner.split(".")[0]]

    def call(model):
        return model.cif_cb([50.0], alpha_ci=1e-3, method="lr")

    before, _ = _call(lambda: call(fresh_conformance_fit(fitter)))

    def broken(*args, **kwargs):
        raise RuntimeError("a fitter's own failure")

    with pytest.MonkeyPatch.context() as mp:
        model = fresh_conformance_fit(fitter)
        mp.setattr(holder, owner.split(".")[1], broken)
        out, messages = _call(lambda: call(model))
    np.testing.assert_array_equal(out, before)
    found = [m for m in messages if "could not be found" in m]
    assert len(found) == 1, messages
    assert "alpha_ci=0.001" in found[0]


def test_the_frailty_limit_rule_cannot_fail_a_call():
    from surpyval import CrowAMSAA
    from surpyval.tests.conformance.registry_fixtures import (
        frailty_recurrent_data,
    )

    d = frailty_recurrent_data()

    def fit():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return CrowAMSAA.fit(
                d["x"], d["i"], d["c"], d["n"], frailty="inverse_gaussian"
            )

    before, _ = _call(lambda: fit().cif_cb(55.0, alpha_ci=1e-3, method="lr"))
    model = fit()
    region = model._region()

    real = type(region.dist)._lr_limit_nlls

    def broken(self, data, *args, **kwargs):
        # (the limit rule's own call, ``_warn_limit``: the searches' calls
        # give their data)
        if data is None:
            raise RuntimeError("a limit's own failure")
        return real(self, data, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(region.dist), "_lr_limit_nlls", broken)
        out, messages = _call(
            lambda: model.cif_cb(55.0, alpha_ci=1e-3, method="lr")
        )
    np.testing.assert_array_equal(out, before)
    assert [m for m in messages if "could not be found" in m], messages


# -- new warnings at the ordinary levels, each shown true ------------------


@functools.lru_cache(maxsize=None)
def _fit_and_searched(name):
    """One fit of a panel case, with the occupancy bounds searched of it."""
    return fresh_conformance_fit(name), {}


def _search_once(mp, model, searched):
    """Let an occupancy bound of ``model`` that is asked for again, with
    every argument of its search the same, be the one ``searched`` before,
    with what it warned. (``bound_type``, a scale of the Wald bounds, is no
    argument of the search.)"""
    name = "_occupancy_by" if hasattr(model, "_occupancy_by") else "_bounds_by"
    real = getattr(type(model), name)

    def once(self, *asked):
        assert self is model
        key = tuple(
            (
                np.asarray(a, dtype=float).tobytes()
                if isinstance(a, (list, np.ndarray))
                else a
            )
            for a in asked
        )
        if key not in searched:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = real(self, *asked)
            searched[key] = out, [w.message for w in caught]
        out, said = searched[key]
        for message in said:
            warnings.warn(message, stacklevel=2)
        return out.copy()

    mp.setattr(type(model), name, once)


@pytest.mark.parametrize(
    "name, method, fname, kwargs, side, alpha_ci, pick, value",
    [
        # Occupancy of 'healthy' at t = 0.5, 95% two-sided, its lower side:
        # a point of the region 1.18e-5 beyond on the search's scale (4.2
        # hairs; multi-start SLSQP, the review of #1932), for both bound
        # types and both panel models.
        (
            "PanelMultiState",
            "cb",
            "occupancy",
            {"bound_type": "log-log"},
            "two-sided",
            0.05,
            (0, 0),
            0.3049063616,
        ),
        (
            "PanelMultiState",
            "cb",
            "occupancy",
            {"bound_type": "plain"},
            "two-sided",
            0.05,
            (0, 0),
            0.3049063617,
        ),
        (
            "ParametricPanelMultiState",
            "cb",
            "occupancy",
            {"bound_type": "log-log"},
            "two-sided",
            0.05,
            (0, 0),
            0.3049063616,
        ),
        (
            "ParametricPanelMultiState",
            "cb",
            "occupancy",
            {"bound_type": "plain"},
            "two-sided",
            0.05,
            (0, 0),
            0.3049063616,
        ),
        # GumbelAH's qf(0.05) at Z = [0, 1.8], 99% two-sided, its lower
        # side: -7.5417 with numpy 2.4.6, where a point of the region is
        # at -7.5946 (deviance 6.6348966010210 against 6.6348966010212,
        # from an independent likelihood; the review of #1932), where that
        # row's hazard is negative below about -8; its search did not
        # converge with numpy 2.5.5 (-4.5771).
        (
            "GumbelAH",
            "quantile_cb",
            "qf",
            {},
            "two-sided",
            0.01,
            (0, 0),
            None,
        ),
    ],
)
@pytest.mark.usefixtures("stays_where_it_stopped")
def test_bounds_shown_short_by_the_review_warn(
    name, method, fname, kwargs, side, alpha_ci, pick, value, monkeypatch
):
    # Each bound is as its search leaves it, shown short of its region
    # independently in the review, and warns. (Occupancy is per state:
    # 'healthy' is the registry's first.)
    if name == "GumbelAH":
        # (it refuses method='lr', a documented gap; the check itself is
        # what is tested here)
        lift_weibull_ah_lr_gap(monkeypatch)
    from surpyval.tests.conformance import test_options as options
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    if method == "cb" and fname == "occupancy":
        import dataclasses

        case = CASE_BY_NAME[name]
        spec = next(
            s
            for s in case.bounds
            if s.method == "cb"
            and {k: v for k, v in s.kwargs.items() if k != "method"} == kwargs
        )
        spec = dataclasses.replace(spec, kwargs={**kwargs, "method": "lr"})
        model, searched = _fit_and_searched(name)
        _search_once(monkeypatch, model, searched)
        out, messages = _call(
            lambda: options._call(
                case,
                spec,
                model,
                side,
                alpha_ci,
                "occupancy",
                "healthy",
                None,
            )
        )
    else:
        out, messages = _registry_call(
            name, method, fname, side, alpha_ci, kwargs=kwargs
        )
    found = float(np.asarray(out)[pick])
    if value is None:
        # (the value depends on the build of numpy and scipy: -7.5417 with
        # numpy 2.4.6 and scipy 1.17.1, -4.5771 with numpy 2.5.5 and scipy
        # 1.18.1, as on dev with each; either is short of the region)
        assert np.isfinite(found)
    else:
        assert found == pytest.approx(value, rel=1e-6)
    messages = _unconfirmed(messages)
    assert len(messages) == 1, messages


@pytest.mark.parametrize("t", [0.5, 6.0])
def test_an_occupancys_lower_end_is_the_regions(t):
    # The fits above, whose search stopped short at some of the times: gone
    # on from the point the check finds, it comes to the least occupancy of
    # 'healthy' in the region, by the likelihood written out here from the
    # transition matrices' exponentials and minimised under the critical
    # value from several starts.
    from scipy.linalg import expm

    model = fresh_conformance_fit("PanelMultiState")
    out, messages = _call(
        lambda: model.cb([t], "healthy", alpha_ci=0.05, method="lr")
    )
    assert not _unconfirmed(messages), messages

    data = model._data
    of = {"healthy": 0, "ill": 1}

    def rates(p):
        a, b, c, d = np.exp(p)
        return np.array([[-a - b, a, b], [c, -c - d, d], [0.0, 0.0, 0.0]])

    def nll(p):
        q, total = rates(p), 0.0
        for k in range(1, len(data.x)):
            if data.unit[k] != data.unit[k - 1]:
                continue
            row = expm(q * (data.x[k] - data.x[k - 1]))[of[data.labels[k - 1]]]
            if data.labels[k] == "dead":
                chance = row[0] * q[0, 2] + row[1] * q[1, 2]
            elif data.labels[k] == "alive":
                chance = row[0] + row[1]
            else:
                chance = row[of[data.labels[k]]]
            total -= np.log(chance)
        return total

    fitted = np.log(model.params)
    best, crit = nll(fitted), chi2.ppf(0.95, 1)
    begin = np.array([10.0, 4.0, 0.0]) / 14

    def log_odds(p):
        healthy = float((begin @ expm(rates(p) * t))[0])
        return np.log(healthy / (1 - healthy))

    rng = np.random.default_rng(20270102)
    ends = []
    for _ in range(4):
        res = minimize(
            log_odds,
            fitted + rng.normal(0.0, 0.3, 4),
            method="SLSQP",
            constraints=[
                {"type": "ineq", "fun": lambda p: crit - 2 * (nll(p) - best)}
            ],
            options={"ftol": 1e-14, "maxiter": 500},
        )
        if 2 * (nll(res.x) - best) < crit + 1e-8:
            ends.append(float(res.fun))
    lower = float(np.ravel(out)[0])
    assert np.log(lower / (1 - lower)) == pytest.approx(min(ends), abs=1e-6)


# PanelMultiState's fast exchange between 'healthy' and 'ill': the profile
# deviance of either rate, and of either mean stay, levels off at 0.9475
# (from a rate of about 1e4). These bounds were 1e14 to 1e17, or 1e-15 to
# 1e-18, silent or warned about by build, where the likelihood broke down
# (#1954; the reference is in ``multistate/test_panel_far_rates.py``).
@pytest.mark.parametrize("alpha_ci, bound", [(0.01, "upper"), (0.05, "upper")])
def test_a_panel_intensity_with_an_open_side_is_unbounded(alpha_ci, bound):
    out, messages = _registry_call(
        "PanelMultiState", "param_cb", None, bound, alpha_ci
    )
    assert np.asarray(out)[2] == np.inf  # ill -> healthy
    assert messages == []


@pytest.mark.parametrize(
    "state, alpha_ci, bound, value",
    [
        ("ill", 0.05, "two-sided", 0.0),
        ("healthy", 0.05, "lower", 0.0),
        # above the critical value 0.708 at 80%: a crossing
        ("ill", 0.2, "lower", 0.112294712),
        ("healthy", 0.2, "lower", 0.113434793),
    ],
)
def test_a_panel_sojourn_lower_bound_is_its_regions(
    state, alpha_ci, bound, value
):
    model = fresh_conformance_fit("PanelMultiState")
    out, messages = _call(
        lambda: model.sojourn_cb(
            state, alpha_ci=alpha_ci, bound=bound, method="lr"
        )
    )
    assert float(np.ravel(out)[0]) == pytest.approx(value, rel=1e-6, abs=0)
    # The check confirms it. Where a side is searched (not the lower side
    # alone, at 0), the one warning is that of every panel model's bound
    # on a function (#2016).
    if value == 0.0 and bound == "lower":
        assert messages == []
    else:
        (message,) = messages
        assert "may stop short of its region" in message


# -- round 4 of the review -------------------------------------------------


def _plant_unconfirmed(mp):
    """Every side the check runs on found unconfirmed (a witness)."""
    mp.setattr(check, "side_reason", lambda *a, **k: "witness")


@pytest.mark.parametrize(
    "name", ["ExponentialMixtureCure", "ExponentialPromotionTimeCure"]
)
def test_a_cure_models_two_sided_quantile_warns_at_the_level_asked(name):
    # A cure model's two-sided quantile_cb takes its lower end, where the
    # upper is infinite, as the one-sided lower bound at alpha_ci / 2. Its
    # warning names the level and the bound asked for: alpha_ci=0.05 and
    # the two-sided bound, not 0.025 and the lower.
    from surpyval.tests.conformance.registry import CASES

    case = next(c for c in CASES if c.name == name)
    model = fresh_conformance_fit(name)
    p = [0.05, 0.2, 0.5, 0.8, 0.95]
    with pytest.MonkeyPatch.context() as mp:
        _plant_unconfirmed(mp)
        _, messages = _call(
            lambda: model.quantile_cb(
                p, case.Z[:5], alpha_ci=0.05, method="lr"
            )
        )
    on_qf = [m for m in _unconfirmed(messages) if "on qf at p" in m]
    assert on_qf, messages
    two_sided = "alpha_ci=0.05 (one or both sides of the two-sided bound)"
    assert all(two_sided in m for m in on_qf), on_qf
    assert not any("0.025" in m for m in messages), messages
    # (and so does the call it gives to check the bound with)
    call = "bound_check(p, on='quantile', Z=row, alpha_ci=0.05)"
    assert all(call in m for m in on_qf), on_qf
    assert not any("(the lower bound)" in m for m in messages), messages


@pytest.mark.parametrize(
    "name, parameter",
    [
        ("LogNormalDistributional", "sigma"),
        ("ExponentialMixtureCure", "lfp_p"),
        ("LogNormalZeroInflated", "f0"),
    ],
)
def test_a_parameter_at_covariates_warns_where_not_confirmed(name, parameter):
    # param_cb(name, Z=...) with method="lr" on a distributional, a cure
    # and a zero-inflated model: the check runs on each row's sides, and
    # a side it does not confirm warns, naming the rows. Not planted,
    # these sides are confirmed: the same numbers, and no such warning.
    from surpyval.tests.conformance.registry import CASES

    case = next(c for c in CASES if c.name == name)
    Z = case.Z[:2]
    out, messages = _call(
        lambda: fresh_conformance_fit(name).param_cb(
            parameter, Z=Z, alpha_ci=0.05, method="lr"
        )
    )
    assert not _unconfirmed(messages), messages
    with pytest.MonkeyPatch.context() as mp:
        _plant_unconfirmed(mp)
        planted, messages = _call(
            lambda: fresh_conformance_fit(name).param_cb(
                parameter, Z=Z, alpha_ci=0.05, method="lr"
            )
        )
    np.testing.assert_array_equal(planted, out)
    warned = _unconfirmed(messages)
    assert len(warned) == 1, messages
    assert f"on {parameter} at rows [0, 1]" in warned[0]
    assert "alpha_ci=0.05 (one or both sides" in warned[0]
    # what was found, not the three possibilities (``reports``)
    assert check.FOUND["witness"] in warned[0]
    assert check.FOUND["search"] not in warned[0]


def test_a_band_far_out_ends_at_the_geometric_limit():
    # The lower end of BetaGeometric's 95% band on sf at the count 96, on
    # the registry's fit, is the Geometric's that the family tends to as a
    # and b grow: the largest p whose likelihood is within the critical
    # value of the fit's. The bound was -32.988037, and -32.988281 where the
    # search went on, past the limit of -32.987837: log sf lost its digits
    # above 64 cycles at a and b of 1e10 and more.
    model = fresh_conformance_fit("BetaGeometric")
    x, c, n = (np.asarray(model.data[k], dtype=float) for k in "xcn")
    failed = float(np.sum(n[c == 0]))
    passed = float(np.sum(n * np.where(c == 0, x - 1, x)))
    best = float(model.neg_ll())

    def excess(p):
        nll = -failed * np.log(p) - passed * np.log1p(-p)
        return 2 * (nll - best) - chi2.ppf(0.95, 1)

    p_hat = failed / (failed + passed)
    assert excess(p_hat) < 0
    limit = 96 * np.log1p(-brentq(excess, p_hat, 0.9, xtol=1e-15))
    out, messages = _call(
        lambda: model.cb([96.0], on="sf", alpha_ci=0.05, method="lr")
    )
    assert not messages
    assert np.log(out[0, 0]) == pytest.approx(limit, abs=1e-6)


def test_a_discrete_quantiles_band_warns_once():
    # BetaGeometric's 95% quantile_cb by likelihood ratio on the registry's
    # fit: its upper bound at p = 0.95 is read from the lower end of the
    # band on sf, far out. With those ends planted unconfirmed that side
    # warns, once, on the quantile, naming the counts.
    model = fresh_conformance_fit("BetaGeometric")
    p = [0.05, 0.2, 0.5, 0.8, 0.95]
    asked = set()
    band_end, real = Parametric._ff_band_end, check.side_reason

    def recorded(self, k, *args, **kwargs):
        asked.add(int(k))
        return band_end(self, k, *args, **kwargs)

    def far_ones(search, direction, bound):
        if direction < 0 and bound < -28.0:
            return "witness"
        return real(search, direction, bound)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Parametric, "_ff_band_end", recorded)
        mp.setattr(check, "side_reason", far_ones)
        out, messages = _call(
            lambda: model.quantile_cb(p, alpha_ci=0.05, method="lr")
        )
    np.testing.assert_array_equal(
        out, [[1, 1], [1, 1], [1, 3], [4, 11], [8, 91]]
    )
    warned = _unconfirmed(messages)
    assert len(warned) == 1, messages
    assert "on qf at p = [0.95]" in warned[0]
    assert "(one or both sides of the two-sided bound)" in warned[0]
    assert "read from the band on ff" in warned[0]
    counts = re.search(r"at the counts \[([\d, ]+)\]", warned[0])
    assert counts, warned[0]
    named = {int(k) for k in counts[1].split(",")}
    assert named <= asked
    assert check.FOUND["witness"] in warned[0]


def test_a_discrete_quantiles_band_warnings_are_given_once_each():
    # With every side planted unconfirmed, Discretize(Weibull)'s lower
    # bounds on five quantiles search the band at eight counts, each of
    # which warns: one warning on the quantile names them all.
    model = fresh_conformance_fit("Discretize(Weibull)")
    p = [0.05, 0.2, 0.5, 0.8, 0.95]
    out, messages = _call(
        lambda: model.quantile_cb(p, alpha_ci=0.05, bound="lower", method="lr")
    )
    assert not _unconfirmed(messages), messages
    with pytest.MonkeyPatch.context() as mp:
        _plant_unconfirmed(mp)
        planted, messages = _call(
            lambda: fresh_conformance_fit("Discretize(Weibull)").quantile_cb(
                p, alpha_ci=0.05, bound="lower", method="lr"
            )
        )
    np.testing.assert_array_equal(planted, out)
    warned = _unconfirmed(messages)
    assert len(warned) == 1, messages
    assert f"on qf at p = {p}" in warned[0]
    assert "(the lower bound)" in warned[0]
    assert "at the counts [1, 2, 3, 4, 5, 6, 7, 8]" in warned[0]


class _Disk:
    """A region in two search coordinates: the disk u.u <= 1 (the
    deviance u.u, its critical value 1), cut by the model's support
    u[1] <= s, with psi = u[1] - s (minus the support's constraint, so
    that psi's gradient is the constraint's outward normal to the last
    bit)."""

    crit = 1.0
    scale = None
    box = [(None, None), (None, None)]
    u_hat = np.zeros(2)

    def __init__(self, s):
        self.s = s
        self.model = self

    def _lr_start(self, y, box):
        return np.asarray(y, dtype=float)

    def support(self, theta):
        return np.array([self.s - theta[1]])

    def theta_of(self, u):
        return np.asarray(u, dtype=float)

    def psi_u(self, u):
        return float(-self.support(u)[0])

    def dev_u(self, u):
        u = np.asarray(u, dtype=float)
        return float(u @ u)

    def nll_grad_u(self, u):
        return np.asarray(u, dtype=float)


@pytest.mark.parametrize("s", [0.3, 0.5])
@pytest.mark.parametrize("gap", [2e-5, 5e-5, 9e-5])
def test_a_probe_steps_onto_a_support_constraint_near_its_edge(s, gap):
    # A side's point on the boundary of the region, ``gap`` below a
    # support constraint near its edge, with psi's gradient the
    # constraint's normal: the active constraints leave psi's gradient no
    # open part, and the one direction they leave free does not move psi.
    # The region's extreme is where the boundary meets the support, psi
    # ``gap`` further out: only the step onto the constraint, keeping the
    # deviance, reaches it.
    region = _Disk(s)
    x = np.array([np.sqrt(1 - (s - gap) ** 2), s - gap])
    assert region.dev_u(x) == pytest.approx(1.0, abs=1e-15)
    y = check._probe(region, 1.0, x)
    assert y is not None
    assert check._in_region(region, y)
    assert region.psi_u(y) - region.psi_u(x) > gap / 2


def test_a_point_off_the_support_is_not_in_the_region():
    # Off the model's support the likelihood is not that of the model,
    # even where it is computed and its deviance is within the critical
    # value: such a point is not a point of the region, and a probe
    # stepping off the support is taken back onto it. A side's point on
    # the support's edge, inside the disk, with psi rising off the
    # support, is confirmed.
    region = _Disk(0.5)
    off = np.array([0.0, 0.6])
    assert region.dev_u(off) <= region.crit
    assert not check._in_region(region, off)
    assert check._probe(region, 1.0, np.array([0.0, 0.5])) is None


# -- round 5 of the review -------------------------------------------------


def test_a_parameter_at_covariates_names_only_the_rows_not_confirmed():
    # LogNormalDistributional's sigma at two rows: only row 1's sides are
    # planted unconfirmed (by their bounds on the search's scale, log
    # sigma), and the warning names row 1 alone, with what was found
    # there.
    model = fresh_conformance_fit("LogNormalDistributional")
    Z = [[0.0, -0.8], [1.0, -0.5]]
    out, messages = _call(
        lambda: model.param_cb("sigma", Z=Z, alpha_ci=0.05, method="lr")
    )
    assert not _unconfirmed(messages), messages
    row_1 = np.log(out[1])
    real = check.side_reason

    def plant(search, direction, bound, *args, **kwargs):
        if np.min(np.abs(row_1 - bound)) < 1e-9:
            return "witness"
        return real(search, direction, bound, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "side_reason", plant)
        planted, messages = _call(
            lambda: fresh_conformance_fit("LogNormalDistributional").param_cb(
                "sigma", Z=Z, alpha_ci=0.05, method="lr"
            )
        )
    np.testing.assert_array_equal(planted, out)
    warned = _unconfirmed(messages)
    assert len(warned) == 1, messages
    assert "on sigma at rows [1] " in warned[0]
    assert check.FOUND["witness"] in warned[0]
    assert check.FOUND["search"] not in warned[0]


def test_a_discrete_quantiles_band_where_ff_is_1_at_the_estimate():
    # Discretize(Weibull)'s quantile_cb at 1e-6: at the counts its upper
    # end is read from, the ff of the estimate rounds to 1, the edge of its
    # range, and the band's lower bound there was that 1 (246 came back as
    # the end of p = 0.95). The two parameters' region by hand: the largest
    # scale of the region at each shape.
    from surpyval.tests.conformance.test_options import Q_PROBS

    model = fresh_conformance_fit("Discretize(Weibull)")
    alpha, beta = model.params
    x, c, n = (np.asarray(model.data[k], dtype=float) for k in "xcn")

    def nll(log_a, b):
        def sf(k):
            return np.exp(-((k / np.exp(log_a)) ** b))

        p = np.where(c == 1, sf(x), sf(x - 1) - sf(x))
        with np.errstate(divide="ignore"):
            return -np.sum(n * np.log(p))

    limit = nll(np.log(alpha), beta) + 0.5 * chi2.ppf(1 - 1e-6, 1)

    def largest_scale(b):
        best = minimize_scalar(
            lambda v: nll(v, b),
            bounds=(np.log(alpha) - 3, np.log(alpha) + 3),
            method="bounded",
        )
        if best.fun >= limit:
            return np.nan
        return np.exp(brentq(lambda v: nll(v, b) - limit, best.x, best.x + 6))

    shapes = np.linspace(0.2, 4.0, 1000)
    scales = np.array([largest_scale(b) for b in shapes])
    assert model.ff(246) == 1.0
    lower, upper = _call(
        lambda: model.cb(246, on="ff", alpha_ci=1e-6, method="lr")
    )[0]
    least = np.nanmin(-np.expm1(-((246 / scales) ** shapes)))
    np.testing.assert_allclose(lower, least, rtol=1e-4)
    assert upper == 1.0
    q95 = np.nanmax(scales * (-np.log(0.05)) ** (1 / shapes))
    out, messages = _call(
        lambda: model.quantile_cb(Q_PROBS, alpha_ci=1e-6, method="lr")
    )
    assert np.all(np.isfinite(out))
    assert out[list(Q_PROBS).index(0.95), 1] == np.ceil(q95) == 275
    # (where the band is not found the quantile says so: the test below)
    assert not any("nan is returned" in m for m in messages), messages


def test_a_planted_failure_of_the_discrete_band_warns_once_on_the_quantile():
    # The band on ff planted not found (the engine's warning, and nan) at
    # the counts 2 and 3, for every p searched: one warning, on the
    # quantile, naming the p whose search met them and the counts.
    from surpyval._likelihood_ratio.engine import NOT_FOUND
    from surpyval.univariate.parametric.parametric import Parametric

    real = Parametric._ff_band_end

    def plant(self, k, end, alpha_ci, bound, method):
        if k in (2.0, 3.0):
            warnings.warn(
                f"{NOT_FOUND}t = [{k}] (the constrained optimiser failed "
                "from every start); nan is returned there.",
                RuntimeWarning,
            )
            return np.nan
        return real(self, k, end, alpha_ci, bound, method)

    p = [0.05, 0.2, 0.5, 0.8, 0.95]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Parametric, "_ff_band_end", plant)
        out, messages = _call(
            lambda: fresh_conformance_fit("Discretize(Weibull)").quantile_cb(
                p, alpha_ci=0.05, bound="lower", method="lr"
            )
        )
    assert np.all(np.isfinite(out))
    assert not any("nan is returned" in m for m in messages), messages
    lost = [m for m in messages if "could not be found at the counts" in m]
    assert len(lost) == 1, messages
    assert "at the counts [2, 3]" in lost[0]
    assert "(the lower bound)" in lost[0]
    assert "on qf at p = [" in lost[0]


@pytest.mark.parametrize(
    "name", ["ExponentialMixtureCure", "ExponentialPromotionTimeCure"]
)
def test_a_cure_models_one_sided_bound_beyond_one_half_names_it(name):
    # alpha_ci=0.7, the lower bound: searched as the upper bound at 0.3,
    # it warns of the level and the side asked for.
    from surpyval.tests.conformance.registry import CASE_BY_NAME
    from surpyval.tests.conformance.test_options import Q_PROBS

    Z = CASE_BY_NAME[name].Z[:5]
    with pytest.MonkeyPatch.context() as mp:
        _plant_unconfirmed(mp)
        _, messages = _call(
            lambda: fresh_conformance_fit(name).quantile_cb(
                Q_PROBS, Z, alpha_ci=0.7, bound="lower", method="lr"
            )
        )
    warned = _unconfirmed(messages)
    assert warned, messages
    assert all("alpha_ci=0.7 (the lower bound)" in m for m in warned), warned
    assert not any("0.3" in m or "(the upper bound)" in m for m in warned)
    call = "bound_check(p, on='quantile', Z=row, alpha_ci=0.7, bound='lower')"
    assert all(call in m for m in warned), warned


@pytest.mark.parametrize(
    "name, parameter",
    [
        ("ExponentialMixtureCure", "lfp_p"),
        ("ExponentialPromotionTimeCure", "theta"),
    ],
)
def test_a_cure_models_upper_quantile_warns_on_the_quantile(name, parameter):
    # The one-sided upper bound on a cure model's quantile is infinite
    # where the lower bound on lfp_p (theta) at the row allows it: a side
    # of that bound not confirmed warns on the quantile, at the side
    # asked for, saying it is read from the bound on the parameter.
    from surpyval.tests.conformance.registry import CASE_BY_NAME
    from surpyval.tests.conformance.test_options import Q_PROBS

    Z = CASE_BY_NAME[name].Z[:5]
    out, _ = _call(
        lambda: fresh_conformance_fit(name).quantile_cb(
            Q_PROBS, Z, alpha_ci=0.05, bound="upper", method="lr"
        )
    )
    with pytest.MonkeyPatch.context() as mp:
        _plant_unconfirmed(mp)
        planted, messages = _call(
            lambda: fresh_conformance_fit(name).quantile_cb(
                Q_PROBS, Z, alpha_ci=0.05, bound="upper", method="lr"
            )
        )
    np.testing.assert_array_equal(planted, out)
    warned = _unconfirmed(messages)
    assert not any(
        m.startswith(f"The likelihood-ratio bound on {parameter}")
        for m in messages
    ), messages
    read = [m for m in warned if "is read from" in m]
    assert len(read) == 1, warned
    assert read[0].startswith("The likelihood-ratio bound on qf at p = [")
    assert "alpha_ci=0.05 (the upper bound)" in read[0]
    assert f"read from the likelihood-ratio bound on {parameter}" in read[0]
    assert check.FOUND["witness"] in read[0]
    assert all("(the upper bound)" in m for m in warned), warned
