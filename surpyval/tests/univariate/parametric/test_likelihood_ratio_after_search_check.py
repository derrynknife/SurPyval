"""The check of a likelihood-ratio bound on a function after its search
(``surpyval._likelihood_ratio.check``).

The check does not change a bound. Where its probes find a point of the
likelihood-ratio region beyond the bound by more than the searches' own
tolerance, the bound warns, naming the level, the side and what to use
instead. Each short bound here is shown short by an independent
calculation; the bounds the check confirms stay silent.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

import surpyval as surv
from surpyval._likelihood_ratio.check import check_side
from surpyval._likelihood_ratio.search import critical_value
from surpyval.tests._helpers import fresh_conformance_fit

_UNCONFIRMED = "is not confirmed as the region's extreme"


def _call(f):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(f(), dtype=float)
    return out, [str(w.message) for w in caught]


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


def test_offset_exponential_sf_lower_at_95_percent_warns():
    model = fresh_conformance_fit("Exponential[offset]")
    out, messages = _call(
        lambda: model.cb([9.0], on="sf", alpha_ci=0.05, method="lr")
    )
    reference = np.exp(
        -_offset_exponential_extreme(
            model, chi2.ppf(0.95, 1), lambda lam, g: lam * (9.0 - g)
        )
    )
    # (an mpmath profile, the review of #1879: 0.681673945539)
    assert reference == pytest.approx(0.681673945539, rel=1e-9)
    lower = float(np.ravel(out)[0])
    assert lower == pytest.approx(0.6820546628, rel=1e-9)  # as on dev
    assert lower - reference > 3e-4
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert "alpha_ci=0.05 (lower side)" in found[0]
    assert "method='bootstrap'" in found[0]
    assert "coverage_check" in found[0]


def test_offset_exponential_median_lower_at_99_percent_warns():
    model = fresh_conformance_fit("Exponential[offset]")
    out, messages = _call(
        lambda: model.quantile_cb([0.5], alpha_ci=0.01, method="lr")
    )
    reference = -_offset_exponential_extreme(
        model, chi2.ppf(0.99, 1), lambda lam, g: -(g + np.log(2) / lam)
    )
    assert reference == pytest.approx(10.0274091005, rel=1e-9)
    lower = float(np.ravel(out)[0])
    assert lower == pytest.approx(10.04219123, rel=1e-9)  # as on dev
    assert lower - reference > 1e-2
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert "alpha_ci=0.01" in found[0]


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


def test_weibull_ah_hazard_lower_at_95_percent_warns():
    # #1880: the 95% lower bound on hf(2) at Z = [0, 1.8] ends where the
    # model's support and the region's boundary meet, 0.0043609; the
    # region's extreme is 0.0041836 (an independent profile, #1880).
    # A point of the region shown here, by the model's likelihood and
    # its hazard in closed form, is below the bound by 1.4e-4.
    from surpyval.univariate.regression._likelihood_ratio import lr_search

    model = fresh_conformance_fit("WeibullAH")
    Z = np.array([0.0, 1.8])
    out, messages = _call(
        lambda: model.cb(
            [2.0], Z[None, :], on="hf", alpha_ci=0.05, method="lr"
        )
    )
    lower = float(np.ravel(out)[0])
    assert lower == pytest.approx(0.0043609, rel=1e-4)  # as on dev

    def hf(t):
        return (t[1] / t[0]) * (2.0 / t[0]) ** (t[1] - 1) + Z @ t[2:]

    params = np.asarray(model.params, dtype=float)
    assert hf(params) == pytest.approx(float(np.ravel(model.hf(2.0, Z))[0]))
    region = lr_search(model, reported=False)
    point = np.array([12.085038819, 3.0714659374, 0.1130339718, -0.0010559779])
    deviance = 2 * (
        region._lr_full_neg_ll(point) - region._lr_full_neg_ll(params)
    )
    assert deviance < chi2.ppf(0.95, 1) - 0.01
    assert lower - hf(point) > 1e-4
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert "alpha_ci=0.05" in found[0]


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


def test_change_point_expected_events_upper_at_99_percent_warns():
    # #1922: 1.175126 at 0.01, 21% short of the profile's first crossing
    # (1.4927655; an SLSQP search of 64 starts agrees, the review of
    # #1879), and unwarned before the check.
    model = fresh_conformance_fit("ChangePoint")
    out, messages = _call(
        lambda: model.expected_events_cb(60, 80, method="lr", alpha_ci=0.01)
    )
    reference = _change_point_expected_events_upper(
        model, float(chi2.ppf(0.99, 1))
    )
    assert reference == pytest.approx(1.4927655, rel=1e-6)
    upper = float(np.ravel(out)[1])
    assert upper == pytest.approx(1.175126238, rel=1e-8)  # as on dev
    found = _unconfirmed(messages)
    assert len(found) == 1, messages
    assert "alpha_ci=0.01 (upper side)" in found[0]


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
