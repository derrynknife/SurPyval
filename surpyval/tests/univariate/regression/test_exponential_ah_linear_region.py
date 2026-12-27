"""The likelihood-ratio bounds of an additive hazards model on the
Exponential baseline, where the likelihood region comes up to the edge of
the model's support (#1884, #2190).

The model is linear in its parameters, so the region is convex and a bound
is one convex programme (``_linear_region``). The searches the other models
use walk out from the estimate and could stop at the first limit they met:
on random fits on the edge 5 of 32 intervals were short, two of them with no
warning. The references are closed forms, and constrained searches of
likelihoods written out here."""

import warnings

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval.univariate.regression.additive_hazards._linear_region import (
    linear_region,
)

LEVELS = [0.2, 0.05, 0.01]


def _silent(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (of the law the region is read against, not of the search for it)
        warnings.filterwarnings("ignore", "These likelihood-ratio bounds can")
        return np.asarray(call(*args, method="lr", **kwargs), dtype=float)


# -- closed forms ----------------------------------------------------------


@pytest.fixture(scope="module")
def groups():
    """Six failures in the first group, none in the second: hazards of
    ``6 / 11.1`` and 0, the second on the edge of the support."""
    x = np.array([1.2, 0.7, 2.9, 1.8, 0.4, 3.1, 1.0, 2.5, 3.5, 2.0])
    Z = np.r_[np.zeros(7), np.ones(3)][:, None]
    c = np.r_[np.zeros(6, int), np.ones(4, int)]
    model = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    return model, 6, float(np.sum(x[:7])), float(np.sum(x[7:]))


def _rate_ends(d, T, crit):
    """The ends of the interval of a rate, ``d`` failures in ``T``:
    ``2 d (r - 1 - log r) = crit``, ``r`` times the estimate."""

    def off(r):
        return 2 * d * (r - 1 - np.log(r)) - crit

    return np.array([brentq(off, 1e-12, 1), brentq(off, 1, 1e3)]) * d / T


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_every_bound_at_a_group_with_no_failures(groups, alpha_ci):
    model, _, _, T = groups
    # The likelihood of its hazard is exp(-h T): up to crit / (2 T), and 0
    h = chi2.ppf(1 - alpha_ci, 1) / (2 * T)
    z, x = [[1.0]], 1.7
    H = h * x
    want = {
        "hf": [0, h],
        "Hf": [0, H],
        "ff": [0, -np.expm1(-H)],
        "sf": [np.exp(-H), 1],
        # (h exp(-h x) has its peak at 1 / x)
        "df": [0, h * np.exp(-H) if H < 1 else np.exp(-1) / x],
    }
    for on, ends in want.items():
        got = _silent(model.cb, x, z, on=on, alpha_ci=alpha_ci)
        np.testing.assert_allclose(got.ravel(), ends, rtol=1e-7, atol=1e-12)
        for bound, k in (("lower", 0), ("upper", 1)):
            if alpha_ci < 0.02:  # (past 99% on one side, which warns)
                continue
            one = _silent(
                model.cb, x, z, on=on, alpha_ci=alpha_ci / 2, bound=bound
            )
            np.testing.assert_allclose(one, ends[k], rtol=1e-7, atol=1e-12)
    got = _silent(model.cs_cb, x, 0.4, z, alpha_ci=alpha_ci)
    np.testing.assert_allclose(got.ravel(), want["sf"], rtol=1e-7)
    got = _silent(model.rmst_cb, x, z, alpha_ci=alpha_ci)
    ends = [-np.expm1(-H) / h, x]
    np.testing.assert_allclose(got.ravel(), ends, rtol=1e-7)


@pytest.mark.parametrize("alpha_ci", LEVELS)
def test_the_rate_and_the_coefficient(groups, alpha_ci):
    model, d, T0, T1 = groups
    crit = chi2.ppf(1 - alpha_ci, 1)
    rate = _rate_ends(d, T0, crit)
    got = _silent(model.param_cb, "failure_rate", alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, rate, rtol=1e-7)
    # The second hazard less the first: least with the second at 0 (all of
    # the drop is the first's), and most where the drop is shared
    share = np.linspace(0, 1, 200_001)[1:-1] * crit
    r = np.linspace(rate[0], d / T0, 200_001) * T0 / d
    drop = 2 * d * (r - 1 - np.log(r))
    first = np.interp(share, drop[::-1], r[::-1]) * d / T0
    most = np.max((crit - share) / (2 * T1) - first)
    got = _silent(model.param_cb, "coef_0", alpha_ci=alpha_ci)
    np.testing.assert_allclose(got, [-rate[1], most], rtol=1e-6)


def test_a_rate_that_can_be_0_ends_at_0():
    # The group with a column of its own needs no baseline: 0, not -0.0
    x = np.array([1.2, 0.7, 2.9, 1.8, 0.4, 3.1, 2.5, 3.5, 2.0])
    Z = np.r_[np.ones(6), np.zeros(3)][:, None]
    c = np.r_[np.zeros(6, int), np.ones(3, int)]
    model = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    lower = _silent(model.param_cb, "failure_rate")[0]
    assert lower == 0 and not np.signbit(lower)


def test_a_line_in_a_coefficient_is_found_in_the_region_itself(groups):
    # A group with no failure has no curvature in its coefficient: the search
    # took its scale from that alone and found nothing, and the bound was left
    # to the walks from the estimate
    model = groups[0]
    region = lr_search(model, True)._linear()
    ends = region.ends(np.array([0.0, 1.0]), chi2.ppf(0.95, 1), (True, True))
    np.testing.assert_allclose(
        ends, _silent(model.param_cb, "coef_0"), rtol=1e-7
    )


def test_a_life_with_no_end(groups):
    # The region holds a hazard of 0 there: no upper bound on a time
    model, _, _, T = groups
    h = chi2.ppf(0.95, 1) / (2 * T)
    got = quietly(model.mean_cb, [[1.0]], method="lr")
    np.testing.assert_allclose(got.ravel(), [1 / h, np.inf], rtol=1e-7)
    got = quietly(model.quantile_cb, 0.1, [[1.0]], method="lr")
    np.testing.assert_allclose(
        got.ravel(), [-np.log(0.9) / h, np.inf], rtol=1e-7
    )


# -- against a constrained search written here -----------------------------

# Two of the random fits: the hazard's upper bound at the row given was 4%
# short with no warning at 80%, and 65% short with one.
SHORT = {
    "17 units": (
        [0.8, 1.0, 0.7, 0.3, 0.6, 0.1, 0.6, 0.1, 1.0, 0.5, 0.1, 0.6, 1.0,
         0.5, 0.4, 0.3, 0.3],
        [[0.17, 1.32, 1.24], [0.21, 1.67, 0.0], [1.1, 0.67, 0.37],
         [1.24, 0.19, 1.8], [1.09, 1.05, 0.8], [1.74, 0.32, 1.97],
         [0.04, 1.38, 1.76], [0.39, 0.41, 1.32], [0.83, 0.55, 0.35],
         [1.44, 1.93, 0.04], [1.1, 1.05, 1.95], [0.36, 1.19, 1.69],
         [1.35, 0.31, 0.75], [0.29, 0.64, 0.24], [1.09, 1.9, 1.34],
         [1.35, 0.79, 1.03], [1.76, 0.09, 0.75]],
        [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    ),
    "9 units": (
        [1.7, 1.7, 1.7, 0.2, 1.6, 1.5, 0.6, 0.6, 0.5],
        [[0.4, -0.1], [-0.8, 0.2], [-0.3, -2.1], [0.5, -0.7], [-0.4, 0.1],
         [2.4, 0.3], [-0.6, -0.6], [-0.8, 0.4], [0.5, 1.0]],
        [1, 1, 1, 0, 0, 0, 0, 0, 0],
    ),
}  # fmt: skip


def _extremes(rows, times, c, a, best, crit, tl=0.0, n=1.0):
    """The least and the greatest ``a'b`` with ``h = rows b >= 0`` and a
    drop of at most ``crit / 2`` in the log-likelihood from ``best``. The
    region is convex, so the end a search from inside it stops at is the
    end; the best of three."""
    times, c = np.asarray(times, dtype=float), np.asarray(c)
    first, last = (
        (times[:, 0], times[:, 1]) if times.ndim == 2 else (times,) * 2
    )
    n = np.broadcast_to(n, c.shape)
    least = 1e-3 * np.min((rows @ best)[c == 0])

    def log(h):
        # (carried on in a straight line below any hazard of a failure in
        # the region, so that the search can step there and come back)
        low = np.maximum(h, least)
        return np.log(low) + np.minimum(h - least, 0) / least

    def log_lik(b):
        h = rows @ b
        with np.errstate(all="ignore"):
            each = np.select(
                [c == 0, c == 1, c == -1],
                [
                    log(h) - h * first,
                    -h * first,
                    np.log(-np.expm1(-h * first)),
                ],
                -h * first + np.log(-np.expm1(-h * (last - first))),
            )
            total = float(n @ (each + h * tl))
        return total if np.isfinite(total) else -1e6

    assert log_lik(best) > -1e6
    middle = best + np.eye(1, best.size)[0] * np.max(np.abs(best))
    out = []
    for way in (-1, 1):
        ends = []
        for step in (1e-3, 1e-2, 0.05):
            res = minimize(
                lambda b: -way * float(a @ b),
                best + step * (middle - best),
                method="SLSQP",
                constraints=[
                    {"type": "ineq", "fun": lambda b: rows @ b},
                    {"type": "ineq", "fun": lambda b: b[:1]},
                    {
                        "type": "ineq",
                        "fun": lambda b: log_lik(b)
                        - log_lik(best)
                        + 0.5 * crit,
                    },
                ],
                options={"ftol": 1e-13, "maxiter": 500},
            )
            inside = min(np.min(rows @ res.x), res.x[0]) > -1e-8
            if inside and log_lik(res.x) - log_lik(best) > -0.5 * crit - 1e-6:
                ends.append(float(a @ res.x))
        out.append(way * np.max(way * np.array(ends)))
    return out


@pytest.mark.parametrize("alpha_ci", LEVELS)
@pytest.mark.parametrize("name", SHORT)
def test_the_hazard_at_every_row_of_a_fit_on_the_edge(name, alpha_ci):
    x, Z, c = (np.array(v) for v in SHORT[name])
    model = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    rows = np.column_stack([np.ones(len(x)), Z])
    asked = np.vstack([Z[::3], Z.mean(axis=0)])
    got = _silent(model.cb, 1.0, asked, on="hf", alpha_ci=alpha_ci)
    crit = chi2.ppf(1 - alpha_ci, 1)
    for z, ends in zip(asked, got):
        want = _extremes(rows, x, c, np.r_[1, z], model.params, crit)
        np.testing.assert_allclose(ends, want, rtol=1e-5, atol=1e-6)


def _mixed():
    """Lives in intervals, known only to have ended or not, seen from a
    time on, and counted; some with nothing to say for the covariate."""
    rng = np.random.default_rng(1884)
    Z = np.round(rng.uniform(0, 2, (40, 2)), 2)
    x = np.round(rng.exponential(1 / (0.1 + Z @ [0.4, 0.1])), 2) + 0.05
    c = np.tile([0, 0, 1, 0, 2, 0, -1, 0], 5)
    tl = np.where(c == -1, 0.0, np.round(0.3 * x * rng.uniform(size=40), 3))
    last = np.where(c == 2, x + 0.4, x)
    return np.column_stack([x, last]), Z, c, tl, rng.integers(1, 4, 40)


@pytest.mark.parametrize("held", [None, {"coef_1": 0.02}])
def test_every_kind_of_observation(held):
    x, Z, c, tl, n = _mixed()
    model = quietly(sp.ExponentialAH.fit, x, Z, c=c, tl=tl, n=n, fixed=held)
    rows, z = np.column_stack([np.ones(40), Z]), np.array([0.1, 1.9])
    best, a = np.asarray(model.params), np.r_[1, z]
    if held:
        # (the coefficient held, as an amount that is not searched)
        got = _silent(model.param_cb, "coef_1")
        np.testing.assert_array_equal(got, [0.02, 0.02])
        assert linear_region(lr_search(model, False)).free.tolist() == [0, 1]
        return
    crit = chi2.ppf(0.95, 1)
    want = _extremes(rows, x, c, a, best, crit, tl, n)
    got = _silent(model.cb, 1.0, z, on="hf")
    # (the row is not one of the data's: the region goes on below a hazard
    # of 0 there, where the bound ends)
    assert want[0] < 0
    np.testing.assert_allclose(got.ravel(), [0, want[1]], rtol=1e-5)
    for j, name in enumerate(["failure_rate", "coef_0", "coef_1"]):
        want = _extremes(rows, x, c, np.eye(3)[j], best, crit, tl, n)
        got = _silent(model.param_cb, name)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e5])
def test_the_bounds_in_any_unit_of_time(unit):
    x, Z, c = (np.array(v) for v in SHORT["17 units"])
    model = quietly(sp.ExponentialAH.fit, x * unit, Z, c=c)
    got = _silent(model.cb, unit, [1.09, 1.05, 0.8], on="hf") * unit
    base = quietly(sp.ExponentialAH.fit, x, Z, c=c)
    want = _silent(base.cb, 1.0, [1.09, 1.05, 0.8], on="hf")
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_where_there_is_no_such_region():
    # Seen only if it ended before a time: the likelihood is not concave.
    # And a baseline that is not linear in its parameters.
    x, Z, c, _, _ = _mixed()
    on = c == 0
    exponential = quietly(sp.ExponentialAH.fit, x[on, 0], Z[on], tr=99.0)
    assert linear_region(lr_search(exponential, False)) is None
    lo, hi = np.ravel(quietly(exponential.cb, 1.0, Z[0], method="lr"))
    assert 0 < lo < float(exponential.sf(1.0, Z[0])) < hi < 1
    for fitter in (sp.WeibullAH, sp.ExponentialPH):
        model = quietly(fitter.fit, x[on, 0], Z[on])
        assert linear_region(lr_search(model, False)) is None
