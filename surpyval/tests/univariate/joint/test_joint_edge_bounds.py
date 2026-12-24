"""The joint model's likelihood-ratio bounds on and near an edge of the
spread (#1746, #1772): a spread of 0 (``spreads_at_zero``), or a
correlation of +-1 (``perfect_correlations``).

The region is the joint likelihood with every reported parameter free in
its range (a spread on [0, inf), a correlation on [-1, 1]), each item's
integral by adaptive Gauss-Hermite quadrature with its nodes placed at
the parameters asked for: at a point on an edge the integral is the
model's on it (the spread's dimension dropped, or one parameter a
multiple of the other), which the whole model's is there. So:

- at the fit, the region's likelihood is the fit's, and it is continuous
  off the edge;
- at the edge (a spread of 0) the profile is the public fit of the model
  with that parameter common to all items, so the deviance there is twice
  the gap between the two fits' log-likelihoods, which the interval
  inverts by the chi-bar-squared rule (Self and Liang 1987; Stram and Lee
  1994): the lower end is the edge exactly where that deviance is at most
  ``chi2_1(1 - alpha)``;
- at each end of an interval, the deviance of an independent
  maximisation (L-BFGS-B over the other parameters) is the critical
  value, and, with 11 nodes in place of 7, within ``REPLACED_TOL`` of it:
  a bound fixed before the first run, as for the fits off an edge
  (test_joint_bounds.py).
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import chi2

import surpyval as sp
from surpyval import JointPH, Weibull
from surpyval.degradation import LinearPath
from surpyval.tests.univariate.joint._fleet import simulate_path
from surpyval.univariate.joint import _bounds
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint.joint_model import internal_theta

CRIT = float(chi2.ppf(0.95, 1))
#: How far from the critical value the deviance with the nodes placed
#: again (and with more nodes) may be at an end: fixed before the first
#: run, as test_joint_bounds.py's.
REPLACED_TOL = 0.05


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _fit(sds, random_effects, seed=0, varying=("a", "b")):
    data = simulate_path(
        LinearPath, [3.0, 1 / 365], sds, 0.4, n=150, seed=seed
    )
    fitter = JointPH(
        Weibull, LinearPath, varying=varying, random_effects=random_effects
    )
    return _quiet(fitter.fit, data), data


@pytest.fixture(scope="module")
def spread_at_zero():
    """The slope's spread held at 0 (no slope spread in the data)."""
    model, data = _fit([0.5, 0.0], "diagonal")
    assert model.spreads_at_zero == ["b"]
    return model, data


@pytest.fixture(scope="module")
def correlation_at_edge():
    """A correlation of -1 held on its edge (test_joint_edges)."""
    model, data = _fit([0.5, 0.0], "full")
    assert model.perfect_correlations == ["corr_a_b"]
    return model, data


def _profile(model, k, value):
    """``(neg_ll, theta)``: the region's likelihood maximised over the
    other free parameters with parameter ``k`` at ``value``, by L-BFGS-B
    within their ranges, from the estimate (independently of the bounds'
    searches)."""
    region = _bounds.region(model)
    free = [
        j
        for j in range(region.params.size)
        if j != k and not np.isnan(model.params[j])
    ]
    lows, highs = zip(*model.parameter_bounds)
    box = [
        (
            None if lows[j] is None else lows[j],
            None if highs[j] is None else highs[j],
        )
        for j in free
    ]
    start = np.array(region.params, dtype=float)
    start[k] = value
    scale = np.maximum(np.abs(start[free]), 1e-3)

    def at(v):
        theta = start.copy()
        theta[free] = v * scale
        return theta

    res = minimize(
        lambda v: region.neg_ll(at(v)),
        start[free] / scale,
        method="L-BFGS-B",
        bounds=[
            (
                None if lo is None else lo / s,
                None if hi is None else hi / s,
            )
            for (lo, hi), s in zip(box, scale)
        ],
        # (the nodes are placed at each point, by a search whose
        # round-off a forward difference of 1e-8 would magnify)
        options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 2000, "eps": 1e-6},
    )
    return float(res.fun), at(res.x)


def _placed_again(model, theta, points):
    """The likelihood at the reported ``theta`` with every item's nodes
    placed there by ``points`` per dimension (the model at ``theta``: on
    the edges it is on)."""
    theta = np.asarray(theta, dtype=float)
    lik, mask = model._model_at(theta)
    arrays = model._fit_data.arrays
    th = internal_theta(theta[mask], lik.layout, model._refs)
    u = lik.layout.pack({k: np.asarray(v, float) for k, v in th.items()})
    kept = lk.GH_FIT
    lk.GH_FIT = points
    try:
        placed, _ = lk.place(u, lik, arrays, (None, None))
    finally:
        lk.GH_FIT = kept
    return float(lk.neg_ll_at(th, lik, arrays, placed))


def _fit_placed_again(model, points):
    """The fit's own likelihood (the model on the edge) by ``points``
    per dimension, its nodes placed at the estimate."""
    lik = model._likelihood_model()
    arrays = model._fit_data.arrays
    th = model._theta()
    u = lik.layout.pack({k: np.asarray(v, float) for k, v in th.items()})
    kept = lk.GH_FIT
    lk.GH_FIT = points
    try:
        placed, _ = lk.place(u, lik, arrays, (None, None))
    finally:
        lk.GH_FIT = kept
    return float(lk.neg_ll_at(th, lik, arrays, placed))


# -- the region -----------------------------------------------------------


@pytest.mark.parametrize("which", ["spread_at_zero", "correlation_at_edge"])
def test_the_region_is_the_fit_at_the_edge_and_continuous_off_it(
    which, request
):
    model, _ = request.getfixturevalue(which)
    region = _bounds.region(model)
    at = region.neg_ll(region.params)
    assert at == pytest.approx(model.neg_ll(), abs=1e-9)
    name = "sd_b" if which == "spread_at_zero" else "corr_a_b"
    k = model.parameter_names.index(name)
    # a step off the edge, small against the parameter's own scale
    # (sd_b's interval reaches about 2e-4): into its range
    theta = np.array(region.params, dtype=float)
    theta[k] = theta[k] + 1e-9
    off = region.neg_ll(theta)
    assert np.isfinite(off)
    assert abs(off - at) < 1e-6
    # every reported parameter is free but the aliased ones
    assert not region._user_fixed_idx()


@pytest.mark.parametrize("spread", [1e-30, 1e-19, 1e-13])
def test_a_spread_too_small_to_resolve_is_the_edge(spread, spread_at_zero):
    # below 1e-9 of the mean (b is about 1/365) a spread is 0, by the
    # fit's rule (JointModel._check_resolved): its nodes would sit within
    # rounding of each other, and the integral be wrong (by about 100 in
    # the log-likelihood at 1e-19)
    model, _ = spread_at_zero
    region = _bounds.region(model)
    theta = np.array(region.params, dtype=float)
    k = model.parameter_names.index("sd_b")
    assert theta[k] == 0.0
    at = region.neg_ll(theta)
    theta[k] = spread
    assert model._edges_at(theta)[0] == ("b",)
    assert region.neg_ll(theta) == at


def test_a_correlation_on_its_edge_needs_a_valid_spread():
    # at corr_a_b = 1, b is a; a correlation matrix is then positive
    # semi-definite only with corr_b_c = corr_a_c: any other point is
    # outside the parameter space (the region is inf there)
    from types import SimpleNamespace

    from surpyval.univariate.joint.joint_model import JointModel

    names = ["sd_a", "sd_b", "sd_c", "corr_a_b", "corr_a_c", "corr_b_c"]
    fake = SimpleNamespace(
        parameter_names=names,
        varying=("a", "b", "c"),
        random_effects_structure="full",
    )

    def valid(ab, ac, bc):
        return JointModel._valid_spread(fake, np.array([1, 1, 1, ab, ac, bc]))

    assert valid(1.0, 0.3, 0.3)
    assert valid(-1.0, 0.3, -0.3)
    assert not valid(1.0, 0.3, -0.9)
    assert not valid(1.0, 0.3, 0.9)
    assert not valid(-1.0, 0.3, 0.3)
    assert valid(0.2, 0.3, 0.4)
    # in diagonal blocks no correlation is read
    fake.random_effects_structure = "diagonal"
    assert valid(1.0, 0.3, -0.9)


def test_a_correlation_that_is_not_a_number_is_outside():
    # A search can ask for such a point. The eigenvalues of a matrix with
    # a nan raise LinAlgError from about 4 by 4 on, which the exact
    # gradient let out of param_cb, and are nan for a smaller one, which
    # then read as valid.
    from itertools import combinations
    from types import SimpleNamespace

    from surpyval.tests._helpers import fresh_conformance_fit
    from surpyval.univariate.joint import _bounds
    from surpyval.univariate.joint.joint_model import JointModel

    for m in (2, 3, 4):
        varying = tuple("abcd"[:m])
        names = [f"corr_{a}_{b}" for a, b in combinations(varying, 2)]
        fake = SimpleNamespace(
            parameter_names=names,
            varying=varying,
            random_effects_structure="full",
        )
        at = np.full(len(names), 0.1)
        assert JointModel._valid_spread(fake, at)
        for value in (np.nan, np.inf):
            at[-1] = value
            assert not JointModel._valid_spread(fake, at)

    # the region there: no likelihood, no slope, and no error
    model = fresh_conformance_fit("WeibullJointPH")
    region = _bounds.region(model)
    k = list(model.parameter_names).index("corr_a_b")
    at = np.array(region.params)
    at[k] = np.nan
    assert region.neg_ll(at) == np.inf
    assert np.isnan(region.neg_ll_grad(at)).all()


def test_laplace_integration_on_an_edge_has_its_region():
    # Laplace's approximation placed at each point: at the fit, the fit's
    data = simulate_path(
        LinearPath, [3.0, 1 / 365], [0.5, 0.0], 0.4, n=150, seed=0
    )
    model = _quiet(
        JointPH(
            Weibull, LinearPath, varying=("a", "b"), random_effects="diagonal"
        ).fit,
        data,
        integration="laplace",
    )
    assert model.spreads_at_zero == ["b"]
    region = _bounds.region(model)
    assert region.neg_ll(region.params) == pytest.approx(
        model.neg_ll(), abs=1e-8
    )


def test_a_fit_on_an_edge_searches_without_the_gradient(
    spread_at_zero, correlation_at_edge
):
    # #1775: with it a bound of such a fit stopped 0.1% short.
    for model, _ in (spread_at_zero, correlation_at_edge):
        assert _bounds.region(model).neg_ll_grad is None


@pytest.mark.parametrize(
    "parameter, edge", [("sd_b", 0.0), ("corr_a_b", 1.0), ("corr_a_b", -1.0)]
)
def test_the_gradient_on_an_edge_is_into_the_range(parameter, edge):
    # #1775: the search of a fit off the edges can come to one. The model
    # there has no slope of its own in what the edge holds, which is by
    # differences into its range; the others' is exact.
    from surpyval.tests._helpers import fresh_conformance_fit

    model = fresh_conformance_fit("WeibullJointPH")
    region = _bounds.region(model)
    names = list(model.parameter_names)
    at = np.array(region.params)
    k = names.index(parameter)
    size = np.maximum(np.abs(at), 1e-4)
    at[k] = edge
    got = region.neg_ll_grad(at)

    def neg_ll(j, by):
        there = at.copy()
        there[j] += by
        return region.neg_ll(there)

    for j, name in enumerate(names):
        h = 1e-3 * size[j]
        if j == k:
            # (near -1 the likelihood bends within 1e-3 of the edge)
            h = h if edge == 0.0 else -1e-5 * edge
            want = (
                4 * neg_ll(j, h) - neg_ll(j, 2 * h) - 3 * neg_ll(j, 0.0)
            ) / (2 * h)
        else:
            want = (neg_ll(j, h) - neg_ll(j, -h)) / (2 * h)
        assert got[j] * size[j] == pytest.approx(
            want * size[j], rel=1e-4, abs=1e-3
        ), name


@pytest.mark.parametrize(
    "name",
    [
        "WeibullJointPH",
        "WeibullJointAFT",
        "WeibullJointPH[causes]",
        "WeibullJointPH[markers]",
    ],
)
def test_the_likelihood_with_every_spread_at_zero(name):
    # #2043: with nothing varying there is no mode to search for, and the
    # search for one failed: the likelihood read as infinite. It is what
    # the likelihood comes to as the spreads fall to 0.
    from surpyval.tests._helpers import fresh_conformance_fit

    model = fresh_conformance_fit(name)
    region = _bounds.region(model)
    spreads = [f"sd_{v}" for v in model.varying]
    at = np.array(region.params)
    k = [list(model.parameter_names).index(s) for s in spreads]

    def neg_ll(share):
        there = at.copy()
        there[k] *= share
        return region.neg_ll(there)

    # (it rises by the spreads' squares)
    near = neg_ll(1e-4), neg_ll(2e-4)
    limit = near[0] + (near[0] - near[1]) / 3
    assert neg_ll(0.0) == pytest.approx(limit, rel=1e-8)
    there = at.copy()
    there[k] = 0.0
    assert np.all(np.isfinite(region.neg_ll_grad(there)))


# -- the edge parameter's own interval ------------------------------------


@pytest.mark.slow
def test_a_spread_held_at_zero_has_its_interval_from_the_edge(
    spread_at_zero,
):
    model, _ = spread_at_zero
    k = model.parameter_names.index("sd_b")
    lo, hi = _quiet(model.param_cb, "sd_b", method="lr")
    # the deviance at the edge is 0 (the fit is there): the edge is in
    assert lo == 0.0
    top = model.neg_ll()
    value, theta = _profile(model, k, hi)
    assert 2 * (value - top) == pytest.approx(CRIT, abs=1e-4)
    # with 11 nodes in place of 7
    again = 2 * (
        _placed_again(model, theta, 11) - _fit_placed_again(model, 11)
    )
    assert abs(again - CRIT) < REPLACED_TOL, again


@pytest.mark.slow
def test_the_chi_bar_edge_by_the_deviance_at_zero():
    """Off the edge, at three levels against one fit's deviance at 0, d:
    ``d`` below ``chi2_1(1 - 2 alpha)`` (the edge in the set), between it
    and ``chi2_1(1 - alpha)`` (the edge the interval's end, the test of 0
    rejected: Self and Liang's mixture), and above (an end inside)."""
    model, data = _fit([0.5, 0.0002], "diagonal", seed=3)
    assert not model.spreads_at_zero
    common, _ = _fit([0.5, 0.0002], "diagonal", seed=3, varying=("a",))
    d = 2 * (common.neg_ll() - model.neg_ll())
    assert d > 0
    # d is between chi2_1(0.90) and chi2_1(0.95): at the levels 0.025,
    # 0.05 and 0.10 it is in each band
    levels = {"edge in": 0.025, "edge the end": 0.05, "end inside": 0.10}
    a = levels["edge in"]
    assert d < chi2.ppf(1 - 2 * a, 1)
    a = levels["edge the end"]
    assert chi2.ppf(1 - 2 * a, 1) < d < chi2.ppf(1 - a, 1)
    a = levels["end inside"]
    assert d > chi2.ppf(1 - a, 1)
    for what, a in levels.items():
        # (the two-sided interval: its critical value is chi2_1(1 - a))
        lo = float(_quiet(model.param_cb, "sd_b", alpha_ci=a, method="lr")[0])
        if what == "end inside":
            assert lo > 0
            k = model.parameter_names.index("sd_b")
            value, _ = _profile(model, k, lo)
            assert 2 * (value - model.neg_ll()) == pytest.approx(
                chi2.ppf(1 - a, 1), abs=1e-4
            )
        else:
            assert lo == 0.0


# -- the other parameters --------------------------------------------------


@pytest.mark.slow
def test_a_parameter_s_profile_ranges_over_the_edge(spread_at_zero):
    model, _ = spread_at_zero
    k = model.parameter_names.index("marker_effect")
    lo, hi = _quiet(model.param_cb, "marker_effect", method="lr")
    assert lo < model.params[k] < hi
    top = model.neg_ll()
    for end in (lo, hi):
        value, theta = _profile(model, k, end)
        assert 2 * (value - top) == pytest.approx(CRIT, abs=1e-4)


# Weekly only (the calibration mark; .github/calibration_plan.py's
# WEEKLY_ONLY, the maintainer's decision of 16 Dec 2026): from 431 s to
# 2,285 s on the runners of three CI runs, over 2,400 s on one (#1837).
@pytest.mark.slow
@pytest.mark.calibration
def test_a_correlation_held_at_minus_one(correlation_at_edge):
    """The slope's spread is ~1e-5 sd: the data hardly inform the
    correlation, and its interval is its range."""
    model, _ = correlation_at_edge
    lo, hi = _quiet(model.param_cb, "corr_a_b", method="lr")
    assert (lo, hi) == (-1.0, 1.0)
    k = model.parameter_names.index("corr_a_b")
    value, _ = _profile(model, k, 1.0)
    assert 2 * (value - model.neg_ll()) < CRIT


@pytest.mark.slow
def test_cb_is_over_the_same_region(spread_at_zero):
    """``cb(method='lr')`` is the extreme of the log cumulative hazard over
    the region (the engine's search, checked on the fits off an edge in
    test_joint_bounds.py), of the item's prediction by the model at each
    point: at the estimate the model's own, and off the edge that of the
    model fitted with those parameters (its spread above 0)."""
    model, _ = spread_at_zero
    item = {"markers": {0.0: 3.0}, "given": 100.0}
    x = np.array([600.0])
    lo, hi = _quiet(model.cb, x, method="lr", **item)[0]
    est = float(model.sf(x, **item)[0])
    assert lo < est < hi

    def log_sf(th):
        th = np.asarray(th, dtype=float)
        g, _, _ = model._log_sf_function(
            x, None, item["markers"], item["given"], th
        )
        return float(g(th[model._model_at(th)[1]])[0])

    region = _bounds.region(model)
    assert log_sf(region.params) == pytest.approx(np.log(est), abs=1e-10)
    names = list(model.parameter_names)
    theta = np.array(region.params, dtype=float)
    theta[names.index("sd_b")] = 1e-4
    theta[names.index("marker_effect")] += 0.1
    other = type(model).__new__(type(model))
    other.__dict__.update(
        {k: v for k, v in model.__dict__.items() if not k.startswith("_lr")}
    )
    other.params = theta
    assert other.spreads_at_zero == []
    expected = float(np.log(other.sf(x, **item)[0]))
    assert log_sf(theta) == pytest.approx(expected, abs=1e-10)


def _short_lives(seed, n):
    """``n`` items with lines of level 2 and slope 1 (sds 0.6 and 0.04,
    correlation 0.2) read eight times over lives up to 5."""
    r = np.random.default_rng(seed)
    cov = 0.2 * 0.6 * 0.04
    spread = np.array([[0.6**2, cov], [cov, 0.04**2]])
    ages = np.linspace(1e-9, 60, 6001)
    data = {"x": [], "c": [], "markers": []}
    for _ in range(n):
        a, b = r.multivariate_normal([2.0, 1.0], spread)
        effect = np.exp(np.clip(0.8 * (a + b * ages - 3), -50, 50))
        hazard = 0.5 * (ages / 4) * effect
        steps = (hazard[1:] + hazard[:-1]) / 2 * np.diff(ages)
        cumulative = np.concatenate([[0], np.cumsum(steps)])
        life = float(np.interp(r.exponential(), cumulative, ages))
        end = min(life, 5.0)
        data["x"].append(end)
        data["c"].append(int(life > 5.0))
        data["markers"].append(
            {
                float(t): float(a + b * t + r.normal(0, 0.4))
                for t in np.linspace(0.0, end, 8)
            }
        )
    return data


def test_a_correlation_the_data_hardly_know_leaves_its_edge():
    # #2043: 16 items, the correlation held at -1. The deviance rises by
    # less than 1 whatever the correlation is, so the search had no scale
    # for it, kept it at -1, and sd_b's upper end was 0.1045, with no
    # warning, where the deviance is 1.27 and not 1.64.
    model = _quiet(sp.WeibullJointPH.fit, **_short_lives(1045, 16))
    assert model.perfect_correlations == ["corr_a_b"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (upper,) = model.param_cb(
            "sd_b", alpha_ci=0.1, bound="upper", method="lr"
        )
    assert upper == pytest.approx(0.1165063708, rel=1e-6)
    region = _bounds.region(model)
    names = list(model.parameter_names)
    k, corr = names.index("sd_b"), names.index("corr_a_b")
    free = [j for j in range(len(names)) if j != k]
    scale = np.maximum(np.abs(region.params), 1e-3)
    fit = region.neg_ll(np.array(region.params))

    def deviance(value, correlation):
        """The least over the other parameters, from that correlation."""
        start = np.array(region.params)
        start[k], start[corr] = value, correlation

        def at(v):
            there = start.copy()
            there[free] = v * scale[free]
            return 2 * (region.neg_ll(there) - fit)

        lows, highs = zip(*model.parameter_bounds)
        res = minimize(
            at,
            start[free] / scale[free],
            method="L-BFGS-B",
            bounds=[
                (
                    None if lows[j] is None else lows[j] / scale[j] + 1e-6,
                    None if highs[j] is None else highs[j] / scale[j] - 1e-6,
                )
                for j in free
            ],
            options={"ftol": 1e-14, "gtol": 1e-8, "eps": 1e-6},
        )
        return res.fun

    critical = chi2.ppf(0.8, 1)
    assert deviance(upper, 0.0) == pytest.approx(critical, abs=1e-5)
    # On the correlation's edge that value is well past the critical one
    held = region.params.copy()
    held[k] = upper
    assert 2 * (region.neg_ll(held) - fit) > critical + 0.05
