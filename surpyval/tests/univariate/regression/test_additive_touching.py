"""Where the edge of an additive hazards model's likelihood region touches a
level of a function (``LinearRegion._touching``): found by steps from the
estimate, and taken only where the conditions of a greatest are met, in place
of the barrier method's hundred looks at the likelihood. The two are held to
the same answers here, and the conditions are written out again."""

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval.tests._helpers import quietly
from surpyval.univariate.regression._likelihood_ratio import lr_search
from surpyval.univariate.regression.additive_hazards._linear_region import (
    LinearRegion,
)

FITTERS = {
    "Exponential": sp.ExponentialAH,
    "Rayleigh": sp.AH(sp.Rayleigh),
    "Weibull": sp.WeibullAH,
    "Gompertz": sp.AH(sp.Gompertz),
}


def _fit(name, seed):
    rng = np.random.default_rng(seed)
    n = 40
    Z = np.column_stack([rng.uniform(0, 2, n), rng.integers(0, 2, n)])
    x = 10 * rng.weibull(1.5, n) * np.exp(-0.3 * Z[:, 0])
    c = (x > 9).astype(int)
    return quietly(FITTERS[name].fit, np.minimum(x, 9.0), Z=Z, c=c), Z


def _bounds(model, z):
    out = [
        model.mean_cb(z, method="lr"),
        model.param_cb("coef_0", method="lr"),
        model.cb([1.0, 5.0], z, on="sf", method="lr"),
        model.cb(5.0, z, on="df", method="lr"),
    ]
    return [np.reshape(each, (-1, 2)) for each in out]


@pytest.mark.parametrize("name", FITTERS)
def test_the_ends_are_the_barrier_methods(name, monkeypatch):
    model, Z = _fit(name, 1)
    quick = quietly(_bounds, model, Z[:1])
    monkeypatch.setattr(LinearRegion, "_touching", lambda *args: None)
    settle = LinearRegion.settle
    monkeypatch.setattr(
        LinearRegion, "settle", lambda self, quick=False: settle(self)
    )
    model, Z = _fit(name, 1)
    for got, want in zip(quick, quietly(_bounds, model, Z[:1])):
        width = np.ptp(want, axis=1, keepdims=True)
        width = np.where(np.isfinite(width), width, 1.0)
        near = np.abs(got - want) <= 1e-7 * width
        assert np.all(near | (got == want) | (np.isnan(got) & np.isnan(want)))


@pytest.mark.parametrize("name", FITTERS)
@pytest.mark.parametrize("seed", [2, 3])
def test_no_point_of_the_region_is_higher(name, seed, monkeypatch):
    """At every point taken: inside the region, and the slope of the function
    a sum, none of its shares below 0, of the slopes of what holds it."""
    touching = LinearRegion._touching
    seen = []

    def watched(self, value, unit, drop, rows, offset):
        v = touching(self, value, unit, drop, rows, offset)
        if v is not None:
            seen.append((self, value, drop, rows, offset, v))
        return v

    monkeypatch.setattr(LinearRegion, "_touching", watched)
    model, Z = _fit(name, seed)
    quietly(model.mean_cb, Z[np.argmin(Z @ [1, 1])][None], method="lr")
    quietly(model.cb, 5.0, Z[:1], on="df", method="lr")
    assert seen
    rng = np.random.default_rng(seed)
    for region, value, drop, rows, offset, v in seen[::7]:
        about = region.estimate[region.free]
        size = np.abs(v - about) + 1e-12
        rise, slope, _ = region._above(v)
        assert abs(rise + drop) <= 1e-9 * drop
        gap = rows @ v + offset
        assert np.all(gap >= -1e-9 * (np.abs(rows) @ size))
        f, f_slope, _ = value(v)
        on = np.abs(gap) <= 1e-9 * (np.abs(rows) @ size)
        holds = np.column_stack([slope * size, (rows[on] * size).T])
        share, *_ = np.linalg.lstsq(holds, -f_slope * size, rcond=None)
        left = holds @ share + f_slope * size
        assert np.linalg.norm(left) <= 1e-7 * np.linalg.norm(f_slope * size)
        if np.linalg.matrix_rank(holds) == holds.shape[1]:
            assert np.all(share >= -1e-7 * np.abs(share).max())
        # and none of some points of the region has a higher value
        for _ in range(20):
            u = about + rng.normal(size=v.size) * size
            inside = region._above(u)[0] + drop >= 0
            if inside and np.all(rows @ u + offset >= 0):
                assert value(u)[0] <= f + 1e-9 * abs(f_slope) @ size


def test_a_greatest_that_is_not_on_the_edge_is_left_to_the_barriers():
    model, Z = _fit("Exponential", 1)
    region = lr_search(model, False)._linear()
    about = region.estimate[region.free]
    top = about + 1e-3 * np.abs(about)
    unit = float(np.linalg.norm(about))

    def peak(v):
        by = (v - top) / unit
        return -float(by @ by) / 2, -by / unit, np.eye(v.size) / unit

    assert region._touching(peak, 1.0, region.drop(3.84), *region.limits) is (
        None
    )
    v, _ = region._climb(peak, 1.0, 3.84)
    np.testing.assert_allclose(v, top, atol=1e-4 * unit)


def test_a_bound_looks_at_the_likelihood_few_times(monkeypatch):
    looks, climbs = [], []
    above, climb = LinearRegion._above, LinearRegion._climb
    monkeypatch.setattr(
        LinearRegion,
        "_above",
        lambda self, v: looks.append(1) or above(self, v),
    )
    monkeypatch.setattr(
        LinearRegion,
        "_climb",
        lambda self, *args: climbs.append(1) or climb(self, *args),
    )
    model, Z = _fit("Weibull", 1)
    quietly(model.mean_cb, Z[:1], method="lr")
    # (the barrier method alone: over 100 a climb. It is still asked where a
    # direction is all but square to a limit that the estimate is on)
    assert len(climbs) > 100
    assert len(looks) < 50 * len(climbs)


def _round_the_edge(region, z, crit):
    """The greatest mean at the covariate ``z`` over points all round
    the edge of a region of two parameters, by bisection from a point inside
    on a likelihood and an integral written out here."""
    failed, h0 = region.failed
    limits, offset = region.limits
    row = np.array([z])
    least = region._least_h(row, np.inf)[region.free]
    if np.any(least):
        limits, offset = np.vstack([limits, least]), np.append(offset, 0.0)
    floor = region.top - 0.5 * crit

    def level(V):
        h = failed @ V + h0[:, None]
        with np.errstate(all="ignore"):
            out = region.n_failed @ np.log(h) - region.lived @ V
        return np.where(np.isfinite(out), out - region.n_lived, -np.inf)

    inside = region.estimate[region.free]
    for k in range(60):
        v = inside + 0.5**k * (region.start - inside)
        if level(v[:, None])[0] > floor and np.all(limits @ v + offset > 0):
            break
    else:
        raise AssertionError("no point inside")
    x, share = np.polynomial.legendre.leggauss(10)
    edges = np.r_[0.0, 2.0 ** np.arange(-24, 40), np.linspace(1, 20, 200)]
    edges = np.unique(edges)
    t = (edges[:-1, None] + np.diff(edges)[:, None] * (x + 1) / 2).ravel()
    share = (np.diff(edges)[:, None] * share / 2).ravel()
    size = 1 / np.linalg.norm(region.log_likelihood(v)[2], axis=0)
    most, turn = 0.0, np.linspace(0, 2 * np.pi, 1501)
    # (all round, and closer and closer about the highest: it can be at a
    # corner, which no even row of points meets)
    for _ in range(4):
        way = np.stack([np.cos(turn), np.sin(turn)]) * size[:, None]
        with np.errstate(all="ignore"):
            to = -(limits @ v + offset)[:, None] / (limits @ way)
        out = np.min(np.where(to > 0, to, 1e4), axis=0)
        near = np.zeros(turn.size)
        for _ in range(60):
            middle = 0.5 * (near + out)
            within = level(v[:, None] + way * middle) >= floor
            near = np.where(within, middle, near)
            out = np.where(within, out, middle)
        w, b = v[:, None] + way * near
        H = np.maximum(w, 0) * region.baseline.G(t)[:, None]
        H = np.maximum(H + b * z * t[:, None], 0.0)
        mean = share @ np.exp(-H)
        k = int(np.argmax(mean))
        most = max(most, float(mean[k]))
        turn = np.linspace(turn[max(k - 2, 0)], turn[min(k + 2, 1500)], 1501)
    return most


@pytest.mark.parametrize("name", FITTERS)
@pytest.mark.parametrize("n", [6, 9, 15])
def test_no_mean_round_the_edge_is_above_the_upper_end(name, n):
    """The mean's log is convex, so that its greatest is not settled by the
    conditions at a point: every slice's edge is looked at all round, on
    small samples at a high level."""
    rng = np.random.default_rng(n)
    Z = rng.uniform(0, 2, (n, 1))
    x = 10 * rng.weibull(1.3, n) * np.exp(-0.3 * Z[:, 0])
    model = quietly(FITTERS[name].fit, x, Z=Z)
    for alpha_ci in (0.05, 0.001):
        crit = chi2.isf(alpha_ci, 1)
        for z in (0.5, float(np.max(Z))):
            high = np.ravel(
                quietly(model.mean_cb, [[z]], alpha_ci=alpha_ci, method="lr")
            )[1]
            if high == np.inf:
                continue
            region = lr_search(model, False)._linear()
            alone = isinstance(region, LinearRegion)
            slices = [region] if alone else region._range(crit).slices
            slices = [each for each in slices if each.drop(crit) > 1e-6]
            most = max(_round_the_edge(each, z, crit) for each in slices)
            assert most <= high * (1 + 1e-7)
            if alone:
                assert most >= high * (1 - 1e-7)


def _hardly_there(seed):
    """Lives far longer than 1, late entry and counts: a Gompertz baseline
    that is estimated at next to nothing, at a shape that says little."""
    rng = np.random.default_rng([7, seed])
    Z = rng.uniform(0.2, 2, (16, 1))
    x = 1e4 * rng.exponential(1 / Z[:, 0])
    n, tl = rng.integers(1, 4, 16), x * rng.uniform(0, 0.5, 16)
    return quietly(FITTERS["Gompertz"].fit, x, Z=Z, n=n, tl=tl)


def _two_groups():
    """At a shape of e**-32 of the fitted one the baseline moves a unit's
    share of the likelihood by its slope alone, and next to nothing by its
    curvature."""
    rng = np.random.default_rng(129)
    Z = rng.integers(0, 2, (27, 2)).astype(float)
    x = 10 * rng.weibull(0.7, 27) * np.exp(-0.3 * Z[:, 0])
    tl = x * rng.uniform(0, 0.6, 27)
    return quietly(FITTERS["Weibull"].fit, x, Z=Z, tl=tl)


def _open_ended(name, seed):
    """A shape whose bounds have no end on one side or both."""
    rng = np.random.default_rng([20261228, 2522, seed])
    n = int(rng.integers(8, 30))
    Z = rng.uniform(0.2, 2, (n, 1))
    x = rng.exponential(1 / (Z[:, 0] * 0.1))
    last = np.quantile(x, 0.8)
    c = (x > last).astype(int)
    return quietly(FITTERS[name].fit, np.minimum(x, last), Z=Z, c=c)


@pytest.mark.parametrize(
    "fit, at",
    [
        (_two_groups, ()),
        (_hardly_there, (0,)),
        (_hardly_there, (2,)),
        (_hardly_there, (5,)),
        *(
            (_open_ended, ("Weibull" if seed % 2 else "Gompertz", seed))
            for seed in range(8)
        ),
    ],
)
def test_a_slice_settles_where_the_barriers_have_it(fit, at):
    """A step is short in units of the curvature, however far it goes, where
    the likelihood is all but straight: a slice settled by its length was too
    low by up to 469, and the bounds with it wrong, or never found."""
    region = lr_search(fit(*at), True)._linear()
    here, found = region.here, 0
    for place in here + np.r_[-(2.0 ** np.arange(5, -7, -1)), 0, 0.1, 1, 5]:
        slow, quick = region._at(place), region._at(place)
        if slow.start is None or not slow.settle():
            continue
        v = quick._along_limits(quick.start)
        if v is None:
            continue
        found += 1
        rows, offset = quick.limits
        assert np.all(rows @ v + offset >= 0)
        level = quick.log_likelihood(v)[0]
        want = slow.log_likelihood(slow.estimate[slow.free])[0]
        assert level == pytest.approx(want, abs=1e-8)
    assert found >= 5


@pytest.mark.parametrize(
    "seed, first, second",
    [
        (0, [-np.inf, np.inf], [0, np.inf]),
        (1, [0, np.inf], [5.595701, np.inf]),
        (2, [-np.inf, np.inf], [0, np.inf]),
        (3, [0, np.inf], [14.173795, np.inf]),
        (4, [-np.inf, np.inf], [0, np.inf]),
        (5, [0, np.inf], [7.823425, np.inf]),
        (6, [-1.4870789, -0.10143114], [0.012495941, 0.37259886]),
        (7, [0, np.inf], [16.154886, np.inf]),
    ],
)
def test_ends_that_are_open_stay_open(seed, first, second):
    """The bounds as the barrier method alone had them. (The walk over the
    shapes did not come to an end on the first, and one that is infinite is
    not to be given as finite.)"""
    name = "Weibull" if seed % 2 else "Gompertz"
    model = _open_ended(name, seed)
    names = ("beta", "alpha") if seed % 2 else ("shape", "rate")
    for parameter, want in zip(names, (first, second)):
        ends = quietly(model.param_cb, parameter, alpha_ci=0.1, method="lr")
        np.testing.assert_allclose(np.ravel(ends), want, rtol=1e-6)


def test_open_ends_of_a_baseline_that_is_not_there():
    """The baseline is estimated at 0, so that its shape says nothing: every
    shape has the same likelihood, and any bound on it is without end. (One
    was given as -0.0109, with no warning.)"""
    x = [20305.8, 15089.6, 40378.9, 21277.6, 37234.5, 3457.7, 2382.6, 30718.2]
    x += [45973.6, 45973.6, 25775.8, 13104.8, 45973.6, 16275.8, 45973.6]
    x += [10642.7]
    Z = [0.4695, 1.7272, 0.5878, 1.8998, 0.9255, 1.6975, 1.4174, 0.5649]
    Z += [0.4902, 0.7673, 1.6196, 1.141, 0.7025, 1.7982, 0.2878, 1.2578]
    tl = [6301.6, 11640.7, 2358.5, 0, 0, 0, 2113.1, 0, 0, 0, 12664.4, 0, 0]
    tl += [11189.3, 26164.2, 0]
    c = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0]
    n = [3, 1, 1, 3, 1, 4, 2, 2, 1, 1, 1, 3, 3, 1, 1, 1]
    model = quietly(
        FITTERS["Gompertz"].fit, x, Z=np.array(Z)[:, None], c=c, n=n, tl=tl
    )
    for alpha in (0.5, 0.2, 0.05):
        ask = {"alpha_ci": alpha, "method": "lr"}
        shape = np.ravel(quietly(model.param_cb, "shape", **ask))
        rate = np.ravel(quietly(model.param_cb, "rate", **ask))
        np.testing.assert_array_equal(shape, [-np.inf, np.inf])
        np.testing.assert_array_equal(rate, [0, np.inf])


def test_a_direction_in_which_nothing_moves():
    """A hazard and a cumulative hazard that read the same of the parameters,
    at a time before any of the baseline: the direction between them can
    cancel, and any point of the region is then the furthest."""
    model, Z = _fit("Weibull", 1)
    region = lr_search(model, False)._linear().about
    gone = np.zeros(region.estimate.size)
    gone[0] = 1e-300
    assert region._unit(gone[region.free], 3.84) == 0
    np.testing.assert_array_equal(region.furthest(gone, 3.84), region.estimate)
    low = np.ravel(quietly(model.cb, 5.0, Z[:1], on="df", method="lr"))[0]
    assert low == pytest.approx(0.0633479199, rel=1e-8)
