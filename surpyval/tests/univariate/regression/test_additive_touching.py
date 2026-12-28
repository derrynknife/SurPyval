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
