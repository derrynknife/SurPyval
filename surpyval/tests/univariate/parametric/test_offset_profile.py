"""Every peak of a likelihood with an offset (``fitters.offset_profile``)."""

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric.fitters import offset_profile as profile
from surpyval.univariate.parametric.fitters.offset_profile import (
    highest_peak,
)

NAMES = ["Weibull", "LogNormal", "LogLogistic"]
_OF_LOG_AGE = {
    "Weibull": stats.gumbel_l,
    "LogNormal": stats.norm,
    "LogLogistic": stats.logistic,
}


def _sample(rng, kind):
    n = int(rng.integers(5, 30))
    x = rng.weibull(rng.choice([1.2, 2.0, 3.5]), n) * 10 + 3
    if rng.random() < 0.3:
        x = np.round(x)
    u = rng.random(n)
    c = np.zeros(n, dtype=int)
    if kind != "complete":
        c[u < 0.35] = 1
    if kind == "any":
        c[u > 0.85] = -1
    c[np.argsort(x)[len(x) // 3 : len(x) // 3 + 3]] = 0
    first = x[c == 0].min()
    c[(c == -1) & (x <= first)] = 0
    return x, c


def _log_likelihood(name, x, c, gamma, a, b, ratio=1.0):
    seen = (c != 1) | (x > gamma)
    c, y = c[seen], np.log(x[seen] - gamma)
    law, z = _OF_LOG_AGE[name], a + b * y
    failed = np.log(ratio * b) + law.logpdf(z) - y
    terms = np.where(c == 0, failed + (ratio - 1.0) * law.logsf(z), 0.0)
    terms = np.where(c == 1, ratio * law.logsf(z), terms)
    return float(np.sum(np.where(c == -1, law.logcdf(z), terms)))


def _profile(name, x, c, gamma, start):
    y = np.log(x[x > gamma] - gamma)
    mean, sd = y.mean(), y.std()

    def neg_ll(u):
        b = np.exp(u[1]) / sd
        return -_log_likelihood(name, x, c, gamma, u[0] - mean * b, b)

    found = minimize(neg_ll, start, method="BFGS", options={"gtol": 1e-8})
    return -found.fun, found.x


@pytest.mark.parametrize("kind", ["complete", "running", "any"])
@pytest.mark.parametrize("name", NAMES)
def test_the_peaks_are_those_of_a_scan(name, kind):
    rng = np.random.default_rng(1226)
    for _ in range(4):
        x, c = _sample(rng, kind)
        data = surv.SurpyvalData(x, c=c)
        found = highest_peak(getattr(surv, name), data)
        assert found is not None
        first, wide = x[c == 0].min(), np.ptp(x)
        gaps = np.geomspace(100.0 * wide, 1e-3 * wide, 45)
        values, start = [], np.zeros(2)
        for gap in gaps:
            value, start = _profile(name, x, c, first - gap, start)
            values.append(value)
        rises = np.sign(np.diff(values))[np.abs(np.diff(values)) > 1e-7]
        peaks = int(np.sum((rises[:-1] > 0) & (rises[1:] < 0)))
        # (one that is next to an end of the scan is not in it)
        if not found.peaks:
            assert peaks == 0
        elif gaps[-2] < first - found.gamma < gaps[1]:
            assert peaks == found.peaks
            beside = np.argmin(np.abs(np.log(gaps / (first - found.gamma))))
            assert found.log_likelihood >= values[beside] - 1e-7


@pytest.mark.parametrize("name", NAMES)
def test_bounds_on_a_cell_hold_inside_it(name):
    rng = np.random.default_rng(3)
    checked = 0
    for kind in ("complete", "running", "any") * 3:
        x, c = _sample(rng, kind)
        data = surv.SurpyvalData(x, c=c)
        rows = profile._read(getattr(surv, name), data, 1.0).rows
        for chart, most in ((profile._Far, 1.0), (profile._Near, 8.0)):
            width = 0.3 * rng.random(12) * most
            low = rng.random(12) * (most - width)
            high, start = low + width, np.tile([0.0, 1.0], (12, 1))
            with np.errstate(all="ignore"):
                t = profile._solved(rows, chart, start, 0.5 * (low + high))
                found = profile._cells(rows, chart, low, high, t)
                for part in np.linspace(0.0, 1.0, 7):
                    s = low + part * width
                    at = profile._solved(rows, chart, t, s)
                    F, M, slope, cross, size = profile._point(
                        rows, chart, at, s
                    )
                    ok = found.ok & np.all(np.abs(F) < 1e-7, axis=1)
                    slack = 1e-6 * (1.0 + size[:, 2])
                    assert np.all((slope >= found.slope[0] - slack)[ok])
                    assert np.all((slope <= found.slope[1] + slack)[ok])
                    checked += int(np.sum(ok))
    assert checked > 500


def test_slopes_are_those_of_the_likelihood():
    """The slope in the chart, against differences of the profile."""
    rng = np.random.default_rng(8)
    for name in NAMES:
        for kind in ("running", "any"):
            x, c = _sample(rng, kind)
            data = surv.SurpyvalData(x, c=c)
            rows = profile._read(getattr(surv, name), data, 1.0).rows
            for chart, s in ((profile._Far, 0.4), (profile._Near, 1.3)):
                at = np.array([s - 1e-4, s, s + 1e-4])
                with np.errstate(all="ignore"):
                    start = np.tile([0.0, 1.0], (3, 1))
                    t = profile._solved(rows, chart, start, at)
                    slope = profile._point(rows, chart, t, at)[2][1]
                    heights = [
                        profile._height(rows, chart, *one)
                        for one in zip(at, t)
                    ]
                by_step = (heights[2] - heights[0]) / 2e-4
                assert slope == pytest.approx(by_step, abs=1e-5, rel=1e-5)


@pytest.mark.parametrize("ratio", [1.0, 2.5])
@pytest.mark.parametrize("name", NAMES)
def test_a_fit_is_on_the_highest_peak(name, ratio):
    rng = np.random.default_rng(42)
    dist = getattr(surv, name)
    x = np.round(rng.weibull(2.0, 60) * 10 + 20, 2)
    c = np.where(rng.random(60) < 0.3, 1, 0)
    model = dist.fit(x, c=c, offset=True, hr=ratio)
    assert model.maximum == "local maximum"
    at = (model.gamma, model.params)
    found = highest_peak(dist, model.surv_data, at, ratio)
    assert found.peaks == 1
    assert found.short_by <= 1e-6
    assert found.gamma == pytest.approx(model.gamma, abs=1e-2)
    assert found.log_likelihood == pytest.approx(-model._neg_ll, abs=1e-6)
    # Not from beside it: said to be lower, or nothing is said
    off = (model.gamma, np.asarray(model.params) * [1.0, 1.02])
    beside = highest_peak(dist, model.surv_data, off, ratio)
    assert beside.short_by is None or beside.short_by > 1e-4


def test_where_there_is_no_peak():
    x = [12, 12.1, 12.3, 12.8, 14, 16, 20, 31]
    data = surv.SurpyvalData(x)
    found = highest_peak(surv.Weibull, data)
    assert found.peaks == 0 and found.rises_from_the_limit
    assert found.gamma is None and found.short_by is None
    # A long tail to the left: down from the Normal's likelihood
    left = surv.SurpyvalData([1, 14, 17, 18, 19, 19.5, 20, 20.2])
    found = highest_peak(surv.LogNormal, left)
    assert found.peaks == 0 and not found.rises_from_the_limit


def test_the_answer_moves_with_the_unit_and_the_origin():
    x = np.array([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35.0])
    c = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0])
    for name in NAMES:
        dist = getattr(surv, name)
        one = highest_peak(dist, surv.SurpyvalData(x, c=c))
        for unit, origin in ((1e-6, 0.0), (1e5, 0.0), (1.0, 1000.0)):
            data = surv.SurpyvalData(x * unit + origin, c=c)
            other = highest_peak(dist, data)
            assert other.peaks == one.peaks
            if one.peaks:
                assert (other.gamma - origin) / unit == pytest.approx(
                    one.gamma, abs=1e-4
                )


def test_what_is_not_covered():
    fits = [
        (surv.Gamma, surv.SurpyvalData([1, 2, 3.0])),
        (surv.Weibull, surv.SurpyvalData([1, 2, 3.0], tl=[0.5, 0, 1])),
        (surv.Weibull, surv.SurpyvalData([1, [2, 5], 3.0], c=[0, 2, 0])),
        (surv.Weibull, surv.SurpyvalData([2, 2, 2.0])),
        (surv.Weibull, surv.SurpyvalData([2, 3, 4.0], c=[-1, 0, 0])),
    ]
    for dist, data in fits:
        assert highest_peak(dist, data) is None
    running = surv.SurpyvalData([1, 2, 3, 4.0], c=[0, 0, 1, 0])
    assert highest_peak(surv.LogNormal, running, hr=0.5) is None
    assert highest_peak(surv.Weibull, running, hr=0.5) is not None
