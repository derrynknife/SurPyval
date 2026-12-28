"""Destructive tests whose response has its location above 0 (a Weibull, a
LogLogistic, a Gamma or an InverseGaussian): the life where the straight path
falls to 0 and below, and the fit in any unit of the response.

Past the time where the path came to 0 ``sf`` was ``nan`` (or, of an
InverseGaussian, a number of no meaning), so the quantiles, the mean and the
draws of the life were ``inf`` and its bootstrap bounds ``nan``. And the
search started a shape at the scatter of the measurements, so a Weibull
response read in millions, or a LogLogistic one in hundredths, had no fit
(#2483).
"""

import warnings

import numpy as np
import pytest

from surpyval import (
    Gamma,
    InverseGaussian,
    LogLogistic,
    LogNormal,
    Normal,
    Weibull,
)
from surpyval.degradation import DestructiveDegradation

ABOVE_0 = [Weibull, LogLogistic, Gamma, InverseGaussian]
ids = [d.name for d in ABOVE_0]


def _strengths(per=10):
    """Strengths that fall by 3 a month from 60."""
    rng = np.random.default_rng(5)
    x = np.repeat([1.0, 2.0, 4.0, 8.0], per)
    return x, (60 - 3 * x) * rng.weibull(12, x.size)


@pytest.mark.parametrize("transform", ["linear", "sqrt", "log"])
@pytest.mark.parametrize("dist", ABOVE_0, ids=ids)
def test_the_life_where_a_falling_path_comes_to_0(dist, transform):
    x, y = _strengths()
    model = DestructiveDegradation.fit(
        x, y, 30, distribution=dist, transform=transform
    )
    b0, b1 = model.beta
    end = b0 / -b1
    end = {"linear": end, "sqrt": end**2, "log": np.exp(end)}[transform]
    # (a hair past the end: at it the path is 0, or 7e-15 by rounding)
    past = end * (1 + 1e-12)
    t = np.array([5.0, 8.0, 0.999 * end, past, 1.001 * end, 2 * end, 1e6])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sf, ff, Hf = model.sf(t), model.ff(t), model.Hf(t)
        df, hf = model.df(t), model.hf(t)
        q = model.qf([0.1, 0.5, 0.9])
    # the law of the response at the times before, and nothing left after
    before = dist.sf(30, b0 + b1 * model._phi(t[:3]), model.sigma)
    np.testing.assert_allclose(sf[:3], before, rtol=1e-12)
    np.testing.assert_array_equal(sf[3:], 0.0)
    np.testing.assert_array_equal(ff[4:], 1.0)
    np.testing.assert_allclose(sf + ff, 1.0, rtol=1e-12)
    np.testing.assert_array_equal(Hf[3:], np.inf)
    np.testing.assert_array_equal(df[4:], 0.0)
    np.testing.assert_array_equal(hf[3:], np.inf)
    assert np.all(np.diff(sf) <= 0)
    np.testing.assert_allclose(model.ff(q), [0.1, 0.5, 0.9], rtol=1e-9)
    grid = np.linspace(0, end, 200_001)[1:]
    area = np.trapezoid(model.sf(grid), grid) + grid[0]
    np.testing.assert_allclose(model.mean(), area, rtol=1e-6)
    draws = model.random(4000, random_state=1)
    assert np.all(draws <= end)
    # (four standard errors)
    assert abs(draws.mean() - area) < 4 * draws.std() / np.sqrt(4000)
    np.testing.assert_array_equal(model.median_degradation(t[3:]), 0.0)


@pytest.mark.parametrize("dist", ABOVE_0, ids=ids)
def test_bootstrap_bounds_of_a_life_that_ends_where_the_path_does(dist):
    x, y = _strengths(5)
    model = DestructiveDegradation.fit(x, y, 30, distribution=dist)
    how = {"n_boot": 20, "random_state": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        band = model.cb([5.0, 9.0, 60.0], **how)
        b50 = model.quantile_cb(0.5, **how)
        mean = model.mean_cb(**how)
    assert np.all(band[:, 0] <= band[:, 1])
    np.testing.assert_array_equal(band[2], 0.0)
    for low, high, at in ((*b50, model.qf(0.5)), (*mean, model.mean())):
        assert 0 < low < at < high < np.inf


@pytest.mark.parametrize("dist", ABOVE_0, ids=ids)
def test_a_rising_path_that_starts_below_0(dist):
    # a response of 0 is not past a threshold above it
    rng = np.random.default_rng(3)
    x = np.repeat([4.0, 6.0, 8.0, 12.0], 6)
    y = (4 * x - 12) * rng.weibull(12, x.size)
    model = DestructiveDegradation.fit(x, y, 30, distribution=dist)
    assert model.direction == "increasing" and model.beta[0] < 0
    np.testing.assert_array_equal(model.ff([0.5, 1.0]), 0.0)
    np.testing.assert_array_equal(model.sf([0.5, 1.0]), 1.0)
    np.testing.assert_array_equal(model.Hf([0.5, 1.0]), 0.0)
    np.testing.assert_array_equal(model.hf([0.5, 1.0]), 0.0)
    q = model.qf([0.1, 0.5])
    np.testing.assert_allclose(model.ff(q), [0.1, 0.5], rtol=1e-9)


@pytest.mark.parametrize("dist", [Normal, LogNormal], ids=["N", "LN"])
def test_a_location_that_can_be_any_number_goes_on(dist):
    x, y = _strengths()
    model = DestructiveDegradation.fit(x, y, 30, distribution=dist)
    t = np.array([5.0, 25.0, 60.0])
    loc = model.beta[0] + model.beta[1] * t
    np.testing.assert_array_equal(model.sf(t), dist.sf(30, loc, model.sigma))
    if dist is Normal:
        assert model.median_degradation(25.0) < 0


def _censored(y, how):
    if how == "right":
        top = np.quantile(y, 0.8)
        return np.minimum(y, top), (y > top).astype(int)
    if how == "left":
        low = np.quantile(y, 0.2)
        return np.maximum(y, low), -(y < low).astype(int)
    return y, np.zeros(y.size, dtype=int)


@pytest.mark.parametrize("how", ["none", "right", "left"])
@pytest.mark.parametrize("dist", ABOVE_0, ids=ids)
def test_a_fit_is_the_same_in_any_unit_of_the_response(dist, how):
    x, y = _strengths(5)
    y, c = _censored(y, how)
    # how beta and sigma go with the unit
    level, scale = {"Gamma": (0, -1), "InverseGaussian": (1, 1)}.get(
        dist.name, (1, 0)
    )
    here = None
    for unit in (1.0, 1e-6, 1e-3, 1e3, 1e5, 1e8):
        with warnings.catch_warnings():
            # (none is "unverified", which warns)
            warnings.simplefilter("error")
            m = DestructiveDegradation.fit(
                x, y * unit, 30 * unit, c=c, distribution=dist
            )
        got = (
            m.neg_ll() - np.sum(c == 0) * np.log(unit),
            np.r_[m.beta / unit**level, m.sigma / unit**scale],
            m.qf([0.1, 0.5]),
        )
        if here is None:
            here = got
        assert m.maximum == "not proven"
        np.testing.assert_allclose(got[0], here[0], rtol=0, atol=1e-6)
        np.testing.assert_allclose(got[1], here[1], rtol=1e-3)
        np.testing.assert_allclose(got[2], here[2], rtol=1e-4)


def test_a_search_that_stalls_in_large_numbers_is_told_apart():
    # In units of 1e-8 the slope looked level to a check in steps of 1, and
    # a point 2.2 below the maximum passed for it
    rng = np.random.default_rng([17, 21])
    x = np.repeat([1.0, 2.0, 4.0, 8.0], 2)
    y = np.exp(4 - 0.08 * x) * rng.weibull(9, 8)
    small = DestructiveDegradation.fit(x, y, 25, distribution=LogLogistic)
    large = DestructiveDegradation.fit(
        x, y * 1e8, 25e8, distribution=LogLogistic
    )
    np.testing.assert_allclose(
        large.neg_ll() - 8 * np.log(1e8), small.neg_ll(), rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("seed", [4, 5, 25])
@pytest.mark.parametrize("dist", [Weibull, Gamma, InverseGaussian])
def test_no_path_is_below_0_at_a_measured_time(dist, seed):
    # Strengths that come near 0 by the last times. A Gamma's likelihood of
    # a shape below 0 is a number, and a path that was there at 18 passed
    # for the best; a Weibull's search stopped at one whose likelihood is nan
    rng = np.random.default_rng([61, seed])
    x = np.sort(rng.choice([1.0, 4, 8, 14, 16, 18], [4, 6, 10][seed % 3]))
    noise = np.exp(0.3 * rng.normal(size=x.size))
    y = np.maximum(60 - 3.5 * x, 1) * noise
    c = np.where(rng.random(x.size) < 0.3 * (seed % 2), -1, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DestructiveDegradation.fit(x, y, 10, c=c, distribution=dist)
    loc = model.beta[0] + model.beta[1] * x
    assert np.all(loc > 0)
    assert np.isfinite(model.neg_ll())
    exact = c == 0
    log_lik = (
        dist.log_df(y[exact], loc[exact], model.sigma).sum()
        + dist.log_ff(y[~exact], loc[~exact], model.sigma).sum()
    )
    np.testing.assert_allclose(model.neg_ll(), -log_lik, rtol=1e-9)


@pytest.mark.parametrize("dist", ABOVE_0, ids=ids)
def test_2483_strength_that_falls_by_3_a_month(dist):
    rng = np.random.default_rng(3)
    t = np.repeat([0, 2, 4, 6, 8, 10, 12, 14.0], 20)
    y = (60 - 3 * t) * rng.gamma(144, 1 / 144, t.size)
    normal = DestructiveDegradation.fit(t, y, 30, distribution=Normal)
    for unit in (1.0, 1e-3, 1e5):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = DestructiveDegradation.fit(
                t, y * unit, 30 * unit, distribution=dist
            )
            q, sf = model.qf([0.1, 0.5]), model.sf([10.0, 25.0])
        # half are below the limit at about 10 months, as a Normal has it
        np.testing.assert_allclose(q, normal.qf([0.1, 0.5]), rtol=0.1)
        np.testing.assert_allclose(model.mean(), normal.mean(), rtol=0.05)
        assert 0.4 < sf[0] < 0.65 and sf[1] == 0


def _near_0(seed):
    rng = np.random.default_rng([61, seed])
    x = np.sort(rng.choice([1.0, 4, 8, 14, 16, 18], [4, 6, 10][seed % 3]))
    noise = np.exp(0.3 * rng.normal(size=x.size))
    y = np.maximum(60 - 3.5 * x, 1) * noise
    return x, y, np.where(rng.random(x.size) < 0.3 * (seed % 2), -1, 0)


def test_a_search_goes_to_the_end_of_a_long_ridge():
    # The check passes a point 3.6e-5 below the maximum of this Gamma
    x, y, c = _near_0(89)
    heights = []
    for unit in (1.0, 1e8):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = DestructiveDegradation.fit(
                x, y * unit, 10 * unit, c=c, distribution=Gamma
            )
        assert m.maximum == "not proven"
        heights.append(m.neg_ll() - np.sum(c == 0) * np.log(unit))
    np.testing.assert_allclose(heights[1], heights[0], rtol=0, atol=1e-6)


def test_a_second_search_that_ends_lower_is_not_the_answer(monkeypatch):
    from scipy.optimize import OptimizeResult

    from surpyval.degradation import destructive

    x, y = _strengths(5)
    c = np.zeros(x.size, dtype=int)
    best = DestructiveDegradation.fit(x, y, 30, distribution=Weibull)
    at = np.r_[best.beta, np.log(best.sigma)]

    def fun(v):
        return DestructiveDegradation._neg_ll(Weibull, x, y, c, v)

    first = OptimizeResult(x=at, fun=fun(at))
    # The first answer passes neither check, and the second search stays
    # where it starts, which does pass: a lower peak
    checks = iter([False, False, True])
    monkeypatch.setattr(
        destructive,
        "verify_or_polish",
        lambda f, res, *a, **k: (res, next(checks)),
    )
    monkeypatch.setattr(
        destructive,
        "minimize",
        lambda f, x0, **k: OptimizeResult(x=x0, fun=f(x0), success=True),
    )
    kept = DestructiveDegradation._in_any_unit(Weibull, x, y, c, (fun, first))
    assert kept is first


#: Two samples whose first search, in units of 1e-8, stopped short
SHORT = [
    (
        np.repeat([1.0, 2.0, 3.0, 8.0, 12.0], 6),
        [59.988, 20.418, 73.872, 103.679, 48.823, 31.099]
        + [190.013, 122.347, 25.411, 24.156, 10.886, 84.262]
        + [124.24, 24.917, 64.009, 173.802, 17.415, 6.032]
        + [22.812, 86.685, 98.358, 62.627, 188.833, 59.647]
        + [30.203, 11.504, 54.574, 18.832, 91.271, 56.227],
        "log",
    ),
    (
        np.repeat([8.0, 12.0, 16.0], 3),
        [58.622, 61.937, 58.551, 57.742, 59.634, 57.085]
        + [57.256, 60.054, 65.19],
        "reciprocal",
    ),
]


@pytest.mark.parametrize("x, y, transform", SHORT, ids=["log", "reciprocal"])
def test_a_polish_that_rises_is_the_answer(x, y, transform):
    def fit(unit):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = DestructiveDegradation.fit(
                x,
                np.array(y) * unit,
                30 * unit,
                distribution=LogLogistic,
                transform=transform,
            )
        return m.neg_ll() - x.size * np.log(unit), m._loc(x) / unit

    height, path = fit(1.0)
    for unit in (1e-3, 1e5, 1e8):
        there = fit(unit)
        np.testing.assert_allclose(there[0], height, rtol=0, atol=1e-6)
        np.testing.assert_allclose(there[1], path, rtol=1e-4)
