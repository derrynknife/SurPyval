"""A mean life scales with the unit of time (#2041).

A rule over the whole half-line has its nodes at most a few hundred from
its start, in any unit: lives in the millions gave a mean of -1, and
lives of 1e-6 a mean of 0. Each mean here is compared with the one of the
same data in a unit in which that rule was right.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import surpyval as sp
from surpyval.univariate.regression.tvc_path import integrate_life

RNG = np.random.default_rng(2)
X = 10 * RNG.weibull(1.8, 80)
Z = RNG.normal(size=80)[:, None]
E = np.where(RNG.uniform(size=80) < 0.5, "a", "b")
C = np.zeros(80, int)
C[:25] = 1
X_CURED = X.copy()
X_CURED[:25] = 1.01 * X.max()


def spline(unit):
    return sp.RoystonParmar.fit(X * unit).mean()


def competing_risks(unit):
    model = sp.ParametricCompetingRisksRegression.fit(X * unit, Z, e=E)
    return model.mean([0.2])


def promotion_time(unit):
    model = sp.PromotionTimeCure(sp.Weibull).fit(X_CURED * unit, Z=Z, c=C)
    return model.mean([0.2], susceptible=True)


def bayes_mrl(unit):
    return sp.Weibull.fit_bayes(X[:20] * unit).mrl(5.0 * unit)


@pytest.mark.parametrize("unit", [1e-6, 1e6])
@pytest.mark.parametrize(
    "mean, expected",
    [
        (spline, 9.0152609),
        (competing_risks, 9.1206),
        (promotion_time, 9.29667),
        (bayes_mrl, None),
    ],
)
def test_the_mean_is_the_same_in_any_unit(mean, expected, unit):
    if expected is None:
        expected = mean(1.0)
    assert_allclose(mean(unit) / unit, expected, rtol=1e-5)


def test_a_spline_whose_survival_falls_too_slowly_has_no_mean():
    # On the odds scale the last stretch is t ** -0.919; the rule over the
    # half-line gave a number.
    u = np.random.default_rng(0).uniform(size=60)
    model = sp.RoystonParmar.fit(10 * (u / (1 - u)) ** (1 / 0.9), scale="odds")
    assert np.isinf(model.mean())


def test_causes_on_the_whole_line():
    x = RNG.normal(5, 3, 80)
    model = sp.ParametricCompetingRisksRegression.fit(
        x, Z, e=E, model=sp.NormalAFT
    )
    t = np.linspace(-60, 60, 120001)
    alive = np.ravel(model.sf(t, [[0.2]]))
    above, below = t >= 0, t <= 0
    by_hand = np.trapezoid(alive[above], t[above]) - np.trapezoid(
        1 - alive[below], t[below]
    )
    assert_allclose(model.mean([0.2]), by_hand, rtol=1e-7)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_integrate_life(scale):
    exponential = integrate_life(
        lambda t: np.exp(-t / scale), 0.0, lambda t: t / scale
    )
    assert_allclose(exponential, scale, rtol=1e-10)
    levels_off = integrate_life(
        lambda t: 0.2 + 0.8 * np.exp(-t / scale),
        0.0,
        lambda t: -np.log(0.2 + 0.8 * np.exp(-t / scale)),
    )
    assert np.isinf(levels_off)
