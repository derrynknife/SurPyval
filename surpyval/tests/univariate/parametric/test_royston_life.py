"""The mean residual life of a Royston-Parmar spline by rules at fixed places
(``_royston_life``): its closed forms, the adaptive integral it stands in
front of, and what is left to that one."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric import _royston_life, royston_parmar
from surpyval.univariate.parametric._royston_life import (
    _HALF_LINE,
    _past,
    life_left,
)

mp = pytest.importorskip("mpmath")

KNOTS = np.log([2.0, 5.0, 9.0, 16.0])


def _spline(low, before, middle, past):
    """The coefficients of the spline with these four numbers: its value and
    slope at the first knot, its value at the second, its slope past the
    last."""
    basis, slope = royston_parmar.rcs_basis, royston_parmar.rcs_deriv
    rows = np.vstack([basis(KNOTS[:2], KNOTS), slope(KNOTS[[0, -1]], KNOTS)])
    return np.linalg.solve(rows, [low, middle, before, past])


SPLINES = {
    "ordinary": _spline(-3.0, 1.5, -1.2, 2.0),
    "steep": _spline(-9.0, 4.0, -5.0, 5.0),
    "levels off": _spline(-2.0, 2.5, -0.6, 0.4),
    "falling hazard": _spline(-1.5, 0.5, -0.9, 0.6),
}


@pytest.mark.parametrize("shape", [0.4, 1.0, 2.0, 7.0])
@pytest.mark.parametrize("age", [0.0, 1.0, 8.0, 40.0])
def test_a_straight_line_is_a_weibull(shape, age):
    line = np.array([-shape * np.log(10.0), shape])
    found = life_left(line, KNOTS[[0, -1]], "hazard", age)
    h, a = mp.mpf(age / 10) ** shape, 1 / mp.mpf(shape)
    exact = 10 * a * mp.gammainc(a, h) * mp.exp(h)
    assert found == pytest.approx(float(exact), rel=1e-12)


@pytest.mark.parametrize("scale", royston_parmar.SCALES)
@pytest.mark.parametrize("name", SPLINES)
def test_it_is_the_adaptive_integral(name, scale, monkeypatch):
    ages = np.array([0.0, 0.7, 2.0, 6.0, 9.0, 30.0])
    params = SPLINES[name]
    past = royston_parmar.rcs_deriv(KNOTS[-1:], KNOTS) @ params
    model = _model(params, scale)
    found = model.mrl(ages)
    mean = model.mean()
    if scale == "odds" and past[0] <= 1:
        assert np.all(np.isposinf(found)) and np.isposinf(mean)
    else:
        assert all(
            life_left(params, KNOTS, scale, age) is not None for age in ages
        )
    monkeypatch.setattr(royston_parmar, "life_left", lambda *args: None)
    assert found == pytest.approx(model.mrl(ages), rel=1e-9)
    assert mean == pytest.approx(model.mean(), rel=1e-9)


def _model(params, scale, knots=KNOTS):
    model = sp.RoystonParmar.fit(
        np.exp(knots), knots=knots[[0, -1]], scale=scale
    )
    model.knots, model.params = knots, params
    return model


@pytest.mark.parametrize("slope", [0.02, 0.24, 0.26, 1.0, 3.0, 12.0])
@pytest.mark.parametrize("start", [-4.0, 0.0, 2.5])
def test_the_end_of_the_range_to_thirty_digits(slope, start):
    """What is left past the last knot, over the survival there, in units of
    the time there."""
    with mp.workdps(30):
        at, s = mp.mpf(start), mp.mpf(slope)
        h, a = mp.exp(at), 1 / s
        hazard = a * mp.gammainc(a, h) * mp.exp(h) * h**-a

        def beyond(z):
            return mp.erfc(z / mp.sqrt(2)) / 2

        normal = mp.exp(a * a / 2 - at * a) * beyond(at - a) / beyond(at) - 1
    for exact, scale in ((hazard, "hazard"), (normal, "normal")):
        if exact > 1e300:
            continue
        found = [_past(start, slope, scale, rule, 0.0) for rule in _HALF_LINE]
        assert found[0] == pytest.approx(float(exact), rel=1e-12)
    if slope > 1:
        # (1 + o) / (1 + o u**s) over u from 1 on
        found = [_past(start, slope, "odds", rule, 0.0) for rule in _HALF_LINE]
        with mp.workdps(30):
            exact = mp.quad(
                lambda y: (1 + h) / (1 + h * mp.exp(s * y)) * mp.exp(y),
                [0, 0.5, 1, 3, 10, 30, 100],
            )
        assert found[0] == pytest.approx(float(exact), rel=1e-12)


@pytest.mark.parametrize("scale", ["hazard", "normal"])
@pytest.mark.parametrize("low", [2.0, 6.55, 7.5])
@pytest.mark.parametrize("slope", [0.0005, 0.05, 0.2, 0.3, 1.0])
@pytest.mark.parametrize("age", [16.0, 1e3, 1e17])
def test_an_age_past_the_last_knot(scale, low, slope, age):
    """Where the hazard so far leaves a survival below the least double, or
    what follows is past the largest."""
    # (a line all along, so that the spline there is the same line)
    line = np.array([low - slope * KNOTS[-1], slope])
    found = life_left(line, KNOTS[[0, -1]], scale, age)
    with mp.workdps(60):
        a = 1 / mp.mpf(slope)
        at = mp.mpf(line[0]) + mp.mpf(slope) * mp.log(age)
        if scale == "hazard":
            h = mp.exp(at)
            exact = age * a * mp.gammainc(a, h) * mp.exp(h) * h**-a
        else:

            def beyond(z):
                return mp.erfc(z / mp.sqrt(2)) / 2

            exact = mp.exp(a * a / 2 - at * a) * beyond(at - a) / beyond(at)
            exact = age * (exact - 1)
    if found is None:
        # (left to the adaptive integral: not that of a small slope)
        assert slope > 0.25
    elif exact > mp.mpf("1.7976931348623157e308"):
        assert found == np.inf
    else:
        assert found == pytest.approx(float(exact), rel=1e-10)


@pytest.mark.parametrize("hazard, past", [(740.0, 5e-4), (800.0, 2e-4)])
def test_a_tail_past_the_largest_double(hazard, past):
    """Survivals of exp(-740) and exp(-800) at the last knot, past which the
    hazard all but stops rising: what is left is next to nothing after the
    one, and of the order of 1e1810 after the other, whose survival there is
    no double."""
    knots = np.log([1.0, 4.0, 16.0])
    basis, slope = royston_parmar.rcs_basis, royston_parmar.rcs_deriv
    rows = np.vstack([basis(knots[[0, 2]], knots), slope(knots[2:], knots)])
    params = np.linalg.solve(rows, [-1.0, np.log(hazard), past])
    found = life_left(params, knots, "hazard", 0.0)
    a = 1 / mp.mpf(past)
    tail = 16 * a * mp.gammainc(a, hazard) * mp.mpf(hazard) ** -a
    if hazard == 800:
        assert tail > 1e308 and found == np.inf
        return
    model = _model(params, "hazard", knots)
    t = np.linspace(0, 16, 400001)
    before = np.trapezoid(model.sf(t), t)
    assert found == pytest.approx(before + float(tail), rel=1e-8)


def test_far_past_the_last_knot_of_many():
    """There the cubics are the small difference of large numbers, and the
    line they come to is not."""
    x = sp.Weibull.random(200, 10, 3, random_state=1)
    model = sp.RoystonParmar.fit(x, df=5)
    knots, params = model.knots, np.asarray(model.params)
    end = knots[-1:]
    at = float((royston_parmar.rcs_basis(end, knots) @ params)[0])
    slope = float((royston_parmar.rcs_deriv(end, knots) @ params)[0])
    # (so great a hazard that the life left is 1 over it, to its own size)
    h = np.exp(at + slope * (np.log(1e6) - end[0]))
    assert model.mrl(1e6) == pytest.approx(1e6 / (slope * h), rel=1e-6)


@pytest.mark.parametrize("past", [0.0, -1e-3, -2.0])
@pytest.mark.parametrize("scale", royston_parmar.SCALES)
def test_a_survival_that_does_not_fall_to_0(scale, past):
    """Its mean is infinite, which the adaptive integral took up to 17 s to
    see."""
    params = _spline(-3.0, 1.5, -1.2, past)
    if past == 0:
        # (exactly: the slope from the solved coefficients is rounded)
        params = np.array([-3.0, 0.0, 0.0, 0.0])
    for age in (0.7, 30.0):
        assert life_left(params, KNOTS, scale, age) == np.inf


def test_what_is_left_to_the_adaptive_integral():
    # A survival that starts at 0 and rises
    assert (
        life_left(_spline(0.0, -1.0, -1.0, 2.0), KNOTS, "hazard", 0.0) is None
    )
    # A fall too steep for the places between the knots
    steep = _spline(-300.0, 1.0, 300.0, 400.0)
    assert life_left(steep, KNOTS, "hazard", 1.0) is None
    # No survival left at the age, and coefficients that are no numbers
    far = life_left(_spline(-3.0, 1.5, 900.0, 2.0), KNOTS, "hazard", 12.0)
    assert far is None
    assert life_left(np.full(4, np.nan), KNOTS, "hazard", 1.0) is None


def test_the_likelihood_ratio_bounds_do_not_change(monkeypatch):
    x = sp.Weibull.random(40, 10, 1.7, random_state=3)
    ask = {"method": "lr", "alpha_ci": 0.1}

    def bounds():
        model = sp.RoystonParmar.fit(np.minimum(x, 14), (x > 14) * 1, df=2)
        return np.append(model.mrl_cb([8.0], **ask), model.mean_cb(**ask))

    found = bounds()
    monkeypatch.setattr(royston_parmar, "life_left", lambda *args: None)
    assert found == pytest.approx(bounds(), rel=1e-7)


def test_the_places_are_worked_out_once():
    _royston_life._places.cache_clear()
    for params in SPLINES.values():
        life_left(params, KNOTS, "hazard", 6.0)
    assert _royston_life._places.cache_info().misses == 1
