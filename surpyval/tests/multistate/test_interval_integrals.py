"""The integrals over the unknown time of an interval-censored move, where a
hazard is steep.

Nodes spread over the whole interval missed a hazard that puts its moves in
a small part of it: the likelihood of one move was off by 3e-5 at a Weibull
shape of 17, by 5e-3 at 60, and a search went where it was off the most.
The references here are closed forms, and on the clock reset, where there
is none, scipy's adaptive quadrature told where the hazards are steep.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad

from surpyval import LogNormal, Weibull
from surpyval.multistate import TransitionMatrix
from surpyval.multistate._data import check_spells
from surpyval.multistate._interval import IntervalLikelihood

TM = TransitionMatrix([("well", "ill"), ("well", "dead"), ("ill", "dead")])


def _hazard(model, t, rows, rate):
    return model.hf(t) if rate else model.Hf(t)


def _likelihood(x, e, state, tl, clock, tm=TM):
    data = check_spells(
        x, e, state, tl=tl, i=[1] * len(x), transitions=tm, intervals=True
    )
    n = len(tm.transitions)
    return IntervalLikelihood(data, clock, _hazard, [0.0] * n)


#: What is seen of a unit found ill at 3 after being well at 1
AFTER = {
    "nothing": ([], [], [], []),
    "still ill": ([[4.0, 4.0]], [None], ["ill"], [3.0]),
    "died": ([[4.0, 4.0]], ["dead"], ["ill"], [3.0]),
    "found dead": ([[3.5, 4.0]], ["dead"], ["ill"], [3.0]),
}


@pytest.mark.parametrize("after", AFTER)
@pytest.mark.parametrize("shape", [0.1, 0.5, 1.0, 3.0, 17.5, 60.0, 400.0])
def test_one_shape_on_the_forward_clock_has_a_closed_form(shape, after):
    """Hazards of one shape are proportional: with ``s = (t / 2) ** shape``
    the cumulative hazards are ``a s``, ``b s`` and ``c s``, and the
    integral over the move is that of ``a exp(-(a + b - c) s)``."""
    a, b, c = 1.0, 0.25, 0.5

    def scale(k):
        return 2.0 * k ** (-1.0 / shape)

    models = [Weibull.from_params([scale(k), shape]) for k in (a, b, c)]
    x, e, state, tl = AFTER[after]
    lik = _likelihood(
        [[1.0, 3.0]] + x, ["ill"] + e, ["well"] + state, [0.0] + tl, "forward"
    )

    def s(t):
        return (t / 2.0) ** shape

    d = a + b - c
    known = np.log(a / d) - d * s(1.0) + np.log(-np.expm1(d * (s(1) - s(3))))
    # What follows, of a unit ill since the move at s: exp(c s) times
    if after == "nothing":
        known -= c * s(3.0)
    elif after == "found dead":
        known += -c * s(3.5) + np.log(-np.expm1(c * (s(3.5) - s(4.0))))
    else:
        known -= c * s(4.0)
        if after == "died":
            known += np.log(c * shape / 2.0) + (shape - 1.0) * np.log(2.0)
    if not np.isfinite(known):
        pytest.skip("the chance is below the smallest number")
    assert_allclose(-lik.neg_ll(models), known, rtol=1e-11)
    assert lik.checked(models)[1]


@pytest.mark.parametrize("after", ["nothing", "still ill", "died"])
@pytest.mark.parametrize("steep", [5.0, 40.0, 300.0])
@pytest.mark.parametrize("dist", ["Weibull", "LogNormal"])
def test_a_steep_hazard_of_the_time_in_a_state(dist, steep, after):
    """On the clock reset the time spent ill, about 1.6, is all but known:
    the unit fell ill that long before the end."""
    well, dead = Weibull.from_params([2.5, 1.4]), Weibull.from_params([6, 1.2])
    ill = (
        Weibull.from_params([1.6, steep])
        if dist == "Weibull"
        else LogNormal.from_params([np.log(1.6), 1.0 / steep])
    )
    x, e, state, tl = AFTER[after]
    lik = _likelihood(
        [[1.0, 3.0]] + x, ["ill"] + e, ["well"] + state, [0.0] + tl, "reset"
    )
    end = 3.0 if after == "nothing" else 4.0

    def f(u):
        left = np.exp(-well.Hf(u) - dead.Hf(u)) * well.hf(u)
        since = np.array([end - u])
        rate = ill.hf(since) if after == "died" else 1.0
        return float(np.ravel(left * ill.sf(since) * rate)[0])

    turn = end - 1.6
    near = turn + np.array([-8, -4, -2, -1, 0, 1, 2, 4, 8]) / steep
    ends = np.unique(np.clip(np.r_[1.0, near, 3.0], 1.0, 3.0))
    known = sum(
        quad(f, lo, hi, epsabs=0, epsrel=1e-12, limit=200)[0]
        for lo, hi in zip(ends[:-1], ends[1:])
    )
    models = [well, dead, ill]
    assert_allclose(np.exp(-lik.neg_ll(models)), known, rtol=1e-9)
    assert lik.checked(models)[1]


@pytest.mark.parametrize("shape", [0.3, 1.0, 17.5, 60.0, 900.0])
def test_one_path_is_a_difference_of_two_chances(shape):
    """No integral is left with one way out, into a state never left."""
    tm = TransitionMatrix([("up", "down")])
    lik = _likelihood([[2.0, 3.0]], ["down"], ["up"], [0.0], "forward", tm)
    H = (np.array([2.0, 3.0]) / 2.5) ** shape
    known = -H[0] + np.log(-np.expm1(H[0] - H[1]))
    model = Weibull.from_params([2.5, shape])
    assert_allclose(-lik.neg_ll([model]), known, rtol=1e-13)
    assert not lik.chains


def test_a_steepness_past_the_panels_is_said_not_to_be_resolved(monkeypatch):
    from surpyval.multistate import _interval

    lik = _likelihood([[1.0, 3.0]], ["ill"], ["well"], [0.0], "forward")
    models = [
        Weibull.from_params(p) for p in ([2.0, 400.0], [2.1, 390.0], [4, 1])
    ]
    assert lik.checked(models)[1]
    monkeypatch.setattr(_interval, "_PANELS", 4)
    lik = _likelihood([[1.0, 3.0]], ["ill"], ["well"], [0.0], "forward")
    assert not lik.checked(models)[1]


def test_an_interval_the_width_of_the_rounding_is_resolved():
    """The chance of leaving in it is a difference of two all but equal
    numbers, right to fewer digits than the integral."""
    for end in 1000.0 + np.array([1e-3, 1e-6, 1e-9]):
        width = end - 1000.0
        lik = _likelihood(
            [[1000.0, end], [1500.0, 1500.0]],
            ["ill", "dead"],
            ["well", "ill"],
            [0.0, 1000.0],
            "reset",
        )
        models = [
            Weibull.from_params(p)
            for p in ([1500, 2.0], [3000, 1.5], [800, 2])
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            value = -lik.neg_ll(models)
        assert lik.checked(models)[1]
        # (all but the same as the density at the middle, times the width)
        middle = 0.5 * width
        well, dead, ill = (
            [float(np.ravel(f(t))[0]) for f in (m.Hf, m.hf)]
            for m, t in zip(
                models, (1000.0 + middle, 1000.0 + middle, 500.0 - middle)
            )
        )
        known = np.log(width * well[1] * ill[1]) - well[0] - dead[0] - ill[0]
        assert_allclose(value, known, atol=1e-10)
