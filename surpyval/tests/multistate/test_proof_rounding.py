"""Chances that are small beside 1, gaps that differ in the last place, and
many units: where rounding must not pass for a proof."""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest

from surpyval import PanelMultiState
from surpyval.multistate import _illness_proof as illness
from surpyval.multistate import _two_way_proof as two_way
from surpyval.multistate import _unknown_times_proof as unknown

BACK = [("a", "b"), ("b", "a")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _long_gap():
    zero = np.zeros(2)
    return illness.Seen(
        np.array([1.0, 200.0]),
        np.array([40.0, 0]),
        np.array([40.0, 1]),
        np.array([40.0, 0]),
        zero,
        np.array([40.0, 0]),
        np.array([60.0, 0]),
        zero,
    )


def test_a_unit_found_ill_after_a_long_gap_is_no_proof_of_a_worse_fit():
    """The chance is far below the last place of 1."""
    from scipy.optimize import minimize

    d = _long_gap()

    def lower(u):
        lam, mu = np.exp(u[:2])
        return -illness.log_likelihood(d, lam, mu, 1 / (1 + np.exp(-u[2])))

    best = minimize(
        lower,
        [0.0, 0.0, 0.0],
        method="Nelder-Mead",
        options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000),
    )
    lam, mu = np.exp(best.x[:2])
    p = 1 / (1 + np.exp(-best.x[2]))
    worse = lower([np.log(1.05 * lam), best.x[1], best.x[2]]) - best.fun
    assert worse > 0.01
    assert illness.shortfall(d, 1.05 * lam, mu, p) is None


def test_the_corners_of_small_chances():
    """Found ill, and found dead by way of the illness alone, where both are
    beyond the digits of 1."""
    for t, lo, hi, kind in (
        (200.0, [0.5, 0.5, 0.4], [0.6, 0.6, 0.6], 2),
        (1.0, [1e-9, 1e-9, 1.0], [1.1e-9, 1.1e-9, 1.0], 3),
    ):
        n = [np.zeros(1) for _ in range(7)]
        n[kind - 1] = np.ones(1)
        d = illness.Seen(np.array([t]), *n)
        lo, hi = np.array(lo), np.array(hi)
        top = illness._at_corners(d, lo[None], hi[None])[0]
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        middle = illness._at_middle(d, c[None], r[None])[0][0]
        lam, mu, p = c
        if kind == 2:
            true = math.log(p * lam * t) - lam * t  # (the two rates equal)
        else:
            y = lam * t  # 1 - exp(-y) (1 + y), by its series
            true = math.log(y**2 / 2 - y**3 / 3)
        assert top >= true
        assert middle >= true


def test_gaps_that_differ_in_the_last_place_are_of_one_length():
    said = []
    for x in ([0.1, 0.2, 0.2, 0.3, 0.0, 1.0], [1.0, 2, 2, 3, 0, 10]):
        times, s, i = [], [], []
        k = 0
        for (a, b), pair, n in (
            (x[0:2], "ab", 3),
            (x[2:4], "ba", 3),
            (x[2:4], "aa", 2),
            (x[0:2], "bb", 2),
            (x[4:6], "aa", 1),
            (x[4:6], "bb", 1),
        ):
            for _ in range(n):
                times += [a, b]
                s += list(pair)
                i += [k, k]
                k += 1
        from surpyval.multistate.panel import _check_panel, _transition_matrix

        tm = _transition_matrix(BACK)
        data = _check_panel(times, s, i, None, None, tm, None, None, None)
        gaps = two_way.gaps_of(data)
        assert gaps.t.size == 2
        said.append(two_way.has_maximum(gaps))
    assert said[0] is said[1]


@pytest.mark.parametrize("a", [1e-6, 9e-5, 2e-4, 9.9e-4, 1.1e-3, 0.02])
def test_the_chance_of_being_found_ill_to_the_last_places(a):
    """Against the series of (1 - exp(-a)) / a in fractions."""
    y = Fraction(a)
    term, whole = Fraction(1), Fraction(0)
    for k in range(1, 25):
        whole += term
        term = -term * y / (k + 1)
    one = np.ones((1, 1))
    g, _ = illness._moments(a * one, 0.0 * one, one)
    assert float(g[0, 0]) == pytest.approx(float(whole), rel=4e-15, abs=0)
    value, _ = unknown._cut_off(np.array([a]), np.ones(1))
    assert float(value[0]) == pytest.approx(
        math.log(float(whole)), rel=0, abs=4e-15
    )


def test_what_the_two_likelihoods_differ_by_is_in_the_gap():
    x = [0.0, 1, 0, 1, 0, 2, 0, 3]
    s = ["a", "b", "a", "a", "b", "b", "b", "a"]
    model = PanelMultiState.fit(x, s, np.repeat(range(4), 2), transitions=BACK)
    rates = np.ravel(model.params)
    level = -float(model.neg_ll())
    near = two_way.gap_of(model._data, rates, level)
    off = two_way.gap_of(model._data, rates, level - 5e-8)
    assert off == pytest.approx(near + 5e-8, abs=1e-9)
