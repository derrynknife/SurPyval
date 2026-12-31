"""The best probability plot: whether there is one, and the proof that a fit
is it (``fitters.plot_proof``).

The ceilings are compared with random offsets, and the answers with the
correlation on a dense grid of offsets, worked out by itself. Seeds were
fixed before the first run.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters import plot_proof
from surpyval.univariate.parametric.fitters.plot_proof import (
    above_the_least,
    straightest,
)

FAMILIES = ["Weibull", "LogNormal", "LogLogistic"]
LIMITS = {
    "Weibull": sp.Gumbel,
    "LogNormal": sp.Normal,
    "LogLogistic": sp.Logistic,
}


def _points(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 12))
    x = np.sort(rng.weibull(rng.choice([1.0, 8.0]), n)) * 10 + 5
    return x, np.sort(rng.normal(0, 1, n))


def _correlation(x, y, gamma):
    """That of ``log(x - gamma)`` and ``y``, for a column of offsets below
    the ages, from the distances to the middle one."""
    x, y = np.asarray(x), np.asarray(y)
    middle = x[x.size // 2]
    far = middle - np.asarray(gamma)[:, None]
    logs = np.log1p((x - middle) / far)
    logs = logs - logs.mean(axis=1, keepdims=True)
    y = y - y.mean()
    return logs @ y / np.sqrt(np.sum(logs**2, axis=1) * (y @ y))


def _grid(x):
    wide = np.ptp(x)
    return x[0] - wide * np.geomspace(1e-9, 1e4, 60_001)


@pytest.mark.parametrize("seed", range(40))
def test_the_straightest_against_a_grid(seed):
    x, y = _points(seed)
    values = _correlation(x, y, _grid(x))
    start = float(x[0] - np.ptp(x))
    found = straightest(sp.Weibull, x, y, start)
    limit = np.corrcoef(x, y)[0, 1]
    if found.exists:
        best = start if found.better is None else found.better
        here = _correlation(x, y, [best])[0]
        assert here > limit
        assert values.max() <= here + 1.1e-7
        again = straightest(sp.Weibull, x, y, best)
        assert again.better is None
        assert again.short_by <= 1.1e-7
    else:
        assert found.exists is False
        assert values.max() <= limit + 1e-9
        # It falls all the way from the limit
        near = _correlation(x, y, x[0] - np.ptp(x) * np.array([1e2, 1e3]))
        assert near[0] < near[1] < limit


def test_both_answers_are_met():
    found = [straightest(sp.Weibull, *_points(k), 0.0) for k in range(40)]
    assert {v.exists for v in found} == {True, False}


def test_a_ceiling_is_above_the_offsets_of_its_piece():
    rng = np.random.default_rng(4)
    for seed in range(20):
        x, y = _points(100 + seed)
        paper = plot_proof._Paper(x, y, np.inf)
        ends = np.sort(rng.random((60, 2)) ** rng.integers(1, 9, (60, 1)))
        f, e = ends.T
        e[:6], f[6:12] = 1.0, 0.0
        top = paper.ceilings(e, f)
        for share in (0.0, 1e-6, 0.1, 0.5, 0.9, 1.0 - 1e-9):
            inner = e + share * (f - e)
            assert np.all(paper.at(inner) <= top + 1e-12)


@pytest.mark.parametrize(
    "x, y, e, f",
    [
        ([0, 8e-25, 1, 2], [0, 0, 0.2, 0.2], 5e-17, 5e-24),
        ([0, 2e-25, 5e-18, 1, 2], [-0.8, -0.8, -0.4, -0.1, 0.2], 4e-17, 1e-24),
    ],
)
def test_a_ceiling_next_to_the_first_age(x, y, e, f):
    # Here 1 - e and 1 - f are the same float. The length of the piece was
    # their difference, 0, and the ceiling was below offsets of the piece
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    paper = plot_proof._Paper(x, y, np.inf)
    top = paper.ceilings(np.array([e]), np.array([f]))[0]
    assert np.all(paper.at(np.geomspace(e, f, 500)) <= top + 1e-12)
    found = straightest(sp.Weibull, x, y, -1.0)
    own = _correlation(x, y, [-1.0])[0]
    every = np.r_[
        np.linspace(0.999, 0.01, 500), np.geomspace(0.01, 1e-60, 3000)
    ]
    assert paper.at(every).max() <= own + found.short_by + 1e-12


@pytest.mark.parametrize("x", [[0, 1e-8, 1], [1, 1.00000001, 2]])
@pytest.mark.parametrize("name", FAMILIES)
def test_the_offset_is_never_the_first_age(name, x):
    # Rounding put the best offset, closer to the first failure than a float
    # can tell from it, at that failure itself
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, name).fit(x, how="MPP", offset=True)
    assert model.gamma < x[0]
    assert np.all(np.isfinite(model.params))
    assert model.maximum_exists


def test_the_scale_of_the_offsets_is_the_offsets():
    x, y = _points(9)
    paper = plot_proof._Paper(x, y, np.inf)
    gamma = x[0] - np.array([0.01, 1.0, 30.0])
    e = (x[0] - gamma) / (paper.over.middle - gamma)
    assert paper.at(e) == pytest.approx(_correlation(x, y, gamma), rel=1e-12)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("rr", ["x", "y"])
def test_a_fit_is_proven_or_says_that_there_is_no_best(name, rr):
    dist, met = getattr(sp, name), set()
    for seed in range(14):
        rng = np.random.default_rng(300 + seed)
        n = int(rng.integers(4, 30))
        x = 5 + 10 * rng.weibull([1.0, 9.0][seed % 2], n)
        c = (rng.random(n) < 0.2).astype(int)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = dist.fit(x, c=c, how="MPP", offset=True, rr=rr)
        said = [str(w.message) for w in caught]
        if model.maximum_exists is False:
            assert len(said) == 1
            assert "No best probability plot was found" in said[0]
            assert LIMITS[name].name in said[0]
        else:
            assert said == []
            assert model._proof.gap <= 1.1e-7
        met.add(model.maximum_exists is False)
    assert met == {True, False}


def test_a_start_read_off_a_plot_says_nothing():
    x = [10, 14, 16, 17, 17.5, 18]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.Weibull.fit(x, how="MSE")
        with sp.univariate.parametric.fitters.mpp.starting_point():
            sp.Weibull.fit(x, how="MPP", offset=True)


def test_an_earlier_unit_found_failed_holds_the_offset():
    x, y = np.array([5.0, 6.0, 8.0, 12.0, 20.0]), np.arange(5.0)
    free = straightest(sp.Weibull, x, y, 3.0)
    assert free.exists
    best = 3.0 if free.better is None else free.better
    held = straightest(sp.Weibull, x, y, 0.5, cap=1.0)
    # The best offset is past the cap, where the plot is straightest at it:
    # nothing is claimed
    assert best > 1.0
    assert held.exists is None


def test_a_cap_before_the_first_plotted_age():
    # Next to the end the two ends of a piece are the same floats, and the
    # ceiling came back as 1: nothing was settled, however short the piece
    y = np.arange(5.0)
    best = straightest(sp.Weibull, 5.0 + np.exp(y / 2.0), y, 5.0, cap=5.5)
    assert best.exists and best.short_by < 1e-7
    none = straightest(sp.Weibull, np.log1p(y), y, -9.0, cap=-0.1)
    assert none.exists is False
    x = [4.4, 5.3, 5.9, 7, 10.2, 10.7, 11.4, 14.5, 22]
    c = [0, 1, 1, 0, 1, 0, 1, 0, 0]
    model = sp.Weibull.fit(x, c=c, how="MPP", offset=True, heuristic="Modal")
    assert model.maximum_check().status == "proven"


def test_none_can_have_a_lower_peak():
    # The correlation falls from that of the ages themselves, and has a peak
    # nearer the first age all the same
    x = np.array([2.3, 2.5, 16.2, 18.0, 22.6, 23.9])
    y = sp.Weibull.mpp_y_transform((np.arange(1, 7) - 0.3) / 6.4)
    r = _correlation(x, y, x[0] - np.geomspace(1e5, 1e-3, 400))
    turns = np.diff(np.sign(np.diff(r)))
    assert np.any(turns < 0) and r.max() < np.corrcoef(x, y)[0, 1]
    assert straightest(sp.Weibull, x, y, 0.0).exists is False


def test_a_line_and_how_far_it_is_above_the_least():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=9), rng.normal(size=9)
    slope, level = np.polyfit(x, y, 1)
    least = np.sum((y - slope * x - level) ** 2)
    assert above_the_least(x, y, slope, level) < 1e-28
    squares = np.sum((y - 0.3 * x - 0.2) ** 2)
    assert above_the_least(x, y, 0.3, 0.2) == pytest.approx(squares - least)


def test_the_line_of_a_fit_is_the_least():
    x = [3.0, 5.0, 8.0, 13.0, 30.0]
    model = sp.Weibull.fit(x, how="MPP")
    alpha, beta = model.params
    hazard = np.cumsum(1.0 / np.arange(5, 0, -1))
    gap = above_the_least(
        np.log(x), np.log(hazard), beta, -beta * np.log(alpha)
    )
    assert gap < 1e-28
    assert model._proof.gap == 0.0


def test_what_it_is_not_known_for():
    x, y = _points(1)
    assert straightest(sp.Gamma, x, y, 0.0) is None
    assert straightest(sp.Weibull, x[:2], y[:2], 0.0).exists is None
    assert straightest(sp.Weibull, x, y[::-1], 0.0).exists is None


@pytest.mark.parametrize("name", ["LogNormal", "LogLogistic"])
def test_the_ceiling_of_a_piece_by_its_formula(name):
    # cos(angle - arcsin(|R| / l)), with |R| a plain length: about its mean R
    # is shorter, and the ceiling would be too low
    x = np.array([2.3, 3.8, 9.0, 38.5, 74.7])
    y = getattr(sp, name).mpp_y_transform((np.arange(1, 6) - 0.3) / 5.4)
    paper = plot_proof._Paper(x, y, np.inf)
    m = paper.over.middle
    k = np.linspace(0, 1, 200001)[:, None]
    for e, f in ((1.0, 0.8), (0.5, 0.4), (0.2, 0.15)):
        s, t = ((1 - v) / (m - x[0]) for v in (e, f))

        def curve(s):
            return np.log1p(s * (x - m)) / s if s > 0 else x - m

        def slope(s):
            d = x - m
            if s == 0:
                return -0.5 * d * d
            return d / (s * (1 + s * d)) - np.log1p(s * d) / s**2

        start, move = curve(s), curve(t) - curve(s)
        R = 0.25 * (t - s) * np.abs(slope(t) - slope(s))
        line = start - start.mean() + k * (move - move.mean())
        sizes = np.linalg.norm(line, axis=1)
        v = (y - y.mean()) / np.linalg.norm(y - y.mean())
        angle = np.arccos(np.max(line @ v / sizes))
        turn = np.arcsin(np.linalg.norm(R) / sizes.min())
        want = np.cos(max(angle - turn, 0.0))
        found = paper.ceilings(np.array([e]), np.array([f]))[0]
        assert found == pytest.approx(want, abs=1e-9)
        assert np.linalg.norm(R - R.mean()) < 0.99 * np.linalg.norm(R)


def test_a_fit_takes_a_straighter_plot_that_its_search_had_missed():
    # The search stopped at an offset of 9718.5, with a correlation of 0.34
    x = [10002.1, 10000.1, 10002.7, 10000.6, 10000.9, 10000.7, 10001.3]
    x += [10000.4, 10000.8, 10000.2, 10001.1, 10000.8, 10002.4, 10000.5]
    x += [10001.4, 10001.0, 10001.0, 10000.7, 10001.0, 10000.7, 10000.8]
    x += [10000.3, 30008.1]
    model = sp.Weibull.fit(x, how="MPP", offset=True)
    assert model.gamma == pytest.approx(10000.09995, abs=1e-4)
    assert model.maximum_check().status == "proven"
