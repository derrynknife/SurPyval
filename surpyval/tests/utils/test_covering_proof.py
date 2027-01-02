"""The cover of ``covering_proof``."""

from fractions import Fraction

import numpy as np
import pytest

from surpyval.tests.utils.test_covering_laws import rows
from surpyval.utils.covering_laws import LAWS
from surpyval.utils.covering_proof import (
    _climb,
    _far,
    _found,
    _out_of_rounding,
    _positive,
    _Search,
    _zones,
    cover,
)


def in_a_flat_cell(store, ids, points):
    """Which ``points`` are in a cell, in fractions: its directions are kept
    as such, and it is flat to the last place in rounded numbers."""
    size = len(ids)
    rows = [
        [*(store.ways[i] if i in store.ways else store.at[i].tolist())]
        + [int(store.fin[i])]
        for i in ids.tolist()
    ]
    # the inverse of the matrix with these columns, by elimination
    left = [
        [Fraction(rows[j][i]) for j in range(size)]
        + [Fraction(int(i == j)) for j in range(size)]
        for i in range(size)
    ]
    for j in range(size):
        # (there is a pivot: no cell is flat, only nearly so)
        k = next(i for i in range(j, size) if left[i][j])
        left[j], left[k] = left[k], left[j]
        left[j] = [x / left[j][j] for x in left[j]]
        for i in range(size):
            if i != j and left[i][j]:
                times = left[i][j]
                left[i] = [x - times * y for x, y in zip(left[i], left[j])]
    inverse = [row[size:] for row in left]
    out = []
    for point in points.tolist():
        full = [*map(Fraction, point), Fraction(1)]
        out.append(
            all(sum(x * y for x, y in zip(row, full)) >= 0 for row in inverse)
        )
    return np.array(out)


@pytest.mark.parametrize("covariates", [0, 1, 2])
def test_every_point_is_in_one_cell(covariates):
    # of the first cells, and still after all have been cut four times
    law, rng = rows(1, "logit", "late", covariates=max(covariates, 1))
    if not covariates:
        law = LAWS["logit"](
            np.ones((8, 1)), law.l[:8], law.s[:8], law.e[:8], law.r[:8], law.n
        )
    start = np.r_[np.zeros(covariates + 1), 3.0]
    search = _Search(law, start, True, 10**6, None)
    cells, d = search.start(), covariates + 2
    points = rng.normal(size=(300, d)) * rng.choice([1, 10, 1e4], (300, 1))
    points[:, -1] = np.abs(points[:, -1])
    for turn in range(5):
        corners = np.concatenate(
            [search.cells.at[cells], search.cells.fin[cells][..., None]], -1
        )
        inside = np.zeros(300, dtype=int)
        for ids, cell in zip(cells, corners):
            size = np.linalg.norm(cell, axis=1)
            cell = cell / size[:, None]
            if np.linalg.svd(cell, compute_uv=False)[-1] < 1e-9:
                # a cell between directions that all but coincide
                inside += in_a_flat_cell(search.cells, ids, points)
                continue
            full = np.c_[points, np.ones(300)].T
            weight = np.linalg.solve(cell.T, full)
            inside += (weight > -1e-9 * np.abs(weight).max(0)).all(0)
        # (a point on a side of two cells is in both)
        assert np.all(inside >= 1) and np.mean(inside == 1) > 0.98
        with np.errstate(all="ignore"):
            best, look = search.settle(cells)
            cells = search.cut(look, best)
        search.turn += 1


@pytest.mark.parametrize("law", ["logit", "cloglog", "probit"])
@pytest.mark.parametrize("kind", ["late", "ends", "both"])
def test_the_top_is_found_and_proven(law, kind):
    M, rng = rows(7, law, kind, units=14)
    found = cover(M, [0.0, 0.0, 1.0], most=30_000)
    assert found.proven and not found.none
    assert found.gap <= 1e-6
    # no point of many, near it or far, is above
    scale = np.exp(4 * rng.normal(size=(20_000, 1)) - 2)
    points = found.at + scale * rng.normal(size=(20_000, 3)) * (
        1 + np.abs(found.at)
    )
    points[:, -1] = np.abs(points[:, -1])
    with np.errstate(all="ignore"):
        value = M.value(points) - M.noise(points)
    assert np.nanmax(value) <= found.value + found.gap


def test_work_that_runs_out_proves_nothing():
    M, _ = rows(7, "logit", "both", units=14)
    found = cover(M, [0.0, 0.0, 1.0], most=100)
    assert not found.proven and not found.none and found.gap is None


def test_positive_for_every_slope():
    x = np.array([[0.0], [1.0], [2.0]])
    # 1 - c e^a + e^2a is above 0 for every a exactly when c < 2
    assert _positive(np.array([1.0, -1.999, 1.0]), x)
    assert not _positive(np.array([1.0, -2.001, 1.0]), x)
    # the last leads as a grows
    assert not _positive(np.array([5.0, 5.0, -1e-3]), x)
    assert _positive(np.array([1.0, 1.0, 1.0]), x)


def test_far_is_told_from_near():
    M, _ = rows(7, "logit", "both", units=14)
    found = cover(M, [0.0, 0.0, 1.0], most=30_000)
    assert not _far(M, found.at, True)
    out = found.at + 200 * np.array([1.0, 0.0, 0.0])
    assert _far(M, out, True)


INF = np.inf
#: Rows by themselves [l, s, e, r], with a best answer under each law.
ONE_SAMPLE = {
    # two watched from the start, one from 0.4: the cells that go on for
    # ever in b are where the bounds once gave way
    "failures": [
        (-INF, 0.152, 0.152, INF),
        (-INF, 0.287, 0.287, INF),
        (0.4, 0.967, 0.967, INF),
    ],
    "any": [
        (-INF, 0.2, 0.2, INF),
        (-INF, 0.6, 0.6, INF),
        (0.0, 0.3, 0.3, 0.9),
        (-INF, -INF, 0.5, 1.0),
        (0.1, 0.4, INF, INF),
        (0.2, 0.5, 0.7, 0.8),
    ],
}


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("kind", ONE_SAMPLE)
def test_no_cell_with_the_best_point_has_a_slope_nowhere_0(law, kind):
    ages = np.array(ONE_SAMPLE[kind]).T
    size = ages.shape[1]
    M = LAWS[law](np.ones((size, 1)), *ages, np.ones(size))
    best = cover(M, [0.0, 2.0])
    assert best.proven
    with np.errstate(all="ignore"):
        search = _Search(M, best.at, True, 4000, None, True)
    store = search.cells
    for eps in (0.01, 0.05, 0.2):
        for way in ((0, 1), (1, 3), (-1, 3), (1, 0), (-1, 0)):
            below = best.at - eps * np.array(way) / 3
            # (the best point is beyond the middle of the two, on the way)
            aside = [0, eps] if way[1] == 0 else [eps, 0]
            if min(below[1] - aside[1], below[1]) <= 0:
                continue
            corners = [
                store.point(below - aside),
                store.point(below + aside),
                store.way((Fraction(way[0]), Fraction(way[1]))),
            ]
            with np.errstate(all="ignore"):
                _, look = search.settle(np.array([corners]))
                assert not search._level(look, np.ones(1, dtype=bool))[0]


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("kind", ONE_SAMPLE)
def test_the_slopes_on_cells_that_go_on_for_ever(law, kind):
    # each bound is a number or infinite, and the slopes are between them
    ages = np.array(ONE_SAMPLE[kind]).T
    size = ages.shape[1]
    M = LAWS[law](np.ones((size, 1)), *ages, np.ones(size))
    rng = np.random.default_rng([4, 40])
    low = np.repeat(rng.normal(size=(60, 1)) * 3, len(M.n), 1)
    high = np.where(np.arange(60)[:, None] % 3, low + 1, INF)
    b0 = np.where(np.arange(60) % 4, np.exp(rng.normal(size=60)), 0.0)
    b1 = np.where(np.arange(60) % 2, INF, b0 + 1)
    with np.errstate(all="ignore"):
        ends = M.slope_ranges(low, high, b0, b1)
        assert not np.isnan(ends).any()
        for _ in range(40):
            up, more = np.exp(2 * rng.normal(size=(2, 60, 1)))
            mu = np.where(np.isinf(high), low + up, low + up / (1 + up))
            b = b0[:, None] + np.where(
                np.isinf(b1[:, None]), more, more / (1 + more)
            )
            slopes = M.slopes(mu, b)
            for x, least, most in zip(slopes, ends[::2], ends[1::2]):
                lost = 1e-9 * (1 + np.abs(x))
                known = np.isfinite(x)
                assert np.all((x >= least - lost)[known])
                assert np.all((x <= most + lost)[known])


def test_a_group_that_all_but_stands_still_is_not_taken_to():
    # covariates that are equal but for rounding: a direction that moves one
    # and not the other moves it by next to nothing, and moves it
    law, _ = rows(1, "logit", "late")
    X = np.c_[np.ones(8), np.where(np.arange(8) % 2, 0.3, 0.1 + 0.2)]
    law = LAWS["logit"](X, law.l, law.s, law.e, law.r, law.n)
    for zone in _zones(law, np.array([30.0, -100.0, 2.0]), None):
        exact = [Fraction(x) for x in law.G[:, 1].tolist()]
        assert exact[0] != exact[1]
        assert np.all(zone.side != 0) or np.sum(zone.side == 0) == 1


def test_a_point_without_a_second_derivative_is_no_error():
    inf, y = np.inf, np.array([0.176, 0.679, 0.761])
    law = LAWS["cloglog"](
        np.ones((3, 1)),
        np.array([0.075, -inf, -inf]),
        y,
        np.array([inf, inf, 0.761]),
        np.full(3, inf),
        np.ones(3),
    )
    assert not cover(law, [0.0, 2.0], True, 500).proven


def test_a_second_derivative_without_eigenvalues_is_no_error():
    z = np.array([2.0, 1.0, 2.0, 2.0, 2.0, 2.0])
    law = LAWS["cloglog"](
        np.c_[np.ones(6), z],
        np.array([0.28, 0, 0.24, 0.11, 0.23, 0.31]),
        np.array([0.38, 0, 0.41, 0.39, 0.36, 0.91]),
        np.array([0.38, 0.13, 0.46, 0.39, 0.36, 0.91]),
        np.array([INF, 0.43, 0.46, INF, 0.36, INF]),
        np.array([1.0, 1, 1, 1, 1, 2]),
    )
    assert not cover(law, [0.0, 0.0, 2.0], True, 4000).proven


def test_a_climb_does_not_go_where_rounding_hides_the_value():
    # far out the sums lose every digit, and can come out as high as one
    # likes: a step of the search once ended there, on one kind of processor
    law, _ = rows(1, "logit", "both")
    top, value = _climb(law, np.array([0.0, 0.0, 1.0]), True)
    asked = []

    class Tempting(type(law)):
        def value(self, at):
            far = np.abs(np.atleast_2d(at)[:, :-1]).max(1) > 1e6
            asked.append(far.any())
            return np.where(far, 1e3, super().value(at))

    law.__class__ = Tempting
    for start in ([0.0, 0.0, 1.0], [5.0, -40.0, 0.1], [-300.0, 200.0, 5.0]):
        with np.errstate(all="ignore"):
            at, there = _climb(law, np.array(start), True)
        assert there < value + 1e-6 and np.abs(at).max() < 1e6
    # and it is not taken for higher where only rounding makes it so
    first = float(law.value(top)[0])
    out = np.array([1e53, 1e53, 1.0])
    assert law.value(out)[0] > first
    assert not _found(law, out, first, None, 0).higher


def test_a_search_that_rounding_hides_to_the_end_proves_nothing():
    """A likelihood as high at every point on the way in, with as much of it
    lost to rounding: the steps in end, and nothing is said."""

    class Hidden:
        looks = 0

        def __init__(self, law):
            self.law = law

        def __getattr__(self, name):
            return getattr(self.law, name)

        def value(self, at):
            return np.zeros(np.atleast_2d(at).shape[0])

        def noise(self, at):
            type(self).looks += 1
            return np.ones(np.atleast_2d(at).shape[0])

    law, _ = rows(3, "logit", "late")
    hidden = Hidden(law)
    assert _out_of_rounding(hidden, np.array([1e9, -1e9, 1.0])) is None
    assert 300 < Hidden.looks < 400
    size = law.G.shape[1]
    found = cover(hidden, np.r_[np.full(size, 1e9), 1e-3])
    assert not found.proven and not found.none and found.gap is None
