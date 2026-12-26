"""The cover of ``covering_proof``."""

from fractions import Fraction

import numpy as np
import pytest

from surpyval.tests.utils.test_covering_laws import rows
from surpyval.utils.covering_laws import LAWS
from surpyval.utils.covering_proof import (
    _far,
    _positive,
    _Search,
    _zones,
    cover,
)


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
        for cell in corners:
            size = np.linalg.norm(cell, axis=1)
            full = np.c_[points, np.ones(300)].T
            weight = np.linalg.solve((cell / size[:, None]).T, full)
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


def test_no_cell_with_the_best_point_has_a_slope_nowhere_0():
    # ages watched from the start and one from 0.4: the cells that go on for
    # ever in b next to the best answer, where the bounds once gave way
    inf, y = np.inf, np.array([0.152, 0.287, 0.967])
    entry = np.array([-inf, -inf, 0.4])
    law = LAWS["cloglog"](
        np.ones((3, 1)), entry, y, y, np.full(3, inf), np.ones(3)
    )
    best = cover(law, [0.0, 2.0])
    assert best.proven
    search = _Search(law, best.at, True, 4000, None, True)
    store = search.cells
    for eps in (0.01, 0.05, 0.2):
        for way in ((0, 1), (1, 3), (-1, 3)):
            below = best.at - eps * np.array([w / 3 for w in way])
            left, right = below - [eps, 0], below + [eps, 0]
            corners = [
                store.point(left),
                store.point(right),
                store.way((Fraction(way[0]), Fraction(way[1]))),
            ]
            with np.errstate(all="ignore"):
                _, look = search.settle(np.array([corners]))
                assert not search._level(look, np.ones(1, dtype=bool))[0]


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
