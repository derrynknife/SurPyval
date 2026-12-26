"""The cover of ``covering_proof``."""

import numpy as np
import pytest

from surpyval.tests.utils.test_covering_laws import rows
from surpyval.utils.covering_laws import LAWS
from surpyval.utils.covering_proof import (
    _far,
    _positive,
    _Search,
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
