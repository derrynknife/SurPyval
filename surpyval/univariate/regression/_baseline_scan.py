r"""One more start for a proportional hazards regression whose covariates are
far from 0: the best of a look over every baseline.

With a covariate coded 30 and 31 a coefficient of 0.1 multiplies the hazard
at ``Z = 0`` by 20, so the baseline there is far from the data, and the
likelihood is a ridge along which the baseline and the coefficients move
together over many powers of ten. A search goes along it a little at a time
and can stop at a lower peak: of 60 samples of 12 units each, 4 of a
LogLogistic's and 7 of a Logistic's did, by up to 1.09 in log-likelihood.

At given ``(a, b)``, ``v = a + b y`` (:mod:`._baseline_cover`), the best
coefficients are found by Newton's method, as the likelihood is concave in
them. So what is left is two numbers, looked at on a grid of their distance
from 0 and angle, and then closer by about its highest points. It is a search:
it proves nothing.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._baseline_cover import Problem

_Array = npt.NDArray

#: The grid: the log of the distance, and the log odds of the angle as a share
#: of a half turn.
_DISTANCE = np.arange(-3.0, 14.0, 0.5)
_ANGLE = np.arange(-14.0, 14.1, 0.7)
#: How many of its highest points are followed, and for how many rounds.
_FOLLOWED = 4
_ROUNDS = 30


def _points(q: _Array) -> _Array:
    """``(a, b)`` at each distance and angle."""
    angle = np.pi / (1.0 + np.exp(-q[:, 1]))
    return np.exp(q[:, :1]) * np.column_stack([np.cos(angle), np.sin(angle)])


def best_of_all(problem: Problem) -> "tuple[_Array, _Array, float] | None":
    """The highest point met: its ``(a, b)``, coefficients and
    log-likelihood; ``None`` where there is none."""
    R, F = np.meshgrid(_DISTANCE, _ANGLE, indexing="ij")
    grid = np.column_stack([R.ravel(), F.ravel()])
    with np.errstate(all="ignore"):
        parts = np.array_split(grid, 4)
        found = [problem.profile(_points(part))[0] for part in parts]
        value = np.concatenate(found).reshape(R.shape)
        wide = np.pad(value, 1, constant_values=-np.inf)
        peak = np.isfinite(value)
        rows, columns = value.shape
        for i in range(3):
            for j in range(3):
                peak &= value >= wide[i : i + rows, j : j + columns]
        at = np.flatnonzero(peak)
        if not at.size:
            return None
        at = at[np.argsort(-value.ravel()[at])][:_FOLLOWED]
        return _closer(problem, grid[at], value.ravel()[at])


def _closer(
    problem: Problem, q: _Array, here: _Array
) -> tuple[_Array, _Array, float]:
    """The highest point met from those at ``q``: a small grid about each,
    laid along its last step where that went to the grid's edge, and halved
    otherwise."""
    side = np.linspace(-1.0, 1.0, 5)
    small = np.array([[i, j] for i in side for j in side])
    count = np.arange(len(q))
    frame = np.tile(np.diag([0.5, 0.7]), (len(q), 1, 1))
    for _ in range(_ROUNDS):
        around = q[:, None] + np.einsum("gi,kij->kgj", small, frame)
        value = problem.profile(_points(around.reshape(-1, 2)))[0]
        value = value.reshape(len(q), -1)
        k = np.argmax(value, axis=1)
        rises = value[count, k] > here
        step = around[count, k] - q
        q = np.where(rises[:, None], around[count, k], q)
        here = np.maximum(here, value[count, k])
        along = rises & (np.max(np.abs(small[k]), axis=1) == 1.0)
        across = 0.5 * np.column_stack([-step[:, 1], step[:, 0]])
        turned = np.stack([1.5 * step, across], axis=1)
        frame = np.where(along[:, None, None], turned, 0.5 * frame)
    best = int(np.argmax(here))
    t = _points(q[best : best + 1])
    return t[0], problem.profile(t)[1][0], float(here[best])
