"""Slopes by differences, all their points worked out at once.

A search that takes its slopes by differences asks for the likelihood at
two points per parameter, all of them known before the first is worked
out. Where a family gives its likelihood at many parameter vectors as one
array calculation (``LikelihoodProblem.neg_ll_many``), they are asked for
together. The points, the values and the differences taken of them are
those of ``search.central_gradient`` and of SciPy's ``"3-point"``, to the
bit, so the search takes the same steps and ends at the same place.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

#: SciPy's relative step for ``"3-point"`` differences.
_THREE_POINT_STEP = np.finfo(float).eps ** (1 / 3)

#: The likelihoods SciPy's L-BFGS-B takes at most by default (``maxfun``),
#: those of its slopes by differences counted.
_MAXFUN = 15000


def central_gradient_at_once(
    many: Callable[[npt.NDArray], npt.NDArray],
    u: npt.NDArray,
    rel_step: float = 1e-6,
) -> npt.NDArray:
    """``search.central_gradient`` of a function that gives its values at
    many points together: ``many`` takes them a row each."""
    steps = [rel_step * max(1.0, abs(v)) for v in u]
    points = np.tile(np.asarray(u, dtype=float), (2 * len(steps), 1))
    for j, h in enumerate(steps):
        points[2 * j, j] += h
        points[2 * j + 1, j] -= h
    f = many(points)
    return np.array(
        [(f[2 * j] - f[2 * j + 1]) / (2 * h) for j, h in enumerate(steps)]
    )


def three_point_steps(
    x: npt.NDArray, bounds: list[tuple[Any, Any]] | None
) -> tuple[npt.NDArray, list[bool]]:
    """For each coordinate of ``x``, a row each: its value at the two
    points at which SciPy's ``minimize`` takes a ``"3-point"`` slope within
    ``bounds``; and whether both are to one side of it, one and two steps
    off, as where a bound is nearer than a step
    (``scipy.optimize._numdiff``)."""
    steps, one_sided = [], []
    for j, at in enumerate(np.asarray(x, dtype=float).tolist()):
        h = _THREE_POINT_STEP * max(1.0, abs(at))
        lower, upper = (None, None) if bounds is None else bounds[j]
        below = np.inf if lower is None else at - lower
        above = np.inf if upper is None else upper - at
        one = below < h or above < h
        if one:
            h = min(h, 0.5 * max(below, above))
            if h <= min(below, above):
                h, one = min(below, above), False
            elif above < below:
                h = -h
        steps.append((at + h, at + 2 * h) if one else (at - h, at + h))
        one_sided.append(one)
    return np.array(steps, dtype=float).reshape(-1, 2), one_sided


class SlopesAtOnce:
    """An objective and its ``"3-point"`` gradient for SciPy's L-BFGS-B,
    which asks for both at every point: the likelihoods of the two are
    worked out together, by ``values(x, steps)``, which gives the
    objective at ``x`` and at ``x`` with each coordinate in turn moved to
    each of its ``steps``."""

    def __init__(
        self,
        values: Callable[
            [npt.NDArray, npt.NDArray], tuple[float, npt.NDArray]
        ],
        bounds: list[tuple[Any, Any]] | None,
        size: int,
    ) -> None:
        self.values = values
        self.bounds = bounds
        #: SciPy's limit on the objectives, those of the slopes not counted
        self.maxfun = _MAXFUN // (2 * size + 1)
        self.at: bytes | None = None
        self.slopes = np.zeros(size)

    def objective(self, x: npt.NDArray) -> float:
        steps, one_sided = three_point_steps(x, self.bounds)
        value, near = self.values(x, steps)
        for j, one in enumerate(one_sided):
            first, second = near[j]
            if one:
                rise = -3.0 * value + 4 * first - second
                self.slopes[j] = rise / (steps[j, 1] - x[j])
            else:
                self.slopes[j] = (second - first) / (steps[j, 1] - steps[j, 0])
        self.at = np.asarray(x, dtype=float).tobytes()
        return value

    def gradient(self, x: npt.NDArray) -> npt.NDArray:
        if np.asarray(x, dtype=float).tobytes() != self.at:
            self.objective(x)
        return self.slopes.copy()
