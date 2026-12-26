r"""The proof that a gamma process fit is the maximum where some increments
were recorded as 0 (censored at the ``resolution``), without stress.

An increment ``y > 0`` over a step ``t`` adds ``log Gamma(k) - k log beta -
(k - 1) log y + beta y`` to the negative log-likelihood, ``k = alpha t``, and
one of 0 adds ``log Gamma(k) - k log beta - J``, with

.. math::
    J(\alpha, \beta) = \log \int_0^\delta e^{(\alpha t - 1) \log u
    - \beta u} du .

``log Gamma(k) - k log beta`` is the log of an integral of the same kind (over
all ``u``), and the log of an integral of exponentials of linear functions is
convex. So in ``(alpha, beta)`` the negative log-likelihood is a convex
function ``C`` less another, the sum of the ``J``. On a triangle ``C`` lies
above its tangent at the centre, and ``-J``, concave, above the plane through
its corners: the least of the two together is at a corner.

*Far away.* The increments above 0 alone have a convex negative log-likelihood
``C+`` that goes to infinity every way out of ``alpha, beta > 0``, unless they
are noise-free (then nothing is proven here), and those of 0 only add to it.
Where ``C+`` is above the fit's value all along a box around the fit, no
point outside is as low: what is as low is a convex set, and it has a point
inside. The box is cut into triangles.

With a stress as well there is one more dimension, in which ``log k`` and not
``k`` is linear: open. So are readings off a gauge, whose likelihood is that
of a path through bins, worked out on a grid of cells."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln, polygamma, psi

from surpyval.utils.maximum_proof import PROVEN_WITHIN

Array = npt.NDArray

#: The rounding allowed for, as a share of the size of what is summed.
_ULP = 64.0 * float(np.finfo(float).eps)
#: How far below the fit's value a triangle that is done may reach, as a
#: share of ``PROVEN_WITHIN``.
_DONE = 0.5


class _Problem:
    """The likelihood in ``v = (alpha, beta)`` as shares of the fit's."""

    def __init__(
        self,
        dt: Array,
        dy: Array,
        resolution: float,
        at: tuple[float, float],
        log_below: Callable[[Array, Array], Array],
    ) -> None:
        zero = dy == 0
        self.alpha, self.beta = at
        # in units in which the fit's beta is 1
        y = dy[~zero] * self.beta
        self.delta = float(resolution) * self.beta
        self.t, self.n = np.unique(dt * self.alpha, return_counts=True)
        self.t_pos, self.n_pos = np.unique(
            dt[~zero] * self.alpha, return_counts=True
        )
        self.t_zero, self.n_zero = np.unique(
            dt[zero] * self.alpha, return_counts=True
        )
        self.linear = -float(np.sum(dt[~zero] * self.alpha * np.log(y)))
        self.size = float(np.sum(dt[~zero] * self.alpha * np.abs(np.log(y))))
        self.constant = float(np.sum(np.log(y)))
        self.Y = float(np.sum(y))
        self.log_below = log_below

    def convex(self, v: Array, alone: bool = False) -> tuple:
        """``C`` at each row of ``v`` (``C+`` with ``alone``), its slope and
        the size of its terms."""
        t, n = (self.t_pos, self.n_pos) if alone else (self.t, self.n)
        k = v[:, :1] * t
        log_b = np.log(v[:, 1])
        T = float(t @ n)
        gammas = gammaln(k)
        value = gammas @ n - v[:, 0] * T * log_b
        value += v[:, 0] * self.linear + v[:, 1] * self.Y + self.constant
        slope = np.column_stack(
            [
                (psi(k) * t) @ n - T * log_b + self.linear,
                self.Y - v[:, 0] * T / v[:, 1],
            ]
        )
        size = np.abs(gammas) @ n + v[:, 0] * (T * np.abs(log_b) + self.size)
        return value, slope, size + v[:, 1] * self.Y + abs(self.constant)

    def zeros(self, v: Array) -> tuple:
        """The sum of the ``J`` at each row of ``v``, or a little more where
        the probabilities are too small for a double, and its terms' size."""
        k = v[:, :1] * self.t_zero
        log_b = np.log(v[:, 1:])
        below = self.log_below(np.log(k), log_b + np.log(self.delta))
        rest = gammaln(k) - k * log_b
        size = np.abs(below) + np.abs(gammaln(k)) + np.abs(k * log_b)
        return (below + rest) @ self.n_zero, size @ self.n_zero

    def value(self, v: Array) -> tuple[float, float]:
        """The negative log-likelihood at ``v`` (without the constant), and a
        bound on its rounding."""
        v = np.atleast_2d(v)
        C, _, size = self.convex(v)
        J, more = self.zeros(v)
        return float((C - J)[0]), float(_ULP * (size + more)[0])

    def floors(self, cells: Array, alone: bool = False) -> Array:
        """The least that it (or ``C+``) can be on each cell."""
        centre = cells.mean(axis=1)
        out = cells - centre[:, None]
        C, slope, size = self.convex(centre, alone)
        planes = C[:, None] + np.einsum("mij,mj->mi", out, slope)
        err = size[:, None] + np.abs(slope[:, None] * out).sum(axis=2)
        if not alone:
            m, corners, _ = cells.shape
            J, more = self.zeros(cells.reshape(-1, 2))
            planes = planes - J.reshape(m, corners)
            err = err + more.reshape(m, corners)
        floors = np.min(planes - _ULP * err, axis=1)
        return np.where(np.isfinite(floors), floors, -np.inf)

    def metric(self) -> Array:
        """What makes a standard error of the increments above 0 a length of
        about 1 in every direction."""
        T = float(self.t_pos @ self.n_pos)
        across = float((polygamma(1, self.t_pos) * self.t_pos**2) @ self.n_pos)
        return np.linalg.cholesky(np.array([[across, -T], [-T, T]])).T


def _halved(cells: Array, metric: Array) -> Array:
    """Each cell cut in two at the middle of its longest edge."""
    size = cells.shape[1]
    first, second = np.triu_indices(size, 1)
    edges = (cells[:, first] - cells[:, second]) @ metric.T
    longest = np.argmax(np.linalg.norm(edges, axis=2), axis=1)
    rows = np.arange(len(cells))
    i, j = first[longest], second[longest]
    middle = 0.5 * (cells[rows, i] + cells[rows, j])
    one, other = cells.copy(), cells.copy()
    one[rows, i], other[rows, j] = middle, middle
    return np.concatenate([one, other])


def _box(problem: _Problem, metric: Array, level: float) -> "Array | None":
    """The corners, in turn, of a box around the fit on whose edges the
    increments above 0 alone are above ``level``."""
    for out in 2.0 ** np.arange(1, 16):
        low, high = 1.0 / out, out
        corners = np.array(
            [[low, low], [high, low], [high, high], [low, high]]
        )
        edges = np.stack([corners, np.roll(corners, -1, axis=0)], axis=1)
        looked = 0
        while len(edges) and looked < 4_000:
            looked += len(edges)
            edges = edges[~(problem.floors(edges, True) >= level)]
            if len(edges):
                edges = _halved(edges, metric)
        if not len(edges):
            return corners
    return None


def prove_zeros(
    dt: Array,
    dy: Array,
    resolution: float,
    at: tuple[float, float],
    log_below: Callable[[Array, Array], Array],
    most: int = 400_000,
) -> "float | None":
    """The most that the log-likelihood can be above its value at the fit
    ``at``, ``(alpha, beta)``, anywhere; ``None`` where it is not proven to be
    ``PROVEN_WITHIN`` or less. ``log_below`` gives the log of the probability
    that a gamma increment is below a level, or a little more."""
    with np.errstate(all="ignore"):
        problem = _Problem(dt, dy, resolution, at, log_below)
        value, err = problem.value(np.ones(2))
        if not (np.isfinite(value) and err < 0.25 * PROVEN_WITHIN):
            return None
        level = value - _DONE * PROVEN_WITHIN
        try:
            metric = problem.metric()
        except np.linalg.LinAlgError:
            return None
        box = _box(problem, metric, value)
        if box is None:
            return None
        # (four triangles about the fit)
        cells = np.stack(
            [np.ones((4, 2)), box, np.roll(box, -1, axis=0)], axis=1
        )
        looked, lowest = 0, value
        while len(cells):
            looked += len(cells)
            if looked > most:
                return None
            floors = problem.floors(cells)
            done = floors >= level
            if np.any(done):
                lowest = min(lowest, float(np.min(floors[done])))
            cells = cells[~done]
            if len(cells):
                cells = _halved(cells, metric)
        return value - lowest + err
