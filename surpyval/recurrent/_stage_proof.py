r"""Proof that a fit to failures and trials by stage is the most likely there
is (``discrete_growth``).

**CrowAMSAADiscrete.** Configuration ``i``, of ``N_i`` trials, fails on one
with the chance ``f_i``. Write ``x = \log f_1``, which is at or below 0, and
``u_i`` for the trials to the end of configuration ``i`` over those of the
first. Then

.. math::
    \log f_i = x + \log\beta + \log \int_{u_{i-1}}^{u_i} u^{\beta - 1} du
               + \log(N_1 / N_i), \qquad i > 1,

with an integral that is log-convex in ``\beta``: ``\log f_i`` is a concave
function plus a convex one. On a triangle of ``(x, \beta)`` it is below the
sum of the tangent of the first at the middle and the plane through the
corners of the second, and above that of the plane and the tangent the other
way round, ``l_i``. The likelihood has ``F_i \log f_i``, which is below ``F_i``
times the upper plane, and ``S_i \log(1 - f_i)``, which is at most ``S_i
\log(1 - e^{l_i})``. That is concave, and so below its own tangent plane at the
middle. The sum of all these planes is highest at a corner, a ceiling for the
triangle. Where ``l_i`` is above 0 all over it no model is there.
A chance of 1 is allowed where every trial of the configuration failed: the
parameters are a closed set, and the best can be on its edge.

Beyond a rectangle, with every ``\log(1 - f_i)`` at most 0:

- for ``\beta`` below some value the integrals, and ``\beta`` with them, are
  at most those there, and ``x`` is at most 0;
- for ``\beta`` above one, ``f_i`` is at most ``f_i / f_K``, ``K`` the last, in
  which the share of the earlier one only falls;
- for ``x`` below one, ``\log f_i`` is at most ``x`` and the rest at the
  greatest ``\beta``.

**LloydLipow.** The log-likelihood is concave in ``(R_\infty, \alpha)``, over
the triangle of the pairs that give a chance at every stage from the first on:
``(0, 0)``, ``(1, 0)`` and ``(1, s_1)``. It is below its tangent plane at the
fit, which is highest over the triangle at one of the three.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from surpyval.recurrent.parametric._inflection_cover import triangles
from surpyval.recurrent.parametric._shape_cover import gap_of, tilted
from surpyval.utils.maximum_proof import PROVEN_WITHIN, not_below_rounding

_ROUNDING = 32.0 * float(np.finfo(float).eps)
#: How far above 0 rounding can leave the log of a chance of 1.
_EDGE = 1e-12
#: The most triangles looked at.
_CELLS = 40_000


class Configurations:
    """The log-likelihood over ``(x, beta)``, of ``failures`` in ``trials``."""

    def __init__(self, failures: NDArray, trials: NDArray) -> None:
        self.F = np.asarray(failures, dtype=float)
        N = np.asarray(trials, dtype=float)
        self.S = N - self.F
        ends = np.log(np.cumsum(N) / N[0])
        self.top, self.width = ends[1:], np.diff(ends)
        self.trials = np.log(N[0] / N)
        self.n = float(N.sum())

    def logs(self, beta: NDArray) -> tuple[NDArray, NDArray]:
        """The convex part of each ``log f_i`` (rows by ``beta``), and its
        slope."""
        value, slope = tilted(beta, self.top, self.width, False)
        zero = np.zeros((beta.size, 1))
        return (
            np.hstack([zero, value]) + self.trials,
            np.hstack([zero, slope]),
        )

    @staticmethod
    def _alive(logs: NDArray) -> NDArray:
        """``log(1 - exp(logs))``."""
        return np.where(
            logs > -0.69,
            np.log(-np.expm1(np.minimum(logs, 0.0))),
            np.log1p(-np.exp(logs)),
        )

    def value(self, z: NDArray) -> NDArray:
        """The log-likelihood at each row of ``z``."""
        logs, _ = self.logs(z[:, 1])
        logs = logs + z[:, :1]
        logs[:, 1:] += np.log(z[:, 1:])
        # (a chance of 1, which is allowed, is over it by rounding)
        logs = np.where((logs > 0) & (logs <= _EDGE), 0.0, logs)
        good = np.where(self.S > 0, self.S * self._alive(logs), 0.0)
        bad = np.where(self.F > 0, self.F * logs, 0.0)
        value = np.sum(good + bad, axis=1)
        return np.where(np.all(logs <= 0, axis=1), value, -np.inf)

    def ceilings(self, cells: NDArray) -> NDArray:
        """A ceiling over each of ``cells`` (``-inf`` where no model is)."""
        middle = np.mean(cells, axis=1)
        away = cells - middle[:, None]
        beta = middle[:, 1:]
        value, slope = self.logs(middle[:, 1])
        corners = self.logs(cells[..., 1].ravel())[0].reshape(
            len(cells), 3, -1
        )
        rise = away[..., 1:] * slope[:, None]
        later = np.append(0.0, np.ones(self.top.size))
        log_beta = np.log(cells[..., 1:]) * later
        tangent = (np.log(beta) + away[..., 1] / beta)[..., None] * later
        x = cells[..., :1]
        upper = x + tangent + corners
        lower = x + log_beta + value[:, None] + rise
        # The tangent plane of log(1 - exp(l)) at the middle of l, or below 0
        # by half of how far l goes where that is more
        spread = np.max(lower, axis=1) - np.min(lower, axis=1)
        at = np.minimum(np.mean(lower, axis=1), -0.5 * spread - 1e-300)
        slope = 1.0 / np.expm1(-at)
        plane = self._alive(at)[:, None] - slope[:, None] * (
            lower - at[:, None]
        )
        good = np.where(self.S > 0, self.S * plane, 0.0)
        each = np.sum(self.F * upper + good, axis=2)
        size = np.sum(self.F * np.abs(upper) + np.abs(good), axis=2) + self.n
        each = each + _ROUNDING * size
        ceiling = np.max(each, axis=1)
        # Where every trial of a configuration failed its l is still at most
        # 0: any multiple of it can be taken off, and lowers the ceiling
        for i in np.flatnonzero(self.S == 0):
            # (which is 0 at most, but for its rounding)
            line = lower[..., i] - _EDGE
            for j, k in ((0, 1), (1, 2), (2, 0)):
                times = (each[:, j] - each[:, k]) / (line[:, j] - line[:, k])
                times = np.where(times > 0, times, 0.0)[:, None]
                ceiling = np.fmin(ceiling, np.max(each - times * line, axis=1))
        nowhere = np.any(np.min(lower, axis=1) > _EDGE, axis=1)
        return np.where(nowhere, -np.inf, ceiling)

    def halved(self, cells: NDArray) -> NDArray:
        """Each of ``cells`` in two, across the side along which the parts
        bend most."""
        middle = np.mean(cells, axis=1)
        beta = middle[:, 1]
        logs, slope = self.logs(beta)
        slope[:, 1:] += 1.0 / beta[:, None]
        logs[:, 1:] += np.log(beta)[:, None]
        side = np.roll(cells, -1, axis=1) - cells
        change = side[..., :1] + side[..., 1:] * slope[:, None]
        spread = np.max(np.abs(change), axis=1)
        at = np.minimum(logs + middle[:, :1], -0.5 * spread - 1e-300)
        curved = self.S * np.exp(at) / np.expm1(at) ** 2
        bend = np.sum(((self.F + 0.1) + curved)[:, None] * change**2, axis=2)
        k, rows = np.argmax(bend, axis=1), np.arange(len(cells))
        p, q = cells[rows, k], cells[rows, (k + 1) % 3]
        r, mid = cells[rows, (k + 2) % 3], 0.5 * (p + q)
        return np.concatenate(
            [np.stack([p, mid, r], axis=1), np.stack([mid, q, r], axis=1)]
        )

    def rectangle(self, goal: float) -> tuple[float, tuple] | None:
        """``(x, least beta, greatest beta)`` of a rectangle beyond which no
        model is as likely as ``goal``, and the ceiling of what is."""

        def early(beta: float) -> float:
            logs = self.logs(np.array([beta]))[0][0]
            logs[1:] += np.log(beta)
            return float(self.F @ np.minimum(0.0, logs))

        def late(beta: float) -> float:
            logs = self.logs(np.array([beta]))[0][0]
            logs[1:] += np.log(beta)
            return float(self.F @ np.minimum(0.0, logs - logs[-1]))

        low, high, x = 0.5, 2.0, -1.0
        while not early(low) < goal:
            low *= 0.5
            if low < 1e-200:
                return None
        while not late(high) < goal:
            high *= 1.5
            if high > 1e5:
                return None
        most = self.logs(np.array([high]))[0][0]
        most[1:] += np.log(high)
        while not float(self.F @ np.minimum(0.0, x + most)) < goal:
            x *= 1.5
            if x < -1e6:
                return None
        beyond = float(self.F @ np.minimum(0.0, x + most))
        return max(early(low), late(high), beyond), (x, low, high)


def prove_configurations(
    failures: NDArray, trials: NDArray, params: Any
) -> tuple[float | None, NDArray | None]:
    """The most that the log-likelihood of any ``CrowAMSAADiscrete`` can be
    above that of ``params``, ``lambda`` and ``beta``, and ``None``; or
    ``None`` and the parameters of one that is more likely by over 1e-6; or
    ``(None, None)`` where neither was shown.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.recurrent import CrowAMSAADiscrete
    >>> from surpyval.recurrent._stage_proof import prove_configurations
    >>> failures, trials = np.array([5, 3, 4, 4]), np.array([14, 19, 15, 20])
    >>> model = CrowAMSAADiscrete.fit(failures, trials)
    >>> gap, better = prove_configurations(failures, trials, model.params)
    >>> 0 <= gap < 1e-6, better is None
    (True, True)
    """
    of = Configurations(failures, trials)
    first = float(np.asarray(trials, dtype=float)[0])
    lam, beta = (float(v) for v in params)
    with np.errstate(all="ignore"):
        place = np.array([[np.log(lam) + (beta - 1.0) * np.log(first), beta]])
        value = float(of.value(place)[0])
        if not np.isfinite(value):
            return None, None
        found = of.rectangle(value - 1e-9 * (1.0 + abs(value)))
        if found is None:
            return None, None
        top, (x, low, high) = found
        across = -np.append(0.0, 2.0 ** np.arange(-3.0, np.log2(-x)))
        across = np.append(across, x)
        up = low * (high / low) ** np.linspace(0.0, 1.0, 9)
        up[-1] = high
        cells = triangles(across, up)
        seen = 0
        while len(cells):
            seen += len(cells)
            if seen > _CELLS:
                return None, None
            middle = np.mean(cells, axis=1)
            here = of.value(middle)
            best = int(np.argmax(here))
            if here[best] > value + PROVEN_WITHIN:
                x, beta = (float(v) for v in middle[best])
                lam = float(np.exp(x - (beta - 1.0) * np.log(first)))
                return None, np.array([lam, beta])
            ceiling = of.ceilings(cells)
            done = ceiling <= value + PROVEN_WITHIN
            top = max(top, float(np.max(ceiling[done], initial=-np.inf)))
            cells = cells[~done]
            if len(cells):
                cells = of.halved(of.halved(cells))
    return gap_of(top, value, of.n), None


def prove_line(
    failures: NDArray, trials: NDArray, stage: NDArray, params: Any
) -> float | None:
    """The most that the log-likelihood of any ``LloydLipow`` can be above that
    of ``params``, ``R_inf`` and ``alpha``; ``None`` where that is not shown to
    be at most 1e-6. (Next to the edge of no growth, ``alpha = 0``, the tangent
    plane is that at the best place on it.)

    Examples
    --------
    More failures as the stages go on, so that no growth is the best:

    >>> import numpy as np
    >>> from surpyval.recurrent._stage_proof import prove_line
    >>> F, N = np.array([3.0, 4, 5, 6, 8]), np.full(5, 20.0)
    >>> 0 <= prove_line(F, N, np.arange(1.0, 6), [0.74, 1e-9]) < 1e-7
    True
    """
    F, x = np.asarray(failures, dtype=float), 1.0 / np.asarray(stage, float)
    S = np.asarray(trials, dtype=float) - F
    params = np.asarray(params, dtype=float)

    def value(p: NDArray) -> float:
        r = p[0] - p[1] * x
        good = np.where(S > 0, S * np.log(np.where(S > 0, r, 1.0)), 0.0)
        bad = np.where(F > 0, F * np.log1p(-np.where(F > 0, r, 0.0)), 0.0)
        return float(np.sum(good + bad))

    def shortfall(p: NDArray) -> float:
        r = p[0] - p[1] * x
        slope = np.where(S > 0, S / np.where(S > 0, r, 1.0), 0.0)
        slope = slope - np.where(F > 0, F / np.where(F > 0, 1.0 - r, 1.0), 0.0)
        g = np.array([np.sum(slope), -np.sum(slope * x)])
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0 / x.max()]])
        size = np.array([np.sum(np.abs(slope)), np.sum(np.abs(slope) * x)])
        reach = np.max(np.abs(corners - p), axis=0)
        return float(np.max((corners - p) @ g) + _ROUNDING * size @ reach)

    with np.errstate(all="ignore"):
        level = np.array([S.sum() / (S.sum() + F.sum()), 0.0])
        here = value(params)
        for p in (params, level):
            gap = value(p) - here + shortfall(p)
            if gap <= PROVEN_WITHIN:
                return not_below_rounding(max(gap, 0.0), float(S.sum()))
    return None
