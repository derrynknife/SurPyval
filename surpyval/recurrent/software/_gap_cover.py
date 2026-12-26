r"""Proof that a Littlewood-Verrall fit is the most likely there is, or that
there is no best one: a ceiling over every ``alpha`` and ``psi`` at once.

With ``alpha`` at its best, ``n / S`` for ``S`` the sum of ``log(1 + t_i /
psi_i)`` over the ``n`` gaps and the time since the last failure, the
log-likelihood is, but for a constant, ``-n log S - sum(log(psi_i + t_i))``.
``psi_i`` is ``p_0 (1 - g_i) + p_1 g_i``, ``p_0`` and ``p_1`` its values at the
first gap and at the next one. Write ``p_0 : p_1 : c = x_0 : x_1 : x_2``, ``c``
the mean gap, the ``x`` at or above 0 and with a sum of 1, and measure the
times in ``c``. With ``m_i = x_0 (1 - g_i) + x_1 g_i``,

.. math::
    P(x) = -\sum_{i \le n} \log(m_i + x_2 t_i) - n \log A(x), \qquad
    A(x) = \sum_{i \le n + 1} \int_0^{t_i} \frac{dv}{m_i + x_2 v}.

**The triangle** of the ``x`` is closed, and holds every fit there can be:

- its side ``x_2 = 0`` is the limit as ``alpha`` grows without bound,
  exponential gaps with the means ``m_i`` to a scale;
- on its side ``x_0 = 0`` ``psi`` is 0 at the first gap, ``A`` infinite, and
  ``P`` is minus infinity;
- on its side ``x_1 = 0`` ``psi`` is 0 at the next gap. If time has passed
  since the last failure ``P`` is minus infinity there too. If not, nothing
  was seen of that gap, and ``P`` has a value that the model does not reach:
  a limit, as the first side is.

**A cell.** Both sums are of functions that are convex in ``x``: minus the log
of something linear, and the log of ``A``, as ``1 / (m_i + x_2 v)`` is
log-convex for every ``v`` and sums and integrals of log-convex functions are.
So on a triangle the first part of ``P`` is below the plane through its values
at the corners, and the second below minus its tangent plane at the middle.
Their sum is highest at a corner, and that is a ceiling for the whole
triangle, above ``P`` by a term in the square of its size. Triangles that are
halved where their ceiling is too high are soon done.

**The corner** ``x_1 = 1``, where the first part is infinite, is cut off. With
``r = x_0 + x_2 t_1``, ``A`` is at least ``t_1 / r``, so there ``P <= (n - 1)
log(r) - n log(t_1) - sum_{i > 1} log(m_i)``, with ``m_i >= x_1 g_i``.

**No best fit.** ``P`` can be shown to be lower everywhere than its highest
value ``B`` on the side ``x_2 = 0``. Along the line from a point of that side
to the opposite corner the ``m_i`` stay as they are, to a scale, and with ``h
= x_2 / (x_0 + x_1)`` the slope of ``P`` in ``h`` is at most, on the way from
0 to ``h``,

.. math::
    -\sum_{i \le n} \frac{t_i}{m_i + h t_i}
    + n \frac{\sum t_i^2 / (2 m_i^2)}{\sum t_i / m_i}.

(Each part is the slope of a convex function, which rises.) Each ``m_i`` is
between its values at the ends of a stretch of the side. So where that is
below 0 at the least and the greatest of them, ``P`` is below its value on the
side all over the stretch, up to ``h``. (At ``h = 0`` it says that the gaps are
less scattered about their means than exponential ones: the mean square of
``t_i / m_i`` is below twice the square of the mean.) What such stretches do
not cover has to have ceilings below ``B``.

The rounding of a ceiling is allowed for by ``_ROUNDING`` last places of the
sizes of its terms.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from surpyval.recurrent.parametric._shape_cover import gap_of, late_mean
from surpyval.utils.maximum_proof import PROVEN_WITHIN

_ROUNDING = 32.0 * float(np.finfo(float).eps)
#: The most triangles looked at, and the most numbers in a table of them.
CELLS = 40_000
_TABLE = 1_000_000
#: How often a cell that is not done is halved before it is looked at again.
_HALVINGS = 2


class Found(NamedTuple):
    """What a cover found: the greatest ceiling; or a point that is higher
    than was asked about; or neither."""

    top: float | None
    better: NDArray | None


class GapPlane:
    """``P`` over the triangle, for the gaps ``t``, the time ``since`` the
    last failure and the places ``g`` of the ``n + 1`` gaps between the first
    (0) and the next (1)."""

    def __init__(self, t: NDArray, since: float, g: NDArray) -> None:
        t = np.asarray(t, dtype=float)
        self.n = t.size
        self.unit = float(np.mean(t))
        self.t = np.append(t, since) / self.unit
        g = np.asarray(g, dtype=float)
        #: The slopes of each ``m_i + x_2 t_i``, to the last gap
        self.rows = np.column_stack([1.0 - g, g, self.t])
        self.open_end = since == 0

    def convex(self, x: NDArray) -> NDArray:
        """The first part of ``P`` at each row of ``x``."""
        with np.errstate(divide="ignore"):
            return -np.sum(np.log(x @ self.rows[:-1].T), axis=1)

    def concave(self, x: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """The second part of ``P`` at each row of ``x``, its slopes, and the
        sum of the sizes of the terms of both parts."""
        seen = self.t > 0
        t, g = self.t[seen], self.rows[seen, 1]
        m = x[:, :1] * (1.0 - g) + x[:, 1:2] * g
        with np.errstate(divide="ignore", invalid="ignore"):
            z = x[:, 2:] * t / m
            near = np.where(z > 0, z, 1.0)
            part = np.where(z > 0, np.log1p(near) / near, 1.0) * t / m
            whole = np.sum(part, axis=1)
            by_m = -t / (m * m * (1.0 + z))
            by_h = -((t / m) ** 2) * late_mean(z)
            slope = np.column_stack(
                [by_m @ (1.0 - g), by_m @ g, np.sum(by_h, axis=1)]
            )
            value = -self.n * np.log(whole)
            slope = -self.n * slope / whole[:, None]
        size = self.n * (2.0 + np.abs(np.log(whole)))
        return value, slope, size

    def value(self, x: NDArray) -> NDArray:
        """``P`` at each row of ``x``."""
        return self.convex(x) + self.concave(x)[0]

    def ceilings(self, cells: NDArray) -> tuple[NDArray, NDArray]:
        """A ceiling of ``P`` over each of ``cells`` (corners by rows), and
        the value at its middle."""
        middle = np.mean(cells, axis=1)
        value, slope, size = self.concave(middle)
        corners = self.convex(cells.reshape(-1, 3)).reshape(-1, 3)
        away = np.einsum("kij,kj->ki", cells - middle[:, None], slope)
        ceiling = np.max(corners + away, axis=1) + value
        size = size + np.max(np.abs(corners) + np.abs(away), axis=1)
        ceiling = ceiling + _ROUNDING * size
        with np.errstate(invalid="ignore"):
            return (
                np.where(np.isnan(ceiling), np.inf, ceiling),
                value + self.convex(middle),
            )

    def corner(self, cut: float) -> float:
        """A ceiling of ``P`` where ``x_1 >= 1 - cut``."""
        first = float(self.t[0])
        r = cut * max(1.0, first)
        rest = float(np.sum(np.log((1.0 - cut) * self.rows[1:-1, 1])))
        value = (self.n - 1) * float(np.log(r)) - rest
        return value - self.n * float(np.log(first))

    def longest(self, cells: NDArray) -> NDArray:
        """Which side of each cell the plane through the corners is furthest
        off along: 0 from its corner 0 to 1, 1 from 1 to 2, 2 from 2 to 0."""
        rows = self.rows[:-1]
        middle = np.mean(cells, axis=1) @ rows.T
        out = [
            np.sum(
                ((cells[:, (k + 1) % 3] - cells[:, k]) @ rows.T / middle) ** 2,
                axis=1,
            )
            for k in range(3)
        ]
        return np.argmax(out, axis=0)

    def falls(self, cells: NDArray) -> NDArray:
        """Whether ``P`` is proven to be, all over each cell, below its value
        on the side ``x_2 = 0`` on the way there (the docstring's last
        part)."""
        t, g = self.t, self.rows[:, 1]
        base = cells[..., 0] + cells[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            share = cells[..., 1] / base
            low, high = np.min(share, axis=1), np.max(share, axis=1)
            h = np.max(cells[..., 2] / base, axis=1)[:, None]
            ends = [
                1.0 - g + w[:, None] * (2.0 * g - 1.0) for w in (low, high)
            ]
            least, most = np.minimum(*ends), np.maximum(*ends)
            down = np.sum(t[:-1] / (most[:, :-1] + h * t[:-1]), axis=1)
            seen = t > 0
            square = np.sum((t[seen] / least[:, seen]) ** 2, axis=1) / 2.0
            up = self.n * square / np.sum(t[seen] / most[:, seen], axis=1)
            return down * (1.0 - 1e-12 * self.n) > up

    def falls_to_end(self, cells: NDArray) -> NDArray:
        """:meth:`falls`, for the side ``x_1 = 0`` where nothing was seen of
        the next gap: along the lines to the corner ``x_1 = 1``."""
        t, late = self.t[:-1], self.rows[:-1, 1]
        base = cells[..., 0] + cells[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            share = cells[..., 2] / base
            low = np.min(share, axis=1)[:, None]
            high = np.max(share, axis=1)[:, None]
            h = np.max(cells[..., 1] / base, axis=1)[:, None]
            m_low, m_high = (1.0 - high) * (1.0 - late), (1.0 - low) * (
                1.0 - late
            )
            ends = [(1.0 - w) * (1.0 - late) + w * t for w in (low, high)]
            least, most = np.minimum(*ends), np.maximum(*ends)
            down = np.sum(late / (most + h * late), axis=1)
            whole = np.sum(np.log1p(high * t / m_high) / high, axis=1)
            up = self.n * np.sum(late * t / (m_low * least), axis=1) / whole
            return down * (1.0 - 1e-12 * self.n) > up

    def best_on_side(self, other: int) -> tuple[float, NDArray]:
        """The highest value found on the side from the corner ``x_0 = 1`` to
        ``x_other = 1`` (1, the limit as ``alpha`` grows; 2, that of no ``psi``
        left at the next gap), and where, by a grid that is refined: it can
         have more than one peak."""
        odds = np.linspace(-30.0, 30.0, 241)
        for _ in range(6):
            share = 1.0 / (1.0 + np.exp(-odds))
            x = np.zeros((odds.size, 3))
            x[:, 0], x[:, other] = 1.0 / (1.0 + np.exp(odds)), share
            with np.errstate(all="ignore"):
                value = np.nan_to_num(self.value(x), nan=-np.inf)
            k = int(np.argmax(value))
            near = odds[max(k - 1, 0)], odds[min(k + 1, odds.size - 1)]
            odds = np.linspace(*near, 33)
        return float(value[k]), x[k]


def _halved(plane: GapPlane, cells: NDArray) -> NDArray:
    """Each of ``cells`` in two, across the side that matters most."""
    side, rows = plane.longest(cells), np.arange(len(cells))
    p, q = cells[rows, side], cells[rows, (side + 1) % 3]
    r, mid = cells[rows, (side + 2) % 3], 0.5 * (p + q)
    return np.concatenate(
        [np.stack([p, mid, r], axis=1), np.stack([mid, q, r], axis=1)]
    )


def cover(
    plane: GapPlane,
    value: float,
    margin: float,
    limit: bool,
    most_cells: int = CELLS,
) -> Found:
    """A ceiling of ``P`` that is at most ``value + margin``, and below
    ``value`` at the sides that no model reaches. With ``limit``, ``value`` is
    the highest there is on the side ``x_2 = 0``, and what is shown is that
    ``P`` is lower everywhere else."""
    slack = _ROUNDING * plane.n * (4.0 + abs(value) / plane.n)
    cut = 0.25
    while not plane.corner(cut) < value - slack:
        cut /= 4.0
        if cut < 1e-60:
            return Found(None, None)
    top = plane.corner(cut)
    # The triangle without the corner x_1 = 1, of a side ``cut``
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    c, d = np.array([cut, 1 - cut, 0.0]), np.array([0.0, 1 - cut, cut])
    cells = np.array([[a, b, c], [b, c, d]])
    seen = 0
    most = max(1, _TABLE // plane.n)
    while len(cells):
        seen += len(cells)
        if seen > most_cells:
            return Found(None, None)
        parts = [
            plane.ceilings(cells[k : k + most])
            for k in range(0, len(cells), most)
        ]
        ceiling = np.concatenate([part[0] for part in parts])
        middle = np.concatenate([part[1] for part in parts])
        best = int(np.argmax(middle))
        if middle[best] > value + max(margin, slack):
            return Found(None, np.mean(cells[best], axis=0))
        # Nothing on a side that no model reaches may be as high as the fit
        side = np.any(cells[..., 2] == 0, axis=1)
        if plane.open_end:
            side |= np.any(cells[..., 1] == 0, axis=1)
        allowed = np.where(side | limit, value - slack, value + margin)
        done = ceiling <= allowed
        top = max(top, float(np.max(ceiling[done], initial=-np.inf)))
        cells = cells[~done]
        if limit and len(cells):
            cells = cells[~plane.falls(cells)]
            if plane.open_end and len(cells):
                cells = cells[~plane.falls_to_end(cells)]
        if not len(cells):
            break
        for _ in range(_HALVINGS):
            cells = _halved(plane, cells)
    return Found(top, None)


def _plane(gaps: Any) -> GapPlane:
    return GapPlane(gaps.t, gaps.since, gaps.g)


def prove_gaps(
    gaps: Any, params: Any, most: int = CELLS
) -> tuple[float | None, NDArray | None]:
    """The most that the log-likelihood of any model of ``gaps`` (a
    ``littlewood_verrall._Gaps``) can be above that of ``params``, ``alpha``
    and the two ends of ``psi``, and ``None``; or ``None`` and those of a
    model that is more likely by over 1e-6; or ``(None, None)`` where neither
    was shown."""
    plane = _plane(gaps)
    alpha, first, last = (float(v) for v in params)
    x = np.array([[first / plane.unit, last / plane.unit, 1.0]])
    x /= np.sum(x)
    with np.errstate(all="ignore"):
        at = alpha / _best_alpha(plane, x[0]) - 1.0
        value = float(plane.value(x)[0])
        value -= plane.n * (at - float(np.log1p(at)))
        if not np.isfinite(value):
            return None, None
        found = cover(plane, value, PROVEN_WITHIN, False, most)
    if found.top is not None:
        size = plane.n * 4.0 + abs(value)
        return gap_of(found.top, value, size), None
    if found.better is None or not found.better[2] > 0:
        return None, None
    first, last = found.better[:2] / found.better[2] * plane.unit
    better = np.array([_best_alpha(plane, found.better), first, last])
    return None, better if np.all(np.isfinite(better)) else None


def _best_alpha(plane: GapPlane, x: NDArray) -> float:
    m = x[0] * (1.0 - plane.rows[:, 1]) + x[1] * plane.rows[:, 1]
    seen = plane.t > 0
    return plane.n / float(np.sum(np.log1p(x[2] * plane.t[seen] / m[seen])))


def better_than_limits(gaps: Any) -> NDArray | None:
    """``alpha`` and the two ends of ``psi`` of a model that is more likely on
    ``gaps`` than every limit, so that there is a best one; ``None`` where the
    cover comes upon none."""
    plane = _plane(gaps)
    value = plane.best_on_side(1)[0]
    with np.errstate(all="ignore"):
        if plane.open_end:
            value = max(value, plane.best_on_side(2)[0])
        if not np.isfinite(value):
            return None
        x = cover(plane, value, PROVEN_WITHIN, False).better
        if x is None or not x[2] > 0:
            return None
        ends = x[:2] / x[2] * plane.unit
        better = np.array([_best_alpha(plane, x), *ends])
    return better if np.all(np.isfinite(better)) else None


def no_best_gaps(gaps: Any) -> str | None:
    """What runs off where every model of ``gaps`` is proven to be less likely
    than a limit: ``"alpha"``, which grows without bound (the limit is of
    exponential gaps), or ``"psi"``, which falls to 0 at the next failure;
    ``None`` where that is not proven."""
    plane = _plane(gaps)
    value, end = plane.best_on_side(1)[0], -np.inf
    if plane.open_end:
        end = plane.best_on_side(2)[0]
    if not np.isfinite(value):
        return None
    with np.errstate(all="ignore"):
        if cover(plane, max(value, end), 0.0, True).top is None:
            return None
    return "psi" if end > value else "alpha"


def best_limit_ends(gaps: Any) -> tuple[float, float]:
    """The mean gaps, the first and the next, of the most likely exponential
    gaps with a mean linear in ``g``."""
    plane = _plane(gaps)
    x = plane.best_on_side(1)[1]
    m = x[0] * (1.0 - plane.rows[:, 1]) + x[1] * plane.rows[:, 1]
    seen = plane.t > 0
    scale = plane.unit * float(np.sum(plane.t[seen] / m[seen])) / plane.n
    return float(scale * x[0]), float(scale * x[1])
