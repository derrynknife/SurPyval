r"""A ceiling on a log-likelihood over a range of one of its parameters, for
likelihoods that are not concave but bend down no faster than is known.

**The inequality.** Let :math:`P(x) = \sup_s L(x, s)`, the highest
log-likelihood at the value ``x`` of one parameter over all the others.
Suppose that on :math:`[x_0, x_1]`, at every ``s`` that matters,
:math:`\partial^2 L / \partial x^2 \ge -K`. Then :math:`L(x, s) + K x^2 / 2`
is convex in ``x`` at each ``s``. A supremum of convex functions is convex, so
:math:`P(x) + K x^2 / 2` is, and it lies below its chord:

.. math::
    P(x) \le \frac{(x_1 - x) P(x_0) + (x - x_0) P(x_1)}{x_1 - x_0}
    + \frac{K}{2} (x - x_0)(x_1 - x).

Nothing is asked of the way in which the best ``s`` moves with ``x``, nor of
``P`` itself. With :math:`w = x_1 - x_0` and :math:`D = P(x_1) - P(x_0)` the
right side is at most the higher end where :math:`|D| \ge K w^2 / 2`, and

.. math:: \frac{P(x_0) + P(x_1)}{2} + \frac{K w^2}{8} + \frac{D^2}{2 K w^2}

elsewhere (:func:`over_ranges`). It is above ``P`` by the square of the
range's width. So next to the maximum ranges in proportion to their distance
from it are enough, and their number grows with the log of the accuracy.

:func:`ceiling` halves the ranges on which that is not low enough. ``P`` at
the ends has to come from above: each value with what its own search left and
its rounding added.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

_Array = npt.NDArray


def over_ranges(p0: _Array, p1: _Array, w: _Array, K: _Array) -> _Array:
    """The ceiling over ranges of widths ``w`` with ``P`` at most ``p0`` and
    ``p1`` at their ends, and a second derivative of at least ``-K``.

    Examples
    --------
    The parabola ``-x**2 / 2`` over (-1, 1), where it is exact, and over
    (1, 2), where the higher end is the ceiling:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric._chord_ceiling import (
    ...     over_ranges,
    ... )
    >>> p0, p1 = np.array([-0.5, -0.5]), np.array([-0.5, -2.0])
    >>> over_ranges(p0, p1, np.array([2.0, 1.0]), np.ones(2)).tolist()
    [0.0, -0.5]
    """
    bend = np.maximum(K, 0.0) * w * w
    rise = p1 - p0
    top = np.maximum(p0, p1)
    with np.errstate(all="ignore"):
        inside = p0 + 0.5 * rise + 0.125 * bend + 0.5 * rise * (rise / bend)
    # (an end at minus infinity leaves the rise infinite: the chord is at
    # minus infinity all along, and the higher end is the ceiling)
    inner = np.abs(rise) < 0.5 * bend
    return np.where(inner, inside, np.where(np.isnan(bend), np.inf, top))


def ceiling(
    profile: Callable[[_Array], _Array],
    bend: Callable[[_Array, _Array], _Array],
    points: _Array,
    level: float,
    most: int = 4000,
) -> "float | None":
    """The most that a profile is anywhere between the first and the last of
    ``points``, once no range needs to be halved again; ``None`` where that
    is not at most ``level`` by the time ``most`` points were taken, or where
    a point is itself above it.

    Parameters
    ----------
    profile : callable
        ``P`` from above, at each of an array of points.
    bend : callable
        ``K`` on each of an array of ranges, from their ends.
    points : ndarray
        The ends of the ranges to begin with, rising.
    level : float
        How low the ceiling has to be.
    most : int, optional
        How many points to give up at.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric._chord_ceiling import ceiling
    >>> ends = np.linspace(-3, 3, 5)
    >>> top = ceiling(np.cos, lambda a, b: a * 0 + 1, ends, 1 + 1e-6)
    >>> 1.0 <= top <= 1 + 1e-6
    True
    """
    x = np.asarray(points, dtype=float)
    p = np.asarray(profile(x), dtype=float)
    taken, top = x.size, -np.inf
    x0, x1, p0, p1 = x[:-1], x[1:], p[:-1], p[1:]
    while x0.size:
        if not np.all(np.maximum(p0, p1) <= level):
            # (a nan too)
            return None
        high = over_ranges(p0, p1, x1 - x0, bend(x0, x1))
        done = high <= level
        top = max(top, float(np.max(high[done], initial=-np.inf)))
        x0, x1, p0, p1, high = (v[~done] for v in (x0, x1, p0, p1, high))
        middle = 0.5 * (x0 + x1)
        taken += middle.size
        if taken > most or np.any((middle <= x0) | (middle >= x1)):
            return None
        if not middle.size:
            break
        p_middle = np.asarray(profile(middle), dtype=float)
        x0, x1 = np.append(x0, middle), np.append(middle, x1)
        p0, p1 = np.append(p0, p_middle), np.append(p_middle, p1)
    return top


def points_about(near: float, low: float, high: float) -> _Array:
    """Points from ``low`` to ``high`` to begin with, closer together about
    ``near``, where the maximum is thought to be.

    Examples
    --------
    >>> from surpyval.univariate.parametric._chord_ceiling import points_about
    >>> points = points_about(0.5, 0.0, 1.0)
    >>> float(points[0]), float(points[-1]), 0.5 in points
    (0.0, 1.0, True)
    """
    ways = near * np.geomspace(2e-4, 1.0, 40)
    parts: "list[_Array]" = [np.array([low, high, near])]
    parts += [near - ways, near + ways, near * 2.0 ** np.arange(12)]
    if low > 0:
        parts.append(np.geomspace(low, high, 12))
    points = np.unique(np.concatenate(parts))
    return points[(points >= low) & (points <= high)]
