r"""The laws that a family tends to and does not reach, for a least-squares fit
to units seen through windows (``squares_in_a_window``).

``windowed_squares_proof`` settles the fit of a Weibull, an Exponential, a
Rayleigh, a Gumbel and a GumbelLEV over every law and every limit at once. The
other fits are searched for, and their answer is held against what is here: if
a limit is as near the points as the answer is, there may be no best answer.

With a location ``m`` and a spread ``s`` on the age or its log ``y``, the
chance of failure given a window :math:`(a, b]` tends to

- *a step*, as ``s`` falls to 0: 0 before some age, any one number at it, and 1
  after it. Before a window it is 1 at every age in it, and after one it is 0;
- *a tilt*, as the window falls into a tail of the law, or as ``s`` grows:

  .. math::

      F_w(y) = \frac{e^{k (y - a)} - 1}{e^{k (b - a)} - 1} ,

  with one number ``k`` for all the windows. Far out in its upper tail a
  Logistic has :math:`k = -1 / s`, and far down in the lower one :math:`k = 1 /
  s`; a Normal has a spread that grows with the distance, and :math:`k = (m -
  y) / s^2`. At :math:`k = 0` it rises evenly. Without an end to the window it
  is :math:`1 - e^{k (y - a)}` for ``k`` below 0, and else 0; and without a
  start :math:`e^{k (y - b)}` for ``k`` above 0, and else 1. Where ``k`` is
  infinite it is a step. With neither (units watched from the start and last
  seen at 5, beside others from 8 on) it is 1 for ``k`` below 0 and 0 for
  ``k`` above 0. At :math:`k = 0`, where ``s`` grows and :math:`m / s` tends
  to a number, it can be any one number, the same for all such points.

For a Normal, a Logistic, a LogNormal and a LogLogistic these are all there
are (Theorem 35 of :doc:`/proofs/other_measures`), as a sequence of members
has one on which ``s``, :math:`m / s` and ``k`` converge, in the wide sense. So
if the answer is nearer the points than every step and every tilt, some member
is the nearest. :math:`F_w` falls as ``k`` rises, so over a range of ``k`` on
one side of 0 it lies between its values at the two ends, and halving the
ranges settles whether any tilt is as near.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import optimize

from .._edge_laws import _GATHER
from .chance_in_a_window import TOLD
from .concave import family_of
from .squares_in_a_window import Seen

_Array = npt.NDArray[np.float64]

#: How often the ranges of ``k`` are halved, and how many are left at most
_HALVED, _LEFT = 60, 4000
#: Sums of squares that differ by less than this are as good
_NOTHING = 1e-13


class Edge(NamedTuple):
    """The nearest of the laws that a family tends to."""

    #: Its sum of squares, and what it is, to follow "the limit in which"
    #: (the nearest of those looked at: where none is as near as what it was held
    #: against the look ends there, and a nearer one can be left)
    squares: float
    what: str
    #: Whether every limit of the family was looked at, and is further from the
    #: points than what it was held against
    none_as_near: bool


def nearest_edge(dist: Any, seen: Seen, reached: float) -> "Edge | None":
    """The nearest to the points of the limits of ``dist`` that are known here,
    for a fit whose sum of squares is ``reached``, with no offset and no
    parameter held; ``None`` where none is known.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (  # noqa: E501
    ...     Seen,
    ... )
    >>> from surpyval.univariate.parametric.fitters.windowed_edges import (
    ...     nearest_edge,
    ... )
    >>> x, p = np.array([4.0, 6.0, 9.0]), np.array([0.5, 0.6, 0.65])
    >>> late = Seen(x, p, np.full(3, 3.0), np.full(3, np.inf))
    >>> found = nearest_edge(sp.Normal, late, 0.05)
    >>> round(found.squares, 4), found.what
    (0.0921, 'the hazard is the same at every age (an Exponential)')
    """
    family = family_of(dist)
    if family not in _GATHER or seen.x.size == 0:
        return None
    squares, what = nearest_step(seen)
    if family not in TOLD:
        return Edge(squares, what, False)
    logs = TOLD[family]
    # (as near to nine digits)
    near = reached + 1e-9 * max(reached, 0.0) + _NOTHING
    k, tilted, none_below = _nearest_tilt(seen, logs, min(squares, near))
    if tilted < squares:
        squares, what = tilted, _tilt_is(k, logs)
    return Edge(squares, what, squares > near and none_below >= near)


def nearest_step(seen: Seen) -> "tuple[float, str]":
    """The sum of squares of the nearest law that has all of its mass at one of
    the ages, and that it has."""
    x, p, start, end = seen
    found = []
    for at in np.unique(x):
        F = np.where((x > at) | (x >= end) | (start >= at), 1.0, 0.0)
        F[x <= start] = 0.0
        here = (x == at) & (x < end) & (x > start)
        if np.any(here):
            F[here] = np.mean(p[here])
        found.append((float(np.sum((F - p) ** 2)), float(at)))
    squares, at = min(found)
    return squares, f"all of its mass is at {at:g}"


def _tilt_is(k: float, logs: bool) -> str:
    if k == 0:
        on = "log of the age" if logs else "age"
        return f"the chance of failure rises evenly with the {on}"
    if k > 0:
        how = "a power" if logs else "the exponential"
        return f"the chance of failure rises as {how} of the age"
    if logs:
        return "the hazard falls as one over the age"
    return "the hazard is the same at every age (an Exponential)"


def apart(u: Any, v: Any, logs: bool) -> Any:
    """``u - v`` or, with ``logs``, ``log(u / v)``, to the last digits also
    where the two are nearly the same."""
    with np.errstate(all="ignore"):
        if not logs:
            return u - v
        near = np.abs(u - v) < 0.5 * v
        return np.where(near, np.log1p((u - v) / v), np.log(u) - np.log(v))


class _Spans(NamedTuple):
    """The points by how far each is from the ends of its window, over the
    range of the ages."""

    p: _Array
    #: From the start to the age, from the age to the end, and the window
    since: _Array
    till: _Array
    span: _Array


def _tilted(
    spans: _Spans, k: _Array, side: "npt.NDArray | None" = None
) -> _Array:
    """The chances under the tilts ``k``, a row each. With ``side`` they are
    those to which the chances tend as ``k`` is reached from above (1) or
    below (-1): these differ at 0, for points with neither a start nor an
    end."""
    p, since, till, span = spans
    k = k[:, None]
    up, down = np.maximum(k, 0.0), np.maximum(-k, 0.0)
    with np.errstate(all="ignore"):
        begun, ended = np.isfinite(since), np.isfinite(till)
        # (each from the end that the law leans on, so that nothing overflows)
        if_up = np.where(
            ended,
            np.exp(-up * till)
            * np.where(begun, np.expm1(-up * since), -1.0)
            / np.where(begun, np.expm1(-up * span), -1.0),
            0.0,
        )
        if_down = np.where(
            begun,
            np.expm1(-down * since)
            / np.where(ended, np.expm1(-down * span), -1.0),
            1.0,
        )
        even = np.where(begun, since / np.where(ended, span, np.inf), 1.0)
    out = np.where(k > 0, if_up, np.where(k < 0, if_down, even))
    free = ~(begun | ended)
    if np.any(free):
        # (at 0 any one number, and so the nearest: the mean)
        level = np.full(k.shape, np.mean(p[free]))
        to = np.sign(k) if side is None else side[:, None]
        level = np.where(to > 0, 0.0, np.where(to < 0, 1.0, level))
        out = np.where(free, level, out)
    out = np.where(np.isposinf(k), 0.0, np.where(np.isneginf(k), 1.0, out))
    return np.where(till <= 0, 1.0, np.where(since <= 0, 0.0, out))


def _nearest_tilt(
    seen: Seen, logs: bool, below: float
) -> "tuple[float, float, float]":
    """The ``k`` of the nearest tilt to the points and its sum of squares, and
    a number that the sum of squares of no tilt is below: ``below`` where that
    can be shown."""
    x, p, a, b = seen
    outside = 0.0
    if logs:
        # (at an age of 0, as where the first inspection starts, every law and
        # every limit has a chance of 0: it is no part of the range)
        outside = float(np.sum(p[x <= 0] ** 2))
        x, p, a, b = (v[x > 0] for v in (x, p, a, b))
        a = np.maximum(a, 0.0)
        if not x.size:
            return 0.0, outside, min(below, outside)
    wide = float(apart(np.max(x), np.min(x), logs)) or 1.0
    two = ((x, a), (b, x), (b, a))
    spans = _Spans(p, *(apart(*pair, logs) / wide for pair in two))

    # ``k`` is the hyperbolic sine of ``u``, which halves as well at any size
    def squares(u: _Array) -> _Array:
        off = _tilted(spans, np.sinh(u)) - p
        return np.sum(off**2, axis=1) + outside

    far = np.r_[np.linspace(8.0, 100.0, 24), np.inf]
    sides = np.r_[-far[::-1], np.linspace(-8.0, 8.0, 257)[1:-1], far]
    low, high = sides[:-1], sides[1:]
    # (0 itself, where such points can have any one chance, and then the ranges
    # on either side of it)
    at, least, known = 0.0, float(squares(np.zeros(1))[0]), -np.inf
    step = 1.0
    for _ in range(_HALVED):
        middle = np.where(np.isinf(low), high - 100.0, 0.5 * (low + high))
        middle = np.where(np.isinf(high), low + 100.0, middle)
        values = squares(middle)
        k = int(np.argmin(values))
        if values[k] < least:
            at, least = float(middle[k]), float(values[k])
            step = min(float(high[k] - low[k]), 1.0)
        # (the chance falls as k rises)
        side = np.where(high > 0, 1, -1)
        top, bottom = (_tilted(spans, np.sinh(u), side) for u in (low, high))
        off = np.maximum(np.maximum(bottom - p, p - top), 0.0)
        bound = np.sum(off**2, axis=1) + outside
        # (either no tilt is as near as ``below``, or the nearest is known to
        # seven digits)
        less = least - (1e-7 * least + _NOTHING)
        keep = bound <= below if below < less else bound < less
        if not np.any(keep):
            known = min(below, less)
            break
        low, middle, high = low[keep], middle[keep], high[keep]
        if 2 * low.size > _LEFT:
            break
        low, high = np.r_[low, middle], np.r_[middle, high]
    polished = optimize.minimize_scalar(
        lambda u: float(squares(np.array([u]))[0]),
        bounds=(at - step, at + step),
        method="bounded",
        options=dict(xatol=1e-12),
    )
    if polished.fun < least:
        at, least = float(polished.x), float(polished.fun)
    level = float(squares(np.zeros(1))[0])
    if level <= least:
        at, least = 0.0, level
    return float(np.sinh(at)) / wide, least, known
