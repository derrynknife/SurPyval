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
    k, tilted, settled = _nearest_tilt(seen, logs, min(squares, reached))
    if tilted < squares:
        squares, what = tilted, _tilt_is(k, logs)
    more = 1e-9 * max(reached, 0.0) + _NOTHING
    return Edge(squares, what, settled and squares > reached + more)


def nearest_step(seen: Seen) -> "tuple[float, str]":
    """The sum of squares of the nearest law that has all of its mass at one of
    the ages, and that it has."""
    x, p, start, end = seen
    found = []
    for at in np.unique(x):
        F = np.where((x > at) | (x >= end) | (start >= at), 1.0, 0.0)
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


def _tilted(
    seen: Seen, k: _Array, side: "npt.NDArray | None" = None
) -> _Array:
    """The chances under the tilts ``k``, a row each. The ages are from the
    last one and in units of their range. With ``side`` they are those to
    which the chances tend as ``k`` is reached from above (1) or below (-1):
    these differ at 0, for points with neither a start nor an end."""
    y, p, a, b = seen
    k = k[:, None]
    up, down = np.maximum(k, 0.0), np.maximum(-k, 0.0)
    with np.errstate(all="ignore"):
        begun, ended = np.isfinite(a), np.isfinite(b)
        # (each from the end that the law leans on, so that nothing overflows)
        if_up = np.where(
            ended,
            np.exp(-up * (b - y))
            * np.where(begun, np.expm1(-up * (y - a)), -1.0)
            / np.where(begun, np.expm1(-up * (b - a)), -1.0),
            0.0,
        )
        if_down = np.where(
            begun,
            np.expm1(-down * (y - a))
            / np.where(ended, np.expm1(-down * (b - a)), -1.0),
            1.0,
        )
        even = np.where(begun, (y - a) / np.where(ended, b - a, np.inf), 1.0)
    out = np.where(k > 0, if_up, np.where(k < 0, if_down, even))
    free = ~(begun | ended)
    if np.any(free):
        # (at 0 any one number, and so the nearest: the mean)
        level = np.full(k.shape, np.mean(p[free]))
        to = np.sign(k) if side is None else side[:, None]
        level = np.where(to > 0, 0.0, np.where(to < 0, 1.0, level))
        out = np.where(free, level, out)
    out = np.where(np.isposinf(k), 0.0, np.where(np.isneginf(k), 1.0, out))
    return np.where(y >= b, 1.0, np.where(y <= a, 0.0, out))


def _nearest_tilt(
    seen: Seen, logs: bool, below: float
) -> "tuple[float, float, bool]":
    """The ``k`` of the nearest tilt to the points and its sum of squares, and
    whether it is settled that no other is nearer than both it and
    ``below``."""
    x, p, a, b = seen
    if logs:
        with np.errstate(divide="ignore", invalid="ignore"):
            x, a, b = (np.log(np.maximum(v, 0.0)) for v in (x, a, b))
    last, wide = np.max(x), float(np.ptp(x)) or 1.0
    seen = Seen((x - last) / wide, p, (a - last) / wide, (b - last) / wide)

    def k_of(u: _Array) -> _Array:
        # from -1 to 1, which are the steps
        with np.errstate(divide="ignore"):
            return u / (1.0 - np.abs(u))

    def squares(u: _Array) -> _Array:
        return np.sum((_tilted(seen, k_of(u)) - p) ** 2, axis=1)

    low, high = np.linspace(-1, 1, 65)[:-1], np.linspace(-1, 1, 65)[1:]
    # (0 itself, where such points can have any one chance, and then the ranges
    # on either side of it)
    at, least, settled = 0.0, float(squares(np.zeros(1))[0]), False
    for _ in range(_HALVED):
        middle = 0.5 * (low + high)
        values = squares(middle)
        k = int(np.argmin(values))
        if values[k] < least:
            at, least = float(middle[k]), float(values[k])
        # (the chance falls as k rises)
        side = np.where(high > 0, 1, -1)
        top, bottom = (_tilted(seen, k_of(u), side) for u in (low, high))
        off = np.maximum(np.maximum(bottom - p, p - top), 0.0)
        bound = np.sum(off**2, axis=1)
        # (either no tilt is as near as ``below``, to the last digit, or the
        # nearest is known to seven)
        less = least - (1e-7 * least + _NOTHING)
        keep = bound <= below if below < less else bound < less
        if not np.any(keep):
            settled = True
            break
        low, middle, high = low[keep], middle[keep], high[keep]
        if 2 * low.size > _LEFT:
            break
        low, high = np.r_[low, middle], np.r_[middle, high]
    step = 1.0 / 64.0
    ends = max(at - step, -1.0 + 1e-12), min(at + step, 1.0 - 1e-12)
    polished = optimize.minimize_scalar(
        lambda u: float(squares(np.array([u]))[0]),
        bounds=ends,
        method="bounded",
        options=dict(xatol=1e-12),
    )
    if polished.fun < least:
        at, least = float(polished.x), float(polished.fun)
    level = float(squares(np.zeros(1))[0])
    if level <= least:
        at, least = 0.0, level
    return float(k_of(np.array([at]))[0]) / wide, least, settled
