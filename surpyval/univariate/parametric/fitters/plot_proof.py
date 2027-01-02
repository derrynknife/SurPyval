r"""Whether a probability plot has a best line, and the proof that a fit by
``how="MPP"`` is it.

Without an offset
-----------------
The points :math:`(X_i, Y_i)`, the ages and the plotting positions on the
paper's scales, are fitted by a line, by least squares of one on the other.
The sum of squares is a parabola in the line's two numbers, with one lowest
point wherever two of the positions along the first differ. Its slope is above
0, so that it is a member of the family, wherever two of the other differ too:
neither falls with age, so that their covariance is a sum of
:math:`(X_i - X_j)(Y_i - Y_j) \ge 0`, one of them above 0. A plot with two
different ages of failure has both. The formula of the line is its own proof,
and :func:`above_the_least` is how far a line is above the least: with ``e``
its residuals, :math:`n \bar e^2 + \{\sum (X_i - \bar X) e_i\}^2 / \sum (X_i -
\bar X)^2`, exactly.

An Exponential's and a Rayleigh's own offset is such a line too: the straight
line of the ages, with the offset where it crosses 0. Where it crosses past
the first failure the offset is held just below that.

With an offset
--------------
A Weibull, LogNormal or LogLogistic has :math:`X = \log(x - \gamma)`, and the
offset is the one with the highest correlation of ``X`` and ``Y``. Write the
offsets as ``s`` in ``offset_spacings``: up to a shift and a stretch, which a
correlation does not see, ``X`` is :math:`u(s)`, with elements
:math:`y_s(d_i)`, from :math:`u(0) = d`, the ages themselves (the paper of a
Gumbel, Normal or Logistic), to the end, where the first age is infinitely far
below the others.

*When there is a best offset.* The correlation is continuous in ``s``, and has
a limit at both ends. It rises from the one at the first failure, with three
different ages or more: near it ``u`` is, up to a stretch, the step
:math:`1\{i > 1\}` plus :math:`1 / |\log(x_1 - \gamma)|` times the logs of the
other distances, and these rise with the ages as ``Y`` does, among the points
after the first, over which the step is level. So there is a best offset
exactly when some offset is no worse than the limit ``s = 0``. (Where the
offset has to stay below an earlier age than the first plotted, of a unit
found failed, the correlation can also be highest there, which no offset
reaches.)

*The ceiling.* A correlation is the cosine of the angle between ``Y`` and
``u``, both about their means. Over a piece of ``s`` each element of ``u`` is
convex or concave, so ``u`` is within ``R`` of the straight line between its
values at the ends, ``R`` with elements a quarter of the piece times the
change of the slope over it. Along a straight line the highest correlation has
a formula. A vector of length ``l`` moved by ``R`` turns by at most
:math:`\arcsin(|R| / l)`, and angles add up, so that no ``u`` of the piece has
an angle smaller than the line's least less that. In the last piece, up to the
first age, the line runs on for ever in the direction of that age alone, and
``R`` is the change of the others. Halving the pieces with a ceiling above the
fit settles all but ties, as ``R`` falls with the square of their length.

*None.* On a first piece, from ``s = 0``, the correlation falls all the way
where :math:`N = \langle u', v \rangle |u|^2 - \langle u, v \rangle \langle u,
u' \rangle`, to which its slope is proportional, is below 0 there: at 0 by
more than it can change over the piece. With all the others below the limit's
own correlation, no offset is best.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from .concave import family_of
from .offset_spacings import _Offsets
from .spacings_proof import Spacings

_Array = npt.NDArray[np.float64]

#: A fit is proven to be the best where no offset has a correlation higher
#: by more than this
PROVEN_WITHIN = 1e-7
#: "None" is said only where a correlation is below the limit's by this much:
#: the rounding is of the order of 1e-15
_FAR_BELOW = 1e-11
_ON_LOG = frozenset({"Weibull_", "LogNormal_", "LogLogistic_"})
_MOST = 200_000


def above_the_least(
    x: npt.ArrayLike, y: npt.ArrayLike, slope: float, level: float
) -> "float | None":
    """How far the sum of squares of ``y`` about the line ``slope x + level``
    is above the least of any line; ``None`` where many lines have the least.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.plot_proof import (
    ...     above_the_least,
    ... )
    >>> above_the_least([0.0, 1.0, 2.0], [1.0, 3.0, 5.0], 2.0, 1.0)
    0.0
    >>> above_the_least([0.0, 1.0, 2.0], [1.0, 3.0, 5.0], 2.0, 1.5)
    0.75
    >>> print(above_the_least([1.0, 1.0], [1.0, 3.0], 2.0, 1.5))
    None
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.all(x == x[0]):
        return None
    off = y - slope * x - level
    away = x - np.mean(x)
    along = float(away @ off) ** 2 / float(away @ away)
    return float(x.size * np.mean(off) ** 2 + along)


class Straightest(NamedTuple):
    """What is known of the offset with the straightest plot."""

    #: Whether there is one; ``None`` where that is not known
    exists: "bool | None"
    reason: str = ""
    #: The most that another offset's correlation can be above that of the
    #: one asked about
    short_by: "float | None" = None
    #: A better offset, where there is one
    better: "float | None" = None


class _Paper:
    """The plotted points over every offset."""

    def __init__(self, x: _Array, y: _Array, cap: float) -> None:
        none = np.empty(0)
        left = np.array([cap]) if cap < x[0] else none
        rows = Spacings(np.unique(x), none, left, none, none, none)
        # (only the scale of the offsets is used, not the measure)
        self.over = _Offsets.__new__(_Offsets)
        self.over.rows = rows
        self.over.end = float(min(cap, x[0]))
        above = rows.ages[rows.ages > self.over.end]
        self.over.middle = float(np.median(above))
        self.over.D = self.over.middle - self.over.end
        self.x = x
        v = y - np.mean(y)
        self.v = v / np.sqrt(v @ v)

    def _centred(self, u: _Array) -> _Array:
        return u - u.mean(axis=1, keepdims=True)

    def at(self, e: _Array) -> _Array:
        """The correlation at each offset."""
        u = self._centred(self.over.y(self.x, e[:, None]))
        return u @ self.v / np.sqrt(np.sum(u * u, axis=1))

    def ceilings(self, e: _Array, f: _Array) -> _Array:
        """A ceiling on the correlation over each piece from ``e`` down to
        ``f``, 0 for the end."""
        over, x = self.over, self.x
        u0 = over.y(x, e[:, None])
        # A first age at the end has no last value: a direction in its place
        open_end = (f == 0) & (x[0] == over.end)
        lone = np.where(x == x[0], -1.0, 0.0)
        u1 = over.y(x, f[:, None])
        d0 = over.dy(x, e[:, None])
        d1 = over.dy(x, f[:, None])
        length = over.length(e, f)
        R = 0.25 * length[:, None] * np.abs(d1 - d0)
        B = u1 - u0
        if np.any(open_end):
            rest = np.where(lone < 0, 0.0, np.abs(B[open_end]))
            R[open_end], B[open_end] = rest, lone
        A, B = self._centred(u0), self._centred(B)
        most = np.where(open_end, np.inf, 1.0)
        p, b = A @ self.v, B @ self.v
        q, r, t = (np.sum(m, axis=1) for m in (A * A, A * B, B * B))

        def on_line(k: _Array) -> _Array:
            return (p + k * b) / np.sqrt(q + 2.0 * k * r + k * k * t)

        turn = np.clip((p * r - b * q) / (b * r - p * t), 0.0, most)
        far = np.where(open_end, b / np.sqrt(t), on_line(np.ones(e.size)))
        top = np.fmax(np.fmax(on_line(np.zeros(e.size)), far), on_line(turn))
        # (next to the end both ends of a piece can be the same floats)
        near = np.where(t > 0, np.clip(-r / t, 0.0, most), 0.0)
        least = np.sqrt(np.maximum(q + 2.0 * near * r + near * near * t, 0.0))
        off = np.sqrt(np.sum(R * R, axis=1))
        angle = np.arccos(np.clip(top, -1.0, 1.0))
        turned = np.arcsin(np.clip(off / least, 0.0, 1.0))
        out = np.cos(np.maximum(angle - turned, 0.0))
        return np.where(off < least, out, 1.0)

    def falls(self, f: float) -> bool:
        """Whether the correlation falls all the way from the limit ``e = 1``
        to ``f``."""
        over, x = self.over, self.x
        u, du = over.y(x, 1.0), over.dy(x, 1.0)
        d1 = float(np.linalg.norm(over.y(x, f) - u))
        d2 = float(np.linalg.norm(over.dy(x, f) - du))
        u, du = u - u.mean(), du - du.mean()
        slope = (du @ self.v) * (u @ u) - (u @ self.v) * (u @ du)
        size, fast = np.linalg.norm(u) + d1, np.linalg.norm(du) + d2
        change = 2.0 * d2 * size**2 + 4.0 * size * fast * d1
        # (and the rounding of the slope)
        change += _FAR_BELOW * size**2 * fast
        return bool(slope + change < 0)


def straightest(
    dist: Any,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    gamma: float,
    cap: "float | None" = None,
    most: int = _MOST,
) -> "Straightest | None":
    """Whether some offset of ``dist`` has the highest correlation of
    ``log(x - gamma)`` and ``y``, the plotting positions on the family's
    scale, and how far below it that of ``gamma`` can be. ``cap`` is the age
    that the offset has to be below, where that is before the first of ``x``.
    ``None`` for a family that this is not known for.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.plot_proof import (
    ...     straightest,
    ... )
    >>> x = 5.0 + np.exp(np.array([0.0, 1.0, 2.0, 3.0]))
    >>> found = straightest(sp.Weibull, x, [0.0, 1.0, 2.0, 3.0], 5.0)
    >>> found.exists, found.short_by < 1e-7, found.better
    (True, True, None)

    One that bends the other way can be straightest against the ages
    themselves, which no offset reaches:

    >>> x = np.log(np.array([1.0, 2.0, 3.0, 4.0]))
    >>> straightest(sp.Weibull, x, [1.0, 2.0, 3.0, 4.0], -50.0).exists
    False
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if family_of(dist) not in _ON_LOG or x.size < 2:
        return None
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    if np.any(np.diff(y) < 0) or y[0] == y[-1]:
        return Straightest(None, "the plotting positions do not rise")
    if np.unique(x).size < 3:
        return Straightest(
            None, "two ages: every offset puts them on a straight line"
        )
    with np.errstate(all="ignore"):
        cap = np.inf if cap is None else cap
        return _search(_Paper(x, y, cap), gamma, most // x.size)


def _search(paper: _Paper, gamma: float, most: int) -> Straightest:
    over = paper.over
    e = (over.end - gamma) / (over.middle - gamma)
    if not 0 < e < 1:
        return Straightest(None, "the offset is not below the first age")
    # (beside the limit, where the offset is far below the data, the digits
    # of the ages decide nothing)
    own = float(paper.at(np.array([e]))[0])
    limit = float(paper.at(np.array([1.0]))[0])
    nodes = 1.0 - np.linspace(0.0, 0.95, 20)
    nodes = np.concatenate([nodes, 10.0 ** -np.arange(2.0, 301.0, 13.0)])
    inner = paper.at(nodes[1:])
    k = int(np.argmax(inner))
    best, where = max((float(inner[k]), float(nodes[1:][k])), (own, e))
    # At the end the first age, or the cap, is reached and no offset is there
    end = _at_the_end(paper)
    low, high = nodes, np.r_[nodes[1:], 0.0]
    seen = 0
    none = best <= limit
    while True:
        seen += low.size
        if seen > most:
            return Straightest(
                True if best > max(limit, end) + 1e-12 else None,
                "the ceiling over the offsets did not settle it",
            )
        top = paper.ceilings(low, high)
        if none:
            # Nothing met so far is above the limit law's paper
            first = low == 1.0
            if np.any(first) and paper.falls(float(high[first][0])):
                low, high, top = low[~first], high[~first], top[~first]
            left = ~(top < limit - _FAR_BELOW)
        else:
            left = ~(top <= best + 0.5 * PROVEN_WITHIN)
        low, high = low[left], high[left]
        if not low.size:
            break
        middle = np.where(
            high > 0.25 * low,
            0.5 * (low + high),
            np.where(high > 0, np.sqrt(low) * np.sqrt(high), 1e-3 * low),
        )
        if not np.all((middle < low) & (middle > high)):
            return Straightest(
                True if best > max(limit, end) + 1e-12 else None,
                "the ceiling over the offsets did not settle it",
            )
        inner = paper.at(middle)
        k = int(np.argmax(inner))
        if inner[k] > best:
            best, where = float(inner[k]), float(middle[k])
            if none and best > limit:
                none = False
                low, high = nodes, np.r_[nodes[1:], 0.0]
                continue
        low, high = np.r_[low, middle], np.r_[middle, high]
    if none:
        return Straightest(
            False,
            "no offset gives a plot as straight as that of the ages "
            "themselves, which it comes as near to as you like as the offset "
            "falls below them",
        )
    exists = True if best > max(limit, end) + 1e-12 else None
    short = max(best - own, 0.0) + 0.5 * PROVEN_WITHIN
    better = None
    if best > own + PROVEN_WITHIN:
        better = over.offset(where)
    return Straightest(exists, "", short, better)


def _at_the_end(paper: _Paper) -> float:
    """The correlation as the offset rises to the end of its range."""
    x = paper.x
    if x[0] == paper.over.end:
        u = np.where(x == x[0], -1.0, 0.0)[None, :]
    else:
        u = paper.over.y(x, 0.0)[None, :]
    u = paper._centred(u)[0]
    return float(u @ paper.v / np.sqrt(u @ u))
