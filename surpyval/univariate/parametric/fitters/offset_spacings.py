r"""The best product of spacings over every offset: whether there is one,
and a ceiling that proves a fit to be it.

For a Weibull, LogNormal or LogLogistic with an offset :math:`\gamma`. The
measure is the log-likelihood of made up rows (``spacings_proof``), here with
:math:`z = \alpha + \beta \log(x - \gamma)`. Write ``x0`` for a middle age,
``d = x - x0``, ``e`` for the first age known to follow the offset (of a
failure, or of a unit found failed) and ``D = x0 - e``. With
:math:`s = 1 / (x_0 - \gamma)`,

.. math::
    z = a + b\, y_s(d), \qquad y_s(d) = \frac{\log(1 + s d)}{s},
    \qquad y_0(d) = d,

for a shape :math:`\beta = b / s`. So every offset is one ``s`` in
:math:`(0, 1/D)`, and at ``s = 0`` is the law that the family tends to as the
offset falls without bound: a Gumbel, Normal or Logistic. For a given ``s``
the measure is concave in ``(a, b)``.

When there is a best answer
---------------------------
*None, if the first failure is tied* and no unit was found failed before
it: let :math:`\gamma` rise to within :math:`\epsilon` of it, with
:math:`\beta = K / |\log\epsilon|`. The chances of failure by the first age
and by the others keep apart, the spacings between the others shrink only as
:math:`1 / |\log \epsilon|`, and the density at the first age grows as
:math:`1 / (\epsilon |\log\epsilon|)`: the measure has no upper limit.

*Otherwise, with a unit that failed between two ages that are both after e*,
there is a best answer exactly when some member's measure is no lower than that
of the best limit law. (There is such a unit where a range starts after ``e``,
or two of the failures are after it: with three different ages among the
failures and the earliest unit found failed, that one only if it is before them
all, and with two of failure or more.) For take members whose measure stays
above some number. Then

1. every spacing stays above some :math:`\delta > 0`. (A tied failure adds
   the log of a density, which is not a chance. But :math:`f(x_j) = g(z_j)\,
   \beta / (x_j - \gamma)`, and with ``h`` the distance to the age before,
   :math:`z_j - z_{j-1} \ge \beta h / (x_j - \gamma)`. So :math:`f(x_j) \le
   g(z_j) (z_j - z_{j-1}) / h`. Where that is large :math:`z_j - z_{j-1}` is,
   and then either ``g(z_j)`` or the chance of failure by ``x_{j-1}``, a
   factor of the measure, is as small as an exponential of it.)
2. So the ``z`` of ``e`` and of those two ages are in a bounded range, and the
   two at least some :math:`\delta'` apart. (The chance of failure by ``e`` is
   no less than that of the row it is of, and nor is that of lasting to the
   start of the unit's range, or of failing by its end.)
3. The offset cannot rise to ``e``: ``log(e - gamma)`` would fall without
   bound, so that :math:`\beta` had to go to 0 for ``z`` to stay in the
   range, and the two later ages would come together.
4. So the members have a subsequence on which :math:`\gamma` either tends to
   an offset below ``e``, and then :math:`\alpha` and :math:`\beta` to those
   of a member, or falls without bound, and the ``z`` tend to a limit law's.

The measure is continuous along both. So its least upper bound is reached by
a member or is a limit law's, and the best of these is known: that measure is
concave too.

The ceiling
-----------
Cut the ``s`` into short pieces :math:`[l, h]`, and write :math:`t = b (s -
l) / (h - l)`, so that :math:`0 \le t \le b`. For one age :math:`y_s(d)` is a
convex function of ``s`` where ``d > 0`` and a concave one where ``d < 0``;
the difference of two ages', :math:`\int dv / (1 + s v)`, is convex, and so
is :math:`1 / (1 + s d)`. A convex function lies below its chord and above
its tangent. Times ``b`` these are linear in ``(a, b, t)``. So on a piece

- each ``z`` lies between two linear functions of ``(a, b, t)``;
- the width of each range, and the slope of ``z`` at a tied failure, are at
  most a linear one.

The log of a range's chance is concave in its place and its width, and rises
with the width; its highest value with the place anywhere between two linear
functions is concave as well. So the piece has a concave function of three
coordinates above the measure, and its highest point, by the planes of
``utils.maximum_proof``, is a ceiling for every member with an offset in the
piece. It is concave for all ``t >= 0``, and the planes are taken there
alone: below 0 a row's two bounds have changed sides. (Outside ``0 <= t <= b``
it need not count: a multiple, not below 0, of the constraint is added, which
only raises it inside. So is a little of ``t (b - t) / b``, concave and not
below 0 there, without which the planes could be level in ``t``.) All the
bounds touch at ``s = l``, so a ceiling is off by the square of the piece's
length, and halving the pieces settles all but ties.

The last piece, up to ``s = 1 / D``, has no chord for the first age: the
chances that it is a bound of are taken from 0 there, which is above them.

*Units found failed between two ages.* Each is a range as the gaps are, and the
offset can be anywhere below its later age: ``e`` is the first of these, of the
failures and of the units found failed. Where an offset of the piece reaches
the earlier age the chance is taken from 0 as well: it is that from there on,
and below it no lower than the unit's own.

*The best offset can be such an age.* The measure has a corner where the offset
passes the earlier age of a range, or the age of a unit still running: up to
there the chance of failure by it is lost to the range, and from there on it is
0. With a shape below 1 that is as steep as can be. No search by slopes settles
there, and no short piece with the corner inside it has a ceiling near its
measure. So a piece with one inside is cut there first (:meth:`_Offsets.cut`),
and the chance of such a range is held by a bound on each of its ends, the
earlier from below and the later from above, and not by its place and width.

*None, near the limit law.* On the first piece, from ``s = 0``, all bounds
touch at the limit law, if no offset in it reaches a unit still running or the
earlier age of a range (whose row is then counted as 0, or from 0, all over the
piece). Where the ceiling falls as ``t``
rises from 0 at the best ``(a, b)`` it is, being concave, below the limit law's
measure all over the piece, and no offset in the piece reaches it.

A search finds that ``(a, b)``, ``p``, to some digits only, and the slope is
wanted at the very best, ``p*``. Two facts give a bound on it
(:meth:`_Offsets.slope_at_the_best`). For a concave function ``V`` and any two
points, :math:`(\nabla V(x) - \nabla V(y)) \cdot (x - y) \le 0`.

- With ``y`` the best at the limit law, where the slope is 0, and ``x`` one of
  three points around ``p``: :math:`g_j \cdot (p^* - p_j) \ge 0`. If 0 is
  inside the triangle of the slopes :math:`g_j`, these three hold ``p*`` in a
  triangle.
- Put each row on the one of its two linear functions that holds it as ``t``
  rises from 0. That function ``V`` is concave for ``t`` below 0 as well, and
  has the slope wanted, ``s``, at :math:`y = (p^*, 0)`, and 0 in ``(a, b)``.
  With :math:`x = (q, -\tau)` this gives :math:`s \le V_t(x) + V_{ab}(x) \cdot
  (p^* - q) / \tau`, at most its value at a corner of the triangle. With ``q``
  near the best for :math:`t = -\tau` the last term is next to nothing. (Where
  the triangle leaves open which of the two holds a row, both are tried.)

What is left to trust is the rounding of the slopes. ``b s`` is a sum over the
units of terms with some 15 digits, and "none" asks for it to be below -1e-9
for each unit, and for the other pieces' ceilings to be as far below the limit
law.
"""

from __future__ import annotations

import heapq
import itertools
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_proof import (
    PROVEN_WITHIN,
    inverse_root,
    prove,
)

from . import _line_laws as laws
from .concave import family_of
from .spacings_proof import Spacings

_Array = npt.NDArray[np.float64]

#: How many pieces a proof may take
_MOST_PIECES = 400

#: The most added to a piece's ceiling to give it one highest point
_BENT = 1e-7

#: "None" is said only where what decides it is below 0 by this much for each
#: unit, in the log of the product: the rounding is of the order of 1e-15
_FAR_BELOW = 1e-9

#: How far inside a piece the highest point of a ceiling that falls into it
#: is put, in its own standard errors
_INSIDE = 3e-4

#: The families: the law of ``z``, the parameters from ``alpha`` and
#: ``beta`` of ``z = alpha + beta log(x - gamma)``, and those from them
_SHAPE = (
    lambda a, b: (np.exp(-a / b), b),
    lambda p: (-p[1] * np.log(p[0]), p[1]),
)
_FAMILIES: "dict[str, tuple]" = {
    "Weibull_": (laws.SMALLEST, *_SHAPE),
    "LogLogistic_": (laws.LOGISTIC, *_SHAPE),
    "LogNormal_": (
        laws.NORMAL,
        lambda a, b: (-a / b, 1.0 / b),
        lambda p: (-p[0] / p[1], 1.0 / p[1]),
    ),
}


def _best_place(law: laws.Law, w: _Array) -> _Array:
    """The lower end of the range of width ``w`` with the highest chance."""
    if law is laws.SMALLEST or law is laws.LARGEST:
        low = np.log(w / np.expm1(w))
        return low if law is laws.SMALLEST else -low - w
    return -0.5 * w


class _Piece(NamedTuple):
    """The linear bounds of a piece, a row each on ``(a, b, t)``."""

    #: Ranges: between which the lower end is, and the most width
    low: _Array
    high: _Array
    width: _Array
    n_range: _Array
    #: Found failed (the highest ``z``) and still running (the lowest)
    left: _Array
    n_left: _Array
    right: _Array
    n_right: _Array
    #: Tied failures: between which ``z`` is, and its most slope
    tie_low: _Array
    tie_high: _Array
    slope: _Array
    n_tied: _Array


class Verdict(NamedTuple):
    """What is known of the best product of spacings over every offset."""

    #: Whether there is one; ``None`` where that is not known
    exists: "bool | None"
    #: Why there is none, or why that is not known
    reason: str = ""
    #: The most that the log of the product can be above that of the
    #: parameters asked about; ``None`` where there is no ceiling
    short_by: "float | None" = None
    #: Better parameters, the offset first, where some were found
    better: "npt.NDArray | None" = None


class _Offsets:
    """The measure of one family on some rows, over every offset."""

    #: The ages that the offset can pass, and where it does. (None for the
    #: points of a plot, ``plot_proof``, which takes only the scale)
    passed: _Array = np.empty(0)
    corners: _Array = np.empty(0)

    def __init__(self, dist: Any, rows: Spacings) -> None:
        self.law, self.back, self.to = _FAMILIES[family_of(dist)]
        self.rows = rows
        self.end = _end(rows)
        above = np.r_[rows.ages, _after(rows, self.end)]
        above = above[above > self.end]
        self.middle = float(np.median(above))
        self.D = self.middle - self.end
        self.n = float(rows.ties.sum() + rows.n_left.sum())
        self.n += float(rows.n_right.sum() + rows.n_between.sum())
        passed = np.r_[rows.low, rows.right]
        self.passed = np.unique(passed[passed < self.end])
        self.corners = np.asarray(self.at(self.passed))

    # -- the scale of the offsets: e = 1 - s D, 1 at the limit law ----------

    # (``e`` can be a column of them: a row for each)

    def q(self, x: _Array, e: Any) -> _Array:
        """``1 + s d``, with the digits of ``e`` kept at the first age."""
        return ((x - self.end) - e * (x - self.middle)) / self.D

    def s(self, e: Any) -> Any:
        return (1.0 - e) / self.D

    def at(self, gamma: Any) -> Any:
        """``e`` at an offset."""
        return (self.end - gamma) / (self.middle - gamma)

    def length(self, e: Any, f: Any) -> Any:
        """The length in ``s`` of the piece from ``e`` down to ``f``. (Not the
        difference of two ``s``: next to the end that is 0 in floats.)"""
        return (e - f) / self.D

    def offset(self, e: float) -> float:
        """The offset at ``e < 1``, a float below the end of the range."""
        corner = np.flatnonzero(self.corners == e)
        if corner.size:
            return float(self.passed[corner[-1]])
        below = float(np.nextafter(self.end, -np.inf))
        return min(float(self.end - self.D * e / (1.0 - e)), below)

    def y(self, x: _Array, e: Any) -> _Array:
        d, s = x - self.middle, self.s(e)
        small = np.abs(s * d) < 0.5
        u = np.where(small, s * d, 0.0)
        # log(1 + u) / u, 1 at 0
        ratio = np.where(u == 0, 1.0, np.log1p(u) / np.where(u == 0, 1.0, u))
        return np.where(small, d * ratio, np.log(self.q(x, e)) / s)

    def dy(self, x: _Array, e: Any) -> _Array:
        """The slope of ``y`` in ``s``."""
        d, s = x - self.middle, self.s(e)
        u = s * d
        small = np.abs(u) < 0.02
        v = np.where(small, u, 0.0)
        # (u / (1 + u) - log(1 + u)) / u^2, by its series
        series = np.zeros_like(v)
        for k in range(9, 0, -1):
            series = series * -v + k / (k + 1.0)
        far = np.where(small, 1.0, u)
        full = (far / self.q(x, e) - np.log(self.q(x, e))) / far**2
        return d * d * np.where(small, -series, full)

    def gap(self, low: _Array, high: _Array, e: float) -> _Array:
        """``y`` of the ages ``high`` less that of ``low``."""
        s = self.s(e)
        r = (high - low) / self.q(low, e)
        return high - low if s == 0 else np.log1p(s * r) / s

    def reached(self, x: _Array, f: float) -> "npt.NDArray[np.bool_]":
        """Which of the ages ``x`` the offset at ``f`` reaches."""
        return (self.at(x) >= f) & (x < self.end) | ~(self.q(x, f) > 0)

    def cut(self, e: float, f: float) -> float:
        """Where to cut the piece from ``e`` down to ``f`` in two."""
        if f == 0:
            # (the piece at the end is only as good as its start)
            split = max(e * e, 1e-306) if e < 0.1 else 0.1 * e
        elif e > 4.0 * f:
            split = float(np.sqrt(e) * np.sqrt(f))
        else:
            split = 0.5 * (e + f)
        inside = self.corners[(self.corners > f) & (self.corners < e)]
        if inside.size:
            return float(inside[np.argmin(np.abs(inside - split))])
        return split

    # -- a piece -------------------------------------------------------------

    def _between(self, x: _Array, e: float, f: float) -> "tuple[_Array, ...]":
        """The linear functions below and above ``z`` at ages ``x``, on the
        piece from ``e`` down to ``f`` (``f = 0`` is the end)."""
        one, h = np.ones(x.size), self.length(e, f)
        y = self.y(x, e)
        tangent = np.column_stack([one, y, self.dy(x, e) * h])
        if h == 0:
            return tangent, tangent
        chord = np.column_stack([one, y, self.y(x, f) - y])
        convex = (x > self.middle)[:, None]
        low = np.where(convex, tangent, chord)
        high = np.where(convex, chord, tangent)
        return low, high

    def piece(self, e: float, f: float) -> _Piece:
        rows, ages = self.rows, self.rows.ages
        low, high = self._between(ages, e, f)
        # The gaps between the failures, and the ranges of units found failed
        reached = self.reached(rows.low, f)
        starts = np.r_[ages[:-1], rows.low[~reached]]
        ends = np.r_[ages[1:], rows.high[~reached]]
        range_low, range_high = self._between(starts, e, f)
        n_range = np.r_[np.ones(ages[1:].size), rows.n_between[~reached]]
        width = np.zeros((starts.size, 3))
        width[:, 1] = self.gap(starts, ends, e)
        # (a range that the offset can come into: its two ends each by their
        # own bound, as the slope at the earlier one can be of any size)
        apart = starts < self.end
        slope = np.zeros((ages.size, 3))
        slope[:, 1] = 1.0 / self.q(ages, e)
        if e != f:
            width[:, 2] = self.gap(starts, ends, f) - width[:, 1]
            slope[:, 2] = 1.0 / self.q(ages, f) - slope[:, 1]
        range_high[apart] = range_low[apart]
        width[apart] = self._between(ends[apart], e, f)[1] - range_low[apart]
        tied = rows.ties > 1
        left, k = high[:1], 0
        if f == 0 and ages.size > 1 and ages[0] == self.end:
            # The first age has no chord: the next range is from 0
            left, k = high[:2], 1
        n_left = np.ones(len(left))
        failed = np.r_[rows.left, rows.high[reached]]
        if failed.size:
            left = np.concatenate([left, self._between(failed, e, f)[1]])
            n_left = np.r_[n_left, rows.n_left, rows.n_between[reached]]
        # A unit still running before the offset adds nothing, and one that
        # an offset of the piece reaches adds 0 at most
        after = ~self.reached(rows.right, f)
        runs = self._between(rows.right[after], e, f)[0]
        # (as does the gap after the one failure there is, at the end)
        last = low[-1:][~self.reached(ages[-1:], f)]
        return _Piece(
            range_low[k:],
            range_high[k:],
            width[k:],
            n_range[k:],
            left,
            n_left,
            np.concatenate([last, runs]),
            np.concatenate([np.ones(len(last)), rows.n_right[after]]),
            low[tied],
            high[tied],
            slope[tied],
            rows.ties[tied] - 1.0,
        )

    def above(
        self,
        piece: _Piece,
        at: _Array,
        held: "tuple[_Array, _Array] | None" = None,
    ) -> "tuple[float, _Array, _Array]":
        """The concave function above the measure on a piece, for ``t`` of 0
        and above, its gradient (at ``t = 0``, into the piece) and minus its
        second derivative. With ``held`` each range and each tie is put on its
        upper linear function (true) or its lower one: a function that is
        concave on both sides of ``t = 0``."""
        law = self.law

        def placed(
            low: _Array, high: _Array, best: _Array, on: "_Array | None"
        ) -> tuple:
            """Where a row is, and the linear function that holds it there."""
            if on is not None:
                by = np.where(on[:, None], high, low)
                return by @ at, by
            below, over = low @ at, high @ at
            z = np.clip(best, below, np.maximum(below, over))
            # (where the two meet, at t = 0, the one that holds the row for
            # t above 0)
            by = np.where((best >= over)[:, None], high, low)
            free = (z > below) & (z < over)
            return z, np.where(free[:, None], 0.0, by)

        w = piece.width @ at
        on, on_t = (None, None) if held is None else held
        z, by = placed(piece.low, piece.high, _best_place(law, w), on)
        zt, by_t = placed(
            piece.tie_low, piece.tie_high, np.zeros(piece.n_tied.size), on_t
        )
        # The rows as they are held, each a linear function plus a number:
        # the engine takes a fourth coordinate, held at 1, for that number
        one = np.r_[at, 1.0]

        def row(by: _Array, z: _Array) -> _Array:
            return np.column_stack([by, z - by @ at])

        def zero(m: _Array) -> _Array:
            return np.column_stack([m, np.zeros(len(m))])

        value, grad, info = laws.log_likelihood(
            law,
            laws.LineRows(
                row(by, z),
                zero(piece.width),
                piece.n_range,
                zero(piece.left),
                piece.n_left,
                zero(piece.right),
                piece.n_right,
                row(by_t, zt),
                zero(piece.slope),
                piece.n_tied,
            ),
            one,
        )
        return value, grad[:3], info[:3, :3]

    # -- the best at one offset, and the ceiling of a piece ------------------

    def start(self, e: float) -> _Array:
        """``(a, b)`` near the best at an offset: the line through the
        middles of the steps."""
        ages, many = self.rows.ages, self.rows.ties
        if self.rows.low.size:
            # (a unit found failed between two ages, at the later one)
            ages = np.r_[ages, self.rows.high]
            by_age = np.argsort(ages, kind="stable")
            many = np.r_[many, self.rows.n_between][by_age]
            ages = ages[by_age]
        y = self.y(ages, e)
        order = np.cumsum(many) - 0.5 * many
        shares = order / (many.sum() + 1.0)
        ends = np.quantile(shares, [0.2, 0.8])
        at = np.interp(ends, shares, y)
        # (between a Normal's quantiles, which is near enough for a start)
        z = np.log(ends / (1.0 - ends)) * 0.6
        b = (z[1] - z[0]) / max(at[1] - at[0], 1e-300)
        return np.array([z.mean() - b * at.mean(), b])

    def best_at(self, e: float, start: _Array) -> "tuple | None":
        """The best measure at one offset, ``(value, ceiling, (a, b))``."""
        piece = self.piece(e, e)

        def at(v: _Array) -> tuple:
            value, grad, info = self.above(piece, np.r_[v, 0.0])
            return value, grad[:2], info[:2, :2]

        for begin in (start, self.start(e)):
            proof = _proven(at, begin, lambda v: v[1] > 0)
            if proof is not None:
                value = at(proof[0])[0]
                return value, value + proof[1], proof[0]
        return None

    def ceiling(
        self, e: float, f: float, low: tuple, high: "tuple | None"
    ) -> "tuple[float, bool] | None":
        """A ceiling on the measure over the piece from ``e`` to ``f``, given
        the best at its ends, and whether it is that of the end ``e``."""
        piece = self.piece(e, f)

        def inside(v: _Array) -> bool:
            # (below t = 0 the bounds of a row's place have changed sides, and
            # the function is not concave across it)
            return bool(v[1] > 0 and v[2] >= 0 and np.all(piece.slope @ v > 0))

        bend = 4.0 * _BENT / low[2][1]

        def with_push(on_e: float, on_f: float) -> Any:
            """The function with ``on_e t + on_f (b - t)`` added, and a
            little of ``t (b - t) / b``."""
            push = np.array([0.0, on_f, on_e - on_f])

            def at(v: _Array) -> tuple:
                value, grad, info = self.above(piece, v)
                r = v[2] / v[1]
                value += float(push @ v) + bend * v[2] * (1.0 - r)
                grad = grad + push + bend * np.array([0.0, r * r, 1 - 2 * r])
                across = np.array([0.0, -r, 1.0])
                info = info + 2.0 * bend / v[1] * np.outer(across, across)
                return value, grad, info

            return at

        def settled(at: Any, begin: _Array) -> "float | None":
            proof = _proven(at, begin, inside)
            if proof is None:
                return None
            return float(at(proof[0])[0] + proof[1])

        begin = np.r_[low[2], 0.0]
        _, grad, info = self.above(piece, begin)
        slope = float(grad[2])
        if slope <= 0:
            # Pushed a little further than to level, so that the highest
            # point is far enough inside for the planes around it
            try:
                # (the bend is all of the curvature in t where the piece is
                # too short for the ages to tell)
                bent = info + np.diag([0.0, 0.0, 2.0 * bend / low[2][1]])
                spread = np.linalg.inv(bent)
                along = 1.0 / float(np.sqrt(spread[2, 2]))
            except np.linalg.LinAlgError:
                return None
            if not np.isfinite(along):
                return None
            begin[2] = _INSIDE / along
            push = max(_INSIDE * along - bend - slope, 0.0)
            top = settled(with_push(push, 0.0), begin)
            if top is None:
                return None
            # (a unit still running that an offset of the piece reaches is
            # counted as 0 on all of it: above its row at the start too)
            passed = np.r_[self.rows.right, self.rows.low]
            whole = not np.any(self.reached(passed, f))
            return top, e == 1.0 and whole and self.falls(piece, low[2])

        # On the other end
        def on_end(v: _Array) -> tuple:
            value, grad, info = self.above(piece, np.r_[v, v[1]])
            J = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
            return value, J.T @ grad, J.T @ info @ J

        for there in (low if high is None else high, low):
            found = _proven(on_end, there[2], lambda v: inside(np.r_[v, v[1]]))
            if found is not None:
                break
        else:
            return None
        begin = np.r_[found[0], found[0][1]]
        slope = self.above(piece, begin)[1][2]
        if slope >= 0:
            top = settled(with_push(0.0, slope), begin)
        else:
            begin[2] *= 0.5
            top = settled(with_push(0.0, 0.0), begin)
        return None if top is None else (top, False)

    def slope_at_the_best(self, piece: _Piece, near: _Array) -> float:
        """A number that the slope in ``t`` of the ceiling of a piece, into
        the piece at the very best ``(a, b)`` of its start, is not above;
        ``near`` is what a search found for that. Infinite where there is no
        such number. See *None* in the module's docstring."""
        # (within 1e-6 in the measure is not near enough)
        for _ in range(3):
            _, slope, info = self.above(piece, np.r_[near, 0.0])
            near = near + np.linalg.solve(info[:2, :2], slope[:2])
        if not (np.all(np.isfinite(near)) and near[1] > 0):
            return np.inf
        first = np.r_[near, 0.0]
        S = inverse_root(self.above(piece, first)[2][:2, :2])
        if S is None:
            return np.inf
        # The triangle that holds the best
        turn = 2.0 * np.pi * np.arange(3) / 3.0
        points = 1e-4 * np.column_stack([np.cos(turn), np.sin(turn)]) @ S.T
        slopes = np.array(
            [self.above(piece, first + np.r_[q, 0.0])[1][:2] for q in points]
        )
        if not np.all(np.isfinite(slopes)):
            return np.inf
        G, sides = slopes @ S, np.sum(slopes * points, axis=1)
        mix = np.linalg.solve(np.vstack([G.T, [1e-4] * 3]), [0.0, 0.0, 1e-4])
        if not np.min(mix) > 1e-3:
            return np.inf
        pairs = [[1, 2], [0, 2], [0, 1]]
        holds = np.array([np.linalg.solve(G[k], sides[k]) for k in pairs])
        holds = near + holds @ S.T

        # On which side of its best place each row can be at the best
        def side(row: _Array, best: _Array) -> "tuple[_Array, _Array]":
            z = holds @ row[:, :2].T
            above, below = best.min(axis=0), best.max(axis=0)
            return above > z.max(axis=0), below < z.min(axis=0)

        w = holds @ piece.width[:, :2].T
        if not np.all(w > 0):
            return np.inf
        ties = np.zeros((3, piece.n_tied.size))
        up, down = (
            np.concatenate(pair)
            for pair in zip(
                side(piece.low, _best_place(self.law, w)),
                side(piece.tie_low, ties),
            )
        )
        moves = np.any(piece.low != piece.high, axis=1)
        moves = np.r_[moves, np.ones(piece.n_tied.size, dtype=bool)]
        open_ = np.flatnonzero(moves & ~np.logical_or(up, down))
        if open_.size > 4:
            return np.inf
        most = -np.inf
        for choice in itertools.product([False, True], repeat=open_.size):
            on = up.copy()
            on[open_] = choice
            held = (on[: len(w[0])], on[len(w[0]) :])
            _, slope, info = self.above(piece, first, held)
            inner = info[:2, :2]
            cross = np.linalg.solve(inner, info[:2, 2])
            bend = max(float(info[2, 2] - info[:2, 2] @ cross), 0.0)
            back = 1e-6 / max(np.sqrt(bend), 1.0 / near[1])
            # (beside the best for t = -back, where the slope in (a, b) is
            # next to nothing)
            at = near + np.linalg.solve(inner, slope[:2]) + back * cross
            slope = self.above(piece, np.r_[at, -back], held)[1]
            if not np.all(np.isfinite(slope)):
                return np.inf
            more = float(np.max((holds - at) @ slope[:2])) / back
            most = max(most, float(slope[2]) + more)
        return most

    def falls(self, piece: _Piece, near: _Array) -> bool:
        """Whether the ceiling falls into the piece from the very best
        ``(a, b)`` of its start, by far more than rounding. (``t`` is in the
        units of ``b``, so that ``b`` times the slope is the same in any unit
        of age.)"""
        try:
            slope = self.slope_at_the_best(piece, near)
            return bool(near[1] * slope < -_FAR_BELOW * self.n)
        except np.linalg.LinAlgError:
            return False

    def params(self, e: float, v: _Array) -> _Array:
        """The parameters, the offset first, at ``e < 1``."""
        s = self.s(e)
        beta = v[1] / s
        alpha = v[0] + beta * np.log(s)
        return np.r_[self.offset(e), self.back(alpha, beta)]


def _proven(at: Any, begin: _Array, inside: Any) -> "tuple | None":
    """The highest point of a concave function and the most that it can be
    short by."""
    seen: dict = {}

    def get(v: _Array) -> tuple:
        key = v.tobytes()
        if key not in seen:
            seen[key] = at(v)
        return seen[key]

    kept = None
    for _ in range(4):
        proof = prove(lambda v: get(v)[:2], lambda v: get(v)[2], begin, inside)
        if proof.short_by is None or not proof.holds:
            break
        begin, kept = proof.at, (proof.at, proof.short_by)
        if proof.short_by <= _BENT:
            break
        # (proven, but with less to spare than the pieces need)
        _, grad, info = get(begin)
        nearer = begin + finite_lstsq(info, grad, rcond=None)[0]
        if not inside(nearer):
            break
        begin = nearer
    return kept


def _end(rows: Spacings) -> float:
    """The first age known to follow the offset."""
    return float(np.min(rows.ages, initial=rows.found))


def _after(rows: Spacings, end: float) -> _Array:
    """The ends of the ranges of units that failed after ``end``."""
    after = rows.low > end
    return np.concatenate([rows.low[after], rows.high[after]])


#: What to do where no offset is best, and where that is for too few ages
HOLD_IT = (
    "Hold the offset at a value you know, fixed={'gamma': value}, or fit "
    "without offset=True"
)
FEW_AGES = (
    "An offset needs failures at three different ages: hold it at a value you "
    "know, fixed={'gamma': value}, or fit without offset=True"
)


def too_few_ages(dist: Any, rows: Spacings) -> "Verdict | None":
    """What is known where no unit is known to have failed between two ages
    that are both after ``t0``, the first by which one had failed (Theorem 34
    of ``other_measures.rst`` for a Weibull, 34a for a LogNormal and a
    LogLogistic); ``None`` for other data and families.

    The failures are then at one age ``x`` after ``t0`` at most. With the
    chances to fail by those two ages held, the chance to fail by an age
    between them falls as the offset does, and that by any other age and the
    density at ``x`` rise. So a farther offset is better for some rows, and a
    nearer one for others.

    A first failure that is tied, with none known before it (Theorem 11), must
    be ruled out first: :func:`no_answer` does."""
    if family_of(dist) not in _FAMILIES:
        return None
    end = _end(rows)
    later = rows.ages > end
    if np.sum(later) > 1 or _after(rows, end).size:
        return None
    if not np.any(later):
        return Verdict(
            None,
            "no unit is known to have failed between two ages later than the "
            f"first by which one had, {end:g}",
        )
    x = float(rows.ages[later][0])
    left, right, low, high = rows.left, rows.right, rows.low, rows.high
    farther = (
        rows.ties[later][0] > 1
        or np.any(left > x)
        or np.any((right > end) & (right < x))
        or np.any((low == end) & (high > x))
    )
    nearer = (
        np.any(right > x)
        or np.any((left > end) & (left < x))
        or np.any((low <= end) & (high > end) & (high < x))
    )
    only = f"{end:g} and {x:g} are the only two ages by which failures"
    if (
        np.any((low < end) & (high > x))
        or farther
        and (nearer or np.any(right < end) or np.any(low < end))
    ):
        return Verdict(
            None,
            f"{only} are told apart, and some units speak for a farther "
            "offset and others for a nearer",
        )
    if farther:
        return Verdict(
            False,
            f"{only} are told apart, and a farther offset always spaces the "
            "data better",
        )
    if nearer:
        return Verdict(
            False,
            f"{only} are told apart, and an offset nearer to {end:g} always "
            "spaces the data better",
        )
    return Verdict(
        None,
        f"{only} are told apart, and many offsets space the data equally well",
    )


def first_is_tied(rows: Spacings) -> bool:
    """Whether several units failed at the first age, and none is known to
    have failed before it (Theorem 11)."""
    return bool(
        rows.ages.size and rows.ages[0] <= rows.found and rows.ties[0] > 1
    )


def no_answer(dist: Any, rows: Spacings) -> "Verdict | None":
    """What is known of the best offset before any search: a first failure
    that is tied, or too few ages (:func:`too_few_ages`)."""
    if first_is_tied(rows):
        return Verdict(
            False,
            f"{rows.ties[0]:g} units failed at the first age "
            f"({rows.ages[0]:g}), whose density has no upper limit as the "
            "offset closes on it",
        )
    return too_few_ages(dist, rows)


def best_offset(
    dist: Any,
    rows: Spacings,
    params: "npt.ArrayLike | None" = None,
    most: int = _MOST_PIECES,
) -> "Verdict | None":
    """Whether ``dist`` with an offset has a best product of spacings on
    ``rows``, with no window and every parameter free, and how far below it
    ``params`` (the offset first) can be; ``None`` for a family that this is
    not known for.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.offset_spacings import (
    ...     best_offset,
    ... )
    >>> from surpyval.univariate.parametric.fitters.spacings_proof import (
    ...     spacings_of,
    ... )
    >>> x = [11.0, 12.5, 14.0, 17.0, 21.0, 30.0]
    >>> model = sp.Weibull.fit(x, how="MPS", offset=True)
    >>> rows = spacings_of(x, [0] * 6, [1] * 6)
    >>> found = best_offset(sp.Weibull, rows, [model.gamma, *model.params])
    >>> found.exists, found.short_by < 1e-5
    (True, True)
    >>> rows = spacings_of([1.0, 1.0, 2.0, 5.0], [0] * 4, [1] * 4)
    >>> best_offset(sp.Weibull, rows).exists
    False
    """
    if family_of(dist) not in _FAMILIES or not np.isfinite(_end(rows)):
        return None
    known = no_answer(dist, rows)
    if known is not None:
        return known
    with np.errstate(all="ignore"):
        return _search(_Offsets(dist, rows), params, most)


def beats_the_limit(dist: Any, rows: Spacings, params: npt.ArrayLike) -> bool:
    """Whether ``params``, the offset first, space the data better than any
    limit law, which proves that there is a best answer: a quick test."""
    if family_of(dist) not in _FAMILIES or not np.isfinite(_end(rows)):
        return False
    if no_answer(dist, rows) is not None:
        return False
    with np.errstate(all="ignore"):
        over = _Offsets(dist, rows)
        limit = over.best_at(1.0, over.start(1.0))
        own = _own(over, np.asarray(params, dtype=float))
    return limit is not None and own is not None and own[1] > limit[1]


def _own(over: _Offsets, params: _Array) -> "tuple[float, float] | None":
    """Where ``params`` are on the scale of the offsets, and their measure;
    ``None`` where that has no digits."""
    s = 1.0 / (over.middle - params[0])
    e = float(over.at(params[0]))
    alpha, beta = over.to(params[1:])
    at = np.array([alpha - beta * np.log(s), beta * s])
    if not (np.all(np.isfinite(at)) and 0 < e < 1 and at[1] > 0):
        return None
    return float(e), over.above(over.piece(e, e), np.r_[at, 0.0])[0]


def _search(over: _Offsets, params: Any, most: int) -> Verdict:
    not_known = Verdict(None, "the ceiling over the offsets did not settle it")
    nodes = [1.0, 0.8, 0.6, 0.4, 0.25, 0.1, 1e-2, 1e-4, 1e-8]
    nodes += [1e-16, 1e-32, 1e-64, 1e-128, 1e-256]
    own = None
    if params is not None:
        asked = _own(over, np.asarray(params, dtype=float))
        if asked is not None:
            e, own = asked
            # (beside the limit law it would only make a piece too short to
            # tell from it)
            if e < 0.999:
                near = over.corners[np.argsort(np.abs(over.corners - e))[:1]]
                nodes = sorted({*nodes, e, *near.tolist()}, reverse=True)
    best_at: dict = {}
    last = over.start(1.0)
    for e in nodes:
        found = over.best_at(e, last)
        if found is None:
            return not_known
        best_at[e], last = found, found[2]
    limit = best_at[1.0]

    # The pieces, the highest ceiling first
    heap: list = []

    def add(e: float, f: float) -> None:
        found = over.ceiling(e, f, best_at[e], best_at.get(f))
        # (a piece without one is halved: a shorter one is easier)
        top, at_end = found or (np.inf, False)
        heapq.heappush(heap, (-top, e, f, at_end))

    for e, f in zip(nodes, nodes[1:] + [0.0]):
        add(e, f)
    for _ in range(most):
        top, e, f, at_end = heap[0]
        member, value = _best_member(best_at)
        floor = max(limit[0], value)
        # A ceiling that is the limit law's own is no member's
        beside = e == 1.0 and at_end
        others = [h for h in heap[1:3]] if beside else heap[:1]
        highest = max((-h[0] for h in others), default=-np.inf)
        if (
            beside
            and limit[0] >= value
            and highest < limit[0] - _FAR_BELOW * over.n
            and -top <= limit[1] + PROVEN_WITHIN
        ):
            return Verdict(
                False,
                "every member's product of spacings is below that of the law "
                "it tends to as the offset falls without bound",
            )
        if -top <= floor + 0.5 * PROVEN_WITHIN and value > limit[1]:
            break
        if beside:
            # (it is done: the next piece is the one to halve)
            top, e, f, at_end = heapq.nsmallest(2, heap)[1]
        if f == 0 and e < 1e-300:
            return not_known
        split = over.cut(e, f)
        if not f < split < e:
            return not_known
        found = over.best_at(split, best_at[e][2])
        if found is None:
            return not_known
        best_at[split] = found
        heap.remove((top, e, f, at_end))
        heapq.heapify(heap)
        add(e, split)
        add(split, f)
    else:
        exists = True if max(value, own or -np.inf) > limit[1] else None
        return not_known._replace(exists=exists)
    top = -heap[0][0]
    if own is None:
        return Verdict(True, better=over.params(member, best_at[member][2]))
    better = None
    # (a search by slopes ends beside a corner, which is the answer itself)
    corner = value > own and member in over.corners
    if corner or value > own + PROVEN_WITHIN:
        better = over.params(member, best_at[member][2])
    return Verdict(True, "", max(top - own, 0.0), better)


def _best_member(best_at: dict) -> "tuple[float, float]":
    """The offset with the highest measure found, and that measure."""
    e = max((e for e in best_at if e < 1.0), key=lambda e: best_at[e][0])
    return e, best_at[e][0]
