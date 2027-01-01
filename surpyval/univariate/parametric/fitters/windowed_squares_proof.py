r"""Whether a least-squares fit to units seen through windows has a best
answer, and the proof that a fit by ``how="MSE"`` is it, for the laws whose
cumulative hazard is a power of the age (a Weibull, an Exponential, a
Rayleigh) or an exponential of it (a Gumbel; a GumbelLEV is one the other way
round).

The points are chances of failure *given the window*
(``squares_in_a_window``), so the measure is

.. math::

    S = \sum_i w_i \{F_i - p_i\}^2 , \qquad
    F_i = \frac{1 - e^{-D_i}}{1 - e^{-E_i}} ,

with :math:`D_i = H(x_i) - H(a_i)` and :math:`E_i = H(b_i) - H(a_i)` for the
window :math:`(a_i, b_i]` of the point, and the denominator 1 for a window
without an end. ``y`` is the age or its log and :math:`H = e^{\beta (y - m)}`.

The two coordinates
-------------------
``P`` is the last of the ages, ``A`` the first of the starts, and
:math:`h = H(P) - H(A)`. Then :math:`D_i = h \rho_i(\beta)` with

.. math::

    \rho_i(\beta) = \frac{e^{\beta y_i} - e^{\beta a_i}}
    {e^{\beta P} - e^{\beta A}} ,

and :math:`E_i = h \sigma_i(\beta)`, the same of :math:`b_i`. Where all share
one window :math:`F_i` rises with ``h`` and falls as :math:`\beta` rises: the
first as :math:`(1 - e^{-h \rho}) / (1 - e^{-h \sigma})` does for :math:`\rho
\le \sigma`; the second as :math:`\rho_i` falls and :math:`\sigma_i` rises. So
over a rectangle of :math:`(h, \beta)` it lies between its values at two
corners, and ``S`` is at least the sum of the squares of how far the
:math:`p_i` are outside those ranges. The sides may be 0 and infinite.

The limits
----------
Members have :math:`0 < h, \beta < \infty`. The rest of the square is what
they tend to:

- :math:`\beta = 0`: a hazard that is even over ``y``, so for a Weibull one
  that falls as :math:`1 / x`. Where some points have no start these have the
  chance :math:`1 - e^{-h}` (1 with an end), beside an even hazard next to 0
  for the others; or, with :math:`h = \infty`, they fail at once beside any
  even hazard;
- :math:`h = 0`: with an end to the window the power law :math:`F_i =
  \rho_i / \sigma_i`, without one no failure at all;
- :math:`h = \infty`: every unit fails at once;
- both :math:`h` and :math:`\beta` large: *a step*, as without a window: 0
  before some age, any ``q`` at it, and 1 after it. That corner is covered by
  rectangles of ``m`` and :math:`\beta` instead.

So there is a best answer exactly when some member is no worse than each of
these. The look goes over the closed square, and says of the lowest law in it
whether it is a member or a limit.

Near the lowest law the ranges are too rough. The second derivatives of ``S``
in :math:`(h, \beta)`, which are finite at :math:`h = 0` and :math:`\beta = 0`
too, are put between two numbers over a rectangle, factor by factor: every
factor is one of :math:`\tilde\kappa(t) = \log\{(1 - e^{-t}) / t\}`, its slope,
which rises, and its second derivative, which falls. ``S`` is then above a
parabola over the rectangle.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from . import _line_laws as laws
from .concave import family_of
from .spacings_proof import _LINES
from .squares_in_a_window import Seen
from .windowed_edges import apart, nearest_step

_Array = npt.NDArray[np.float64]

#: Where a look for ever larger hazards, or ever steeper laws, is given up
_ENDLESS = 1e12

#: The most work of a look: rectangles times points, and what a round of cuts
#: takes at least, however few are left
_MOST = 4_000_000
_A_ROUND = 2_000
#: What a sum of squares has to be above another by to be taken for more: a
#: share of it, and this
_MORE = 1e-9
_NOTHING = 1e-13
#: What rounding can add to one, over its size
_ROUNDING = 1e-14
#: Chances that differ by less may do so by rounding (Turnbull's)
_LEVEL = 1e-9
#: Ages, and ends of windows, nearer each other than this share of the range of
#: the ages are not told apart well enough by steep laws
_TOLD_APART = 1e-10


# -- three functions of one number, for t from 0 to infinity ------------------


def _log_share(t: _Array) -> _Array:
    """``log((1 - exp(-t)) / t)``: 0 at 0, and falling."""
    with np.errstate(all="ignore"):
        out = np.log(-np.expm1(-t)) - np.log(t)
        return np.where(t < 1e-5, -0.5 * t + t**2 / 24.0, out)


def _slope(t: _Array) -> _Array:
    """Its slope ``1 / (exp(t) - 1) - 1 / t``: -1/2 at 0, rising to 0."""
    with np.errstate(all="ignore"):
        out = 1.0 / np.expm1(t) - 1.0 / t
        near = -0.5 + t / 12.0 - t**3 / 720.0 + t**5 / 30240.0
        near = near - t**7 / 1209600.0 + t**9 / 47900160.0
    return np.where(t < 0.25, near, np.where(np.isinf(t), 0.0, out))


def _bend(t: _Array) -> _Array:
    """The slope of that, ``1 / t^2 - 1 / (4 sinh(t / 2)^2)``: 1/12 at 0,
    falling to 0."""
    with np.errstate(all="ignore"):
        half = np.exp(-0.5 * t) / -np.expm1(-t)
        out = 1.0 / t**2 - half**2
        near = 1.0 / 12.0 - t**2 / 240.0 + t**4 / 6048.0 - t**6 / 172800.0
        near = near + t**8 / 5322240.0 - 7601.0 * t**10 / 1307674368000.0
    return np.where(t < 0.25, near, np.where(np.isinf(t), 0.0, out))


def _by_slope(t: _Array) -> _Array:
    """``t`` times ``_slope``: 0 at 0, falling to -1."""
    with np.errstate(all="ignore"):
        return np.where(t > 1e3, -1.0, t * _slope(t))


def _by_bend(t: _Array) -> _Array:
    """``t^2`` times ``_bend``: 0 at 0, rising to 1."""
    with np.errstate(all="ignore"):
        return np.where(t > 1e3, 1.0, t**2 * _bend(t))


def _over(h: _Array, rho: _Array, power: int) -> _Array:
    """``rho k'(h rho)`` for the power 1, and ``rho^2 k''(h rho)`` for 2, with
    ``k`` being ``_log_share``, also where ``rho`` is past the largest
    number."""
    of, by = (_slope, _by_slope) if power == 1 else (_bend, _by_bend)
    with np.errstate(all="ignore"):
        t = np.where(h == 0, 0.0, h * rho)
        near = rho**power * of(t)
        return np.where(t > 1.0, by(t) / h**power, near)


# -- numbers known to lie between two others ----------------------------------


def _times(a: Any, b: Any) -> Any:
    """The range of a product."""
    with np.errstate(invalid="ignore"):
        four = [
            np.where((p == 0) | (q == 0), 0.0, p * q) for p in a for q in b
        ]
    return np.minimum.reduce(four), np.maximum.reduce(four)


def _plus(*ranges: Any) -> Any:
    return sum(r[0] for r in ranges), sum(r[1] for r in ranges)


def _less(a: Any, b: Any) -> Any:
    return a[0] - b[1], a[1] - b[0]


def _square(a: Any) -> Any:
    low, high = a[0] ** 2, a[1] ** 2
    inside = (a[0] < 0) & (a[1] > 0)
    return np.where(inside, 0.0, np.minimum(low, high)), np.maximum(low, high)


# -- the points ---------------------------------------------------------------


class Windowed(NamedTuple):
    """The points as ages from -1 to 0 (the last), a row each."""

    y: _Array
    p: _Array
    weight: _Array
    #: The start and the end of the window of each, infinite for none
    a: _Array
    b: _Array
    #: From the start to the age, from the age to the end, and from the start
    #: to the end: each from the ages as given, as two that are far from the
    #: last one can be one number, measured from it
    since: _Array
    till: _Array
    span: _Array
    #: The part of the sum of squares that no law changes
    rest: float
    #: The last age, and what the ages were divided by
    last: float
    wide: float
    #: The least distance between two ages, or an age and an end of its window,
    #: over the range of the ages
    finest: float
    #: Whether the ages are logs, whether they were turned round, and the
    #: only slope of the family where it has one
    logs: bool
    turned: bool
    only: "float | None"
    line: Any


#: What there is one of for each point, but for its weight
_ROWS = ("y", "p", "a", "b", "since", "till", "span")


def windowed_points(
    dist: Any,
    x: npt.ArrayLike,
    p: npt.ArrayLike,
    start: npt.ArrayLike,
    end: npt.ArrayLike,
) -> "Windowed | None":
    """The points ``(x, p)`` in the windows ``(start, end]``, those at one age
    in one window taken together; ``None`` for a family this is not known
    for, or no point that a law changes.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.windowed_squares_proof import (  # noqa: E501
    ...     windowed_points,
    ... )
    >>> seen = windowed_points(
    ...     sp.Gumbel, [2, 4, 6], [0.2, 0.5, 0.7], [1] * 3, [8] * 3
    ... )
    >>> seen.y.tolist(), seen.a.tolist(), seen.b.tolist()
    ([-1.0, -0.5, 0.0], [-1.25, -1.25, -1.25], [0.5, 0.5, 0.5])
    """
    line = _LINES.get(family_of(dist))
    if line is None or line.law not in (laws.SMALLEST, laws.LARGEST):
        return None
    ages, q, a, b = (np.asarray(v, dtype=float) for v in (x, p, start, end))
    keep, outside = np.isfinite(ages), 0.0
    if line.logs:
        # (every member has a chance of 0 there)
        outside = float(np.sum(q[keep & (ages <= 0)] ** 2))
        keep &= ages > 0
        a = np.maximum(a, 0.0)
    if not np.any(keep):
        return None
    # (at the start every member has a chance of 0, and at the end of 1)
    here = (ages <= a) | (ages >= b)
    outside += float(np.sum((q - (ages >= b))[here & keep] ** 2))
    keep &= ~here
    if not np.any(keep):
        return None
    turned = line.law is laws.LARGEST
    q = 1.0 - q[keep] if turned else q[keep]
    rows, at = np.unique(
        np.column_stack([ages, a, b])[keep], axis=0, return_inverse=True
    )
    at = np.ravel(at)
    weight = np.bincount(at).astype(float)
    mean = np.bincount(at, q) / weight
    rest = float(np.sum((q - mean[at]) ** 2)) + outside
    ages, a, b = rows.T
    least, most = np.min(ages), np.max(ages)
    wide = float(apart(most, least, line.logs)) or 1.0
    own = least if turned else most
    last = float(np.log(own) if line.logs else own)
    y, first, final = (apart(v, own, line.logs) / wide for v in (ages, a, b))
    since, till, span = (
        apart(u, v, line.logs) / wide
        for u, v in ((ages, a), (b, ages), (b, a))
    )
    each = np.unique(ages)
    gaps = [apart(each[1:], each[:-1], line.logs) / wide, since, till]
    finest = float(np.min(np.concatenate(gaps), initial=1.0))
    if turned:
        y, first, final, last = -y, -final, -first, -last
        since, till = till, since
    only = None if line.only is None else float(line.only) * wide
    return Windowed(
        *(y, mean, weight, first, final, since, till, span),
        *(rest, last, wide, finest, line.logs, turned, only, line),
    )


# -- the sum of squares over (h, beta) ----------------------------------------


class _Plane:
    """The sum of squares over ``(h, beta)``, ``beta`` in units of one over the
    range of the ages. Everything takes a column of each, and gives a row for
    each and a column for each point."""

    def __init__(self, points: Windowed) -> None:
        self.points = points
        self.first = float(np.min(points.a))
        self.ended = np.isfinite(points.b)
        #: Those for which ``F`` is highest and lowest at two corners
        self.level = (points.a == self.first) & (points.b >= 0.0)
        #: Each age, and each end (the last age for none), and how far that is
        #: from the start (1 for none)
        lone = np.isneginf(points.a)
        self._end = np.where(self.ended, points.b, 0.0)
        span = np.where(self.ended, points.span, -points.a)
        self._age = points.y, np.where(lone, 1.0, points.since)
        self._until = self._end, np.where(lone, 1.0, span)

    # The log of rho (for the age) or of sigma (for the end), and its slopes

    def _log_rho(self, beta: _Array, to: _Array, size: _Array) -> _Array:
        a, first = self.points.a, self.first
        with np.errstate(all="ignore"):
            out = np.where(to == 0, 0.0, beta * to)
            lone = np.isneginf(a)
            if np.isneginf(first):
                # (1 - exp(-beta (y - a)), over 1)
                own = np.log(-np.expm1(-beta * size))
                return out + np.where(lone, 0.0, own)
            own = _log_share(beta * size) + np.log(size)
            whole = _log_share(beta * -first) + np.log(-first)
            # (both fall as -log(beta), so at its limit neither matters)
            far = np.isinf(beta)
            return out + np.where(far, 0.0, own - np.where(far, 0.0, whole))

    def _slopes(
        self, low: _Array, high: _Array, to: _Array, size: _Array
    ) -> "tuple[Any, Any]":
        """The ranges of the first and the second derivative of the log of
        rho, by ``beta`` between two."""
        a, first = self.points.a, self.first
        lone = np.isneginf(a)
        one: Any
        two: Any
        with np.errstate(all="ignore"):
            one = size * _slope(low * size), size * _slope(high * size)
            two = size**2 * _bend(high * size), size**2 * _bend(low * size)
            if np.isneginf(first):
                one = one[0] + 1.0 / high, one[1] + 1.0 / low
                two = two[0] - 1.0 / low**2, two[1] - 1.0 / high**2
                one, two = (
                    tuple(np.where(lone, 0.0, v) for v in r)
                    for r in (one, two)
                )
            else:
                L = -first
                whole = L * _slope(low * L), L * _slope(high * L)
                one = _less(one, whole)
                same = L**2 * _bend(high * L), L**2 * _bend(low * L)
                two = _less(two, same)
                # (one window from the first start to the last age)
                alike = (a == first) & (to == 0)
                one, two = (
                    tuple(np.where(alike, 0.0, v) for v in r)
                    for r in (one, two)
                )
        return (one[0] + to, one[1] + to), two

    def _log_rhos(
        self, low: _Array, high: _Array, to: _Array, size: _Array
    ) -> Any:
        """The range of the log of rho by ``beta`` between two."""
        ends = self._log_rho(low, to, size), self._log_rho(high, to, size)
        hull = np.minimum(*ends), np.maximum(*ends)
        if np.all(self.level):
            return hull
        a, first, same = self.points.a, self.first, self.level
        with np.errstate(all="ignore"):
            # Part by part ...
            lone = np.isneginf(a)
            line = (
                np.where(to == 0, 0.0, low * to),
                np.where(to == 0, 0.0, high * to),
            )
            line = np.minimum(*line), np.maximum(*line)
            own = tuple(
                np.where(lone, 0.0, np.log(-np.expm1(-v * size)))
                for v in (low, high)
            )
            whole = tuple(
                (
                    np.zeros_like(v)
                    if np.isneginf(first)
                    else np.log(-np.expm1(v * first))
                )
                for v in (low, high)
            )
            parts = _less(_plus(line, own), whole)
            # ... and by the slope
            slope = self._slopes(low, high, to, size)[0]
            wide = high - low
            down = np.fmin(slope[0], 0.0) * wide
            up = np.fmax(slope[1], 0.0) * wide
            lower = np.fmax(parts[0], ends[0] + down)
            upper = np.fmin(parts[1], ends[0] + up)
            lower = np.where(np.isnan(lower), -np.inf, lower)
            upper = np.where(np.isnan(upper), np.inf, upper)
        return (
            np.where(same, hull[0], np.minimum(lower, hull[0])),
            np.where(same, hull[1], np.maximum(upper, hull[1])),
        )

    def chance(self, h: _Array, beta: _Array) -> _Array:
        """``F`` at each ``(h, beta)``, either of which can be 0 or, not both
        at once, infinite."""
        h, beta = h[:, None], beta[:, None]
        rho = self._log_rho(beta, *self._age)
        sigma = self._log_rho(beta, *self._until)
        share = self._log_share_of_end(beta)
        return self._given(h, rho, sigma, share)

    def _log_share_of_end(self, beta: _Array) -> _Array:
        """The log of ``rho / sigma``, which falls as ``beta`` rises."""
        lone, one, two = (
            np.isneginf(self.points.a),
            self._age[1],
            self._until[1],
        )
        with np.errstate(all="ignore"):
            out = -beta * np.where(self.ended, self.points.till, 1.0)
            own = _log_share(beta * one) - _log_share(beta * two)
            own = own + np.log(one / two)
            own = np.where(np.isinf(beta) | lone, 0.0, own)
        return np.where(self.ended, out + own, 0.0)

    def _given(self, h: Any, rho: Any, sigma: Any, share: Any) -> _Array:
        """``(1 - exp(-h rho)) / (1 - exp(-h sigma))`` by the logs. With a
        ``rho`` and a ``sigma`` from two places, of which the first can be the
        larger, a number that is no less."""
        with np.errstate(all="ignore"):
            top = np.where(h == 0, 0.0, h * np.exp(rho))
            top = np.where(np.isinf(h), np.inf, top)
            end = np.where(h == 0, 0.0, h * np.exp(sigma))
            end = np.where(np.isinf(h), np.inf, end)
            small = end < 1e-8
            by = np.where(small, 1.0, -np.expm1(-end))
            out = np.where(
                small,
                np.exp(share) * (1.0 + 0.5 * np.maximum(end - top, 0.0)),
                -np.expm1(-top) / by,
            )
            return np.where(self.ended, out, -np.expm1(-top))

    def chances(self, h: Any, beta: Any) -> Any:
        """The range of ``F`` over rectangles."""
        low, high = self.chance(h[0], beta[1]), self.chance(h[1], beta[0])
        if np.all(self.level):
            return low, high
        h0, h1, b0, b1 = (v[:, None] for v in (*h, *beta))
        rho = self._log_rhos(b0, b1, *self._age)
        sigma = self._log_rhos(b0, b1, *self._until)
        shares = self._log_share_of_end(b1), self._log_share_of_end(b0)
        # ``F`` rises with ``h sigma`` and with ``rho / sigma``
        lower, upper = (
            self._given(
                hs,
                np.where(self.ended, share + end, own),
                end,
                share,
            )
            for hs, own, end, share in zip((h0, h1), rho, sigma, shares)
        )
        # ... and with ``h`` and ``rho``, and falls as ``sigma`` rises
        with np.errstate(invalid="ignore"):
            # (no number where both round to 0, and then neither counts)
            other = [
                self._given(hs, own, end, np.minimum(own - end, 0.0))
                for hs, own, end in zip((h0, h1), rho, sigma[::-1])
            ]
        lower = np.fmax(lower, other[0])
        upper = np.fmin(upper, np.fmin(other[1], 1.0))
        return (
            np.where(self.level, low, lower),
            np.where(self.level, high, upper),
        )

    def least(self, low: _Array, high: _Array) -> _Array:
        """The least sum of squares with each ``F`` between two."""
        p = self.points.p
        off = np.maximum(low - p, 0.0) + np.maximum(p - high, 0.0)
        return off**2 @ self.points.weight + self.points.rest

    def squares(self, h: float, beta: float) -> float:
        F = self.chance(np.array([h]), np.array([beta]))
        return float(self.least(F, F)[0])

    def slopes(self, h: Any, beta: Any) -> "tuple[_Array, _Array, _Array]":
        """The sum of squares in the middle of rectangles with finite sides,
        its gradient there, and of its second derivatives over the rectangle
        the least of the ``hh`` and of the ``beta beta``, and the range of the
        ``h beta``. The last are bounds where the ends of both sides are above
        0 (Theorem 36b). At a single point with ``h`` or ``beta`` at 0 the
        ``beta beta`` can be wrong, for points with and without a start
        together: there they are for the length of a step alone."""
        points, w = self.points, self.points.weight
        middle = tuple((0.5 * (v[0] + v[1]),) * 2 for v in (h, beta))
        F, one = self._derivatives(*middle)[:2]
        off = F[0] - points.p
        value = off**2 @ w + points.rest
        with np.errstate(all="ignore"):
            slope = np.column_stack([2.0 * (off * v[0]) @ w for v in one])
            F, one, two = self._derivatives(h, beta)
            off = F[0] - points.p, F[1] - points.p
            hh = _plus(_square(one[0]), _times(off, two[0]))
            hb = _plus(_times(*one), _times(off, two[1]))
            bb = _plus(_square(one[1]), _times(off, two[2]))
            bends = 2.0 * np.column_stack([v @ w for v in (hh[0], bb[0], *hb)])
        return value, slope, bends

    def _derivatives(self, h: Any, beta: Any) -> Any:
        """The ranges of ``F``, of its two first and of its three second
        derivatives (``hh``, ``h beta``, ``beta beta``) over rectangles."""
        F = self.chances(h, beta)
        h, beta = (tuple(v[:, None] for v in r) for r in (h, beta))
        with np.errstate(all="ignore"):
            one, two = self._without_an_end(h, beta)
            if np.any(self.ended):
                ended = self._with_an_end(F, h, beta)
                one, two = (
                    [
                        tuple(np.where(self.ended, v, u) for v, u in zip(*w))
                        for w in zip(*both)
                    ]
                    for both in zip(ended, (one, two))
                )
            started = np.isneginf(self.first) & np.isfinite(self.points.a)
            if np.any(started):
                # (both hold: whichever is the narrower)
                other = self._by_rho_itself(F, h, beta)
                one, two = (
                    [
                        (
                            np.where(started, np.fmax(u[0], v[0]), u[0]),
                            np.where(started, np.fmin(u[1], v[1]), u[1]),
                        )
                        for u, v in zip(*both)
                    ]
                    for both in zip((one, two), other)
                )
        return F, one, two

    def _by_rho_itself(self, F: Any, h: Any, beta: Any) -> Any:
        """The same for the points that have a start where others have none,
        by the slopes of ``rho = exp(beta y) - exp(beta a)`` and not of its
        log, which have no bound where ``beta`` goes to 0."""
        y, a, b = self.points.y, self.points.a, self._end
        a = np.where(np.isfinite(a), a, y - 1.0)
        # (numbers that could overflow are none)
        known = beta[1] * np.maximum(b, 0.0) < 300.0

        def of(to: _Array, size: _Array) -> Any:
            # exp(beta t), and its slopes t exp(beta t) and t^2 exp(beta t),
            # of which the first rises with beta
            def ends(t: _Array, power: int) -> Any:
                two = tuple(t**power * np.exp(v * t) for v in beta)
                return np.minimum(*two), np.maximum(*two)

            logs = self._log_rhos(beta[0], beta[1], to, size)
            rho = np.exp(logs[0]), np.exp(logs[1])
            return rho, *(_less(ends(to, k), ends(a, k)) for k in (1, 2))

        rho, rho1, rho2 = of(*self._age)
        D, D1, D2 = (_times(h, v) for v in (rho, rho1, rho2))
        out = np.exp(-D[1]), np.exp(-D[0])
        less = 1.0 - D[1], 1.0 - D[0]
        bent = _less(D2, _square(D1))
        plain = [
            _times(rho, out),
            _times(D1, out),
            _times((-(rho[1] ** 2), -(rho[0] ** 2)), out),
            _times(_times(rho1, out), less),
            _times(bent, out),
        ]
        parts = []
        for to, size in (self._age, self._until):
            rho, rho1, rho2 = of(to, size)
            D, D1, D2 = (_times(h, v) for v in (rho, rho1, rho2))
            k1 = _slope(D[0]), _slope(D[1])
            k2 = _bend(D[1]), _bend(D[0])
            # ... and of the log of the share rho / sigma
            s1 = tuple(to + size * _slope(v * size) for v in beta)
            s2 = tuple(size**2 * _bend(v * size) for v in beta[::-1])
            parts.append(
                (
                    _times(rho, k1),
                    _plus(_times(k1, D1), s1),
                    _times(_square(rho), k2),
                    _times(rho1, _plus(k1, _times(D, k2))),
                    _plus(_times(k2, _square(D1)), _times(k1, D2), s2),
                )
            )
        Lh, Lb, Lhh, Lhb, Lbb = (_less(u, v) for u, v in zip(*parts))
        ended = [
            _times(F, Lh),
            _times(F, Lb),
            _times(F, _plus(Lhh, _square(Lh))),
            _times(F, _plus(Lhb, _times(Lh, Lb))),
            _times(F, _plus(Lbb, _square(Lb))),
        ]
        found = [
            tuple(
                np.where(known, np.where(self.ended, v, u), np.nan)
                for v, u in zip(*pair)
            )
            for pair in zip(ended, plain)
        ]
        return found[:2], found[2:]

    def _without_an_end(self, h: Any, beta: Any) -> Any:
        """Of ``1 - exp(-h rho)``."""
        logs = self._log_rhos(beta[0], beta[1], *self._age)
        r1, r2 = self._slopes(beta[0], beta[1], *self._age)
        rho = np.exp(logs[0]), np.exp(logs[1])
        D = h[0] * rho[0], h[1] * rho[1]
        out = np.exp(-D[1]), np.exp(-D[0])
        less = 1.0 - D[1], 1.0 - D[0]
        by_rho, by_D = _times(rho, out), _times(D, out)
        # (t exp(-t) is highest at 1)
        by_D = by_D[0], np.minimum(by_D[1], np.exp(-1.0))
        minus = _times((-rho[1], -rho[0]), by_rho)
        mixed = _times(_times(by_rho, r1), less)
        bent = _plus(r2, _times(_square(r1), less))
        return [by_rho, _times(by_D, r1)], [minus, mixed, _times(by_D, bent)]

    def _with_an_end(self, F: Any, h: Any, beta: Any) -> Any:
        """Of ``exp(L)`` with ``L = k(h rho) - k(h sigma) + log(rho / sigma)``,
        ``k`` being ``_log_share``."""
        parts = []
        for to in (self._age, self._until):
            logs = self._log_rhos(beta[0], beta[1], *to)
            r1, r2 = self._slopes(beta[0], beta[1], *to)
            rho = np.exp(logs[0]), np.exp(logs[1])
            D = tuple(np.where(u == 0, 0.0, u * v) for u, v in zip(h, rho))
            # t k'(t) falls from 0 to -1 and t^2 k''(t) rises from 0 to 1, and
            # so they do where rho is past the largest number
            Dk1 = _by_slope(D[1]), _by_slope(D[0])
            DDk2 = _by_bend(D[0]), _by_bend(D[1])
            # rho k'(h rho) falls with rho and rises with h, and
            # rho^2 k''(h rho) the other way round
            by_h = (
                _over(h[0], rho[1], 1),
                _over(h[1], rho[0], 1),
            )
            by_hh = (
                _over(h[1], rho[0], 2),
                _over(h[0], rho[1], 2),
            )
            squared = _square(r1)
            parts.append(
                (
                    by_h,
                    _plus(_times(Dk1, r1), r1),
                    by_hh,
                    _times(r1, _plus(by_h, _times(h, by_hh))),
                    _plus(
                        _times(Dk1, _plus(squared, r2)),
                        _times(DDk2, squared),
                        r2,
                    ),
                )
            )
        Lh, Lb, Lhh, Lhb, Lbb = (_less(u, v) for u, v in zip(*parts))
        one = [_times(F, Lh), _times(F, Lb)]
        two = [
            _times(F, _plus(Lhh, _square(Lh))),
            _times(F, _plus(Lhb, _times(Lh, Lb))),
            _times(F, _plus(Lbb, _square(Lb))),
        ]
        return one, two

    def steep(self, m: Any, beta: Any) -> Any:
        """The range of ``F`` by the place ``m`` (where the cumulative hazard
        is 1) and ``beta``, over rectangles."""
        m0, m1, b0, b1 = (v[:, None] for v in (*m, *beta))
        points, y, b = self.points, self.points.y, self._end
        till = np.where(self.ended, points.till, -y)
        span = np.where(self.ended, points.span, -points.a)

        def between(to: _Array, size: _Array) -> Any:
            # the log of H(to) (1 - exp(-beta size))
            near, far = to - m1, to - m0
            with np.errstate(all="ignore"):
                low = np.where(near >= 0, b0 * near, b1 * near)
                high = np.where(far > 0, b1 * far, b0 * far)
                low = np.where(near == 0, 0.0, low)
                high = np.where(far == 0, 0.0, high)
                some = size > 0
                return tuple(
                    np.where(some, z + np.log(-np.expm1(-s * size)), -np.inf)
                    for z, s in ((low, b0), (high, b1))
                )

        with np.errstate(all="ignore"):
            D, more = (
                tuple(np.exp(v) for v in between(*pair))
                for pair in ((y, points.since), (b, till))
            )

            def given(top: _Array, after: _Array, none: float) -> _Array:
                # (``none`` where the hazard rounds to 0)
                by = -np.expm1(-(top + after))
                out = -np.expm1(-top)
                over = np.where(out > 0, out / np.where(by > 0, by, 1), none)
                return np.where(self.ended, over, out)

            low = given(D[0], more[1], 0.0)
            high = given(D[1], more[0], 1.0)
            # ``F`` rises with ``H(b) - H(a)`` and with ``rho / sigma`` (by the
            # logs: the first can be past the largest number where the second
            # is next to 0)
            whole = between(b, span)
            shares = self._log_share_of_end(b1), self._log_share_of_end(b0)
            other = [
                self._given(1.0, share + end, end, share)
                for share, end in zip(shares, whole)
            ]
            low = np.where(self.ended, np.fmax(low, other[0]), low)
            high = np.where(self.ended, np.fmin(high, other[1]), high)
        return low, np.minimum(high, 1.0)

    # -- to and from the parameters

    def of(self, params: Any) -> "tuple[float, float]":
        """The ``(h, beta)`` of a member."""
        points = self.points
        m, b = points.line.to(np.asarray(params, dtype=float))
        m = -float(m) if points.turned else float(m)
        beta = float(b) * points.wide
        z = float(b) * (points.last - m)
        own = 1.0 if np.isneginf(self.first) else -np.expm1(beta * self.first)
        with np.errstate(over="ignore"):
            # (infinite for a law that is steep for the range)
            return float(np.exp(z) * own), beta

    def params(self, h: float, beta: float) -> _Array:
        points = self.points
        b = beta / points.wide
        own = 1.0 if np.isneginf(self.first) else -np.expm1(beta * self.first)
        m = points.last - (np.log(h) - np.log(own)) / b
        return np.array(points.line.back(-m if points.turned else m, b))


# -- the look -----------------------------------------------------------------


class Lowest(NamedTuple):
    """The lowest law that a look over all of them and their limits found."""

    #: Its ``(h, beta)``: a limit where one of them is 0
    at: "tuple[float, float]"
    #: Its sum of squares, and the most that another law's can be below it
    value: float
    loss: float
    #: Whether every other law, and every limit, is above it
    alone: bool
    #: Whether every limit is, where that is not so or not settled
    from_limits: bool = False


#: From here on the square of ``h`` is past the numbers of the computer
_FAR_OUT = 1e150


def _polished(plane: _Plane, at: "tuple[float, float]") -> _Array:
    """``at`` moved to the bottom of its valley in the closed quarter plane."""
    now = np.array(at, dtype=float)
    free = np.array([True, plane.points.only is None])
    value = plane.squares(*now)
    for _ in range(100):
        if now[0] > _FAR_OUT:
            break
        sides = tuple((now[k : k + 1],) * 2 for k in (0, 1))
        _, slope, bends = (v[0] for v in plane.slopes(*sides))
        H = np.array([[bends[0], bends[2]], [bends[2], bends[1]]])
        # (the valley of steep laws is straight in the log of h)
        by_log = now[0] > 1.0
        if by_log:
            scale = np.array([now[0], 1.0])
            H = H * np.outer(scale, scale)
            slope = slope * scale
            H[0, 0] += slope[0]
        moves = free & ~((now <= 0) & (slope >= 0))
        if not np.any(moves) or not np.all(np.isfinite(H)):
            break
        unit = 1.0 / np.sqrt(np.maximum(np.abs(np.diag(H)), 1e-300))[moves]
        scaled = H[np.ix_(moves, moves)] * np.outer(unit, unit)
        down = slope[moves] * unit
        sizes, turn = np.linalg.eigh(scaled)
        damped, better = 0.0, False
        for _ in range(40):
            by = np.maximum(np.abs(sizes), 1e-9) + damped
            step = np.zeros(2)
            step[moves] = unit * (turn @ ((turn.T @ down) / by))
            there = np.maximum(now - step, 0.0)
            if by_log:
                there[0] = now[0] * np.exp(np.clip(-step[0], -30.0, 30.0))
            # (a long step is one that the slopes say nothing about)
            most = 8.0 * now + 1.0
            if by_log:
                most[0] = np.inf
            there = np.minimum(there, most)
            next_value = plane.squares(*there)
            if next_value < value:
                better = True
                break
            least = float(np.min(np.maximum(np.abs(sizes), 1e-9)))
            damped = max(4.0 * damped, min(least, 1e-3))
        if not better:
            break
        moved = np.max(np.abs(there - now) / (1e-300 + np.abs(there)))
        now, value = there, next_value
        if moved < 1e-13:
            break
    return _levelled(plane, now)


def _levelled(plane: _Plane, now: _Array) -> _Array:
    """``now`` with the slopes as near 0 as the numbers go. (The sum of squares
    is level to its last digit some way from the bottom.)"""
    free = np.array([True, plane.points.only is None]) & (now > 0)

    def slopes(at: _Array) -> Any:
        sides = tuple((at[k : k + 1],) * 2 for k in (0, 1))
        _, slope, bends = (v[0] for v in plane.slopes(*sides))
        H = np.array([[bends[0], bends[2]], [bends[2], bends[1]]])
        return slope[free], H[np.ix_(free, free)]

    if not np.any(free):
        return now
    slope, H = slopes(now)
    for _ in range(5):
        if not np.all(np.isfinite(H)) or np.any(np.linalg.eigvalsh(H) <= 0):
            break
        there = now.copy()
        there[free] -= np.linalg.solve(H, slope)
        if np.any(there[free] <= 0):
            break
        next_slope, next_H = slopes(there)
        size = now[free]
        if not np.max(np.abs(next_slope * size)) < np.max(
            np.abs(slope * size)
        ):
            break
        now, slope, H = there, next_slope, next_H
    return now


#: A bottom as near to a limit as this is the limit but for the rounding of
#: the plotted chances, each of which is right to some 1e-16
_AT_A_LIMIT = 1e-12


def _valley(plane: _Plane, at: _Array) -> "tuple[_Array, float]":
    """How far around the bottom ``at`` no law is lower (half the sides of a
    rectangle, cut off at 0; 0 for not at all), and the most that one can be
    lower there by the slopes left at ``at``."""
    fixed = plane.points.only is not None
    slope = plane.slopes(*((at[k : k + 1],) * 2 for k in (0, 1)))[1][0]
    edge = (at <= 0) & (slope > 0)

    def holds(half: _Array) -> bool:
        low, high = np.maximum(at - half, 0.0), at + half
        sides = tuple((low[k : k + 1], high[k : k + 1]) for k in (0, 1))
        hh, bb, low_hb, high_hb = plane.slopes(*sides)[2][0]
        cross = max(abs(low_hb), abs(high_hb))
        if not np.all(np.isfinite([hh, bb, cross])):
            return False
        if fixed:
            return bool(
                hh > 0 or (edge[0] and slope[0] + 0.5 * hh * half[0] > 0)
            )
        if hh > 0 and bb > 0 and hh * bb > cross**2 * (1.0 + 1e-9):
            # (beside a limit the slope left along it is to be next to none
            # of the one up from it: Theorem 36c, part 1)
            along = np.where(edge, 0.0, np.abs(slope))[::-1]
            left = 2.0 * np.array([hh, bb]) * along
            if not np.any(at <= 0) or np.any(edge & (left < cross * slope)):
                return True
        # At an edge the slope up from it does as well
        up = slope + 0.5 * np.minimum([hh, bb], 0.0) * half
        if edge[1] and up[1] > cross * half[0]:
            return bool(hh > 0 or (edge[0] and up[0] > 0))
        return bool(edge[0] and up[0] > cross * half[1] and bb > 0)

    half = np.array([max(0.5 * at[0], 0.05), max(0.5 * at[1], 0.25)])
    if fixed:
        half[1] = 0.0
    for _ in range(60):
        if holds(half):
            break
        half = 0.6 * half
    else:
        return np.zeros(2), np.inf
    for side in (0,) if fixed else (0, 1):
        for _ in range(8):
            longer = half.copy()
            longer[side] *= 1.4
            if not holds(longer):
                break
            half = longer
    half = _clear_of_the_limits(plane, at, half, slope)
    loss = float(np.sum(np.where(edge, 0.0, np.abs(slope)) * half))
    return half, loss


def _beside_a_limit(plane: _Plane, at: _Array) -> bool:
    """Whether ``at`` is a limit, and but for rounding could as well be a law
    next to it: the squares do not clearly rise from there."""
    sides = tuple((at[k : k + 1],) * 2 for k in (0, 1))
    _, slope, bends = (v[0] for v in plane.slopes(*sides))
    clear = slope > _AT_A_LIMIT * (1.0 + np.abs(bends[:2]))
    return bool(np.any((at <= 0) & ~clear))


def _clear_of_the_limits(
    plane: _Plane, at: _Array, half: _Array, slope: _Array
) -> _Array:
    """``half`` cut short where the rectangle has a limit in it that is not
    above the law at the bottom ``at`` by the bends over it (Theorem 36,
    part 4)."""
    low = np.maximum(at - half, 0.0)
    sides = tuple((low[k : k + 1], (at + half)[k : k + 1]) for k in (0, 1))
    hh, bb, low_hb, high_hb = plane.slopes(*sides)[2][0]
    bends, cross = (hh, bb), max(abs(low_hb), abs(high_hb))
    down, half = np.abs(slope), half.copy()
    for k in (0, 1):
        if not (half[k] > 0 and low[k] <= 0 < at[k]):
            continue
        rise, j = at[k] * (0.5 * bends[k] * at[k] - down[k]), 1 - k
        # What the other number can win back as it moves: from a limit it
        # moves up alone, against its slope
        own = -slope[j] if at[j] <= 0 < slope[j] else down[j]
        back = own + cross * at[k]
        if half[j] > 0 and back > 0:
            rise -= back**2 / (2 * bends[j]) if bends[j] > 0 else np.inf
        if not rise > 0:
            half[k] = 0.5 * at[k]
    return half


def _edge_of(plane: _Plane, at: _Array, half: _Array, best: float) -> float:
    """About how much higher than ``best``, at the bottom ``at``, the sum of
    squares is around the rectangle there, where that is lowest."""
    if not np.any(half):
        return 0.0
    along = np.linspace(-1.0, 1.0, 33)
    sides = [(k, end) for k in (0, 1) if half[k] > 0 for end in (-1.0, 1.0)]
    edges = []
    for k, end in sides:
        moved = np.column_stack([along, along])
        moved[:, k] = end
        edges.append(at + moved * half)
    points = np.concatenate(edges)
    # (where the rectangle ends at the limits, nothing is beyond that side)
    points = points[np.all(points >= 0, axis=1)]
    F = plane.chance(points[:, 0], points[:, 1])
    return float(np.min(plane.least(F, F)) - best)


def _cut(low: _Array, high: _Array) -> _Array:
    """Where to cut a range of numbers from 0 to infinity."""
    with np.errstate(invalid="ignore", over="ignore"):
        middle = 0.5 * (low + high)
        far = high > 4.0 * low
        middle = np.where(
            far, np.where(low > 0, np.sqrt(low * high), 0.25 * high), middle
        )
    return np.where(np.isposinf(high), np.maximum(4.0 * low, 1.0), middle)


def _halves(cells: "list[_Array]", first: _Array, cuts: Any) -> "list[_Array]":
    """Each cell cut in two along its first side, or else its second."""
    a0, a1, b0, b1 = cells
    am, bm = cuts
    return [
        np.concatenate(pair)
        for pair in (
            (a0, np.where(first, am, a0)),
            (np.where(first, am, a1), a1),
            (b0, np.where(first, b0, bm)),
            (np.where(first, b1, bm), b1),
        )
    ]


def _look(
    plane: _Plane,
    at: _Array,
    half: _Array,
    best: float,
    floor: float,
    most: int,
) -> "tuple[_Array | None, int]":
    """Whether any law or limit outside the rectangle around ``at`` has a sum
    of squares below ``floor``: one below ``best``, an empty array for none,
    or ``None`` where it is not settled; and how much work that took."""
    points, seen, n = plane.points, 0, plane.points.y.size
    nothing, only = np.empty(0), points.only
    h = max(float(at[0]), 0.25)
    sides = np.unique([0.0, h / 4, h / 2, h, 2 * h, 4 * h, 1.0, np.inf])
    if only is not None:
        steep = np.inf
        cells = [sides[:-1], sides[1:]]
        cells += [np.full(cells[0].size, only)] * 2
    else:
        beta = max(float(at[1]), 0.5)
        steep = max(2.0 * beta, 8.0)
        slants = np.unique([0.0, beta / 2, beta, 1.5 * beta, steep])
        i, j = (
            g.ravel()
            for g in np.meshgrid(
                np.arange(sides.size - 1), np.arange(slants.size - 1)
            )
        )
        cells = [sides[i], sides[i + 1], slants[j], slants[j + 1]]
        # A cumulative hazard of at most 1, and any slope from there up
        low = sides[1:] <= 1.0
        k = int(np.sum(low))
        cells = [
            np.concatenate(pair)
            for pair in zip(
                cells,
                (
                    sides[:-1][low],
                    sides[1:][low],
                    np.full(k, steep),
                    np.full(k, np.inf),
                ),
            )
        ]
    from_h, to_h = at[0] - half[0], at[0] + half[0]
    from_b, to_b = at[1] - half[1], at[1] + half[1]
    while cells[0].size:
        seen += max(cells[0].size * n, _A_ROUND)
        if seen > most:
            return None, seen
        h0, h1, b0, b1 = cells
        inside = (h0 >= from_h) & (h1 <= to_h) & (b0 >= from_b) & (b1 <= to_b)
        h0, h1, b0, b1 = (c[~inside] for c in cells)
        if not h0.size:
            break
        bound = plane.least(*plane.chances((h0, h1), (b0, b1)))
        keep = ~(bound >= floor)
        h0, h1, b0, b1 = (c[keep] for c in (h0, h1, b0, b1))
        if not h0.size:
            break
        if np.max(h0) > 1e300:
            # (the next cut would be past the numbers of the computer)
            return None, seen
        first = (h1 > 4.0 * h0) & ((h1 > 1e-3) | (b1 - b0 <= 1e-3))
        endless = np.isinf(h1)
        if only is None and np.any(endless):
            # (along ``h`` where ``beta`` leaves little open at its least)
            foot = (h0[endless],) * 2, (b0[endless], b1[endless])
            low, high = plane.chances(*foot)
            first[endless] = np.max(high - low, axis=1) < 0.25
        if np.any(first & endless & (b0 == 0) & (h0 > _ENDLESS)):
            # Points without a start that fail at once beside an even hazard
            # look the same however far out: no number of cuts settles them
            return None, seen
        hm, bm = _cut(h0, h1), np.where(
            np.isposinf(b1), 2.0 * b0, 0.5 * (b0 + b1)
        )
        small = np.isfinite(h1) & np.isfinite(b1)
        small &= (b1 - b0 <= 2.0) & (h1 <= 64.0 * np.maximum(h0, 0.05))
        F = plane.chance(hm, bm)
        value = plane.least(F, F)
        where = np.column_stack([hm, bm])
        done = np.zeros(h0.size, dtype=bool)
        if np.any(small):
            box = (h0[small], h1[small]), (b0[small], b1[small])
            there, slope, bends = plane.slopes(*box)
            a, b = 0.5 * (h1 - h0)[small], 0.5 * (b1 - b0)[small]
            hh, bb = bends[:, 0], bends[:, 1]
            cross = np.maximum(np.abs(bends[:, 2]), np.abs(bends[:, 3]))
            with np.errstate(all="ignore"):
                both = np.sqrt(np.maximum(hh, 0.0) * np.maximum(bb, 0.0))
                parts = (
                    np.abs(slope[:, 0]) * a,
                    np.abs(slope[:, 1]) * b,
                    0.5 * np.maximum(-hh, 0.0) * a**2,
                    0.5 * np.maximum(-bb, 0.0) * b**2,
                    np.maximum(cross - both, 0.0) * a * b,
                )
                bound = there - sum(parts)
            done[small] = bound >= floor
            # Cut along the side that costs more
            along = parts[0] + parts[2] >= parts[1] + parts[3]
            # (or, where the slopes have no bound, the one that is longer)
            wide = (h1 - h0)[small] > (b1 - b0)[small] * np.maximum(
                h1[small], 1e-3
            )
            first[small] = np.where(np.isfinite(bound), along, wide)
            lower = there < value[small]
            value[small] = np.minimum(there, value[small])
            k = np.flatnonzero(small)[lower]
            where[k] = np.column_stack([(h0 + h1) / 2, (b0 + b1) / 2])[k]
        k = int(np.argmin(value))
        if value[k] < best - max(1e-12 * best, 1e-15):
            return where[k], seen
        if only is not None:
            first[:] = True
        else:
            wide = ~small & ~first & ~endless & (h0 > 0)
            with np.errstate(all="ignore"):
                first[wide] = (np.log(h1 / h0) > b1 - b0)[wide]
        cells = _halves(
            [c[~done] for c in (h0, h1, b0, b1)],
            first[~done],
            (hm[~done], bm[~done]),
        )
    if only is not None:
        return nothing, seen

    # The steep laws: the place ``m`` up to the last age, and ``beta`` from
    # ``steep`` up
    cells = [
        np.array([-np.inf, -2.0, -1.0, -0.5]),
        np.array([-2.0, -1.0, -0.5, 0.0]),
        np.full(4, steep),
        np.full(4, np.inf),
    ]
    while cells[0].size:
        seen += max(cells[0].size * n, _A_ROUND)
        if seen > most:
            return None, seen
        m0, m1, b0, b1 = cells
        if b0.max() > _ENDLESS:
            # (a step is as low)
            return None, seen
        keep = ~(plane.least(*plane.steep((m0, m1), (b0, b1))) >= floor)
        m0, m1, b0, b1 = (c[keep] for c in cells)
        if not m0.size:
            break
        mm = np.where(np.isinf(m0), 2.0 * m1, 0.5 * (m0 + m1))
        bm = np.where(np.isinf(b1), 2.0 * b0, 0.5 * (b0 + b1))
        F = plane.steep((mm, mm), (bm, bm))[0]
        value = plane.least(F, F)
        k = int(np.argmin(value))
        if value[k] < best - max(1e-12 * best, 1e-15):
            own = 1.0
            if np.isfinite(plane.first):
                own = -np.expm1(bm[k] * plane.first)
            top = float(np.exp(min(-bm[k] * mm[k], 700.0))) * own
            return np.array([top, bm[k]]), seen
        # (both: how much each matters is not clear from their sizes)
        cells = _halves([m0, m1, b0, b1], np.ones(m0.size, bool), (mm, bm))
        m0, m1, b0, b1 = cells
        bm = np.where(np.isinf(b1), 2.0 * b0, 0.5 * (b0 + b1))
        cells = _halves(cells, np.zeros(m0.size, bool), (m0, bm))
    return nothing, seen


def lowest(
    points: Windowed,
    start: "tuple[float, float] | None" = None,
    most: int = _MOST,
) -> "Lowest | None":
    """The lowest law over the points, found and shown to be so by a look over
    every law and every limit of them, from ``start``; ``None`` where that is
    not settled in ``most`` work."""
    plane = _Plane(points)
    at = (1.0, 1.0) if start is None else start
    if points.only is not None:
        at = at[0], points.only
    now, seen = _polished(plane, at), 0
    while True:
        now = np.where(now < _AT_A_LIMIT, 0.0, now)
        beside = _beside_a_limit(plane, now)
        best = plane.squares(*now)
        if now[0] > _FAR_OUT:
            return None
        if now[0] > 100.0:
            level = _at_once_beside_even(points)
            if level <= best:
                # (the laws come down to that limit ever further out: only one
                # from another valley can be lower)
                other = _lower_than(plane, level)
                if other is None:
                    return None
                now = other
                continue
        half, loss = _valley(plane, now)
        more = max(_MORE * best, _NOTHING)
        if not loss <= more:
            # (not at the bottom of one: nothing is left out of the look)
            half, loss = np.zeros(2), 0.0
        # (next to the rectangle left out a law is above the best by less than
        # that where the valley is level)
        above = min(more, 0.25 * _edge_of(plane, now, half, best))
        for floor, alone in (
            (best + above, True),
            (best - 1e3 * more, False),
        ):
            if alone and not above > _ROUNDING * max(best, _NOTHING):
                continue
            # (that no other is as low can take long, where many nearly are)
            share = 4 if alone else 1
            left, work = _look(
                plane, now, half, best, floor, (most - seen) // share
            )
            seen += work
            if left is not None:
                break
        if left is None:
            return None
        if not left.size:
            loss = loss if alone else loss + 1e3 * more
            apart = not alone and min(now) > 0 and _off_the_limits(plane, best)
            at = float(now[0]), float(now[1])
            return Lowest(at, best, loss, alone and not beside, apart)
        lower = _polished(plane, (float(left[0]), float(left[1])))
        if not plane.squares(*lower) < best:
            return None
        now = lower


def _lower_than(plane: _Plane, level: float) -> "_Array | None":
    """The lowest of some thousands of laws, if its sum of squares is below
    ``level``."""
    beta = np.repeat(np.logspace(-3, 4, 57), 65)
    by = np.tile(np.linspace(0.0, 1.0, 65), 57)
    h = np.exp(-14.0 + by * (23.0 + np.minimum(1.3 * beta, 320.0)))
    F = plane.chance(h, beta)
    value = plane.least(F, F)
    k = int(np.argmin(value))
    if not value[k] < level * (1.0 - 1e-9) - _NOTHING:
        return None
    return _polished(plane, (float(h[k]), float(beta[k])))


def _nearest_limit(points: Windowed, seen: Any) -> "tuple[float, str]":
    """About the least sum of squares of the limits of the laws (Theorem 35),
    and that limit, to follow "a law with"."""
    plane = _Plane(points)
    if points.only is not None:
        F = plane.chance(np.zeros(1), np.full(1, points.only))
        at_once = (1.0 - points.p) ** 2 @ points.weight + points.rest
        return min(
            (float(plane.least(F, F)[0]), _limit(points, 0.0, points.only)),
            (float(at_once), "every unit failing at once"),
        )
    step, at = nearest_step(Seen(*seen))
    flat, beta = _along_a_side(plane, 0)
    even, h = _along_a_side(plane, 1)
    who = "the units without a late entry (tl) failing at once"
    if points.turned:
        who = "the units without an end (tr) never failing"
    return min(
        (step, at.replace(" is at ", " at ")),
        (flat, _limit(points, 0.0, beta)),
        (even, _limit(points, h, 0.0)),
        (
            _at_once_beside_even(points),
            f"{who}, and {_even(points)} for the others",
        ),
    )


def _along_a_side(plane: _Plane, side: int) -> "tuple[float, float]":
    """About the least sum of squares of the limits with ``h`` (0) or ``beta``
    (1) at 0, and the other number there."""
    # (up to where a law is a step between the two ages next to each other)
    least, at, low = np.inf, 0.0, -4.0
    high = min(max(8.0, 3.0 - float(np.log10(plane.points.finest))), 300.0)
    for _ in range(14):
        # (each time around the lowest of the last)
        other = np.logspace(low, high, 65 if high - low <= 12 else 513)
        sides = [other, other]
        sides[side] = np.zeros(other.size)
        F = plane.chance(*sides)
        value = plane.least(F, F)
        k, by = int(np.argmin(value)), (high - low) / (other.size - 1)
        if value[k] < least:
            least, at = float(value[k]), float(other[k])
        middle = low + k * by
        low, high = middle - 1.5 * by, middle + 1.5 * by
    return least, at


def _at_once_beside_even(points: Windowed) -> float:
    """About the least sum of squares where points without a start fail at once
    beside an even hazard of the others; infinite where there are not both."""
    lone = np.isneginf(points.a)
    if points.only is not None or np.all(lone) or not np.any(lone):
        return np.inf
    p, w = points.p, points.weight
    rest = points.rest + float((1.0 - p[lone]) ** 2 @ w[lone])
    some = {k: getattr(points, k)[~lone] for k in _ROWS}
    others = points._replace(weight=w[~lone], rest=rest, **some)
    return _along_a_side(_Plane(others), 1)[0]


def _off_the_limits(plane: _Plane, best: float) -> bool:
    """Whether every limit of the laws (Theorem 35) has a sum of squares above
    ``best``."""
    points, p, w = plane.points, plane.points.p, plane.points.weight
    floor = best + max(1e-12 * best, 1e-15)
    at_once = float((1.0 - p) ** 2 @ w) + points.rest
    if points.only is not None:
        zero, only = np.zeros(1), np.full(1, points.only)
        F = plane.chance(zero, only)
        return bool(min(at_once, plane.least(F, F)[0]) >= floor)
    for at in np.unique(points.y):
        F = np.where(points.y > at, 1.0, 0.0)
        here = points.y == at
        F[here] = np.average(p[here], weights=w[here])
        if (F - p) ** 2 @ w + points.rest < floor:
            return False
    if not _line_is_above(plane, floor, 1):
        return False
    lone = np.isneginf(points.a)
    if np.all(lone) or not np.any(lone):
        return _line_is_above(plane, floor, 0)
    # With beta at 0 those without a start have any one chance, and the others
    # the one of no hazard; or the first fail at once, and the others evenly
    level = plane.chance(np.ones(1), np.zeros(1))[0]
    for some, others in ((lone, level), (~lone, np.ones(p.size))):
        rest = points.rest + float((others - p)[~some] ** 2 @ w[~some])
        of = {k: getattr(points, k)[some] for k in _ROWS}
        part = points._replace(weight=w[some], rest=rest, **of)
        if not _line_is_above(_Plane(part), floor, 0):
            return False
    return True


def _line_is_above(plane: _Plane, floor: float, along: int) -> bool:
    """Whether the sum of squares is above ``floor`` at every ``(h, 0)``, or
    with ``along`` at 1 every ``(0, beta)``."""
    low, high = np.array([0.0, 0.25, 1, 4]), np.array([0.25, 1, 4, np.inf])
    for _ in range(80):
        sides = [(np.zeros(low.size),) * 2] * 2
        sides[along] = low, high
        keep = ~(plane.least(*plane.chances(*sides)) >= floor)
        low, high = low[keep], high[keep]
        if not low.size:
            return True
        if low.size > 2000:
            break
        cut = _cut(low, high)
        low, high = np.r_[low, cut], np.r_[cut, high]
    return False


# -- the answer ---------------------------------------------------------------


class Answer(NamedTuple):
    """What a look over every law and every limit says."""

    #: Whether some member has the least sum of squares, or ``None`` where
    #: that is not known; and the limit that is lower, or why not
    exists: "bool | None"
    why: str
    #: The parameters of the lowest member, where that is as low as any limit
    params: "_Array | None" = None
    #: The least sum of squares known, of a limit where there are no
    #: parameters, and the most that it can be above the least there is
    squares: float = np.inf
    short_by: float = np.inf
    #: The sum of squares of a limit that may be the least, where that was not
    #: shown, and the limit, to follow "a law with": a fit that is not below it
    #: runs towards it
    limit: "tuple[float, str] | None" = None
    #: Whether the limits say if there is a best member (Theorem 36c), and not
    #: the look over every member alone (Theorem 36)
    by_limits: bool = False


def _even(points: Windowed) -> str:
    """The law with ``beta`` at 0 for points with a start."""
    if points.turned:
        return "the same reversed hazard at every age"
    if points.logs:
        return "a hazard that falls as one over the age"
    return "the same hazard at every age (an Exponential)"


def _limit(points: Windowed, h: float, beta: float) -> str:
    """The law in the limit, to follow "a law with"."""
    if beta <= 0:
        lone = np.isneginf(points.a)
        if not np.any(lone):
            return _even(points)
        if np.all(lone):
            return "every unit failing at once or never"
        who = "an end (tr)" if points.turned else "a late entry (tl)"
        return (
            f"the units without {who} failing at once or never, and "
            f"{_even(points)}, next to 0, for the others"
        )
    if points.turned:
        what = "a chance of survival that falls as the exponential of the age"
    elif not points.logs:
        what = "a chance of failure that rises as the exponential of the age"
    elif points.only is None:
        what = "a chance of failure that rises as a power of the age"
    elif round(float(points.line.only)) == 1:
        what = "a chance of failure that rises evenly with the age"
    else:
        what = "a chance of failure that rises as the square of the age"
    return f"{what}, over its window"


def answer(dist: Any, seen: Any, most: int = _MOST) -> "Answer | None":
    """The best least-squares fit of ``dist`` to the points ``seen``
    (``squares_in_a_window.Seen``), every parameter free and no offset, and
    whether there is one; ``None`` for a family that this is not known for.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (
    ...     Seen,
    ... )
    >>> from surpyval.univariate.parametric.fitters.windowed_squares_proof import (  # noqa: E501
    ...     answer,
    ... )
    >>> x, p = np.array([4.0, 6.0, 9.0]), np.array([0.25, 0.5, 0.75])
    >>> late = Seen(x, p, np.full(3, 2.0), np.full(3, np.inf))
    >>> found = answer(sp.Weibull, late)
    >>> found.exists, found.params.round(3), found.short_by < 1e-9
    (True, array([6.739, 1.525]), True)
    >>> x, p = np.array([4.0, 6.0, 9.0]), np.array([0.5, 0.6, 0.65])
    >>> early = Seen(x, p, np.full(3, 2.0), np.full(3, np.inf))
    >>> answer(sp.Weibull, early)[:2]
    (False, 'a hazard that falls as one over the age')
    """
    # (the fit, whether it exists and its check all ask for the same look)
    found = _looked_up(
        dist, tuple(np.asarray(v, dtype=float).tobytes() for v in seen), most
    )
    if found is None or found.params is None:
        return found
    return found._replace(params=found.params.copy())


@lru_cache(maxsize=32)
def _looked_up(
    dist: Any, seen: "tuple[bytes, ...]", most: int
) -> "Answer | None":
    """:func:`answer`, for the numbers of ``seen`` as they are in memory."""
    return _answer(dist, Seen(*(np.frombuffer(v) for v in seen)), most)


def _answer(dist: Any, seen: Seen, most: int) -> "Answer | None":
    points = windowed_points(dist, *seen)
    if points is None:
        return None
    p, why = points.p, ""
    if not np.any(p > 0):
        why = "no point is above 0"
    elif not np.any(p < 1):
        why = "no point is below 1"
    elif np.any((p > 0) & (p < _LEVEL)):
        why = "a point is at 0 but for rounding"
    if why:
        # (the limits are known all the same, and the fit is held to them)
        limit = _nearest_limit(points, seen)
        return Answer(None, why, None, limit[0], limit=limit)
    if points.only is None:
        if np.ptp(points.y) == 0 and p.size == 1:
            return Answer(None, "one age: many laws pass through its point")
        at = _one_step(points)
        if at is not None:
            what = f"all of its mass at {at:g}, which fits every point"
            return Answer(False, what, None, points.rest, 0.0, by_limits=True)
        if points.finest < _TOLD_APART:
            limit = _nearest_limit(points, seen)
            why = "some ages are too near each other, for the range of all"
            return Answer(None, why, None, limit[0], limit=limit)
    found = lowest(points, most=most)
    if found is None:
        why = "whether another law is lower was not settled"
        limit = _nearest_limit(points, seen)
        return Answer(None, why, None, limit[0], limit=limit)
    h, beta = found.at
    if min(h, beta) <= 0:
        what = _limit(points, h, beta)
        if found.alone:
            squares, loss = found.value, found.loss
            return Answer(False, what, None, squares, loss, by_limits=True)
        why = f"the least known is a limit, {what}"
        limit = found.value, what
        return Answer(None, why, None, found.value, limit=limit)
    params = _Plane(points).params(h, beta)
    if not np.all(np.isfinite(params)) or np.any(params == 0) and points.logs:
        why = "the best is out of the reach of the numbers"
        limit = _nearest_limit(points, seen)
        return Answer(None, why, None, limit[0], limit=limit)
    if found.alone or found.from_limits:
        squares, loss, by = found.value, found.loss, not found.alone
        return Answer(True, "", params, squares, loss, by_limits=by)
    why = "another law, or a limit, is as low to nine digits"
    near: "tuple[float, str] | None" = _nearest_limit(points, seen)
    if near is not None and near[0] > found.value * (1.0 + 1e-9) + _NOTHING:
        near = None
    return Answer(None, why, params, found.value, found.loss, near)


#: How far the squares of a fit can be above those of the look's best, as
#: ``is_the_least`` of ``squares_proof`` has it, for the fit to be proven
_SHORT = 1e-9


def bottom_near(
    dist: Any, seen: Any, params: npt.ArrayLike
) -> "_Array | None":
    """The parameters at the bottom of the valley of the sum of squares that
    ``params`` is in; ``None`` for a family that this is not known for, or a
    valley that goes down to a limit.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (
    ...     Seen,
    ... )
    >>> from surpyval.univariate.parametric.fitters.windowed_squares_proof import (  # noqa: E501
    ...     bottom_near,
    ... )
    >>> x, p = np.array([4.0, 6.0, 9.0]), np.array([0.25, 0.5, 0.75])
    >>> late = Seen(x, p, np.full(3, 2.0), np.full(3, np.inf))
    >>> bottom_near(sp.Weibull, late, [6.7, 1.5]).round(3)
    array([6.739, 1.525])
    """
    points = windowed_points(dist, *seen)
    if points is None:
        return None
    plane = _Plane(points)
    at = plane.of(params)
    if not (np.all(np.isfinite(at)) and min(at) > 0):
        return None
    now = _polished(plane, at)
    if min(now) <= 0:
        return None
    found = plane.params(float(now[0]), float(now[1]))
    return found if np.all(np.isfinite(found)) else None


class Held(NamedTuple):
    """What a look says of a fit in hand."""

    exists: "bool | None"
    why: str
    #: The most that its sum of squares can be above the least, where that is
    #: as good as nothing; else better parameters, where there are some
    short_by: "float | None" = None
    better: "_Array | None" = None
    #: As that of an :class:`Answer`
    by_limits: bool = False


def held_against(dist: Any, seen: Any, squares: float) -> "Held | None":
    """What :func:`answer` says of a fit whose sum of squares is ``squares``;
    ``None`` for a family that it is not known for.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_in_a_window import (
    ...     Seen,
    ... )
    >>> from surpyval.univariate.parametric.fitters.windowed_squares_proof import (  # noqa: E501
    ...     held_against,
    ... )
    >>> x, p = np.array([4.0, 6.0, 9.0]), np.array([0.25, 0.5, 0.75])
    >>> late = Seen(x, p, np.full(3, 2.0), np.full(3, np.inf))
    >>> held_against(sp.Weibull, late, 0.1).better.round(3)
    array([6.739, 1.525])
    """
    found = answer(dist, seen)
    if found is None:
        return None
    if found.params is None:
        return Held(found.exists, found.why, by_limits=found.by_limits)
    above = squares - found.squares
    if above <= _SHORT * found.squares + 1e-3 * _LEVEL:
        # (a fit can be lower than the look's own by rounding)
        short_by = max(above, 0.0) + found.short_by
        return Held(
            found.exists, found.why, short_by, by_limits=found.by_limits
        )
    return Held(found.exists, found.why, None, found.params, found.by_limits)


def _one_step(points: Windowed) -> "float | None":
    """The age of a step that passes through every point: 0 before it and 1
    after it. With points at other ages no member does, as each has a chance
    between the two at every age."""
    ages = np.unique(points.y)
    if ages.size == 1:
        return None
    for at in ages:
        before, after = points.y < at, points.y > at
        here = points.p[points.y == at]
        if np.all(points.p[before] == 0) and np.all(points.p[after] == 1):
            if np.all(here == here[0]):
                y = points.last + points.wide * at
                y = -y if points.turned else y
                return float(np.exp(y) if points.logs else y)
    return None
