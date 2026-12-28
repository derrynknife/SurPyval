r"""Whether a least-squares fit of a distribution function has a best answer,
and the proof that a fit by ``how="MSE"`` is it.

The measure is :math:`S = \sum_i \{F(x_i) - p_i\}^2` over the plotted points,
whose chances :math:`p_i` do not fall with age and are below 1. Points at one
age share one value of ``F``, so they count as one point at their mean, with
their number for its weight (and a part of ``S`` that no law changes). Below,
the ages are different, :math:`x_1 < \dots < x_k`.

When there is a best answer
---------------------------
For a Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel or GumbelLEV,
:math:`F(x) = G(b (y - m))`, ``y`` the age or its log. Take members whose
``S`` falls to its greatest lower bound. The values :math:`z_i = b (y_i - m)`
have limits, finite or not, on a subsequence. If two of them are finite, ``b``
and ``m`` have limits too, and unless ``b`` falls to 0 the members tend to a
member, which is then a best answer. Otherwise they tend to one of

- *a flat law*, the same chance ``c`` at every age;
- *a step*: 0 before some :math:`x_j`, any ``q`` at it, and 1 after it.

So there is a best answer exactly when some member is no worse than the best
of these. And:

*From a flat law* ``S`` *falls*, unless all the :math:`p_i` are the same. The
best has ``c`` the mean of the ``p``, inside (0, 1); a small slope ``b``
changes ``S`` by :math:`-2 b\, g \sum (y_i - \bar y)(p_i - c)`, which is
below 0 as the ``p`` rise with the ages. If they are all the same (above 0,
and at two ages or more) the flat law has no error at all, no member is as
good, and there is *no best answer*.

*From a step at* :math:`x_j` *it falls* wherever each earlier point is above
0. Its best ``q`` is :math:`p_j`. A member with :math:`F(x_j) = p_j` and a
steep slope has :math:`F(x_i) = \delta_i`, small, before it and
:math:`1 - \delta_i` after it, and ``S`` changes by :math:`\sum_{i<j}
(\delta_i^2 - 2 p_i \delta_i) + \sum_{i>j} (\delta_i^2 - 2 (1 - p_i)
\delta_i)`, below 0 when the :math:`\delta_i` are small.

So *there is a best answer whenever the first plotted point is above 0*, which
is so where the first age in the data is a failure's, and the ``p`` are not
all the same.

*Where units were withdrawn before the first failure* the first points are at
0. If they all are but the last, the step at the last has no error at all, no
member is as good, and there is *no best answer*. Otherwise let :math:`x_a` be
the last of them and :math:`x_j` the next age. A step later than :math:`x_j`
has a point above 0 between, whose gain is of the first order in a
:math:`\delta` that is at least that of :math:`x_a`; a step at a point at 0 is
worse than the one at :math:`x_j`. That one is left: the gain is of the order
of :math:`1 - G` a step up to the next age, and the loss of :math:`G^2` a step
down to :math:`x_a`. For the GumbelLEV the first is always the larger, and
there is a best answer. With ``A`` the step up and ``B`` the step down, in
``y``, the gain falls as :math:`e^{-b A}` and the loss as :math:`e^{-2 b B}`
for the Logistic and LogLogistic, and as :math:`e^{-b^2 A^2 / 2}` and
:math:`e^{-b^2 B^2}` for the Normal and LogNormal. So there is a best answer
where ``A`` is less than twice ``B``, and less than :math:`\sqrt 2` times.
Otherwise, and for the Weibull and Gumbel, it depends on the ages, and the fit
has to beat the step.

*A Gamma* has the same limits and no others. With its shape between two
numbers above 0 its scale has a limit, and the law tends to a member, or to
one with the same chance, 0 or 1, at every age. As the shape grows without
bound the spread of the log of the age falls to 0: a step. As it falls to 0
the chance at ``x`` tends to :math:`(\lambda x)^\alpha`, whose limit is the
same at every age. It falls from a flat law ``c`` too, as :math:`c x^\alpha`
is :math:`c (1 + \alpha \log x)` to first order, and from a step as above. So
there is a best answer where the first point is above 0, and the ``p`` are not
all the same; and otherwise where a member is below the step.

The proof that a fit is it
--------------------------
``u`` and ``v`` are the ``z`` of the first and the last age. Each :math:`z_i`
is a mix of the two and rises with both, so on a rectangle of ``(u, v)`` it
lies between its values at two corners, and each :math:`F(x_i)` too. ``S`` is
then at least the sum of the squares of how far the :math:`p_i` are outside
those ranges. Rectangles may reach to infinity. The corner where ``u`` falls
and ``v`` rises without bound, where the steps are, is covered instead by
rectangles of ``m`` and ``b`` with ``b`` from some value up. A rectangle whose
bound is above the fit's ``S`` is done, and the others are halved.

Near the fit those bounds are too rough. The second derivative of ``S`` is
:math:`2 \sum J_i J_i' \{g^2 + (F - p_i) g'\}`, with :math:`J_i` the shares
of ``u`` and ``v`` in :math:`z_i`, and over a rectangle it has a lower bound
``H``: the braces change no faster than :math:`3 |g g'| + |g''|`, whose
highest value over a range of ``z`` is known for each ``G``. So ``S`` lies
above the parabola with ``H`` that touches it in the middle, and the least of
that over the rectangle is a bound that is off by the cube of its size. Where
``H`` is positive definite around the fit ``S`` is convex there, and no lower
than :math:`S - \nabla' H^{-1} \nabla / 2` of the fit.

*Open*: an offset, and the families with three parameters or more, or that
are not of the form above. The fit is compared with their limits, where these
are known (``_edge_laws.least_squares_limit``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from . import _line_laws as laws
from .concave import family_of
from .spacings_proof import _LINES

_Array = npt.NDArray[np.float64]

#: The highest value of ``3 |g g'| + |g''|`` over the line, for each law,
#: rounded up
_CHANGE = (
    (laws.NORMAL, 0.61),
    (laws.LOGISTIC, 0.17),
    (laws.SMALLEST, 0.60),
    (laws.LARGEST, 0.60),
)
#: Points at 0, then two or more above it: some member beats the step at the
#: first of these where the next is nearer than this many times the last at 0
_BEATS_A_STEP = (
    (laws.NORMAL, float(np.sqrt(2.0))),
    (laws.LOGISTIC, 2.0),
    (laws.LARGEST, np.inf),
)
#: The most work of a look: rectangles times points
_MOST = 20_000_000
#: The sum of squares may be this much better elsewhere, as a share of itself
#: (or in all, for one next to 0), in a fit proven to be the best
PROVEN_SHARE = 1e-6
_NOTHING = 1e-12
#: Chances that differ by less may do so by rounding (Turnbull's)
_LEVEL = 1e-9


class Points(NamedTuple):
    """The plotted points, one for each age."""

    y: _Array
    p: _Array
    weight: _Array
    #: The part of the sum of squares that no law changes
    rest: float


def points_of(logs: bool, x: npt.ArrayLike, p: npt.ArrayLike) -> Points:
    """The points ``(x, p)`` with those at one age taken together.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.squares_proof import (
    ...     points_of,
    ... )
    >>> points = points_of(False, [1.0, 2.0, 2.0], [0.0, 0.25, 0.75])
    >>> points.y.tolist(), points.p.tolist(), points.rest
    ([1.0, 2.0], [0.0, 0.5], 0.125)
    """
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float)
    ages, at = np.unique(x, return_inverse=True)
    weight = np.bincount(at.ravel()).astype(float)
    mean = np.bincount(at.ravel(), p) / weight
    rest = float(np.sum((p - mean[at.ravel()]) ** 2))
    return Points(np.log(ages) if logs else ages, mean, weight, rest)


def _chance(law: laws.Law, z: _Array) -> _Array:
    return np.exp(law.log_ff(z))


#: A Gamma is on no line, and only its limits are known
_ON_NO_LINE = _LINES["LogNormal_"]._replace(law=laws.EXPONENTIAL)


def _plotted(dist: Any, x: Any, p: Any) -> "tuple | None":
    family = family_of(dist)
    line = _ON_NO_LINE if family == "Gamma_" else _LINES.get(family)
    if line is None:
        return None
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float)
    keep = np.isfinite(x)
    outside = 0.0
    if line.logs:
        # (every member has a chance of 0 there)
        outside = float(np.sum(p[keep & (x <= 0)] ** 2))
        keep &= x > 0
    if not np.any(keep):
        return None
    points = points_of(line.logs, x[keep], p[keep])
    return line, points._replace(rest=points.rest + outside)


def best_exists(
    dist: Any, x: npt.ArrayLike, p: npt.ArrayLike, reached: float = np.inf
) -> "tuple[bool | None, str]":
    """Whether some parameters of ``dist`` have the least sum of squares over
    the points ``(x, p)``, with every parameter free and no offset: ``True``;
    ``False``, with the law that it keeps falling towards; or ``None``, not
    known, with why. ``reached`` is the sum of squares of a member, which can
    settle it.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_proof import (
    ...     best_exists,
    ... )
    >>> best_exists(sp.Weibull, [1.0, 2.0, 4.0], [0.2, 0.5, 0.8])
    (True, '')
    >>> best_exists(sp.Weibull, [1.0, 2.0], [0.5, 0.5])
    (False, 'the same chance of failure, 0.5, at every age')

    A unit withdrawn at 1, before the first failure:

    >>> best_exists(sp.Weibull, [1.0, 2.0, 4.0], [0.0, 0.5, 0.8])[0] is None
    True
    >>> best_exists(sp.LogNormal, [1.0, 2.0, 4.0], [0.0, 0.5, 0.8])
    (True, '')
    """
    found = _plotted(dist, x, p)
    if found is None:
        return None, "no rule is proven for this family"
    line, points = found
    share = points.p
    if np.any(np.diff(share) < 0) or not np.all((share >= 0) & (share < 1)):
        return None, "the points do not rise, or reach 1"
    if not share[-1] > 0:
        return None, "no point is above 0"
    if line.only is not None:
        # From all at 0, and from all at 1, the squares fall
        return True, ""
    if share.size < 2:
        return None, "one age: many laws pass through its point"
    if share[0] != share[-1] and share[-1] - share[0] < _LEVEL:
        return None, "the points are level but for rounding"
    if share[0] == share[-1]:
        return (
            False,
            f"the same chance of failure, {share[0]:.3g}, at every age",
        )
    if np.any((share > 0) & (share < _LEVEL)):
        return None, "a point is at 0 but for rounding"
    k = int(np.argmax(share > 0))
    if k == share.size - 1:
        at = np.exp(points.y[k]) if line.logs else points.y[k]
        return False, f"all of its mass at {at:g}, which fits every point"
    if k == 0:
        return True, ""
    after = points.weight[k + 1 :] @ (1.0 - share[k + 1 :]) ** 2
    step = float(points.rest + after)
    if reached < step - PROVEN_SHARE * step:
        return True, ""
    at = np.exp(points.y[k]) if line.logs else points.y[k]
    law = f"the law with all of its mass at {at:g}"
    up, down = points.y[k + 1] - points.y[k], points.y[k] - points.y[k - 1]
    # (a Gamma is not one of these)
    times = next((c for known, c in _BEATS_A_STEP if known is line.law), 0.0)
    if up < times * down * (1.0 - 1e-9):
        if np.isfinite(reached):
            return True, f"some member is below {law}, and the fit is not"
        return True, ""
    return None, f"the fit is not below {law}"


# -- the ceiling -------------------------------------------------------------


class _Plane:
    """The sum of squares over ``(u, v)``."""

    def __init__(self, law: laws.Law, points: Points) -> None:
        self.law, self.points = law, points
        y = points.y
        self.wide = float(y[-1] - y[0])
        self.r = (y - y[0]) / self.wide
        self.J = np.column_stack([1.0 - self.r, self.r])
        self.most = next(c for known, c in _CHANGE if known is law)

    def z(self, u: _Array, v: _Array) -> _Array:
        """A row for each ``(u, v)``; either can be infinite, not both in
        opposite directions."""
        r = self.r
        with np.errstate(invalid="ignore"):
            first = np.where(r < 1, u[:, None] * (1.0 - r), 0.0)
            return first + np.where(r > 0, v[:, None] * r, 0.0)

    def least(self, low: _Array, high: _Array) -> _Array:
        """The least sum of squares with each ``z`` between two."""
        p, rest = self.points.p, self.points.rest
        off = np.maximum(_chance(self.law, low) - p, 0.0)
        off = off + np.maximum(p - _chance(self.law, high), 0.0)
        return off**2 @ self.points.weight + rest

    def squares(self, at: _Array) -> "tuple[float, _Array]":
        """The sum of squares and its gradient at one ``(u, v)``."""
        z = self.J @ at
        off = _chance(self.law, z) - self.points.p
        w = self.points.weight
        g = np.exp(self.law.log_g(z))
        value = float(w @ off**2) + self.points.rest
        return value, 2.0 * self.J.T @ (w * off * g)

    def change(self, low: _Array, high: _Array) -> _Array:
        """The highest value of ``3 |g g'| + |g''|`` for ``z`` between two.
        With ``g' = g s`` and ``g'' = g (s^2 - t)``, ``g`` rises to 0 and
        falls from it, the score ``s`` falls all the way, and ``t`` is
        highest at an end or at 0."""
        law, top = self.law, np.clip(0.0, low, high)
        g = np.exp(law.log_g(top))
        s = np.maximum(np.abs(law.score(low)), np.abs(law.score(high)))
        t = np.maximum(law.bend(low), law.bend(high))
        t = np.maximum(t, law.bend(top))
        there = g * (3.0 * g * s + s * s + t)
        return np.where(there < self.most, there, self.most)

    def bends(self, at: _Array, half: _Array) -> _Array:
        """For each ``(u, v)`` of ``at``, a row, a matrix that the second
        derivative is nowhere below on the rectangle around it with sides
        ``2 half``: its corners ``uu``, ``uv`` and ``vv``."""
        J = self.J
        z, wide = at @ J.T, half @ J.T
        off = _chance(self.law, z) - self.points.p
        g = np.exp(self.law.log_g(z))
        braces = g * g + off * g * self.law.score(z)
        braces = braces - wide * self.change(z - wide, z + wide)
        shares = np.column_stack(
            [J[:, 0] ** 2, J[:, 0] * J[:, 1], J[:, 1] ** 2]
        )
        return 2.0 * (braces * self.points.weight) @ shares

    def parabolas(self, at: _Array, half: _Array) -> "tuple[_Array, _Array]":
        """The sum of squares in the middle of each such rectangle, and a
        bound below it over the rectangle."""
        z = at @ self.J.T
        off = _chance(self.law, z) - self.points.p
        w = self.points.weight
        g = np.exp(self.law.log_g(z))
        slope = np.abs(2.0 * (off * g * w) @ self.J)
        uu, uv, vv = self.bends(at, half).T
        a, b = half.T
        # (along each side by itself, and the two together at their worst)
        bent = np.minimum(uu, 0.0) * a**2 + np.minimum(vv, 0.0) * b**2
        both = np.sqrt(np.maximum(uu, 0.0) * np.maximum(vv, 0.0))
        bent = bent - 2.0 * np.maximum(np.abs(uv) - both, 0.0) * a * b
        value = off**2 @ w + self.points.rest
        return value, value - np.sum(slope * half, axis=1) + 0.5 * bent


def _polished(plane: _Plane, at: _Array) -> _Array:
    """``at`` moved to the bottom of its valley by Newton's method."""
    value, slope = plane.squares(at)
    for _ in range(20):
        H = _matrix(plane.bends(at[None, :], np.zeros((1, 2)))[0])
        sizes = np.linalg.eigvalsh(H) if np.all(np.isfinite(H)) else [0, 0]
        if not sizes[0] > 1e-12 * sizes[1]:
            break
        step = np.linalg.solve(H, slope)
        there, next_slope = plane.squares(at - step)
        if not there <= value:
            break
        at, value, slope = at - step, there, next_slope
        if np.max(np.abs(step)) < 1e-14 * (1.0 + np.max(np.abs(at))):
            break
    return at


def _matrix(corners: _Array) -> _Array:
    uu, uv, vv = corners
    return np.array([[uu, uv], [uv, vv]])


def _valley(plane: _Plane, at: _Array) -> "tuple[_Array, float]":
    """How far around the bottom ``at`` the sum of squares is convex (half
    the sides of a rectangle; 0 for not at all), and the most that it can be
    lower there."""
    slope = plane.squares(at)[1]

    def lower(half: _Array) -> float:
        H = _matrix(plane.bends(at[None, :], half[None, :])[0])
        if not np.all(np.isfinite(H)):
            return np.inf
        sizes = np.linalg.eigvalsh(H)
        # (above 0 by more than rounding)
        if not sizes[0] > 1e-12 * sizes[1]:
            return np.inf
        return 0.5 * float(slope @ np.linalg.solve(H, slope))

    half = np.ones(2)
    for _ in range(30):
        if np.isfinite(lower(half)):
            break
        half = 0.5 * half
    else:
        return np.zeros(2), np.inf
    # Longer along one side, where it can be
    for side in (0, 1):
        for _ in range(8):
            longer = half.copy()
            longer[side] *= 1.5
            if not np.isfinite(lower(longer)):
                break
            half = longer
    return half, lower(half)


def _ends(value: float) -> _Array:
    """Cuts of a line, infinite at both ends."""
    inner = np.array([-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0])
    return np.concatenate([[-np.inf], value + inner, [np.inf]])


def _between(low: _Array, high: _Array) -> _Array:
    """Where to cut a range: the middle, or a doubling of an infinite one."""
    with np.errstate(invalid="ignore"):
        middle = 0.5 * (low + high)
    middle = np.where(np.isneginf(low), 2.0 * np.minimum(high, -1.0), middle)
    return np.where(np.isposinf(high), 2.0 * np.maximum(low, 1.0), middle)


class Ceiling(NamedTuple):
    """What a look over every member found."""

    #: The most that the sum of squares can be below the fit's; ``None``
    #: where it is not settled
    short_by: "float | None"
    #: A better member, where there is one
    better: "npt.NDArray | None" = None


def is_the_least(found: "Ceiling | None", value: float) -> bool:
    """Whether a fit with the sum of squares ``value`` is proven to be the
    best by what :func:`least_squares_ceiling` found: no member is lower by
    more than three millionths of it, or 3e-12 if that is more.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.squares_proof import (
    ...     Ceiling,
    ...     is_the_least,
    ... )
    >>> is_the_least(Ceiling(1e-8), 0.1), is_the_least(Ceiling(0.1), 0.13)
    (True, False)
    """
    if found is None or found.short_by is None or found.better is not None:
        return False
    return found.short_by <= 3.0 * max(PROVEN_SHARE * value, _NOTHING)


def least_squares_ceiling(
    dist: Any,
    x: npt.ArrayLike,
    p: npt.ArrayLike,
    params: npt.ArrayLike,
    most: int = _MOST,
) -> "Ceiling | None":
    """How far the sum of squares of ``dist`` at ``params`` over the points
    ``(x, p)`` can be above the least of any member; ``None`` for a family or
    points this is not known for.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.squares_proof import (
    ...     least_squares_ceiling,
    ... )
    >>> x, p = [3.0, 5.0, 8.0, 13.0], [0.22, 0.44, 0.67, 0.86]
    >>> found = least_squares_ceiling(sp.Weibull, x, p, [8.0, 1.3])
    >>> better = least_squares_ceiling(sp.Weibull, x, p, found.better)
    >>> better.short_by < 1e-8, better.better
    (True, None)
    """
    found = _plotted(dist, x, p)
    if found is None:
        return None
    line, points = found
    if line is _ON_NO_LINE or best_exists(dist, x, p)[0] is False:
        return None
    if line.only is None and points.y.size < 2:
        return None
    params = np.asarray(params, dtype=float)
    with np.errstate(all="ignore"):
        m, b = line.to(params)
        if line.only is None and points.y.size == 2:
            return _through_both(line, points, float(m), float(b))
        if line.only is not None:
            return _along(line, points, float(m), most // points.y.size)
        given = b * (points.y[[0, -1]] - m)
        if not (np.all(np.isfinite(given)) and given[1] > given[0]):
            return None
        plane = _Plane(line.law, points)
        return _search(plane, line, given, most // points.y.size)


def _through_both(
    line: Any, points: Points, m: float, b: float
) -> "Ceiling | None":
    """Two ages: one member passes through both points, where they are inside
    (0, 1), and leaves only ``points.rest``."""
    if not 0 < points.p[0] < points.p[1] < 1:
        return None
    z = _quantile(line.law, points.p)
    slope = float(z[1] - z[0]) / float(points.y[1] - points.y[0])
    better = np.array(line.back(points.y[0] - z[0] / slope, slope))
    off = _chance(line.law, b * (points.y - m)) - points.p
    more = float(points.weight @ off**2)
    close = max(PROVEN_SHARE * points.rest, _NOTHING)
    # (not a number is not close)
    return Ceiling(more + _NOTHING, None if more <= close else better)


def _quantile(law: laws.Law, p: _Array) -> _Array:
    if law is laws.NORMAL:
        return ndtri(p)
    if law is laws.LOGISTIC:
        return np.log(p) - np.log1p(-p)
    if law is laws.SMALLEST:
        return np.log(-np.log1p(-p))
    return -np.log(-np.log(p))


def _search(plane: _Plane, line: Any, given: _Array, most: int) -> Ceiling:
    reached = plane.squares(given)[0]
    at = _polished(plane, given)
    # Its valley, and the best that anything found can be
    best = plane.squares(at)[0]
    seen = 0
    while True:
        close = max(PROVEN_SHARE * best, _NOTHING)
        half, lower = _valley(plane, at)
        if not lower <= close:
            # (not at the bottom of one: nothing is left out of the look)
            half = np.zeros(2)
        floor = best - close
        left, count = _look(plane, at, half, floor, most - seen)
        seen += count
        if left is None:
            return Ceiling(None)
        if not left.size:
            break
        # A member below the fit was met: from there
        at = _polished(plane, left)
        now = plane.squares(at)[0]
        if not now < best:
            return Ceiling(None)
        best = now
    gap = reached - best + close
    y = plane.points.y
    b = (at[1] - at[0]) / plane.wide
    better = np.array(line.back(y[0] - at[0] / b, b), dtype=float)
    return Ceiling(gap, better if reached - best > close else None)


def _look(
    plane: _Plane, at: _Array, half: _Array, floor: float, most: int
) -> "tuple[npt.NDArray | None, int]":
    """Whether any member outside the rectangle around ``at`` has a sum of
    squares below ``floor``: such a member, an empty array for none, or
    ``None`` where it is not settled; and how many rectangles that took."""
    seen = 0
    nothing = np.empty(0)

    # Where ``u`` and ``v`` do not both run off in opposite directions
    u, v = _ends(at[0]), _ends(at[1])
    # (so that what is left over has a middle between the ages)
    u[1], v[-2] = min(u[1], -1.0), max(v[-2], 1.0)
    u0, v0 = (g.ravel() for g in np.meshgrid(u[:-1], v[:-1], indexing="ij"))
    u1, v1 = (g.ravel() for g in np.meshgrid(u[1:], v[1:], indexing="ij"))
    # (the rest is left to the other rectangles: a slope of at least)
    steep = np.isneginf(u0) & np.isposinf(v1)
    slopes = (v[-2] - u[1]) / plane.wide
    cells = [c[~steep] for c in (u0, u1, v0, v1)]
    while cells[0].size:
        seen += cells[0].size
        if seen > most:
            return None, seen
        u0, u1, v0, v1 = cells
        # A member has u < v
        keep = u0 < v1
        inside = np.maximum(np.abs(u0 - at[0]), np.abs(u1 - at[0])) <= half[0]
        inside &= np.maximum(np.abs(v0 - at[1]), np.abs(v1 - at[1])) <= half[1]
        keep &= ~inside
        u0, u1, v0, v1 = (c[keep] for c in cells)
        low = plane.least(plane.z(u0, v0), plane.z(u1, v1))
        # (what is not a number is not done)
        keep = ~(low >= floor)
        u0, u1, v0, v1 = (c[keep] for c in (u0, u1, v0, v1))
        um, vm = _between(u0, u1), _between(v0, v1)
        small = np.maximum(u1 - u0, v1 - v0) <= 1.0
        value = np.full(u0.size, np.inf)
        keep = np.ones(u0.size, dtype=bool)
        if np.any(small):
            value[small], bound = plane.parabolas(
                np.column_stack([um, vm])[small],
                0.5 * np.column_stack([u1 - u0, v1 - v0])[small],
            )
            keep[small] = ~(bound >= floor)
        if not np.all(small):
            z = plane.z(um[~small], vm[~small])
            value[~small] = plane.least(z, z)
        value = np.where(um < vm, value, np.inf)
        if value.size and np.min(value) < floor:
            k = int(np.argmin(value))
            return np.array([um[k], vm[k]]), seen
        u0, u1, v0, v1, um, vm = (c[keep] for c in (u0, u1, v0, v1, um, vm))
        # Halved along the side over which the ``z`` change more
        with np.errstate(invalid="ignore"):
            along_u = (u1 - u0) >= (v1 - v0)
        cells = [
            np.concatenate(pair)
            for pair in (
                (u0, np.where(along_u, um, u0)),
                (np.where(along_u, um, u1), u1),
                (v0, np.where(along_u, v0, vm)),
                (np.where(along_u, v1, vm), v1),
            )
        ]

    # The steep laws: ``m`` between the ages, and ``b`` from some value up
    y = plane.points.y
    m0, m1 = y[:1], y[-1:]
    b0, b1 = np.array([slopes]), np.array([np.inf])
    while m0.size:
        seen += m0.size
        if seen > most:
            return None, seen
        # The most and the least that b (y - m) can be
        near, far = y - m1[:, None], y - m0[:, None]
        by0, by1 = b0[:, None], b1[:, None]
        low = np.where(near >= 0, by0 * near, _times(by1, near))
        high = np.where(far > 0, _times(by1, far), by0 * far)
        keep = ~(plane.least(low, high) >= floor)
        m0, m1, b0, b1 = (c[keep] for c in (m0, m1, b0, b1))
        if not m0.size:
            break
        mm = 0.5 * (m0 + m1)
        bm = np.where(np.isinf(b1), 2.0 * b0, 0.5 * (b0 + b1))
        z = bm[:, None] * (y - mm[:, None])
        value = plane.least(z, z)
        k = int(np.argmin(value))
        if value[k] < floor:
            return bm[k] * (y[[0, -1]] - mm[k]), seen
        # (both: how much each matters is not clear from their sizes)
        m0, m1, b0, b1 = (
            np.concatenate(four)
            for four in (
                (m0, mm, m0, mm),
                (mm, m1, mm, m1),
                (b0, b0, bm, bm),
                (bm, bm, b1, b1),
            )
        )
    return nothing, seen


def _along(line: Any, points: Points, m: float, most: int) -> "Ceiling":
    """:func:`_search` for a family with one parameter, whose ``z`` is
    ``a + b y`` with ``b`` known: rectangles are ranges of ``a``."""
    law, b, w = line.law, float(line.only), points.weight
    shape = b * points.y
    plane = _Plane.__new__(_Plane)
    plane.law, plane.points = law, points
    plane.most = next(c for known, c in _CHANGE if known is law)

    def parts(a: _Array, half: _Array) -> "tuple[_Array, ...]":
        """The sum of squares, its slope, and a number that its second
        derivative is not below within ``half``."""
        z = a[:, None] + shape
        off = _chance(law, z) - points.p
        g = np.exp(law.log_g(z))
        braces = g * g + off * g * law.score(z)
        wide = half[:, None]
        braces = braces - wide * plane.change(z - wide, z + wide)
        return (
            off**2 @ w + points.rest,
            2.0 * (off * g) @ w,
            2.0 * braces @ w,
        )

    def bottom(a: float) -> float:
        for _ in range(50):
            value, slope, bend = (
                float(v[0]) for v in parts(np.array([a]), np.zeros(1))
            )
            step = slope / bend if bend > 0 else np.nan
            if not float(parts(np.array([a - step]), np.zeros(1))[0][0]) <= (
                value
            ):
                break
            a -= step
            if abs(step) < 1e-14 * (1.0 + abs(a)):
                break
        return a

    def at(a: float) -> float:
        return float(parts(np.array([a]), np.zeros(1))[0][0])

    given = -b * m
    if not np.isfinite(given):
        return Ceiling(None)
    reached, a, seen = at(given), bottom(given), 0
    while True:
        best = at(a)
        close = max(PROVEN_SHARE * best, _NOTHING)
        floor = best - close
        half = np.ones(1)
        for _ in range(30):
            _, slope, bend = (float(v[0]) for v in parts(np.array([a]), half))
            if bend > 0:
                break
            half = 0.5 * half
        if not (bend > 0 and 0.5 * slope**2 / bend <= close):
            # (not at the bottom of a valley)
            half = np.zeros(1)
        cuts = _ends(a)
        low, high = cuts[:-1], cuts[1:]
        lower = None
        while low.size and lower is None:
            seen += low.size
            if seen > most:
                return Ceiling(None)
            keep = np.maximum(np.abs(low - a), np.abs(high - a)) > half[0]
            low, high = low[keep], high[keep]
            bound = plane.least(low[:, None] + shape, high[:, None] + shape)
            middle, side = 0.5 * (low + high), 0.5 * (high - low)
            finite = np.isfinite(side)
            value, tilt, bent = parts(
                np.where(finite, middle, 0.0), np.where(finite, side, 0.0)
            )
            rough = value - np.abs(tilt) * side
            rough = rough + 0.5 * np.minimum(bent, 0.0) * side**2
            bound = np.where(finite, np.fmax(bound, rough), bound)
            left = ~(bound >= floor)
            low, high = low[left], high[left]
            middle = _between(low, high)
            value = plane.least(
                middle[:, None] + shape, middle[:, None] + shape
            )
            if value.size and np.min(value) < floor:
                lower = float(middle[np.argmin(value)])
            low, high = (
                np.concatenate([low, middle]),
                np.concatenate([middle, high]),
            )
        if lower is None:
            break
        now = bottom(lower)
        if not at(now) < best:
            return Ceiling(None)
        a = now
    gap = reached - best + close
    better = np.array(line.back(-a / b, b), dtype=float)
    return Ceiling(gap, better if reached - best > close else None)


def _times(b: _Array, by: _Array) -> _Array:
    """``b by``, 0 for an infinite ``b`` times 0."""
    with np.errstate(invalid="ignore"):
        return np.where(by == 0, 0.0, b * by)
