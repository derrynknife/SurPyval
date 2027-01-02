r"""Proof that a Beta fitted to censored rows is the maximum, over every
parameter value there is.

Write ``B(a, b)`` for the beta function, ``n`` for the weight of all rows and
``S``, ``T`` for the sums of :math:`\log x` and :math:`\log(1 - x)` over the
exact failures. Any other row is a range ``I`` of ages. But for a constant the
log-likelihood is

.. math::
    L(a, b) = \underbrace{a S + b T - n \log B(a, b)}_{A} +
    \sum_I \underbrace{\log \int_I x^{a - 1} (1 - x)^{b - 1} dx}_{K_I} .

*Two shapes.* :math:`\log B` and each :math:`K_I` are logs of integrals of
exponentials of linear functions of ``(a, b)``, and so convex (Hoelder). So
``A`` is concave and below its tangent plane at any point, and :math:`K_I` is
convex and, on a triangle, below the plane through its values at the corners.

**1. A ceiling on a triangle.** Take the tangent plane at the middle ``m``. The
sum of the planes is highest at a corner ``v``, where it is

.. math::
    L(v) + n D(v, m), \quad D(v, m) = \log B(v) - \log B(m) - (v - m)'
    \nabla \log B(m) \ge 0 .

So no point of the triangle has a higher log-likelihood than the highest of
these three. ``D`` falls with the square of the triangle's size.

**2. The triangles to look at.** A probability is at most 1: ``L`` is at most
``C``, the log-likelihood of the exact failures alone. That is concave, and
where two of them differ it falls to minus infinity on every way out of the
parameter space, ``a`` or ``b`` to 0 included. So ``L`` can be as high as at
the fit only inside a bounded convex set, where ``C`` is. Around that set a
polygon is drawn: at points where ``C`` has fallen to 0.01 below the fit's
log-likelihood, a line across which ``C`` is lower still (its tangent plane).
The 0.01 is more than rounding moves the lines by. The polygon is cut into
triangles that meet at the fit.

**3. The cover.** A triangle whose ceiling is no more than 8e-7 above the fit
is done; any other is halved across its longest side, measured by the second
derivative of :math:`\log B`. Next to the fit the triangles have to be small,
a thousandth of a standard error, and they grow with the distance from it.
There is then a maximum too: ``L`` is continuous on the polygon, and lower
outside.

The logs of the probabilities carry a bound on their rounding, which is added
to every ceiling.

*What is not proven:* without two exact failures at different ages nothing here
bounds the region (inspections and intervals alone), and rows seen through
windows. Whether there can be two peaks is not known: the proof does not need
to know.

The theorems and their proofs are in ``docs/proofs/gamma_beta_gompertz.rst``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.maximum_proof import inverse_root, not_below_rounding

_Array = npt.NDArray

#: The most that the log of a tail is rounded by, as a share of its size or of
#: 1, whichever is more
_ROUNDING = 1e-13

#: The last place of a sum of a few terms
_LAST = 64.0 * float(np.finfo(float).eps)

#: What is allowed above the fit, of the 1e-6 that a proof may leave
_ALLOWED = 8e-7

#: The most tails that the proof of one fit takes, about a fifth of the time
#: of the fit (some 0.5 microseconds each)
AT_A_FIT = 40_000

#: The most points looked at
_MOST_POINTS = 30_000

#: The lines first drawn around the region
_LINES = 12


class Rows(NamedTuple):
    """The rows of a fit: the sums over the exact failures, and the ages of
    the others, each with one less it, and their weights."""

    exact: float
    log_x: float
    log_rest: float
    right: _Array
    n_right: _Array
    left: _Array
    n_left: _Array
    low: _Array
    high: _Array
    n_between: _Array

    @property
    def weight(self) -> float:
        censored = (self.n_right, self.n_left, self.n_between)
        return self.exact + float(sum(np.sum(n) for n in censored))

    @property
    def tails(self) -> int:
        """How many tails one point takes."""
        return self.right.size + self.left.size + 4 * self.low.size


def rows_of(data: Any) -> "Rows | None":
    """The rows of ``data`` (a ``SurpyvalData``); ``None`` without two exact
    failures at different ages."""
    x, n = np.asarray(data.x_o, dtype=float), np.asarray(data.n_o, dtype=float)
    x, n = x[n > 0], n[n > 0]
    if x.size < 2 or np.ptp(x) <= 1e-12 * np.max(x):
        return None
    if not (np.min(x) > 0 and np.max(x) < 1):
        return None

    def once(ages: Any, counts: Any) -> "tuple[_Array, _Array]":
        ages = np.asarray(ages, dtype=float)
        some = np.asarray(counts, dtype=float) > 0
        at, where = np.unique(ages[some], return_inverse=True)
        n = np.asarray(counts, dtype=float)[some]
        return at, np.bincount(where, weights=n, minlength=at.size)

    low, high = (np.asarray(v, dtype=float) for v in (data.x_il, data.x_ir))
    n_i = np.asarray(data.n_i, dtype=float)
    # An interval from 0 is a unit found failed by its end, one up to 1 a unit
    # still running at its start
    early, late = low <= 0, (high >= 1) & (low > 0)
    middle = ~(early | late) & (n_i > 0)
    right = once(
        np.concatenate([data.x_r, low[late]]),
        np.concatenate([data.n_r, n_i[late]]),
    )
    left = once(
        np.concatenate([data.x_l, high[early]]),
        np.concatenate([data.n_l, n_i[early]]),
    )
    return Rows(
        float(np.sum(n)),
        float(n @ np.log(x)),
        float(n @ np.log1p(-x)),
        *right,
        *left,
        low[middle],
        high[middle],
        n_i[middle],
    )


def _log_tail(x: _Array, a: _Array, b: _Array, upper: bool) -> _Array:
    """The log of the chance above ``x`` or below it, at each of the ages
    (columns) for each pair of parameters (lines)."""
    from surpyval.univariate.parametric.distributions.beta import Beta

    with np.errstate(all="ignore"):
        tail = special.betainc(a, b, x)
        if upper:
            # From what is below while that is not nearly all, and else from
            # the other end, whose 1 - x has lost the digits of a small x
            most = tail > 0.9
            part = np.where(most, 0.0, np.log1p(-tail))
            if np.any(most):
                ages, first, second = (
                    np.broadcast_to(v, tail.shape)[most] for v in (x, a, b)
                )
                part[most] = np.log(
                    np.where(
                        ages < 0.1,
                        special.betaincc(first, second, ages),
                        special.betainc(second, first, 1.0 - ages),
                    )
                )
            tail = part
        else:
            tail = np.log(tail)
    # (below the smallest numbers: by logs)
    far = ~(tail > -600.0)
    if np.any(far):
        ages, first, second = (
            np.broadcast_to(v, tail.shape)[far] for v in (x, a, b)
        )
        log = Beta.log_sf if upper else Beta.log_ff
        tail[far] = np.asarray(log(ages, first, second), dtype=float)
    return tail


def _log_likelihood(rows: Rows, v: _Array) -> "tuple[_Array, _Array]":
    """``L`` at each point ``v`` (a line each), and its rounding."""
    a, b = v[:, :1], v[:, 1:]
    value, rounding = _failures(rows, v)

    def add(log: _Array, n: _Array, care: Any = 1.0) -> None:
        nonlocal value, rounding
        value = value + log @ n
        rounding = (
            rounding
            + (
                _ROUNDING * np.maximum(np.abs(log), 1.0) * care
                + _LAST * (a + b)
            )
            @ n
        )

    if rows.right.size:
        add(_log_tail(rows.right, a, b, True), rows.n_right)
    if rows.left.size:
        add(_log_tail(rows.left, a, b, False), rows.n_left)
    if rows.low.size:
        below_1 = _log_tail(rows.low, a, b, False)
        above_1 = _log_tail(rows.low, a, b, True)
        below_2 = _log_tail(rows.high, a, b, False)
        above_2 = _log_tail(rows.high, a, b, True)
        # From the smaller tail
        upper = above_1 < below_2
        near = np.where(upper, above_1, below_2)
        beyond = np.where(upper, above_2, below_1) - near
        rest = -np.expm1(np.minimum(beyond, -1e-300))
        log = near + np.log(rest)
        size = np.maximum(np.abs(near), 1.0) / np.maximum(np.abs(log), 1.0)
        add(log, rows.n_between, 3.0 * size / rest)
    return value, rounding


def _failures(rows: Rows, v: _Array) -> "tuple[_Array, _Array]":
    """``C``, the log-likelihood of the exact failures alone, at each point
    ``v``, and its rounding."""
    a, b = v[:, 0], v[:, 1]
    terms = np.array(
        [a * rows.log_x, b * rows.log_rest, -rows.exact * special.betaln(a, b)]
    )
    size = np.sum(np.abs(terms), axis=0) + rows.exact * (a + b)
    return np.sum(terms, axis=0), 2.0 * _LAST * size


def _slope_of_log_beta(v: _Array) -> _Array:
    """The gradient of ``log B`` at each point."""
    return special.digamma(v) - special.digamma(np.sum(v, axis=1))[:, None]


def _bend_of_log_beta(v: _Array) -> _Array:
    """Its second derivative."""
    both = special.polygamma(1, np.sum(v, axis=1))
    out = np.empty((len(v), 2, 2))
    out[:] = -both[:, None, None]
    out[:, 0, 0] += special.polygamma(1, v[:, 0])
    out[:, 1, 1] += special.polygamma(1, v[:, 1])
    return out


def _region(rows: Rows, at: _Array, level: float) -> "_Array | None":
    """The corners, in order, of a polygon that holds every point at which
    ``C`` is as high as ``level``, which it is at the point ``at``."""
    # (a circle about the fit, by the information of one failure)
    root = inverse_root(_bend_of_log_beta(at[None])[0])
    if root is None:
        return None

    def slope(v: _Array) -> _Array:
        return np.array(
            [rows.log_x, rows.log_rest]
        ) - rows.exact * _slope_of_log_beta(v)

    def edge(way: _Array) -> _Array:
        """Where ``C`` is a little below the level, in each direction."""
        # As far as the axes at most
        with np.errstate(divide="ignore"):
            limit = np.min(np.where(way < 0, -at / way, np.inf), axis=1)
        inner = np.zeros(len(way))
        outer = np.minimum(1.0, 0.5 * limit)

        def below(t: _Array) -> _Array:
            value, rounding = _failures(rows, at + t[:, None] * way)
            return ~(value + rounding >= level)

        for _ in range(200):
            more = ~below(outer)
            if not np.any(more):
                break
            inner = np.where(more, outer, inner)
            further = np.minimum(2.0 * outer, 0.5 * (outer + limit))
            outer = np.where(more, further, outer)
        else:
            return np.full((len(way), 2), np.nan)
        for _ in range(45):
            middle = 0.5 * (inner + outer)
            out = below(middle)
            inner = np.where(out, inner, middle)
            outer = np.where(out, middle, outer)
        return at + outer[:, None] * way

    angles = np.linspace(0.0, 2.0 * np.pi, _LINES, endpoint=False)
    points = edge(np.column_stack([np.cos(angles), np.sin(angles)]) @ root.T)
    for count in range(60):
        if not np.all(np.isfinite(points)):
            return None
        # Where each line meets the next one
        g = slope(points)
        g = g / np.linalg.norm(g, axis=1, keepdims=True)
        g_next, next_ = np.roll(g, -1, axis=0), np.roll(points, -1, axis=0)
        turn = g[:, 0] * g_next[:, 1] - g[:, 1] * g_next[:, 0]
        # (from its own point along its own line, so that rounding moves it
        # off the next line by no more than the last place of the step)
        with np.errstate(all="ignore"):
            step = np.sum(g_next * (next_ - points), axis=1) / turn
            corner = points + step[:, None] * np.column_stack(
                [-g[:, 1], g[:, 0]]
            )
        good = (turn > 1e-14) & np.all(corner > 0, axis=1)
        if count < 4:
            # (one far beyond the two points leaves too much to do)
            reach = np.linalg.norm(next_ - points, axis=1)
            good &= np.linalg.norm(corner - points, axis=1) <= 3.0 * reach
        if np.all(good):
            return corner
        if len(points) > 400:
            return None
        # One more line where two do not meet well, between them
        bad = np.nonzero(~good)[0]
        # (half way in angle, seen from the fit, where the region ends in a
        # tip between them)
        chord = 0.5 * (points + next_)[bad] - at
        seen = (points - at) @ np.linalg.inv(root).T
        seen = seen / np.linalg.norm(seen, axis=1, keepdims=True)
        half = (seen + np.roll(seen, -1, axis=0))[bad] @ root.T
        more = edge(np.where((turn[bad] <= 0)[:, None], half, chord))
        points = np.insert(points, bad + 1, more, axis=0)
    return None


def _halved(corners: _Array) -> "tuple[_Array, _Array, _Array]":
    """Each triangle's longest side, by the second derivative of ``log B`` at
    its middle, as the places of its ends and of the corner opposite."""
    bend = _bend_of_log_beta(np.mean(corners, axis=1))
    sides = np.roll(corners, -1, axis=1) - corners
    length = np.einsum("tsi,tij,tsj->ts", sides, bend, sides)
    first = np.argmax(length, axis=1)
    return first, (first + 1) % 3, (first + 2) % 3


def above_the_fit(
    rows: Rows, params: npt.ArrayLike, most: float = np.inf
) -> "float | None":
    """The most that the log-likelihood of ``rows`` can be above its value at
    ``params``, at any others; ``None`` where the ceiling is not within
    :data:`_ALLOWED` of it, or would take more than ``most`` tails.

    Examples
    --------
    >>> from surpyval import Beta, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.beta_proof import (
    ...     above_the_fit, rows_of,
    ... )
    >>> data = SurpyvalData([0.2, 0.3, 0.45, 0.6, 0.6], [0, 0, 0, 1, 1])
    >>> alpha, beta = Beta.fit(data).params
    >>> above_the_fit(rows_of(data), [alpha, beta]) < 1e-6
    True
    >>> print(above_the_fit(rows_of(data), [1.05 * alpha, beta]))
    None
    """
    at = np.asarray(params, dtype=float)
    if not (np.all(np.isfinite(at)) and np.all(at > 0)):
        return None
    n = rows.weight
    with np.errstate(all="ignore"):
        value, rounding = _log_likelihood(rows, at[None])
        fit = float(value[0] - rounding[0])
        if not np.isfinite(fit):
            return None
        # (a little lower, so that the fit is well inside)
        corners = _region(rows, at, fit - 0.01)
        if corners is None:
            return None
        points = np.concatenate([at[None], corners])
        count = len(corners)
        ring = np.arange(1, count + 1)
        triangles = np.column_stack(
            [np.zeros(count, dtype=int), ring, np.roll(ring, -1)]
        )
        top = _tops(rows, points)
        places: "dict[bytes, int]" = {}
        highest = 0.0
        for _ in range(400):
            v = points[triangles]
            middle = np.mean(v, axis=1)
            flat = middle.repeat(3, axis=0)
            step = v.reshape(-1, 2) - flat
            logs = special.betaln(v[..., 0], v[..., 1])
            at_middle = special.betaln(middle[:, 0], middle[:, 1])[:, None]
            slopes = np.sum(step * _slope_of_log_beta(flat), axis=1)
            above = logs - at_middle - slopes.reshape(-1, 3)
            size = (
                np.abs(logs)
                + np.abs(at_middle)
                + np.sum(middle, axis=1)[:, None]
            )
            above = n * (np.maximum(above, 0.0) + 0.25 * _LAST * size)
            ceiling = np.max(top[triangles] + above, axis=1) - fit
            done = ceiling <= _ALLOWED
            if np.any(done):
                highest = max(highest, float(np.max(ceiling[done])))
            triangles = triangles[~done]
            if not len(triangles):
                return highest
            i, j, k = _halved(v[~done])
            line = np.arange(len(triangles))
            i, j, k = (triangles[line, s] for s in (i, j, k))
            new = 0.5 * (points[i] + points[j])
            if np.any(np.all((new == points[i]) | (new == points[j]), axis=1)):
                return None
            keys = [p.tobytes() for p in new]
            fresh: "list[int]" = []
            for place, key in enumerate(keys):
                if key not in places:
                    places[key] = len(points) + len(fresh)
                    fresh.append(place)
            count = len(points) + len(fresh)
            if count * rows.tails > most or count > _MOST_POINTS:
                return None
            if fresh:
                points = np.concatenate([points, new[fresh]])
                top = np.concatenate([top, _tops(rows, new[fresh])])
            m = np.array([places[key] for key in keys])
            triangles = np.concatenate(
                [np.column_stack([i, m, k]), np.column_stack([m, j, k])]
            )
    return None


def _tops(rows: Rows, points: _Array) -> _Array:
    """The most that ``L`` is at each point; infinite where it is not known."""
    value, rounding = _log_likelihood(rows, points)
    top = value + rounding
    return np.where(np.isnan(top), np.inf, top)


def gap(
    data: Any, params: npt.ArrayLike, most: float = np.inf
) -> "float | None":
    """The most that the log-likelihood of a Beta on ``data`` (a
    ``SurpyvalData``) can be above that at ``params``, at any others, where it
    is shown to be no more than 1e-6, by at most ``most`` evaluations of a
    tail; ``None`` where that is not shown, without two exact failures at
    different ages, or where a unit was seen through a window."""
    if np.any(data.tl_unique > 0) or np.any(data.tr_unique < 1):
        return None
    rows = rows_of(data)
    if rows is None:
        return None
    short = above_the_fit(rows, params, most)
    return None if short is None else not_below_rounding(short, 0.0)
