"""The highest value of a function over the region of a concave
log-likelihood, climbed to along the region's edge.

The members that a likelihood-ratio bound allows are the points ``b`` with
``ll(b) >= L``. Where ``ll`` is concave they are a convex set around its
maximum, so each ray from the maximum leaves the set once, and every point
off the maximum has one point of the edge on its ray. The climb goes from
one such point to the next: Newton's step for the condition of an end
(the slope of the function and the slope of the likelihood on one line),
brought back onto the edge along its ray, and halved until the function has
risen. Every point it stands on is a member, so what it returns is never
beyond the end; that it is an end is checked at the last point by the two
conditions, that no direction along the edge rises, and that the function
bends down in each of them.

These say that nothing *near* goes further. That nothing else does is for
the caller to say: it holds for a function whose top is the only one (one
that is linear, or increasing in a linear one, or concave), and else the
climb is made from several starts.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import LinAlgError, solve_triangular

Array = npt.NDArray

#: Steps along the edge, halvings of one, and looks for a ray's crossing.
_STEPS, _HALVINGS, _LOOKS = 60, 40, 60
#: How far the last step could still have raised the function, over its
#: distance from the estimate, and how far a ray's crossing may miss the
#: critical value (the answer is corrected for the miss).
_NEAR, _ON_EDGE = 1e-13, 1e-9
#: The farthest that a ray is followed, over the first try.
_FAR = 1e6
#: A climb that is this near to an end already found (in the information's
#: size, over the region's), and would come this near to its value (over its
#: distance from the estimate), has the same end.
_CLOSE, _SAME = 0.2, 1e-7


class Region(NamedTuple):
    """The members: the log-likelihood, its score and information, its
    maximum and the critical value of twice the fall from it."""

    ll: Callable[[Array], float]
    fisher: Callable[[Array], tuple[Array, Array]]
    top: Array
    crit: float


def onto_edge(region: Region, to: Array) -> tuple[Array, float] | None:
    """Where the ray from the maximum through ``to`` leaves the region, and
    twice the fall of the likelihood there, or ``None`` where it does not
    leave it, or could not be followed. The root of the fall is near to a
    line along a ray, so the secant's steps on it are few."""
    way = to - region.top
    if not np.all(np.isfinite(way)) or not np.any(way):
        return None
    ll_top = region.ll(region.top)
    want = float(np.sqrt(region.crit))

    def miss(r: float) -> float:
        fall = 2.0 * (ll_top - region.ll(region.top + r * way))
        return float(np.sqrt(max(fall, 0.0))) - want

    inner, outer = 0.0, np.inf
    was, had, r = 0.0, -want, 1.0
    for _ in range(_LOOKS):
        m = miss(r)
        if np.isnan(m):
            return None
        if abs(m) <= _ON_EDGE * want:
            return region.top + r * way, (m + want) ** 2
        if m < 0:
            inner = r
        else:
            outer = r
        if inner > _FAR or (
            np.isfinite(outer) and outer - inner <= 4e-16 * outer
        ):
            return None
        # (a line through the last two looks)
        ahead = r - m * (r - was) / (m - had) if m != had else np.inf
        was, had = r, m
        if not inner < ahead < outer or not ahead < 8.0 * r:
            ahead = 0.5 * (inner + outer) if np.isfinite(outer) else 8.0 * r
        r = ahead
    return None


def _tangent(score: Array) -> Array:
    """An orthonormal basis (columns) of the directions along the edge,
    those with no slope of the likelihood: a Householder reflection's
    columns but the first."""
    unit = score / np.linalg.norm(score)
    turn = unit.copy()
    turn[0] += np.copysign(1.0, unit[0])
    whole = np.eye(unit.size) - np.outer(turn, turn) * (2.0 / (turn @ turn))
    return whole[:, 1:]


def climb(
    region: Region,
    g: Callable[[Array], tuple[float, Array, Array]],
    side: float,
    start: Array,
    known: tuple[tuple[float, Array], ...] = (),
) -> tuple[float, Array] | None:
    """The end of the region that the climb from ``start`` leads to, on
    the ``side`` (-1 lowest, 1 highest) of the function ``g`` (which gives
    its value, slope and second slopes), and the point there; ``None``
    where a ray does not leave the region, where a value is not finite, or
    where the end's conditions do not hold at the last point. A climb that
    runs into one of the ends ``known`` stops with it."""
    here = onto_edge(region, start)
    if here is None:
        return None
    b, fall = here
    value, slope, bend = g(b)
    t_hat = g(region.top)[0]
    want, turned = float(np.sqrt(region.crit)), 0
    for _ in range(_STEPS):
        if value == side * np.inf:
            # (a member at which the function is at the end of its scale to
            # rounding: nothing is beyond it)
            return value, b
        score, info = region.fisher(b)
        up = side * slope
        if not (
            np.isfinite(value)
            and np.all(np.isfinite(up))
            and np.all(np.isfinite(bend))
            and np.all(np.isfinite(info))
            and np.any(score)
        ):
            return None
        # The multiplier: the two slopes against each other, in the
        # information's own size
        try:
            root = np.linalg.cholesky(info)
        except np.linalg.LinAlgError:
            return None
        s = solve_triangular(root, score, lower=True)
        u = solve_triangular(root, up, lower=True)
        size = float(np.linalg.norm(u) / np.linalg.norm(s))
        weight = -float(u @ s) / float(s @ s)
        if weight < 1e-3 * size:
            # (not near an end: a step of the slope's own size)
            weight = size
        if not weight > 0:
            return None
        along = _tangent(score)
        rise = along.T @ up
        inner = along.T @ info @ along
        curved = weight * inner - side * (along.T @ bend @ along)
        step, bends = _newton_step(curved, weight * inner, rise)
        if step is None:
            return None
        gain = float(rise @ step)
        far = max(abs(value - t_hat), 1e-300)
        for end in known:
            apart = b - end[1]
            if (
                bends
                and apart @ info @ apart <= _CLOSE**2 * region.crit
                and abs(value + side * gain / 2.0 - end[0]) <= _SAME * far
            ):
                return end
        if gain <= _NEAR * far:
            if bends and turned == 0 and not -float(u @ s) > 0:
                # (here the function rises inwards: no end, but a start on
                # the far side. The climb goes on from where the way it
                # rises leaves the region on the other side)
                turned = 1
                way = solve_triangular(root.T, u, lower=False)
                there = onto_edge(
                    region, region.top + way * want / np.linalg.norm(u)
                )
                if there is None:
                    return None
                b, fall = there
                value, slope, bend = g(b)
                continue
            if not bends or not -float(u @ s) > 0:
                return None
            # (the value where the fall is the critical value itself: the
            # multiplier is the function's slope in the likelihood)
            return value + side * weight * (region.crit - fall) / 2.0, b
        move = along @ step
        # (no farther than across the region)
        reach = float(np.sqrt(move @ info @ move) / np.linalg.norm(s))
        move /= max(1.0, reach)
        for _ in range(_HALVINGS):
            nxt = onto_edge(region, b + move)
            if nxt is not None:
                found = g(nxt[0])
                if side * (found[0] - value) > 0:
                    break
            move = move * 0.5
        else:
            # (the function no longer rises to rounding)
            if gain <= 1e-9 * far and bends and -float(u @ s) > 0:
                return value + side * weight * (region.crit - fall) / 2.0, b
            return None
        (b, fall), (value, slope, bend) = nxt, found
    return None


def _newton_step(
    curved: Array, safe: Array, rise: Array
) -> tuple[Array | None, bool]:
    """Newton's step along the edge, and whether the function bends down
    in every direction there; where it does not, the step of a bend with
    enough of the likelihood's own added."""
    if rise.size == 0:
        return np.zeros(0), True
    for k in range(20):
        try:
            root = np.linalg.cholesky(
                curved if k == 0 else curved + (4.0**k - 1.0) * safe
            )
        except np.linalg.LinAlgError:
            continue
        try:
            half = solve_triangular(root, rise, lower=True)
            return solve_triangular(root.T, half, lower=False), k == 0
        except (LinAlgError, ValueError):
            return None, False
    return None, False


def highest(
    region: Region,
    g: Callable[[Array], tuple[float, Array, Array]],
    side: float,
    starts: list[Array],
) -> tuple[float, Array] | None:
    """The farthest of the ends that the climbs from ``starts`` lead to
    (:func:`climb`), or ``None`` where one of them has no answer."""
    found: list[tuple[float, Array]] = []
    for start in starts:
        end = climb(region, g, side, start, tuple(found))
        if end is None:
            return None
        found.append(end)
    return max(found, key=lambda end: side * end[0], default=None)
