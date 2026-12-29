"""Likelihood-ratio bounds of a model with an offset, off a drawing of the
likelihood region's edge, each shown to be the bound before it is given
(``docs/proofs/offset_bounds.rst``). Asked before the searches
(``_likelihood_ratio_extended``), beside ``surpyval.univariate._direct_lr``.

For a Weibull, a LogNormal and a LogLogistic without truncation the
log-likelihood is concave in ``a`` and ``b`` of ``z = a + b log(age)`` at each
offset (``fitters.concave``). So a slice of the region at one offset is
convex, it holds the best ``(a, b)`` there, and a ray from that leaves it once.
The offsets with a slice, on from the estimate's both ways to the first without
one, are a stretch, and the slices over it are the piece of the region that
holds the estimate.

**The end is found** (:class:`_Region`) as the highest place on the edge, read
at ``_ACROSS`` offsets of the stretch and ``_AROUND`` rays of each, all at
once; from there it is taken to the highest by Newton's steps in the two
numbers that say where on the edge a place is. The two ends of the stretch are
the bounds of the offset. Nothing rests on how it was found.

**It is shown** (:class:`OffsetBounds`, with ``_offset_floor``) that the
region goes no further than :data:`_SURE` of the distance from the estimate
past it, and that it is joined to the estimate. A bound for which that is not
shown is left to the searches, as are the density, the hazard and the means.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import logit, ndtri

from surpyval.univariate.parametric.fitters import _offset_floor as shown
from surpyval.univariate.parametric.fitters._line_laws import (
    LOGISTIC,
    NORMAL,
    SMALLEST,
    Law,
)
from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.parametric.fitters.offset_cells import _Far, _Near
from surpyval.utils.enclosures import Iv, iv_exp, iv_log

Array = npt.NDArray


class _Left(Exception):
    """A bound that is left to the searches, and why."""


def _settled(
    of: "Callable[[float], float]", a: float, b: float, xtol: float
) -> float:
    """Where ``of`` crosses 0 between ``a`` and ``b``; left to the searches
    if this does not settle on it."""
    at, run = brentq(
        of, a, b, xtol=xtol, rtol=1e-14, full_output=True, disp=False
    )
    if not run.converged:
        raise _Left("the end is not found")
    return float(at)


class _AtTheLimit(_Left):
    """An end that is only reached as the offset runs off."""


#: How far beyond a bound the true one may be, over its distance from the
#: estimate, and how far short of it
_SURE = 1e-7
#: The most rows of data: a look at each of them for every cell takes longer
#: than the searches do at more
_MOST_ROWS = 5_000
#: The size of a first cell of offsets, in the log of the gap, and the gap, in
#: ranges of the ages, from which they are in one over it
_CELL, _FAR = 0.25, 4.0
#: How far past the ends of the stretch the walls are, in the log of the gap
_PAST = (1e-3, 1e-2, 1e-1)
#: How far from an end towards the best of its slice a member is looked for
_BACK = (1e-10, 1e-9, 1e-8, 1e-7, 1e-6)
#: The offsets, and the rays at each, at which the edge is read
_ACROSS, _AROUND = 28, 16
#: A step of the look for the ends of the stretch, in the log of the gap to
#: the first failure, and the furthest gap, in ranges of the ages: where the
#: shared searches stop too (``_LR_FAR_OFFSET``)
_STEP, _FURTHEST = 0.35, 1e6
#: Why there is no region here where the likelihood comes above the fit's as
#: the offset closes on the first failure, by so much, without having left the
#: region: it is unbounded there
CORNER, _ABOVE = "the region reaches the first failure", 1.0
#: The most numbers looked at in one go
_AT_ONCE = 200_000
#: How much of its value a bound may still move by in the last step
_SETTLED = 1e-9


class _Rows(NamedTuple):
    """The rows by what is known of them, their ages from the offset's upper
    end ``first``."""

    exact: Array
    n_exact: Array
    right: Array
    n_right: Array
    left: Array
    n_left: Array
    low: Array
    high: Array
    n_two: Array
    first: float
    range: float
    #: The times themselves, as they are stored
    times: "tuple[Array, Array, Array, Array, Array]"


class _Slices(NamedTuple):
    """The rows at some offsets, a row of numbers each: the logs of the ages
    over the gap, less ``middle``, over ``size``; 0 counts for those that say
    nothing there."""

    exact: Array
    right: Array
    n_right: Array
    left: Array
    low: Array
    high: Array
    #: Whether the first of two ages is after the offset
    after: Array
    middle: Array
    size: Array
    #: What the log-likelihood has beside the laws' terms and the log of ``B``
    rest: Array


def _slices(rows: _Rows, gap: Array) -> _Slices:
    def logs(d: Array) -> "tuple[Array, Array]":
        share = d / gap[:, None]
        after = share > -1.0
        return np.log1p(np.where(after, share, 0.0)), after

    y, _ = logs(rows.exact)
    n = rows.n_exact
    total = float(np.sum(n))
    middle = y @ n / total
    size = np.sqrt((y - middle[:, None]) ** 2 @ n / total)
    right, there = logs(rows.right)
    left, _ = logs(rows.left)
    low, after = logs(rows.low)
    high, _ = logs(rows.high)
    beyond = np.max(
        np.concatenate([y, right, left, high], axis=1), axis=1, initial=0.0
    )
    size = np.where(size > 0, size, beyond - middle)

    def scaled(y: Array) -> Array:
        return (y - middle[:, None]) / size[:, None]

    return _Slices(
        scaled(y),
        scaled(right),
        np.where(there, rows.n_right, 0.0),
        scaled(left),
        scaled(low),
        scaled(high),
        after,
        middle,
        size,
        -total * (np.log(size) + np.log(gap)) - y @ n,
    )


def _taken(s: Any, k: Array) -> Any:
    return type(s)(*(part[k] for part in s))


class _Look(NamedTuple):
    """Minus the log-likelihood at ``(A, B)`` of ``z = A + B u``, its slopes
    and its second slopes (in ``A A``, ``A B`` and ``B B``)."""

    value: Array
    slope: Array
    H: Array


def _line_look(rows: _Rows, law: Law, s: _Slices, at: Array) -> _Look:
    A, B = at[:, :1], at[:, 1:]
    total = float(np.sum(rows.n_exact))
    b = at[:, 1]
    value = s.rest + total * np.log(b)
    g_a, g_b = np.zeros(len(at)), total / b
    aa, ab, bb = np.zeros(len(at)), np.zeros(len(at)), total / b**2

    def add(u: Array, n: Array, one: Array, two: Array) -> None:
        """Terms of the slope ``one`` in ``z``, and minus the second
        ``two``."""
        nonlocal g_a, g_b, aa, ab, bb
        one, two = n * one, n * two
        g_a = g_a + np.sum(one, axis=1)
        g_b = g_b + np.sum(one * u, axis=1)
        aa = aa + np.sum(two, axis=1)
        ab = ab + np.sum(two * u, axis=1)
        bb = bb + np.sum(two * u * u, axis=1)

    z = A + B * s.exact
    value = value + law.log_g(z) @ rows.n_exact
    add(s.exact, rows.n_exact, law.score(z), law.bend(z))
    if rows.right.size:
        z = A + B * s.right
        term = law.log_sf(z)
        h = np.exp(law.log_g(z) - term)
        value = value + np.sum(s.n_right * term, axis=1)
        add(s.right, s.n_right, -h, h * (h + law.score(z)))
    if rows.left.size:
        z = A + B * s.left
        term = law.log_ff(z)
        h = np.exp(law.log_g(z) - term)
        value = value + term @ rows.n_left
        add(s.left, rows.n_left, h, h * (h - law.score(z)))
    if rows.low.size:
        n, after = rows.n_two, s.after
        z_2 = A + B * s.high
        low = np.where(after, s.low, 0.0)
        z_1 = np.where(after, A + B * low, z_2 - 1.0)
        # (one that began before the offset has failed by its end)
        term = np.where(after, law.log_range(z_1, z_2 - z_1), law.log_ff(z_2))
        p_2 = np.exp(law.log_g(z_2) - term)
        p_1 = np.where(after, np.exp(law.log_g(z_1) - term), 0.0)
        value = value + term @ n
        add(s.high, n, p_2, p_2 * (p_2 - law.score(z_2)))
        add(low, n, -p_1, p_1 * (p_1 + law.score(z_1)))
        # (what the two ends have together)
        both = n * p_1 * p_2
        aa = aa - 2.0 * np.sum(both, axis=1)
        ab = ab - np.sum(both * (low + s.high), axis=1)
        bb = bb - 2.0 * np.sum(both * low * s.high, axis=1)
    return _Look(
        -value, -np.stack([g_a, g_b], axis=1), np.stack([aa, ab, bb], axis=1)
    )


class _Line:
    """The three laws of ``z = a + b log(age)``."""

    #: Which of the two coordinates stay above 0
    positive = np.array([False, True])

    def __init__(self, law: Law) -> None:
        self.law = law

    def slices(self, rows: _Rows, gap: Array) -> _Slices:
        return _slices(rows, gap)

    def look(self, rows: _Rows, s: Any, at: Array) -> _Look:
        return _line_look(rows, self.law, s, at)

    def to_line(self, core: Array, log_gap: Array, s: _Slices) -> Array:
        """The coordinates of the family's own parameters."""
        first, second = float(core[0]), float(core[1])
        normal = self.law is NORMAL
        place = first if normal else np.log(first)
        B = (1.0 / second if normal else second) * s.size
        return np.stack([B / s.size * (log_gap + s.middle - place), B], axis=1)

    def core(self, at: Array, log_gap: Array, s: _Slices) -> Array:
        """The family's own parameters at coordinates of the slices."""
        A, B = at.T
        place, b = log_gap + s.middle - A * s.size / B, B / s.size
        if self.law is NORMAL:
            return np.stack([place, 1.0 / b], axis=1)
        return np.stack([np.exp(place), b], axis=1)


_LAWS = {
    "Weibull_": _Line(SMALLEST),
    "LogNormal_": _Line(NORMAL),
    "LogLogistic_": _Line(LOGISTIC),
}


def _rows(e: Any) -> "tuple[_Rows, Any] | None":
    """The data of the searches ``e``, and the law, where they are for this
    module."""
    law = _LAWS.get(family_of(e.dist))
    j = e._gamma_idx
    if law is None or j is None or e._p_idx is not None:
        return None
    if e._f0_idx is not None or e._held or e.hr != 1:
        return None
    data = e.surv_data
    x, c, n, t = (
        np.asarray(v, dtype=float) for v in (data.x, data.c, data.n, data.t)
    )
    weights = getattr(data, "w", None)
    if np.any(np.isfinite(t)) or not np.all(n > 0) or e._bounds[j][1] is None:
        return None
    if weights is not None and np.ptp(np.asarray(weights, float)) > 0:
        return None
    low, high = (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)
    first = float(e._bounds[j][1])
    ends = np.concatenate([low[c != -1], high[c != 1]])
    if not np.any(c == 0) or not np.all(np.isfinite(ends)):
        return None
    width = float(np.max(ends) - min(np.min(ends), first))
    if not 0 < width < np.inf or np.min(low[c == 0]) > first:
        return None
    k = [c == v for v in (0, 1, -1, 2)]
    return (
        _Rows(
            low[k[0]] - first,
            n[k[0]],
            low[k[1]] - first,
            n[k[1]],
            high[k[2]] - first,
            n[k[2]],
            low[k[3]] - first,
            high[k[3]] - first,
            n[k[3]],
            first,
            width,
            (low[k[0]], low[k[1]], high[k[2]], low[k[3]], high[k[3]]),
        ),
        law,
    )


def _wall(law: Any, at: Array, way: Array) -> Array:
    """How far along ``way`` a coordinate that stays above 0 comes to it."""
    far = np.where(way < 0, -at / np.where(way < 0, way, 1.0), np.inf)
    return np.min(np.where(law.positive, far, np.inf), axis=1)


def _best(rows: _Rows, law: Any, s: Any, at: Array) -> "tuple[Array, _Look]":
    """The best coordinates of each slice, from ``at``, and the look
    there."""
    seen = law.look(rows, s, at)
    done = np.zeros(len(at), dtype=bool)
    for _ in range(60):
        aa, ab, bb = seen.H.T
        g_a, g_b = seen.slope.T
        det = aa * bb - ab * ab
        move = np.stack([ab * g_b - bb * g_a, ab * g_a - aa * g_b], axis=1)
        move = move / det[:, None]
        down = -np.sum(move * seen.slope, axis=1)
        if not np.all(np.isfinite(down) & (det > 0)):
            raise _Left("a slice of the region has no best place")
        done = down <= 1e-18 * np.maximum(1.0, np.abs(seen.value))
        if done.all():
            return at, seen
        share = np.minimum(1.0, 0.9 * _wall(law, at, move))
        for _ in range(40):
            there = at + (share * ~done)[:, None] * move
            after = law.look(rows, s, there)
            worse = after.value > seen.value - 0.1 * share * down + 1e-13 * (
                1.0 + np.abs(seen.value)
            )
            worse &= ~done
            if not worse.any():
                break
            share = np.where(worse, 0.5 * share, share)
        else:
            raise _Left("a slice of the region has no best place")
        at, seen = there, after
        if np.all(down <= 1e-14):
            return at, seen
    raise _Left("a slice of the region has no best place")


class _Region:
    """The piece of the region at the critical value ``crit`` that holds the
    estimate."""

    def __init__(self, e: Any, crit: float) -> None:
        known = _rows(e)
        if known is None:
            raise _Left("an offset, on such data or with such options")
        self.e, (self.rows, self.law) = e, known
        self.level = float(e._lr_reference_nll()) + 0.5 * crit
        self.crit = crit
        gap = self.rows.first - float(e.params[e._gamma_idx])
        if not gap > 0:
            raise _Left("the offset is on the first failure")
        self.here = float(np.log(gap))
        core = np.asarray(e.params, dtype=float)[e._core_idx]
        s = self.law.slices(self.rows, np.array([gap]))
        self.near = self.law.to_line(core, np.array([self.here]), s)
        at, seen = _best(self.rows, self.law, s, self.near)
        if not seen.value[0] < self.level:
            raise _Left("the estimate is not in the region")
        # (as the searches have it, to the digits that both hold)
        own = float(e._lr_neg_ll(self.theta(np.array([self.here]), at, s)[0]))
        size = max(1.0, abs(own))
        if not abs(own - seen.value[0]) < 1e-9 * size:
            raise _Left("the likelihood is not the family's")
        self.off = own - float(seen.value[0])
        self.fit = float(seen.value[0])
        self.level -= self.off
        self.near = at
        far = float(np.log(_FURTHEST * self.rows.range))
        self.open = False
        self.high = self._end(1.0, max(far, self.here + 2.0))
        self.low = self._end(-1.0, float(np.log(self.rows.range)) - 60.0)
        self._mesh: "tuple | None" = None

    def theta(self, log_gap: Array, at: Array, s: Any) -> Array:
        """The parameters at coordinates of the slices ``s``."""
        out = np.empty((len(at), 3))
        out[:, self.e._gamma_idx] = self.rows.first - np.exp(log_gap)
        out[:, self.e._core_idx] = self.law.core(at, log_gap, s)
        return out

    def _over(self, log_gap: float, near: Array) -> "tuple[float, Array]":
        """How far the best place at an offset is above the level."""
        s = self.law.slices(self.rows, np.exp(np.array([log_gap])))
        at, seen = _best(self.rows, self.law, s, near)
        return float(seen.value[0]) - self.level, at

    def _end(self, way: float, last: float) -> float:
        """Where the stretch ends on the side ``way`` of the estimate."""
        inside, near = self.here, self.near
        while way * (last - inside) > 0:
            there = inside + way * _STEP
            there = min(there, last) if way > 0 else max(there, last)
            over, at = self._over(there, near)
            if over > 0:
                break
            if way < 0 and over < self.fit - self.level - _ABOVE:
                raise _Left(CORNER)
            inside, near = there, at
        else:
            if way < 0:
                raise _Left("the region runs on to the first failure")
            self.open = True
            return last

        def of(log_gap: float) -> float:
            nonlocal near
            over, near = self._over(log_gap, near)
            return over

        return _settled(of, inside, there, 1e-13)

    def places(self, along: Array, ray: Array) -> "tuple[Array, Array]":
        """The parameters where the rays ``ray`` (angles) leave the slices at
        ``along`` (angles too: 0 is the end of the stretch by the first
        failure and pi the other), and their search angles."""
        half = 0.5 * (self.high - self.low)
        logs, back = np.unique(
            self.low + half * (1.0 - np.cos(along)), return_inverse=True
        )
        back = back.ravel()
        s = self.law.slices(self.rows, np.exp(logs))
        near = np.tile(self.near, (len(logs), 1))
        best, seen = _best(self.rows, self.law, s, near)
        room = np.maximum(self.level - seen.value, 0.0)[back]
        aa, ab, bb = seen.H.T
        # (H = C C', and the slice is about a circle in C' (at - best))
        c_1 = np.sqrt(aa)
        c_2 = ab / c_1
        c_3 = np.sqrt(bb - c_2**2)
        w_2 = np.sin(ray) / c_3[back]
        way = np.stack([(np.cos(ray) - c_2[back] * w_2) / c_1[back], w_2], 1)
        one = _taken(s, back)
        start = best[back]
        r = np.sqrt(2.0 * room)
        wall = _wall(self.law, start, way)
        r = np.minimum(r, 0.9 * wall)
        inside, outside = np.zeros(len(r)), wall
        for _ in range(60):
            look = self.law.look(self.rows, one, start + r[:, None] * way)
            over = look.value - self.level
            slope = np.sum(look.slope * way, axis=1)
            inside = np.where(over <= 0, np.maximum(inside, r), inside)
            outside = np.where(over > 0, np.minimum(outside, r), outside)
            step = over / slope
            after = r - step
            ok = (after > inside) & (after < outside) & np.isfinite(after)
            middle = np.where(
                np.isfinite(outside), 0.5 * (inside + outside), 2.0 * r
            )
            after = np.where(ok, after, middle)
            still = (np.abs(over) > 1e-12 * (1.0 + abs(self.level))) & (
                np.abs(after - r) > 1e-14 * r
            )
            if not still.any():
                break
            r = np.where(still, after, r)
        else:
            raise _Left("a ray does not leave the region")
        at = start + r[:, None] * way
        return self.theta(logs[back], at, one), at

    def mesh(self) -> "tuple[Array, Array, Array]":
        """The offsets' angles, the rays' and the parameters at each pair,
        kept."""
        if self._mesh is None:
            along = (np.arange(_ACROSS) + 0.5) * np.pi / _ACROSS
            ray = np.arange(_AROUND) * 2.0 * np.pi / _AROUND
            one, two = (v.ravel() for v in np.meshgrid(along, ray))
            rows = sum(part.size for part in self.rows[:9:2])
            each = max(_AT_ONCE // max(rows, 1), _AROUND)
            parts = [
                self.places(one[i : i + each], two[i : i + each])[0]
                for i in range(0, len(one), each)
            ]
            theta = np.concatenate(parts).reshape(_AROUND, _ACROSS, 3)
            self._mesh = along, ray, theta
        return self._mesh


def _highest(region: _Region, P: Callable[[Array], Array]) -> Array:
    """The parameters where ``P`` (of an array of them) is greatest on the
    edge."""
    along, ray, theta = region.mesh()
    value = P(theta.reshape(-1, 3)).reshape(theta.shape[:2])
    # (minus infinity is a place that is not the greatest: a survival of 1
    # where the offset is past the time)
    if not np.all(value < np.inf):
        raise _Left("the function is not a number on the edge")
    padded = np.pad(value, ((0, 0), (1, 1)), constant_values=-np.inf)
    padded = np.concatenate([padded[-1:], padded, padded[:1]])
    beside = np.max(
        [
            padded[1 + i : 1 + i + _AROUND, 1 + j : 1 + j + _ACROSS]
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if (i, j) != (0, 0)
        ],
        axis=0,
    )
    tops = np.argwhere((value >= beside) & (value > -np.inf))
    order = np.argsort([-value[i, j] for i, j in tops], kind="stable")
    best = None
    for i, j in tops[order][:3]:
        found = _climbed(region, P, float(along[j]), float(ray[i]))
        if best is None or found[0] > best[0]:
            best = found
    assert best is not None
    return best[1]


def _climbed(
    region: _Region, P: Callable[[Array], Array], one: float, two: float
) -> "tuple[float, Array]":
    """Newton's steps to where ``P`` is greatest near the angles ``one`` and
    ``two``."""
    at, last = np.array([one, two]), np.inf
    room = np.array([np.pi / _ACROSS, 2.0 * np.pi / _AROUND])
    h = 0.05
    grid = np.array([(i, j) for i in (-1.0, 0.0, 1.0) for j in (-1.0, 0, 1)])
    top, where = -np.inf, np.empty(3)
    for _ in range(40):
        points = at + h * room * grid
        # (beyond an end of the stretch is the way back on the other side)
        theta, _ = region.places(points[:, 0], points[:, 1])
        v = P(theta)
        if not np.all(np.isfinite(v)):
            # (next to where it is minus infinity)
            h *= 0.25
            if np.any(np.isnan(v)) or np.any(v == np.inf) or h < 1e-4:
                raise _Left("the function is not a number on the edge")
            continue
        k = int(np.argmax(v))
        if v[k] > top:
            top, where = float(v[k]), theta[k]
        m = v.reshape(3, 3)
        g = np.array([m[2, 1] - m[0, 1], m[1, 2] - m[1, 0]]) / 2.0
        H = np.empty((2, 2))
        H[0, 0] = m[2, 1] + m[0, 1] - 2.0 * m[1, 1]
        H[1, 1] = m[1, 2] + m[1, 0] - 2.0 * m[1, 1]
        H[0, 1] = H[1, 0] = (m[2, 2] - m[2, 0] - m[0, 2] + m[0, 0]) / 4.0
        w, V = np.linalg.eigh(H)
        noise = 1e-13 * max(1.0, abs(top))
        # (a way that does not bend down is followed up, a step at a time)
        step = V @ ((V.T @ g) / np.maximum(-w, noise))
        gain = 0.5 * float(g @ step)
        long = float(np.max(np.abs(step)))
        most = 1.0 / h
        if long > most:
            step = step * most / long
        at = at + h * room * step
        size = max(1.0, abs(top))
        if long <= 1.0 and w[1] < 0 and gain < _SETTLED * 0.1 * size:
            theta, _ = region.places(at[:1], at[1:])
            v = P(theta)
            if v[0] >= top:
                top, where = float(v[0]), theta[0]
            return top, where
        if long <= 2.0 and h > 2e-3:
            h = max(0.25 * h, 2e-3)
        last = gain
    raise _Left(f"the steps did not settle: {last:.1e} was left")


class OffsetBounds:
    """The bounds of a fitted model with an offset, asked as
    ``_direct_lr.Direct`` is: ``nan`` for one that is left to the searches."""

    def __init__(self, searches: Any) -> None:
        self.e = searches
        self.regions: "dict[float, _Proven | None]" = {}

    def _at(self, crit: float) -> "_Proven | None":
        if crit not in self.regions:
            try:
                self.regions[crit] = _Proven(self.e, crit)
            except _Left:
                self.regions[crit] = None
        return self.regions[crit]

    def _ends(
        self,
        crit: float,
        want: "tuple[bool, bool]",
        n: int,
        end: "Callable[[_Proven, int, float], float]",
    ) -> "tuple[Array, Array] | None":
        """``end(region, k, way)`` for each of ``n`` and each side asked
        for."""
        with np.errstate(all="ignore"):
            region = self._at(crit)
            if region is None:
                return None
            out = np.full((2, n), np.nan)
            sides = [i for i in (1, 0) if want[i]]
            for k in range(n):
                try:
                    for i in sides:
                        out[i, k] = end(region, k, 2.0 * i - 1.0)
                except _Left:
                    # (the searches are asked for both sides at once)
                    out[:, k] = np.nan
        return out[0], out[1]

    def parameter(
        self, name: str, crit: float, want: "tuple[bool, bool]"
    ) -> "tuple[float, float] | None":
        """The least and the greatest value of the parameter ``name``."""
        idx = self.e.model.param_map.get(name)
        if idx is None:
            return None
        found = self._ends(crit, want, 1, lambda r, k, way: r.param(idx, way))
        return found and (float(found[0][0]), float(found[1][0]))

    def band(
        self, t: Array, Z: Array, on: str, crit: float, want: "tuple"
    ) -> "tuple[Array, Array] | None":
        """The least and the greatest ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``)
        at each time."""
        falling = on == "sf"
        found = self._ends(
            crit,
            want[::-1] if falling else want,
            len(t),
            lambda r, k, way: r.survival(float(t[k]), on, way),
        )
        return found and (found[::-1] if falling else found)

    def quantiles(
        self, p: Array, Z: Array, crit: float, want: "tuple[bool, bool]"
    ) -> "tuple[Array, Array] | None":
        """The least and the greatest time by which the share ``p[k]`` has
        failed."""
        return self._ends(
            crit, want, len(p), lambda r, k, way: r.quantile(float(p[k]), way)
        )


class _Proven(_Region):
    """The region, and its ends with what shows them."""

    def __init__(self, e: Any, crit: float) -> None:
        super().__init__(e, crit)
        rows, law = self.rows, self.law.law
        name = {id(v): k for k, v in shown._NUMBERS.items()}[id(law)]
        x = rows.times
        data = shown.data_of(
            name,
            (x[0], rows.n_exact),
            (x[1], rows.n_right),
            (x[2], rows.n_left),
            rows.first,
            rows.range,
            (x[3], x[4], rows.n_two),
        )
        if data is None:
            raise _Left("no ranges on this machine, or a unit found failed")
        self.data = data
        self.hat = np.asarray(e.params, dtype=float)
        self._walls: "tuple[float, float] | None" = None
        self._limit: "bool | None" = None

    # -- between the coordinates ---------------------------------------------
    def q_of(self, log_gap: Any) -> Any:
        """The coordinate of ``_Near``, of ages in the data's range."""
        return np.log(self.rows.range) - log_gap

    def line(self, theta: Array) -> "tuple[float, float, float]":
        """The offset's ``q`` and ``(A, b)``, ``z = A + b y`` for ``y`` the log
        of an age over the first failure's."""
        gap = self.rows.first - theta[self.e._gamma_idx]
        place, b = self.place(theta)
        return float(self.q_of(np.log(gap))), b * (np.log(gap) - place), b

    def place(self, theta: Array) -> "tuple[float, float]":
        """The log of the scale, or the location, and the shape ``b``."""
        first, second = theta[self.e._core_idx]
        if self.law.law is NORMAL:
            return float(first), 1.0 / float(second)
        return float(np.log(first)), float(second)

    def best(self, q: Array) -> Array:
        """The best ``(A, b)`` at some offsets."""
        logs = np.log(self.rows.range) - q
        s = self.law.slices(self.rows, np.exp(logs))
        near = np.tile(self.near, (len(q), 1))
        at, _ = _best(self.rows, self.law, s, near)
        b = at[:, 1] / s.size
        return np.stack([at[:, 0] - b * s.middle, b], axis=1)

    # -- what is shown -------------------------------------------------------
    def walls(self) -> "tuple[float, float]":
        """The ``q`` of two offsets, one on each side of the estimate, that no
        member of the region has (the first minus infinity where the stretch
        is open on that side)."""
        if self._walls is None:
            found = []
            for log_gap, way in ((self.high, 1.0), (self.low, -1.0)):
                if way > 0 and self.open:
                    found.append(-np.inf)
                    continue
                for past in _PAST:
                    q = float(self.q_of(log_gap + way * past))
                    at = self.best(np.array([q]))
                    if shown.wall(self.data, q, at) > self.level:
                        found.append(q)
                        break
                else:
                    raise _Left("no wall was shown")
            self._walls = found[0], found[1]
        return self._walls

    def beyond(self, held: Any) -> None:
        """No member of the region has what is ``held``, or it is left."""
        first, last = self.walls()
        far = float(-np.log(_FAR))
        timed = isinstance(held, shown.AtTime)
        if not np.isfinite(first) and not timed:
            first = -held.furthest(self.data, self.level)
            if not np.isfinite(first):
                raise _Left("not shown to end")
        near = max(first, far) if timed else first
        graded = None
        if timed and self.first_past(held.d) <= last:
            # Offsets that come up to the time from before it: the cells are
            # smaller with what is left to it, and the last bit has a floor of
            # its own
            graded = self._up_to(held, near)
        parts: list[tuple[Any, Array, Array]] = []
        if graded is not None:
            q = 0.5 * (graded[1:] + graded[:-1])
            parts.append((_Near, graded, self._free(held, q)))
        elif near < last:
            many = max(int(np.ceil((last - near) / _CELL)), 4)
            edges = np.linspace(near, last, many + 1)
            q = 0.5 * (edges[1:] + edges[:-1])
            parts.append((_Near, edges, self._free(held, q)))
        if first < near:
            # (in one over the gap: from 0, where there is no end to that)
            start = float(np.exp(first)) if np.isfinite(first) else 0.0
            edges = np.linspace(start, np.exp(min(near, last)), 5)
            edges[0], edges[-1] = start * (1 - 1e-15), edges[-1] * (1 + 1e-15)
            s = 0.5 * (edges[1:] + edges[:-1])
            parts.append((_Far, edges, self._free(held, np.log(s)) * s))
        for chart, edges, x in parts:
            if not shown.clears(self.data, chart, held, edges, self.level, x):
                raise _Left("not shown to end")

    def first_past(self, d: Iv) -> float:
        """The ``q`` of the offset that is a time ``d`` after the first
        failure: infinity for a time that no offset reaches."""
        before = -float(d.hi.max())
        return float(-np.log(before)) if before > 0 else np.inf

    def _up_to(self, held: Any, near: float) -> Array:
        """Cells from ``near`` up to so near the time that is held that the
        rest is shown."""
        d = float(held.d.mid[0])
        far = np.exp(-near) + d
        if not far > 0:
            raise _Left("a time that far offsets of the region can be past")
        steps = np.arange(0.0, 25.0, _CELL)
        q = -np.log(far * np.exp(-steps) - d)
        for k in range(4, len(q)):
            gap = (held.d + iv_exp(Iv(-q[k]))).hi[0]
            if shown.next_to(self.data, held, gap) > self.level:
                return q[: k + 1]
        raise _Left("not shown to end next to the time")

    def _free(self, held: Any, q: Array) -> Array:
        """Starts for the free number at some offsets, from the best place at
        each."""
        A, b = self.best(q).T
        if isinstance(held, shown.AtShape):
            s = self.law.slices(self.rows, self.rows.range * np.exp(-q))
            return A + (b - held.b) * s.middle + held.b * q
        return b

    def holds(
        self, theta: Array, of: "Callable[[Array], float]", most: float
    ) -> None:
        """The region goes to ``theta``, on its edge, in one piece from the
        estimate, or it is left: a place next to it, where ``of`` differs by no
        more than ``most``, is a member, and so is a path from there."""
        q, A, b = self.line(theta)
        off = np.array([A, b]) - self.best(np.array([q]))[0]
        here = float(self.q_of(self.here))
        j, core = self.e._gamma_idx, self.e._core_idx
        # (the edge is found to the digits of a sum, so from within: towards
        # the best of the slice, or where that is next to the edge itself, as
        # it is by an end of the stretch, towards the estimate's offset)
        for along in (0.0, 1.0):
            for back in _BACK:
                q_ = q + along * back * (here - q)
                at = self.best(np.array([q_]))[0] + (1.0 - back) * off
                near = theta.copy()
                near[core] = self.core(q_, at)
                if along:
                    near[j] = self.rows.first - self.rows.range * np.exp(-q_)
                if not abs(of(near) - of(theta)) <= most:
                    break
                if shown.most_at(self.data, _Near, q_, at) <= self.level:
                    return self.path(q_)
        raise _Left("the end is not shown to be in the region")

    def core(self, q: float, at: Array) -> "tuple[float, float]":
        """The family's own parameters at the ``(A, b)`` of an offset."""
        place = np.log(self.rows.range) - q - at[0] / at[1]
        if self.law.law is NORMAL:
            return float(place), 1.0 / float(at[1])
        return float(np.exp(place)), float(at[1])

    def path(self, q: float) -> None:
        ends = float(self.q_of(self.here)), q
        if not shown.joined(self.data, _Near, self.best, ends, self.level):
            raise _Left("not shown to be joined")

    def far_best(self, s: Array) -> Array:
        """The best ``(A, b)`` in the far chart, about."""
        # (the limit is told from 1e-7 by a part in 1e7, and nothing rests on
        # where a path goes)
        s = np.maximum(s, 1e-7)
        return self.best(np.log(s)) * np.stack([np.ones(len(s)), s], axis=1)

    def to_the_limit(self) -> None:
        """The region runs on to an offset of minus infinity, or it is
        left."""
        if self._limit is None:
            here = float(self.q_of(self.here))
            far = min(here, float(-np.log(_FAR)))
            self.path(far)
            # (the least above it, so that the two paths meet)
            ends = 0.0, float(np.nextafter(np.exp(far), np.inf))
            self._limit = shown.joined(
                self.data, _Far, self.far_best, ends, self.level
            )
        if not self._limit:
            raise _Left("not shown to run on")

    def limit_end(
        self, held: "Callable[[float], Any]", at: Any, hat: float, way: float
    ) -> float:
        """The end over the members at the limit, where what is bounded is
        ``at((A, b))`` and ``held`` holds it: shown to be that of the whole
        region."""
        best = self.far_best(np.zeros(1))[0]
        x, start = float(best[1]), float(at(best))

        def over(v: float) -> float:
            nonlocal x
            value, found = shown.held_value(self.data, held(v), x)
            x = found if np.isfinite(value) else x
            return value - self.level

        if not over(start) < 0:
            raise _Left("the limit is not in the region")
        step = way * abs(start - hat) + way * 1e-3 * (1.0 + abs(start))
        inside, outside = start, start + step
        for _ in range(60):
            if over(outside) > 0:
                break
            inside, outside = outside, outside + 2.0 * (outside - inside)
        else:
            raise _Left("no end at the limit")
        end = _settled(over, inside, outside, 1e-14)
        far = abs(end - hat)
        self.beyond(held(self._past(end, hat, way)))
        over(end)
        there = self.limit_place(held(end), x)
        for back in _BACK:
            near = (1.0 - back) * there + back * best
            if not abs(at(near) - end) <= _SURE * far:
                break
            if shown.most_at(self.data, _Far, 0.0, near) <= self.level:
                self.to_the_limit()
                return end
        raise _Left("the end is not shown to be in the region")

    @staticmethod
    def limit_place(held: Any, x: float) -> Array:
        """The ``(A, b)`` at the limit, with ``held`` and the free number."""
        return np.array([held.z - x * float(held.d.mid[0]), x])

    def _past(self, value: float, hat: float, way: float) -> float:
        if not way * (value - hat) > 0:
            raise _Left("the estimate is past the end")
        return value + _SURE * (value - hat)

    def _found(self, P: "Callable[[Array], Array]", way: float) -> Array:
        """The parameters of the end of ``P`` on the side ``way``, checked by
        the model's own likelihood."""
        try:
            theta = _highest(self, lambda many: way * P(many))
        except _Left as why:
            if self.open:
                # (flat, as the function is next to its limit)
                raise _AtTheLimit(*why.args) from None
            raise
        gap = self.rows.first - theta[self.e._gamma_idx]
        if self.open and np.log(gap) > self.high - 2.0:
            raise _AtTheLimit("it is reached as the offset runs off")
        over = float(self.e._lr_neg_ll(theta)) - self.level - self.off
        if not abs(over) <= 1e-8 * self.crit:
            raise _Left("the place found is not on the edge")
        return theta

    # -- the bounds ----------------------------------------------------------
    def param(self, idx: int, way: float) -> float:
        """The end of the parameter ``idx``."""
        e, rows = self.e, self.rows
        if idx == e._gamma_idx:
            return self._offset(way)
        normal, second = self.law.law is NORMAL, idx == e._core_idx[1]
        if self.open and way == (-1.0 if normal and second else 1.0):
            # (the shape is b s / s, and the place goes with the gap)
            self.to_the_limit()
            return 0.0 if normal and second else np.inf

        def P(theta: Array) -> Array:
            v = theta[:, idx]
            return v if normal and not second else np.log(v)

        theta = self._found(P, way)
        place, b = self.place(theta)
        place_0, b_0 = self.place(self.hat)
        if second:
            side = -way if normal else way
            held: Any = shown.AtShape(self._past(b, b_0, side))
        else:
            past = Iv(self._past(place, place_0, way))
            held = shown.AtPlace(past - iv_log(Iv(rows.range)))
        of, far = (1, abs(b - b_0)) if second else (0, abs(place - place_0))
        self.beyond(held)
        self.holds(theta, lambda one: self.place(one)[of], _SURE * far)
        return float(theta[idx])

    def _offset(self, way: float) -> float:
        """The end of the offset, which is that of the stretch."""
        if way < 0 and self.open:
            self.to_the_limit()
            return -np.inf
        first = self.rows.first
        end = first - float(np.exp(self.high if way < 0 else self.low))
        hat = float(self.hat[self.e._gamma_idx])
        past = self._past(end, hat, way)
        if not past < first:
            raise _Left("the end is at the first failure")
        q, back = (
            float(self.q_of(np.log(first - v)))
            for v in (past, end - (past - end))
        )
        if not shown.wall(self.data, q, self.best(np.array([q]))) > self.level:
            raise _Left("not shown to end")
        self.path(back)
        return end

    def _z(self, theta: Array, time: float) -> float:
        place, b = self.place(theta)
        left = time - theta[self.e._gamma_idx]
        return b * (float(np.log(left)) - place) if left > 0 else -np.inf

    def survival(self, time: float, on: str, way: float) -> float:
        """The end of the standard value at ``time``, as ``on``."""
        if not np.isfinite(time):
            raise _Left("no time")
        d, j = self.data.after_first(time), self.e._gamma_idx
        past = self.first_past(d)
        if way < 0 and past <= self.walls()[1]:
            # (nothing has failed by then where the offset is past the time)
            self.path(past + 1e-9 * (1.0 + abs(past)))
            return 1.0 if on == "sf" else 0.0

        def P(theta: Array) -> Array:
            return np.array([self._z(one, time) for one in theta])

        if not self.hat[j] < time:
            raise _Left("the fit has no failure by then")

        hat = self._z(self.hat, time)
        try:
            theta = self._found(P, way)
        except _AtTheLimit:
            t = float(d.mid[0])
            z = self.limit_end(
                lambda v: shown.AtTime(v, d),
                lambda m: m[0] + m[1] * t,
                hat,
                way,
            )
            law = self.law.law
            if on == "ff":
                return float(np.exp(law.log_ff(z)))
            log = float(law.log_sf(z))
            return float(np.exp(log)) if on == "sf" else -log
        z = self._z(theta, time)
        self.beyond(shown.AtTime(self._past(z, hat, way), d))
        self.holds(theta, lambda one: self._z(one, time), _SURE * abs(z - hat))
        core = theta[self.e._core_idx]
        of = getattr(self.e.dist, on)
        return float(of(np.array([time - theta[j]]), *core)[0])

    def quantile(self, p: float, way: float) -> float:
        """The end of the time by which the share ``p`` has failed."""
        if not 0 < p < 1:
            raise _Left("no time")
        law, j = self.law.law, self.e._gamma_idx
        z = _SHARE[id(law)](p)

        def T(theta: Array) -> float:
            place, b = self.place(theta)
            return float(theta[j] + np.exp(place + z / b))

        def P(theta: Array) -> Array:
            return np.array([T(one) for one in theta])

        try:
            theta = self._found(P, way)
        except _AtTheLimit:
            return self.limit_end(
                lambda v: shown.AtTime(z, self.data.after_first(v)),
                lambda m: self.rows.first
                + self.rows.range * (z - m[0]) / m[1],
                T(self.hat),
                way,
            )
        end = T(theta)
        past = self._past(end, T(self.hat), way)
        self.beyond(shown.AtTime(z, self.data.after_first(past)))
        self.holds(theta, T, _SURE * abs(end - T(self.hat)))
        return end


#: The standard value below which the share ``p`` is
_SHARE = {
    id(SMALLEST): lambda p: float(np.log(-np.log1p(-p))),
    id(NORMAL): lambda p: float(ndtri(p)),
    id(LOGISTIC): lambda p: float(logit(p)),
}


def offset_bounds(model: Any) -> "OffsetBounds | None":
    """The bounds of a fitted ``Parametric`` model with an offset, or ``None``
    where they are the searches'."""
    if not model.offset or model.lfp or model.zi:
        return None
    if family_of(model.dist) not in _LAWS or model.method != "MLE":
        return None
    searches = model._lr_extended()
    known = _rows(searches)
    if known is None:
        return None
    # (one that failed between two ages is in two of them, and takes longer)
    if sum(one.size for one in known[0].times) > _MOST_ROWS:
        return None
    return OffsetBounds(searches)
