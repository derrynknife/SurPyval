"""A likelihood-ratio bound of a model with an offset, off a drawing of the
likelihood region's edge: asked before the shared searches
(``_likelihood_ratio.quick``), whose steps the shape of such a region defeats.

For a Weibull, a LogNormal and a LogLogistic without truncation the
log-likelihood is concave in ``a`` and ``b`` of ``z = a + b log(age)`` at each
offset (``fitters.concave``). So a slice of the region at one offset is
convex, it holds the best ``(a, b)`` there, and a ray from that leaves it once.
The offsets with a slice, on from the estimate's both ways to the first without
one, are a stretch, and the slices over it are the piece of the region that
holds the estimate.

The edge is read at ``_ACROSS`` offsets of the stretch and ``_AROUND`` rays of
each, all at once, and the bound of a function starts at the places where it is
higher than at those beside them. From there it is taken to the highest by
Newton's steps in the two numbers that say where on the edge a place is: how
far along the stretch, and which ray. **That is looked for and not proven:** a
function can have a higher place between the readings. The two ends of the
stretch are the bounds of the offset.

``quick.NotQuick`` is raised, and today's searches are asked, for any other
model, for a stretch that runs on to the first failure, for the offset where it
runs on without end, and where the steps do not settle.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import digamma, gammaln, polygamma

from surpyval._likelihood_ratio.quick import _SHARED, NotQuick
from surpyval.univariate.parametric.fitters._line_laws import (
    LOGISTIC,
    NORMAL,
    SMALLEST,
    Law,
)
from surpyval.univariate.parametric.fitters.concave import family_of

Array = npt.NDArray

# (the regions do not hang on what was asked before)
_SHARED.add("_lr_quick_offsets")

#: The offsets, and the rays at each, at which the edge is read
_ACROSS, _AROUND = 28, 16
#: A step of the look for the ends of the stretch, in the log of the gap to
#: the first failure, and the furthest gap, in ranges of the ages: where the
#: shared searches stop too (``_LR_FAR_OFFSET``)
_STEP, _FURTHEST = 0.35, 1e6
#: The largest shape of a Gamma that keeps the digits
_LARGEST = 1e6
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

    def start(self, s: _Slices, near: Array) -> Array:
        """Where to look for the best of each slice from, with one ``near``
        them."""
        return near

    def loses(self, at: Array) -> bool:
        """Whether no digits are left further out."""
        return False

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


class _Sums(NamedTuple):
    """Of the failures at some offsets: the mean of the log of the age over
    the mean age, and that mean."""

    logs: Array
    mean: Array


class _GammaLaw:
    """A Gamma on failures alone, in its shape and its rate times the mean
    age: the logarithm of its density is concave in the shape and the rate,
    as they are those of an exponential family."""

    positive = np.array([True, True])

    def slices(self, rows: _Rows, gap: Array) -> _Sums:
        n = rows.n_exact / np.sum(rows.n_exact)
        d = rows.exact
        mean = gap + float(n @ d)
        # (log(age / mean), from how far each is from the mean)
        off = (d - float(n @ d)) / mean[:, None]
        # (or from the age itself, for one far below it)
        logs = np.where(
            off > -0.5,
            np.log1p(np.maximum(off, -0.5)),
            np.log(gap[:, None] + d) - np.log(mean)[:, None],
        )
        return _Sums(logs @ n, mean)

    def look(self, rows: _Rows, s: Any, at: Array) -> _Look:
        k, r = at.T
        total = float(np.sum(rows.n_exact))
        log_r = np.log(r)
        value = k * log_r - gammaln(k) + (k - 1.0) * s.logs - r
        value = value - np.log(s.mean)
        slope = np.stack([log_r - digamma(k) + s.logs, k / r - 1.0], axis=1)
        H = np.stack([polygamma(1, k), -1.0 / r, k / r**2], axis=1)
        return _Look(-total * value, -total * slope, total * H)

    def start(self, s: _Sums, near: Array) -> Array:
        # (the rate times the mean is the shape there, and that is known to
        # 1.5%: Minka, 2002)
        off = -s.logs
        k = 3.0 - off + np.sqrt((off - 3.0) ** 2 + 24.0 * off)
        k = k / (12.0 * off)
        return np.stack([k, k], axis=1)

    def loses(self, at: Array) -> bool:
        # (its terms are as large as the shape, and what they leave is not)
        return bool(at[0] > _LARGEST)

    def to_line(self, core: Array, log_gap: Array, s: _Sums) -> Array:
        shape = np.full(len(s.mean), float(core[0]))
        return np.stack([shape, float(core[1]) * s.mean], axis=1)

    def core(self, at: Array, log_gap: Array, s: _Sums) -> Array:
        return np.stack([at[:, 0], at[:, 1] / s.mean], axis=1)


_LAWS = {
    "Weibull_": _Line(SMALLEST),
    "LogNormal_": _Line(NORMAL),
    "LogLogistic_": _Line(LOGISTIC),
    "Gamma_": _GammaLaw(),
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
    if isinstance(law, _GammaLaw) and np.any(c != 0):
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
        ),
        law,
    )


def _wall(law: Any, at: Array, way: Array) -> Array:
    """How far along ``way`` a coordinate that stays above 0 comes to it."""
    far = np.where(way < 0, -at / way, np.inf)
    return np.min(np.where(law.positive, far, np.inf), axis=1)


def _best(rows: _Rows, law: Any, s: Any, at: Array) -> "tuple[Array, _Look]":
    """The best coordinates of each slice, from ``at``, and the look
    there."""
    at = law.start(s, at)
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
            raise NotQuick("a slice of the region has no best place")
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
            raise NotQuick("a slice of the region has no best place")
        at, seen = there, after
        if np.all(down <= 1e-14):
            return at, seen
    raise NotQuick("a slice of the region has no best place")


class _Region:
    """The piece of the region at the critical value ``crit`` that holds the
    estimate."""

    def __init__(self, e: Any, crit: float) -> None:
        known = _rows(e)
        if known is None:
            raise NotQuick("an offset, on such data or with such options")
        self.e, (self.rows, self.law) = e, known
        self.level = float(e._lr_reference_nll()) + 0.5 * crit
        self.crit = crit
        gap = self.rows.first - float(e.params[e._gamma_idx])
        if not gap > 0:
            raise NotQuick("the offset is on the first failure")
        self.here = float(np.log(gap))
        core = np.asarray(e.params, dtype=float)[e._core_idx]
        s = self.law.slices(self.rows, np.array([gap]))
        self.near = self.law.to_line(core, np.array([self.here]), s)
        at, seen = _best(self.rows, self.law, s, self.near)
        if not seen.value[0] < self.level:
            raise NotQuick("the estimate is not in the region")
        # (as the searches have it, to the digits that both hold)
        own = float(e._lr_neg_ll(self.theta(np.array([self.here]), at, s)[0]))
        size = max(1.0, abs(own))
        if not abs(own - seen.value[0]) < 1e-9 * size:
            raise NotQuick("the likelihood is not the family's")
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
                raise NotQuick(CORNER)
            inside, near = there, at
            if way > 0 and self.law.loses(at[0]):
                self.open = True
                return inside
        else:
            if way < 0:
                raise NotQuick("the region runs on to the first failure")
            self.open = True
            return last

        def of(log_gap: float) -> float:
            nonlocal near
            over, near = self._over(log_gap, near)
            return over

        return float(brentq(of, inside, there, xtol=1e-13, rtol=1e-14))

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
            raise NotQuick("a ray does not leave the region")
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
        raise NotQuick("the function is not a number on the edge")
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
                raise NotQuick("the function is not a number on the edge")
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
    raise NotQuick(f"the steps did not settle: {last:.1e} was left")


def region_at(e: Any, crit: float) -> "_Region | str":
    """The region of the searches ``e`` at ``crit``, or why there is none
    here; kept."""
    kept = e.__dict__.setdefault("_lr_quick_offsets", {})
    if crit not in kept:
        with np.errstate(all="ignore"):
            try:
                kept[crit] = _Region(e, crit)
            except NotQuick as why:
                kept[crit] = str(why)
    return kept[crit]


def offset_end(
    e: Any, psi: Any, free: "list[int]", crit: float, way: float
) -> "tuple[float, Array]":
    """The end on the side ``way`` of ``psi`` (as ``quick.extreme`` is asked)
    for the searches ``e`` (``ExtendedLikelihoodRatio``) of a model with an
    offset."""
    region = region_at(e, crit)
    if isinstance(region, str):
        raise NotQuick(region)
    coords = e._lr_coords()[0]
    if callable(psi):

        def P(theta: Array) -> Array:
            return way * np.array([psi(one) for one in theta], dtype=float)

        theta = _highest(region, P)
    else:
        idx = free[psi]
        coord = coords[idx]
        if idx == e._gamma_idx:
            if way < 0 and region.open:
                raise NotQuick("the offset runs on without an end")
            log_gap = region.high if way < 0 else region.low
            _, at = region._over(log_gap, region.near)
            here = np.array([log_gap])
            s = region.law.slices(region.rows, np.exp(here))
            theta = region.theta(here, at, s)[0]
        else:
            theta = _highest(
                region,
                lambda theta: way
                * np.array([coord.to_u(v) for v in theta[:, idx]]),
            )
    over = float(e._lr_neg_ll(theta)) - region.level - region.off
    if not abs(over) < 1e-8 * max(1.0, abs(region.level)):
        raise NotQuick("the place found is not on the edge")
    if callable(psi):
        return float(psi(theta)), theta
    return float(coord.to_u(theta[idx])), theta
