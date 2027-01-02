r"""A ceiling over every member of the Logistic or the LogLogistic on truncated
data: a proof that none is more than a stated amount above a fit
(``docs/proofs/logistic_peaks.rst``, Theorems 4 to 7).

The half-plane of ``b`` and ``a`` (:mod:`._logistic_peaks`) is cut into boxes,
and what is beyond them: small ``b``, large ``b``, and on either side of the
boxes ``a`` far below and far above the ages. For each of the four there is a
bound in a formula. On a box there are two, and the lower one counts:

- the log-likelihood is a concave function and a convex one. The concave one is
  below its tangent plane, and the sum of that and the convex one is the
  highest at a corner;
- by the second derivatives, which are bounded over the box, it is below a
  parabola through its middle, whose highest point in the box is known.

A box whose bound is not low enough is cut in two. The ages are measured from
the fit's own place, so that a box follows the fit as ``b`` changes.

Each bound has an allowance for rounding added to it, a share of the sizes of
all that is summed.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters._logistic_peaks import (
    Ages,
    ages_of,
    likelihood,
    member_at,
)
from surpyval.utils.enclosures import trusted

Array = npt.NDArray

#: Rounding, as a share of the sizes of what is summed (the most seen in 1,200
#: members, against 40 digits, was 2e-16), and how much more for each of the
#: ages, as a long sum can lose more
_ROUNDING, _FOR_EACH = 4e-15, 1.4e-17
_NO_DIGITS = (
    "with so many units a log-likelihood has too few digits for a proof"
)
#: How far beyond the ages the boxes go in ``a``, tried in turn
_BEYOND = (8.0, 16.0, 30.0)
#: The width of the first boxes, in the log of ``b``
_WIDTH = 0.5
#: Boxes times ages held at once
_AT_ONCE = 200_000
_LOG2 = float(np.log(2.0))
#: The boxes that a proof is expected to take: few of some 200 samples took
#: more
_EXPECTED = 700
#: A box is as much work as this many ages at least; and the most boxes that
#: are left to cut at one time
_A_BOX, _MOST_BOXES = 25, 300_000


class Ceiling(NamedTuple):
    """How far above the fit any member can be at most, or ``None`` and
    ``why`` not; and the ``work``, in boxes times ages (:func:`_each`)."""

    gap: "float | None"
    why: str
    work: int


class _Sum(NamedTuple):
    """:class:`Ages` with the ages measured from the fit's place, parted by
    sign: ``up`` and ``down`` are the ``c`` above 0 and, turned, those below;
    ``d`` and ``m`` of the ranges and ``e`` and ``w`` of the windows."""

    y: Array
    up: Array
    down: Array
    v: float
    vy: float
    #: the same two sums of the sizes
    v_size: float
    vy_size: float
    d: Array
    m: Array
    e: Array
    w: Array
    exact: float
    density: float
    #: how far a ``y`` can be off, times the most that this can matter, per b
    blur: float


def _sum_of(ages: Ages, place: float) -> _Sum:
    y = ages.y - place
    ranged = ages.m > 0
    return _Sum(
        y,
        np.maximum(ages.c, 0.0),
        np.maximum(-ages.c, 0.0),
        float(np.sum(ages.v)),
        float(np.sum(ages.v * y)),
        float(np.sum(np.abs(ages.v))),
        float(np.sum(np.abs(ages.v * y))),
        ages.d[ranged],
        ages.m[ranged],
        ages.d[~ranged],
        -ages.m[~ranged],
        ages.exact,
        ages.density,
        ages.blur
        * float(np.sum(np.maximum(abs(ages.v), abs(ages.c - ages.v)))),
    )


def _soft(t: Array) -> Array:
    """``log(1 + e^t)``."""
    return np.maximum(t, 0.0) + np.log1p(np.exp(-np.abs(t)))


def _length(t: Array) -> Array:
    """``log(1 - e^{-t})``."""
    return np.log(-np.expm1(-t))


def _bend(t: Array) -> Array:
    """The slope of the logistic function, ``S (1 - S)``."""
    e = np.exp(-np.abs(t))
    return e / (1.0 + e) ** 2


def _highest_on(
    g: "tuple[Array, Array]",
    J: "tuple[Array, Array, Array]",
    h: Array,
    k: Array,
) -> Array:
    """The highest value of ``g . q + q' J q / 2`` for ``|q1| <= h`` and ``|q2|
    <= k``: at a corner, on an edge along which it bends down, or inside where
    it bends down every way."""
    (g1, g2), (p, q, r) = g, J
    top = np.full(len(h), -np.inf)
    for one in (-1.0, 1.0):
        # (along the edge q1 = +-h, and along q2 = +-k)
        for slope, bend, half, fixed in (
            (g2 + one * h * q, r, k, g1 * one * h + 0.5 * p * h * h),
            (g1 + one * k * q, p, h, g2 * one * k + 0.5 * r * k * k),
        ):
            best = np.where(
                bend < 0,
                np.clip(slope / np.where(bend < 0, -bend, 1.0), -half, half),
                np.sign(slope) * half,
            )
            best = np.where((bend >= 0) & (slope == 0), half, best)
            top = np.maximum(
                top, fixed + slope * best + 0.5 * bend * best * best
            )
    whole = p * r - q * q
    down = (p < 0) & (r < 0) & (whole > 0)
    safe = np.where(down, whole, 1.0)
    # (its highest point anywhere, no lower than that inside)
    inside = -0.5 * (r * g1 * g1 - 2.0 * q * g1 * g2 + p * g2 * g2) / safe
    x, y = -(r * g1 - q * g2) / safe, -(p * g2 - q * g1) / safe
    here = down & (np.abs(x) <= h * 1.001) & (np.abs(y) <= k * 1.001)
    return np.where(here, np.maximum(top, inside), top)


def _over_boxes(
    s: _Sum, b: Array, h: Array, a: Array, k: Array, aim: float = -np.inf
) -> "tuple[Array, Array]":
    """A number that no member with its ``b`` within ``h`` and its ``a`` within
    ``k`` is above (Theorem 4), for each box; and one that the member at its
    middle is not below. Part (b) of the theorem is only used for a box that
    part (a) leaves above ``aim``."""
    y = s.y
    t = a[:, None] - b[:, None] * y
    e = np.exp(-np.abs(t))
    soft = np.maximum(t, 0.0) + np.log1p(e)
    share = np.where(t > 0, 1.0, e) / (1.0 + e)
    td, te = b[:, None] * s.d, b[:, None] * s.e
    flat = s.exact * np.log(b) + s.v * a - s.vy * b + s.density
    flat += _length(td) @ s.m
    lost = _length(te) @ s.w
    here = flat - lost - soft @ (s.up - s.down)
    # The slopes of the concave part, for its tangent
    rate = (td / np.expm1(td)) @ s.m / b
    gb = s.exact / b - s.vy + rate + share @ (s.up * y)
    ga = s.v - share @ s.up
    convex = s.down > 0
    down, ages = s.down[convex], y[convex]
    top = np.full(len(b), -np.inf)
    for one in (-1.0, 1.0):
        to = (b + one * h)[:, None]
        gone = _length(to * s.e) @ s.w
        for two in (-1.0, 1.0):
            far = _soft((a + two * k)[:, None] - to * ages) @ down
            top = np.maximum(top, far - gone + gb * one * h + ga * two * k)
    top += flat - soft @ s.up
    allowed = _allowed(s, b + h, np.abs(a) + k)
    i = np.flatnonzero(~(top + allowed < aim))
    if len(i):
        away = (te[i] / np.expm1(te[i])) @ s.w / b[i]
        g = (
            gb[i] - away - share[i] @ (s.down * y),
            ga[i] + share[i] @ s.down,
        )
        J = _bends(s, b[i], h[i], k[i], np.abs(t[i]))
        top[i] = np.minimum(top[i], here[i] + _highest_on(g, J, h[i], k[i]))
    return top + allowed, here - allowed


def _bends(
    s: _Sum, b: Array, h: Array, k: Array, away: Array
) -> "tuple[Array, Array, Array]":
    """The matrix ``J`` of Theorem 4 (b); ``away`` is how far the ages are from
    the middle of each box."""
    y, low, high = s.y, b - h, b + h
    reach = k[:, None] + h[:, None] * np.abs(y)
    most = _bend(np.maximum(away - reach, 0.0))
    least = _bend(away + reach)
    sq = y * y
    p = (
        most @ (s.down * sq)
        - least @ (s.up * sq)
        - s.exact / high**2
        + _curl(low[:, None] * s.e, 0.0) @ s.w / low**2
        - _curl(high[:, None] * s.d, 1.0 / 12.0) @ s.m / high**2
    )
    r = most @ s.down - least @ s.up
    q = 0.5 * (most + least) @ ((s.up - s.down) * y)
    off = 0.5 * (most - least) @ ((s.up + s.down) * np.abs(y))
    # (2 off |q1 q2| is at most off (q1^2 k / h + q2^2 h / k))
    return p + off * k / h, q, r + off * h / k


def _allowed(s: _Sum, b: Array, a: Array) -> Array:
    """What rounding can be of a sum for a member with a ``b`` and a size of
    ``a`` of at most these: a share of the sizes of its terms, and what it is
    that the ages ``y`` have themselves."""
    units = float(np.sum(s.up + s.down))
    lengths = float(np.sum(s.m) + np.sum(s.w)) + s.exact
    ages = float(np.sum((s.up + s.down) * np.abs(s.y))) + s.vy_size
    far = float(np.sum(s.m * s.d) + np.sum(s.w * s.e))
    logs = float(np.sum(s.m * np.abs(np.log(s.d))))
    logs += float(np.sum(s.w * np.abs(np.log(s.e))))
    size = (units + s.v_size) * (a + 1.0) + b * (ages + far) + logs
    size = size + lengths * np.abs(np.log(b)) + abs(s.density)
    # (the slope in a y is b (c S - v), S between 0 and 1)
    moved = b * s.blur
    return (_ROUNDING + _FOR_EACH * len(s.y)) * size + moved


def _curl(t: Array, less: float) -> Array:
    """``t^2 / (4 sinh^2(t / 2))``, which falls from 1 to 0; next to 0, where
    it is between ``1 - t^2 / 12`` and 1, ``1 - less t^2``."""
    return np.where(
        t < 1e-4,
        1.0 - less * t * t,
        (0.5 * t / np.sinh(np.minimum(0.5 * t, 350.0))) ** 2,
    )


def _small(s: _Sum, b: float) -> float:
    """A number that no member with a ``b`` of at most this is above
    (Theorem 5)."""
    up, down = float(np.sum(s.up)), float(np.sum(s.down))
    count = s.exact + float(np.sum(s.m) - np.sum(s.w))
    count = 0.0 if abs(count) < 1e-9 * (up + down) else count
    if count < 0:
        return np.inf
    total = up - down
    level = 0.0
    for part in (s.v, total - s.v):
        if part > 1e-12 * (up + down):
            level += part * float(np.log(part / total))
    grows = 0.5 * float(np.sum(s.w * s.e)) + abs(s.vy)
    grows += float(np.sum((s.up + s.down) * np.abs(s.y)))
    lengths = float(np.sum(s.m * np.log(s.d)) - np.sum(s.w * np.log(s.e)))
    top = count * float(np.log(b)) + lengths + level + b * grows + s.density
    return top + float(_allowed(s, np.array(b), np.array(1.0)))


def _large(s: _Sum) -> "tuple[float, float]":
    """``tau``, and the terms without ``b``, of Theorem 6."""
    c = s.up - s.down
    over = s.y * np.cumsum(c) - np.cumsum(c * s.y)
    tau = float(np.max(s.v * s.y - s.vy - over))
    return tau, float(np.sum(s.down)) * _LOG2 + s.density


def _above(s: _Sum, large: "tuple[float, float]", b: float) -> float:
    """A number that no member with a ``b`` of at least this is above (Theorem
    6), where that is far enough out."""
    tau, more = large
    if not tau < 0 or b * -tau < s.exact:
        return np.inf
    lost = float(np.sum(s.w * _length(b * s.e)))
    top = s.exact * float(np.log(b)) + b * tau + more - lost
    return top + float(_allowed(s, np.array(b), np.array(1.0)))


def _beside(s: _Sum, b: Array, h: Array, far: float) -> Array:
    """A number that no member with its ``b`` within ``h`` and its ``a``
    ``far`` or more beyond all the ages is above, on either side (Theorem
    7)."""
    out = np.full(len(b), -np.inf)
    down = float(np.sum(s.down)) * np.exp(-far)
    total = float(np.sum(s.up) - np.sum(s.down))
    moment = float(np.sum((s.up - s.down) * s.y))
    td = b[:, None] * s.d
    slope = s.exact / b + (td / np.expm1(td)) @ s.m / b
    base = s.exact * np.log(b) + _length(td) @ s.m
    # Below the ages the log-likelihood is a line in a with the slope V, above
    # them with the slope V - C
    for lean, weight, edge, side in (
        (-s.vy, s.v, s.y[0], -1.0),
        (moment - s.vy, total - s.v, s.y[-1], 1.0),
    ):
        weight = max(float(weight), 0.0)
        for one in (-1.0, 1.0):
            to = b + one * h
            line = lean * to - weight * (side * to * edge + far)
            value = base + slope * one * h + line
            value -= _length(to[:, None] * s.e) @ s.w
            out = np.maximum(out, value)
    reach = (b + h) * float(np.max(np.abs(s.y))) + far
    return out + down + s.density + _allowed(s, b + h, reach)


def _between(
    s: _Sum, level: float, b: float
) -> "tuple[float | None, float | None]":
    """Two ``b`` on either side of ``b`` beyond which no member is as high as
    ``level``; ``None`` for one that is not to be had."""
    low, high, large = min(0.1, b / 10.0), max(4.0 * b, 20.0), _large(s)
    ends: "list[float | None]" = [None, None]
    # (the bound falls with b, to a limit or without end)
    for _ in range(60 if _small(s, 1e-30) < level else 0):
        if _small(s, low) < level:
            ends[0] = low
            break
        low *= 0.25
    for _ in range(60 if large[0] < 0 else 0):
        if _above(s, large, high) < level:
            ends[1] = high
            break
        high *= 1.5
    return ends[0], ends[1]


#: How far below the best of a few members a peak is no longer looked for
_NO_INTEREST = 50.0


def where_to_look(ages: Ages) -> "tuple[float | None, float | None]":
    """The ``b`` between which every peak is that is not ``_NO_INTEREST``
    lower than a member; ``None`` for one that is not known."""
    b = np.repeat(np.logspace(-0.5, 2.0, 6), 7)
    a = b * np.tile(np.linspace(-0.5, 0.5, 7), 6)
    with np.errstate(all="ignore"):
        best = float(np.nanmax(likelihood(ages, b, a)))
        return _between(_sum_of(ages, 0.0), best - _NO_INTEREST, 1.0)


def prove(
    ages: Ages,
    level: float,
    b: float,
    a: float,
    within: float = 1e-6,
    most: float = 2e6,
) -> Ceiling:
    """Whether no member is more than ``within`` above ``level``, the
    log-likelihood of a fit at ``b`` and ``a``, by no more work than
    ``most``: where more is to be expected, none is done."""
    s, aim, each = _sum_of(ages, a / b), level + within, _each(ages.y)
    if not trusted():
        return Ceiling(None, "numpy is less exact here than is needed", 0)
    if _EXPECTED * each > most:
        return Ceiling(None, "the proof takes too much work", 0)
    with np.errstate(all="ignore"):
        # (the edges have to be below the fit whatever its own rounding)
        rounding = float(_allowed(s, np.array(b), np.zeros(1))[0])
        if 2.0 * rounding > within:
            return Ceiling(None, _NO_DIGITS, 0)
        level_at_least = level - rounding
        low, high = _between(s, level_at_least, b)
        if low is None or high is None:
            return Ceiling(None, "a simpler law is near", 0)
        many = int(np.ceil(np.log(high / low) / _WIDTH))
        edges = np.geomspace(low, high, many + 1)
        edges[0], edges[-1] = low, high
        work = 0
        for far in _BEYOND:
            strips, used = _strips(s, edges, far, level_at_least, most - work)
            work += used * each
            if strips is not None:
                break
        else:
            return Ceiling(None, "a simpler law is near", work)
        done = _cut_until_below(s, _boxes(s, *strips, far), aim, most - work)
    top, why, used = done
    if top is None:
        return Ceiling(None, why, work + used)
    # (what is outside the boxes is below the fit itself)
    gap = max(float(np.nextafter(top - level, np.inf)), 0.0)
    return Ceiling(gap, "", work + used)


def _each(y: Array) -> int:
    """The work of one box."""
    return max(len(y), _A_BOX)


def _boxes(s: _Sum, lo: Array, hi: Array, far: float) -> Array:
    """A box for each strip of ``b`` from ``lo`` to ``hi``, ``far`` beyond the
    ages in ``a``: the middle and half the width of both."""
    ends = np.stack([lo * s.y[0], hi * s.y[0], lo * s.y[-1], hi * s.y[-1]])
    first, last = np.min(ends, axis=0) - far, np.max(ends, axis=0) + far
    return np.stack(
        [
            0.5 * (lo + hi),
            0.5 * (hi - lo),
            0.5 * (first + last),
            0.5 * (last - first),
        ]
    )


def _cut_until_below(
    s: _Sum, boxes: Array, aim: float, most: float
) -> "tuple[float | None, str, int]":
    """The highest bound of the ``boxes``, each cut in two until its own is
    below ``aim``; or ``None`` and why that is not to be had; and the work."""
    each, width = _each(s.y), float(np.max(np.abs(s.y)))
    at_once = max(_AT_ONCE // len(s.y), 1)
    top, work = -np.inf, 0
    while boxes.shape[1]:
        work += boxes.shape[1] * each
        if work > most or boxes.shape[1] > _MOST_BOXES:
            return None, "the proof takes too much work", work
        b, h, a, k = boxes
        parts = [
            slice(i, i + at_once) for i in range(0, boxes.shape[1], at_once)
        ]
        found = [_over_boxes(s, b[i], h[i], a[i], k[i], aim) for i in parts]
        tops, middles = (np.concatenate(v) for v in zip(*found))
        if np.max(middles) > aim:
            return None, "another member is higher", work
        left = ~(tops < aim)
        top = max(top, float(np.max(tops[~left], initial=-np.inf)))
        b, h, a, k = boxes[:, left]
        if np.any((h < 1e-9 * b) & (k < 1e-9)):
            return None, "a box could not be settled", work
        tall = k > h * np.maximum(width, 1.0 / b)
        h, k = np.where(tall, h, 0.5 * h), np.where(tall, 0.5 * k, k)
        db, da = np.where(tall, 0.0, h), np.where(tall, k, 0.0)
        boxes = np.concatenate(
            [
                np.stack([b - db, h, a - da, k]),
                np.stack([b + db, h, a + da, k]),
            ],
            axis=1,
        )
    return top, "", work


def _strips(
    s: _Sum, edges: Array, far: float, level: float, most: float
) -> "tuple[tuple[Array, Array] | None, int]":
    """The strips of ``b`` between the ``edges``, cut until no member with its
    ``a`` ``far`` beyond the ages is as high as ``level``; and how many were
    worked out. ``None`` where that is not to be had."""
    lo, hi = edges[:-1], edges[1:]
    kept, used = [], 0
    for _ in range(12):
        used += len(lo)
        if used * _each(s.y) > most:
            break
        tops = _beside(s, 0.5 * (lo + hi), 0.5 * (hi - lo), far)
        done = tops < level
        kept.append((lo[done], hi[done]))
        lo, hi = lo[~done], hi[~done]
        if not len(lo):
            below, above = (np.concatenate(v) for v in zip(*kept))
            return (below, above), used
        middle = np.sqrt(lo * hi)
        lo, hi = np.append(lo, middle), np.append(middle, hi)
    return None, used


def ceiling_above(
    dist: Any, data: Any, params: npt.ArrayLike, neg_ll: float, most: float
) -> "Ceiling | None":
    """How far any member of a Logistic or a LogLogistic can be above the fit
    ``params``, whose negative log-likelihood is ``neg_ll``, on truncated
    ``data``; ``None`` for another family, or data not covered."""
    ages = ages_of(dist, data, whole=True)
    if ages is None:
        return None
    b, a = member_at(ages, params)
    # (far out the two are apart by the rounding of either)
    level = min(-neg_ll, float(likelihood(ages, b, a)[0]))
    if not np.isfinite(level):
        return Ceiling(None, "the fit is too far out", 0)
    return prove(ages, level, b, a, most=most)
