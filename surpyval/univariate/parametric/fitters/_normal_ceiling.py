r"""A ceiling on the one curve of :mod:`._one_curve` for the Normal and the
LogNormal: a proof that no member is more than a stated amount above a fit
(``docs/proofs/counting_peaks.rst``, Theorems 13 to 15).

With :math:`k = 1 / \sigma^2` and :math:`\eta = \mu / \sigma^2` a row adds
:math:`A(R) - A(W)`, for its range and its window, :math:`A(S)` being the log
of the integral of :math:`e^{\eta y - k y^2 / 2}` over ``S`` (or the exponent
alone, for a failure at a known age). The curve is the highest log-likelihood
over :math:`\eta` at each ``k``. Over a strip of ``k`` take a line for
:math:`\eta`, close to the best. The log-likelihood along it is bounded by its
first two derivatives at the middle and the largest third one over the strip,
and what a better :math:`\eta` adds by the slope across the line and the least
curvature there. All of these are cumulants of ``y`` and ``y^2`` under the law
in a stretch, and over a strip their bounds are taken at the corners of a box.

*The numbers* are plain ones and not enclosures, unlike those of
:mod:`._curve_ceiling`: ``_SLACK`` times the sizes of all the terms is added to
each ceiling for their rounding, which is an estimate of it. The integrals are
by one Gauss rule on each side of the highest point of the integrand, which is
cut where it has fallen by :math:`e^{-45}`: the rule's own error is far below
the rounding, and what is cut is allowed for by ``_CUT_OFF``.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, log_ndtr

from surpyval.univariate.parametric.fitters._one_curve import (
    Curve,
    _some_rows,
    follow,
)
from surpyval.univariate.parametric.fitters._strips import edges_about

Array = npt.NDArray

#: For the rounding: a share of the sizes of the terms
_SLACK = 2e-14
#: And for that of the ages, which lie within half a unit of 0
_AGE = 2.0**-53
#: A stretch is cut where the integrand has fallen by e^-this
_DROP = 45.0
#: The moved laws of a strip are nowhere more than e^this times that at its
#: middle, so what was cut stays below e^-25 of the highest point
_MOVED = 20.0
#: What the roots of the moments are raised by for what was cut
_CUT_OFF = 1.0 + 1e-6
#: The Gauss rule of 40 points, from 0 to 1: the points up to the middle and
#: their weights, as numpy's are off by up to 7e-13 of themselves. The rule's
#: error is that of the 80th derivative of an exponent of at most 45: below
#: 1e-25
_X = np.array(
    [
        0.0008811451447203998,
        0.004636880650271497,
        0.011370025008112869,
        0.021041590393104173,
        0.03359359586066173,
        0.04895059651556285,
        0.06702024839387025,
        0.08769388458334416,
        0.1108471742867403,
        0.13634087240503645,
        0.16402165769291022,
        0.19372305516600988,
        0.2252664374524359,
        0.25846209915691065,
        0.2931103978141975,
        0.32900295458712076,
        0.36592390749637316,
        0.40365120964931445,
        0.4419579646623724,
        0.48061379124697456,
    ]
)
_W = np.array(
    [
        0.0022606385492665955,
        0.005249142265576406,
        0.008210529190953945,
        0.01112292459708348,
        0.0139685034900117,
        0.016730097641273922,
        0.019391083987236008,
        0.021935454092836634,
        0.024347903817536116,
        0.02661392349196841,
        0.028719884549695776,
        0.03065312124646447,
        0.03240200672830052,
        0.03395602290761695,
        0.03530582369564339,
        0.03644329119790203,
        0.03736158452898413,
        0.03805518095031312,
        0.038519909082123986,
        0.0387529739892124,
    ]
)
_X = np.concatenate([_X, 1.0 - _X[::-1]])
_W = np.concatenate([_W, _W[::-1]])
#: Numbers held at once
_AT_ONCE = 2_000_000


class Stretches(NamedTuple):
    """The different stretches from ``low`` to ``high``, their lengths, and
    the units of each: above 0 for ranges and below 0 for windows."""

    low: Array
    high: Array
    span: Array
    n: Array


class Law(NamedTuple):
    """The law in each stretch (the last axis but one) at the middle of each
    strip (the first): the point where it is highest, the ages of the rule less
    that, their weights, and the log of the integral over the integrand
    there."""

    top: Array
    ages: Array
    weights: Array
    log: Array


class Summed(NamedTuple):
    """The rows: those of a range and the windows by :class:`Stretches`, and
    the failures at known ages by their number, sum and sum of squares."""

    stretches: Stretches
    failed: float
    first: float
    second: float
    units: float


def summed(curve: Curve) -> Summed:
    """The rows of ``curve`` with equal stretches put together."""
    ranged, n = ~curve.exact, curve.n
    found = np.column_stack(
        [
            np.concatenate([curve.start[ranged], curve.opens]),
            np.concatenate([curve.end[ranged], curve.closes]),
            np.concatenate([curve.across[ranged], curve.window]),
        ]
    )
    each, at = np.unique(found, axis=0, return_inverse=True)
    count = np.bincount(
        at.ravel(), np.concatenate([n[ranged], -n]), minlength=len(each)
    )
    # (a range that is some other row's window can leave none)
    each, count = each[count != 0], count[count != 0]
    y, m = curve.start[curve.exact], n[curve.exact]
    return Summed(
        Stretches(each[:, 0], each[:, 1], each[:, 2], count),
        float(np.sum(m)),
        float(np.sum(m * y)),
        float(np.sum(m * y * y)),
        float(np.sum(n)),
    )


def _law(some: Stretches, k: Array, eta: Array) -> Law:
    """The law of each stretch at each ``k`` and ``eta``."""
    k, eta = k[:, None], eta[:, None]
    # (without a k the integrand is highest at one of the ends)
    with np.errstate(all="ignore"):
        best = np.where(k > 0, eta / k, np.where(eta > 0, np.inf, -np.inf))
    top = np.clip(best, some.low, some.high)
    top = np.where(np.isfinite(top), top, 0.0)
    inside = (best > some.low) & (best < some.high)
    fall = np.where(inside, 0.0, np.abs(eta - k * top))
    up = np.where(top == some.low, some.span, some.high - top)
    down = np.where(top == some.high, some.span, top - some.low)
    up = np.where(top == some.high, 0.0, up)
    down = np.where(top == some.low, 0.0, down)
    # fall t + k t^2 / 2 = _DROP
    reach = 2.0 * _DROP / (fall + np.sqrt(fall**2 + 2.0 * k * _DROP))
    up, down = np.minimum(reach, up), np.minimum(reach, down)
    ages = np.concatenate([up[..., None] * _X, -down[..., None] * _X], -1)
    weights = np.concatenate([up[..., None] * _W, down[..., None] * _W], -1)
    far = np.abs(ages)
    weights = weights * np.exp(
        -(fall[..., None] + 0.5 * k[..., None] * far) * far
    )
    size = np.sum(weights, -1)
    return Law(top, ages, weights / size[..., None], np.log(size))


def ceilings(
    rows: Summed, lo: Array, hi: Array, middle: Array, eta: Array
) -> Array:
    """For each strip from ``lo`` to ``hi`` of ``k`` a number that the
    log-likelihood does not pass at any mean (Theorem 13); infinite where none
    is shown. ``eta`` is close to the best at ``middle``."""
    each = max(_AT_ONCE // (2 * len(_X) * max(len(rows.stretches.n), 1)), 1)
    out = np.empty(len(lo))
    with np.errstate(all="ignore"):
        for i in range(0, len(lo), each):
            at = slice(i, i + each)
            out[at] = _ceilings(rows, lo[at], hi[at], middle[at], eta[at])
    return np.where(np.isnan(out), np.inf, out)


def _ceilings(
    rows: Summed, lo: Array, hi: Array, middle: Array, eta: Array
) -> Array:
    some, n = rows.stretches, rows.stretches.n
    size = np.abs(n)
    for i in range(4):
        law = _law(some, middle, eta)
        w = law.weights
        off = np.sum(w * law.ages, -1)
        y = law.ages - off[..., None]
        squares = y * y
        var = np.sum(w * squares, -1)
        # (far out the best eta is known to a share of its size only, which is
        # many spreads: Newton's steps from there)
        curved = -np.sum(n * var, -1)
        across = np.sum(n * (law.top + off), -1) + rows.first
        poor = (curved > 0) & (across**2 > 1e-4 * curved)
        if i == 3 or not poor.any():
            break
        eta = np.where(poor, eta + across / curved, eta)
    third = np.sum(w * squares * y, -1)
    # The exponent about a point by the mean: what that leaves out is the same
    # for the range (or the failure) and the window of each row
    point = np.where(middle > 0, eta / middle, 0.0)
    point = np.clip(np.where(np.isfinite(point), point, 0.0), -0.5, 0.5)
    slope = eta - middle * point
    N = rows.failed
    s1 = rows.first - N * point
    s2 = np.maximum(rows.second - 2.0 * point * rows.first + N * point**2, 0.0)
    at_top = law.top - point[:, None]
    up = slope[:, None] * at_top
    fall = 0.5 * middle[:, None] * at_top**2
    value = slope * s1 - 0.5 * middle * s2
    value = value + np.sum(n * (up - fall + law.log), -1)
    sizes = (np.abs(slope) + middle) * N + N
    sizes = sizes + np.sum(
        size * (np.abs(up) + fall + np.abs(law.log) + 1.0), -1
    )
    # (an age has half a unit in its last place, which is many of a spread
    # that is next to none)
    moves = np.sqrt(middle) * np.sum(size, -1)
    moves = moves + middle * np.sum(size * np.abs(at_top), -1)
    value = value + _AGE * moves

    # Across the line (in eta): the slope and the curvature there, and how the
    # best eta changes with k, by which the line goes
    mean = at_top + off
    across = s1 + np.sum(n * mean, -1)
    curved = -np.sum(n * var, -1)
    mixed = np.sum(n * ((mean + point[:, None]) * var + 0.5 * third), -1)
    turn = -mixed / curved
    turn = np.where(np.isfinite(turn), turn, 0.0)
    # f = turn y - y^2 / 2 less its mean is the slope of the exponent in k
    lean = (turn - point)[:, None]
    f = (lean - mean)[..., None] * y - 0.5 * (squares - var[..., None])
    along = (turn - point) * s1 - 0.5 * s2
    along = along + np.sum(n * (lean * mean - 0.5 * (mean**2 + var)), -1)
    of_along = np.abs(turn - point) * (np.abs(s1) + N) + N
    of_along = of_along + np.sum(
        size * (np.abs(lean * mean) + 0.5 * (mean**2 + var)), -1
    )
    f2 = f * f
    bend = np.sum(n * np.sum(w * f2, -1), -1)
    drift = np.sum(n * np.sum(w * f * y, -1), -1)
    f4, y4 = f2 * f2, squares * squares

    back, on = lo - middle, hi - middle
    h = np.maximum(-back, on)
    # (where large variances cancel, what is left is as exact as they are)
    curved = curved - _SLACK * np.sum(size * var, -1)
    curved = np.maximum(curved, 1e-300)
    # How far eta may be from the line: a guess, and enough or not
    fs = (np.sum(w * f2, -1) * np.sum(w * f4, -1)) ** (1 / 9)
    ys = (var * np.sum(w * y4, -1)) ** (1 / 18)
    far = np.abs(across) + np.abs(drift) * h
    far = far + 2.0 * np.sum(size * (fs * ys) ** 3, -1) * h * h
    far = 3.0 * far / curved + 1e-9 / np.sqrt(curved)

    # Along the line, to the second order
    level = np.abs(along) * h + 0.5 * np.maximum(bend, 0.0) * h * h
    top = np.where(bend < 0, along**2 / (-2.0 * bend), np.inf)
    level = np.fmin(level, top)
    known = value + level + _SLACK * (sizes + of_along * h)
    out = np.full(len(lo), np.inf)
    left = np.arange(len(lo))
    steps = np.stack([back, on])
    for _ in range(3):
        moment = _moments(w, (y, squares, y4), (f, f2, f4), steps, far)
        if moment is None:
            break
        f_3, y_3, moved = moment
        cubes = [np.sum(size * f_3**i * y_3 ** (3 - i), -1) for i in range(4)]
        least = curved - h * cubes[1] - far * cubes[0]
        # The most that the slope across the line is on it
        most = np.abs(across) + np.abs(drift) * h + 0.5 * cubes[2] * h * h
        good = (least > 0) & (far * least >= 2.0 * most) & (moved <= _MOVED)
        gain = most**2 / (2.0 * np.where(good, least, 1.0))
        found = known + cubes[3] * h**3 / 6.0 + gain
        out[left[good]] = found[good]
        # (again only where the curvature is there and the guess too small)
        again = ~good & (least > 0) & (moved <= _MOVED)
        if not again.any():
            break
        far = (2.5 * most / np.where(least > 0, least, 1.0))[again]
        left, steps, h = left[again], steps[:, again], h[again]
        across, drift = across[again], drift[again]
        curved, known = curved[again], known[again]
        w, f, y, squares = w[again], f[again], y[again], squares[again]
        f2, f4, y4 = f2[again], f4[again], y4[again]
    return out


def _moments(
    w: Array,
    of_y: "tuple[Array, Array, Array]",
    of_f: "tuple[Array, Array, Array]",
    steps: Array,
    far: Array,
) -> "tuple[Array, Array, Array]":
    """Numbers that the cube roots of the third absolute central moments of
    ``f`` and ``y`` do not pass under any law of the strips, and by how much
    the moved laws are raised. The integrals are convex in the two steps, so
    each is the highest at a corner; and that of the cube is at most the root
    of those of the square and the fourth power, which are smooth."""
    (y, y2, y4), (f, f2, f4) = of_y, of_f
    shape = w.shape[:-1]
    a2, a4, b2, b4 = (np.zeros(shape) for _ in range(4))
    moved = np.zeros(shape[0])
    aside = far[:, None, None] * y
    for step in steps:
        ahead = step[:, None, None] * f
        for move in (ahead - aside, ahead + aside):
            moved = np.maximum(moved, np.max(move, axis=(1, 2)))
            q = w * np.exp(move)
            a2 = np.maximum(a2, np.sum(q * f2, -1))
            a4 = np.maximum(a4, np.sum(q * f4, -1))
            b2 = np.maximum(b2, np.sum(q * y2, -1))
            b4 = np.maximum(b4, np.sum(q * y4, -1))
    # Less their means under the moved law, which are integrals of variances
    # along the way to it
    H, P = np.max(np.abs(steps), 0)[:, None], far[:, None]
    both = np.sqrt(a2 * b2)
    return (
        ((a2 * a4) ** (1 / 6) + H * a2 + P * both) * _CUT_OFF,
        ((b2 * b4) ** (1 / 6) + H * both + P * b2) * _CUT_OFF,
        moved,
    )


def _without(curve: Curve, drop: Array) -> "Curve | None":
    """``curve`` without some rows that are no failures at known ages, each of
    which adds at most 0; ``None`` where that leaves no best mean."""
    keep = np.flatnonzero(~drop)
    if len(keep) in (0, len(drop)):
        return None
    rows = _some_rows(curve, keep, curve.n[keep])
    if np.any(rows.start > rows.opens) and np.any(rows.end < rows.closes):
        return rows
    return None


class Side(NamedTuple):
    """The rows, and the same without those found failed whose life starts
    outside every window, or without those still running: at a large spread
    these can be next to certain, with curvatures that cancel."""

    curve: Curve
    rows: Summed
    fewer: "list[tuple[Curve, Summed]]"


def side_of(curve: Curve) -> Side:
    """The rows of ``curve`` as the ceilings take them."""
    fewer = [
        (some, summed(some))
        for drop in (np.isneginf(curve.start), np.isposinf(curve.end))
        if drop.any() and (some := _without(curve, drop)) is not None
    ]
    return Side(curve, summed(curve), fewer)


def over_strips(side: Side, lo: Array, hi: Array, aim: float) -> Array:
    """For each strip from ``lo`` to ``hi`` of ``b``, one over the spread, a
    number that the log-likelihood does not pass at any mean: the first found
    below ``aim``."""
    out = _on_strips(side.curve, side.rows, lo, hi)
    for curve, rows in side.fewer:
        left = np.flatnonzero(~(out < aim))
        if len(left):
            found = _on_strips(curve, rows, lo[left], hi[left])
            out[left] = np.minimum(out[left], found)
    return out


def _on_strips(curve: Curve, rows: Summed, lo: Array, hi: Array) -> Array:
    # (rounded outwards, as two strips share an end)
    low = np.nextafter(lo * lo, 0.0)
    high = np.nextafter(hi * hi, np.inf)
    middle = 0.5 * (low + high)
    b = np.sqrt(middle)
    eta = b * follow(curve, b).log_k
    return ceilings(rows, low, high, middle, eta) + curve.density


# The two ends
# ------------


def beyond(curve: Curve, b: Array) -> Array:
    """For each of ``b`` a number that the log-likelihood does not pass at any
    slope from there up, that is at any smaller spread (Theorem 14)."""
    none = np.full(len(b), np.inf)
    opens, start, end, closes = curve[:4]
    early, late = end < closes, start > opens
    if not (early.any() and late.any()):
        return none
    q, p = float(np.min(end[early])), float(np.max(start[late]))
    exact, n = curve.exact, curve.n
    if not (q < p or (q == p and not exact.any())):
        # (one age explains every row)
        return none
    if not exact.any():
        # Worse rows, for which the curve falls from b on
        age = 0.5 * (q + p)
        one = early & (end <= age)
        two = ~one & late & (start >= age)
        keep = one | two
        low, far = np.full(len(n), -np.inf), np.full(len(n), np.inf)
        rows = curve._replace(
            opens=np.where(one, low, opens)[keep],
            start=np.where(one, low, start)[keep],
            end=np.where(one, end, far)[keep],
            closes=np.where(one, closes, far)[keep],
            before=np.where(one, 0.0, curve.before)[keep],
            across=far[keep],
            window=far[keep],
            exact=exact[keep],
            n=n[keep],
        )
        return _on_strips(rows, summed(rows), b, b)
    # Plain numbers, and a margin far beyond their rounding
    k = (b * b)[:, None]
    G = 0.5 * (p - q)
    with np.errstate(all="ignore"):
        after = np.where(np.isfinite(closes), closes - end, np.inf)
        near = np.minimum(curve.before, after)
        each = 0.5 + np.log(np.maximum(np.sqrt(k), 1.0 / near))
        each = np.where(exact, each, 0.0)
        out = -none
        for on, room in (
            (early & (end == q), after),
            (late & (start == p), curve.before),
        ):
            rate = 0.5 * k * G
            z = rate * np.minimum(room, 0.5 * G)
            # (log of rate / (e^z - 1))
            known = np.log(rate) - z - np.log(-np.expm1(-z))
            terms = np.where(exact, known, -z)
            terms = np.where(on, terms, each)
            rise = np.sum(n * exact * np.where(on, 1.0, 0.5))
            falls = np.sum(n * np.where(on, z, 0.0), 1) > rise
            total = np.sum(n * terms, 1)
            total += 1e-9 * (1.0 + np.sum(n * np.abs(terms), 1))
            out = np.maximum(out, np.where(falls, total, np.inf))
    return np.where(np.isnan(out), np.inf, out) + curve.density


def below(side: Side, b: Array, aim: float) -> Array:
    """For each of ``b`` a number that the log-likelihood does not pass at any
    slope from there down to 0, that is at any larger spread (Theorem 15)."""
    out = np.full(len(b), np.inf)
    for one in (-1, 1):
        out = np.minimum(out, _from_0(side.curve, b * b, one))
    for i in np.flatnonzero(~(out < aim)):
        out[i] = min(out[i], _level(side.curve, float(b[i])))
        if out[i] < aim:
            # (the bound is the lower the smaller b is)
            break
    return out


def _from_0(curve: Curve, k: Array, sign: int) -> Array:
    """The strips from 0 to ``k``, from the exponential laws in the windows at
    0: falling ones with a ``sign`` of -1, where a window without a start has
    to be that of a unit found failed, whose row is left out."""
    none = np.full(len(k), np.inf)
    first, last = np.isneginf(curve.opens), np.isposinf(curve.closes)
    if sign < 0:
        left, others, tail = first, last, np.isneginf(curve.start)
    else:
        left, others, tail = last, first, np.isposinf(curve.end)
    if np.any(left & ~tail) or np.all(left):
        return none
    keep = np.flatnonzero(~left)
    curve = _some_rows(curve, keep, curve.n[keep])
    rows, held = summed(curve), bool(np.any(others[keep]))

    def slope(eta: Array) -> Array:
        some = rows.stretches
        with np.errstate(all="ignore"):
            law = _law(some, np.zeros(len(eta)), eta)
            mean = law.top + np.sum(law.weights * law.ages, -1)
        return rows.first + np.sum(some.n * mean, -1)

    # The best rate there: where the slope, which falls, is 0
    size = 2.0 ** np.arange(-12.0, 13.0)
    at = np.sort(sign * size) if held else np.append(-size[::-1], size)
    for _ in range(9):
        up = slope(at) > 0
        i = int(np.sum(up))
        if i in (0, len(at)):
            # (none, or one that is no use)
            return none
        at = np.linspace(at[i - 1], at[i], 33)
    eta = np.full(len(k), at[16])
    zero = np.zeros(len(k))
    top = np.nextafter(k, np.inf)
    return ceilings(rows, zero, top, zero, eta) + curve.density


def _log_hazard(z: Array) -> Array:
    """The log of the hazard of a standard normal."""
    up = 0.5 * np.log(2.0 / np.pi)
    up = up - np.log(erfcx(np.maximum(z, -5.0) * np.sqrt(0.5)))
    low = -0.5 * z * z - 0.5 * np.log(2.0 * np.pi) - log_ndtr(-z)
    return np.where(z > -5.0, up, low)


def _level(curve: Curve, t: float) -> float:
    """What no law with a slope of ``t`` or less passes, by a sum that is
    concave in the mean over the spread (Theorem 15 (b))."""
    # (the ages from 0 to 1)
    start, end = curve.start + 0.5, curve.end + 0.5
    n, exact, k = curve.n, curve.exact, t * t
    first, last = np.isneginf(curve.opens), np.isposinf(curve.closes)
    open_, shut = first & last, ~first & ~last
    failed, runs = open_ & np.isneginf(start), open_ & np.isposinf(end)
    amid = open_ & ~failed & ~runs
    after = ~first & last & np.isfinite(end)
    before = first & ~last & np.isfinite(start)
    span = np.where(exact, 1.0, curve.across)
    until = np.where(exact, 1.0, curve.before + curve.across)
    # (the parts that do not depend on the mean)
    with np.errstate(all="ignore"):
        fixed = np.where(amid, np.log(t * span / np.sqrt(2.0 * np.pi)), 0.0)
        since = np.where(exact, 1.0, curve.closes - curve.start)
        fixed = np.where(after, np.log(t * until), fixed)
        fixed = np.where(before, np.log(t * since), fixed)

    def bound(c: Array, near: "float | None") -> Array:
        c = c[:, None]
        away = np.maximum(np.maximum(-c, c - t), 0.0)
        terms = fixed - 0.5 * np.where(amid, away * away, 0.0)
        for some, value in (
            (failed, lambda i: log_ndtr(t * end[i] - c)),
            (runs, lambda i: log_ndtr(c)),
            (after, lambda i: _log_hazard(t - c)),
            (before, lambda i: _log_hazard(c)),
        ):
            if some.any():
                terms[:, some] += value(some)
        if shut.any():
            wide = curve.window[shut]
            if near is None:
                far = np.log(1.0 / wide + t * np.abs(c) + k)
                terms[:, shut] = np.where(exact[shut], far, 0.0)
            else:
                share = np.log(span[shut] / wide)
                terms[:, shut] = share + (t * near + k) * wide
        return np.sum(n * terms, axis=1)

    Z = max(t**-0.5, 2.0)
    far = 1e4 * Z
    top = -np.inf
    with np.errstate(all="ignore"):
        for low, high, near in (
            (-Z, Z, Z),
            (Z, far, None),
            (-far, -Z, None),
        ):
            top = max(top, _concave_top(lambda c: bound(c, near), low, high))
        for c in (far, -far):
            # (and it goes on falling)
            a, b = bound(np.array([c, c * (1.0 + 1e-6)]), None)
            if not b <= a:
                return np.inf
    top += 1e-9 * (1.0 + abs(top) + float(np.sum(n)))
    return np.inf if np.isnan(top) else top + curve.density


def _concave_top(
    f: "Callable[[Array], Array]", low: float, high: float
) -> float:
    """What a concave function does not pass from ``low`` to ``high``: between
    two points it is below the chords of its neighbours, carried on."""
    for i in range(9):
        c = np.linspace(low, high, 33)
        y = f(c)
        j = int(np.argmax(y))
        if i < 8:
            # (the top is next to the highest point)
            low, high = c[max(j - 1, 0)], c[min(j + 1, 32)]
    step = np.diff(y)
    ahead = np.append(np.inf, y[1:-1] + np.maximum(step[:-1], 0.0))
    behind = np.append(y[1:-1] + np.maximum(-step[1:], 0.0), np.inf)
    return float(np.max(np.minimum(ahead, behind)))


#: The ends that are tried at once, each half as far out as the next
_AT_A_TIME = 8


def first_strips(
    side: Side, near: float, aim: float
) -> "tuple[Array, float] | str":
    """The edges of the first strips, and the most that the log-likelihood is
    beyond them, below ``aim``; or why there are none. ``near`` is the ``b`` of
    the fit."""
    ends, top = [], -np.inf
    for by, where in ((0.5, "large"), (2.0, "small")):
        b, before = near, np.inf
        for _ in range(8):
            some = b * by ** np.arange(1.0, _AT_A_TIME + 1.0)
            if by < 1:
                found = below(side, some, aim)
            else:
                found = beyond(side.curve, some)
            if np.any(found < aim):
                break
            least = float(np.min(found))
            if before - least < 1e-9 * abs(least):
                # (it falls all the way: here to a limit above the fit)
                return f"no ceiling is shown at {where} spreads"
            b, before = float(some[-1]), least
        else:
            return f"no ceiling is shown at {where} spreads"
        i = int(np.argmax(found < aim))
        ends.append(float(some[i]))
        top = max(top, float(found[i]))
    return edges_about(ends[0], ends[1], near, _CENTRE, _LAYOUT), top


#: How the first strips lie (:func:`edges_about`): over a wide one the moved
#: laws are mostly too far from the middle's for any ceiling
_CENTRE = 0.003
_LAYOUT = {side: (1.0, 0.05, np.inf, 0.05) for side in (1.0, -1.0)}
