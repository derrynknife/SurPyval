r"""Every peak of a likelihood with an offset, for the families whose
likelihood has no highest point with one (:mod:`.no_ceiling`): the Weibull,
the LogNormal and the LogLogistic, on exact failures, units still running and
units found failed by an age. It is proven how many peaks there are, that
there is none, or that a fit is on the highest (:func:`highest_peak`).

It takes about as long as the fit itself or longer (some 0.1 seconds for up to
200 units, and in proportion to them beyond), so no fit runs it.

One number is left
------------------
Let the offset be ``v`` before the first exact failure, the age of a unit be
``w`` from the offset, and ``z = a + b log w``. For a given ``v`` the
log-likelihood is strictly concave in ``(a, b)`` (:mod:`.concave`), so it has
one highest point at most there. Call its value ``P(v)``, the profile. The
best ``(a, b)`` moves smoothly with ``v``, so the slope of the whole
log-likelihood is zero exactly where that of ``P`` is, and a peak of one is a
peak of the other. All peaks are found by the signs of the slope of ``P`` over
``0 < v < inf``.

Three charts
------------
With ``d`` the age from the first failure, that range is covered by

- *far* (:class:`_Far`): ``s = 1 / v`` from 0 to 1, with ``y = log(1 + s d) /
  s`` in place of ``log w``. It is ``d`` at ``s = 0``: the limit of the family
  as the offset runs off (a Gumbel, a Normal, a Logistic) is an ordinary point.
- *near* (:class:`_Near`): ``q = -log v`` from 0 on, with ``y = log w``.
- *the corner* (:class:`_Corner`): ``e = 1 / q`` down to 0, with ``y = e log
  w``, which tends to -1 for the first failure and to 0 for every later row.
  Beside what a law of ``z`` adds, ``P`` has the terms ``R log e + n1 / e``,
  less ``log w`` for each later failure, for ``R`` failures of which ``n1`` at
  the first age. With ``A`` the most that the slope in ``e`` of the law's part
  is on ``0 <= e <= E`` the slope of ``P`` is at most ``(R E - n1 + E^2 A) /
  e^2``: where that is below 0, ``P`` rises all the way to the first failure
  from ``q = 1 / E`` on.

In each, ``(a, b)`` is scaled with it: a change of coordinates, which moves no
peak.

A cell
------
On a cell of a chart, with ``s`` its middle, the best ``(a, b)`` at ``s`` is
found by Newton's method, and the line ``t(s') = t + T (s' - s)`` along which
it moves from there. Let ``e`` be the distance from that line, in standard
errors at the middle. For ``e`` of at most ``r``, and all over the cell, each
row's ``z``, its movement along the line and the first and second derivative
of its term are bounded from their values at the ends, as each is monotone
(:class:`~.share_proof._Law`). Summed over the rows these bound

- ``m``, the least that the log-likelihood curves down in ``e``;
- ``k``, the most that its slope in ``e`` changes along the line, for a step
  of 1; and
- its second derivative along the line, between ``B1`` and ``B2``.

With ``f`` the slope in ``e`` at the middle (rounding, and what Newton's
method left), the slope at ``e = 0`` is at most ``f + k h`` on the cell, ``h``
half its width. Where ``(f + k h) / m < r`` the slope points inwards all round
the circle of that radius, so the best ``(a, b)`` is inside it, for each ``s'``
of the cell. It exists, then, and is the only one. The second derivative of
``P`` is between ``B1`` and ``B2 + k^2 / m``, and its slope is that at the
middle with these times ``h`` added.

So on each cell the slope of ``P`` is shown to have one sign, or to only rise
or only fall, or the cell is halved. The signs at the ends of the cells of the
second kind then say whether it turns there, once, or not at all. Where that
settles every cell, all turns are known.

A unit running before the first failure
---------------------------------------
As the offset passes the age of such a unit its term, ``log S(z)`` with ``z``
running to minus infinity, goes to 0 and stays there. Its derivatives in ``v``
need not be bounded, but its slopes in ``(a, b)`` are, and small, and it only
raises ``P`` as the offset comes in (:func:`_as_it_passes`).

How far below the highest peak a fit is
---------------------------------------
On the stretch where ``P`` curves down by ``B`` or more, a fit at which its
slope is ``g`` is at most ``g^2 / (2 B)`` below its top, and ``f^2 / (2 m)``
for its own ``(a, b)``.

A known hazard ratio ``h`` is a shift of ``a`` for a Weibull. For the others a
failure is one and ``h - 1`` units still running, and a unit still running is
``h`` of them: so for ``h >= 1`` and no unit found failed by an age.

Rounding: each row's bounds are widened by more than theirs, and each sum at
the middle of a cell by 1e-12 of the sizes of its terms.

Open: intervals, late entry (with it there can be two peaks), a limited share,
zeros, held parameters, and the other families.

How many peaks
--------------
With units still running before the first failure there is no limit to the
number of peaks of a Weibull or a LogLogistic: for every ``K`` some data have
``K``. Eight ages give a LogLogistic three, each just before the age of such a
unit (``test_three_peaks_of_a_loglogistic``). For a LogNormal there is no limit
with exact failures alone. For a Weibull or LogLogistic on exact failures alone
it is not known, and no data with two are.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from .concave import family_of, kinds_of_data
from .share_proof import _FAMILIES, _LAWS, _Law

_Array = npt.NDArray
_ROUNDING = 1e-12


class _Ages(NamedTuple):
    """An age's coordinate ``y`` on cells of a chart, and its first two
    derivatives there: each its least and its most, cells by rows. (0 for an
    age that the offset passes on the cell, or comes near: ``_Passed`` has
    those.)"""

    y: "tuple[_Array, _Array]"
    y1: "tuple[_Array, _Array]"
    y2: "tuple[_Array, _Array]"


class _Passed(NamedTuple):
    """The running units whose age the offset passes on a cell, or comes near:
    with ``w`` the time from the offset to it, in units of which there is at
    most 1, ``y`` is ``scale log w`` and the size of its derivative at most
    ``speed / w``."""

    some: _Array
    #: The most ``w`` is on the cell
    w: _Array
    #: The least and the most ``scale`` is
    scale: "tuple[_Array, _Array]"
    speed: _Array


def _reached(first: _Array, last: _Array) -> "tuple[_Array, _Array]":
    """Which rows are ahead of the offset all over a cell, by a time that
    changes by no more than a half on it, and which ones it passes, or comes
    near; from the times on its two sides. (The others are behind it.)"""
    ahead = last > 0.5 * first
    return ahead & (first > 0), ~ahead & (first > 0)


def _means(t: _Array) -> "tuple[_Array, _Array, _Array]":
    """``log(1 + t) / t``, and minus the first and half the second derivative
    of it in ``t``: the means over ``r`` in ``(0, 1)`` of ``(1 + t r) ** -1``,
    ``r (1 + t r) ** -2`` and ``r^2 (1 + t r) ** -3``."""
    small = np.abs(t) < 0.02
    s = np.where(small, 1.0, t)
    log = np.log1p(s)
    first = log / s
    second = (log - s / (1.0 + s)) / s**2
    third = (log - s / (1.0 + s) - 0.5 * (s / (1.0 + s)) ** 2) / s**3
    k = np.arange(10)
    powers = (-t[..., None]) ** k
    return (
        np.where(small, powers @ (1.0 / (k + 1)), first),
        np.where(small, powers @ ((k + 1.0) / (k + 2)), second),
        np.where(small, powers @ (0.5 * (k + 1.0) * (k + 2) / (k + 3)), third),
    )


def _sorted(a: _Array, b: _Array) -> "tuple[_Array, _Array]":
    return np.minimum(a, b), np.maximum(a, b)


class _Far:
    """The offset ``1 / s`` before the first failure, ``s`` from 0 on: ``y =
    log(1 + s d) / s``, which at ``s = 0`` is the age ``d`` itself, the limit
    as the offset runs off."""

    @staticmethod
    def reached(d: _Array, low: _Array, high: _Array) -> tuple:
        first, last = 1.0 + low[:, None] * d, 1.0 + high[:, None] * d
        ahead, some = _reached(first, last)
        if not np.any(some):
            return ahead, None
        # (|dy/ds| is |d| / (s w) at most, for a negative d)
        s = np.maximum(low, 1e-300)[:, None]
        scale = 1.0 / high[:, None] + 0.0 * d, 1.0 / s + 0.0 * d
        return ahead, _Passed(some, first, scale, np.abs(d) / s)

    @staticmethod
    def ages(d: _Array, low: _Array, high: _Array) -> _Ages:
        ahead = _Far.reached(d, low, high)[0]

        def at(s: _Array) -> "tuple[_Array, _Array, _Array]":
            one, two, three = _means(np.where(ahead, s[:, None] * d, 0.0))
            one, two, three = (
                np.where(ahead, v, 0) for v in (one, two, three)
            )
            return d * one, -(d**2) * two, 2.0 * d**3 * three

        return _Ages(*(_sorted(a, b) for a, b in zip(at(low), at(high))))

    @staticmethod
    def own(
        d: _Array, n: _Array, low: _Array, high: _Array
    ) -> "tuple[_Array, _Array, _Array, _Array]":
        """The first two derivatives of what the failures add beside ``log b
        + log g(z)``, ``-log(1 + s d)``: their least and their most."""
        a, b = (d / (1.0 + s[:, None] * d) for s in (low, high))
        # (falls with s, for d of either sign)
        least, most = _sorted(a * a, b * b)
        return -a @ n, -b @ n, least @ n, most @ n


class _Near:
    """The offset ``exp(-q)`` before the first failure: ``y = log(d +
    exp(-q))``."""

    @staticmethod
    def reached(d: _Array, low: _Array, high: _Array) -> tuple:
        first, last = (d + np.exp(-q)[:, None] for q in (low, high))
        # (a failure is never passed, however near)
        ahead, some = _reached(first, last)
        ahead, some = ahead | (d >= 0), some & (d < 0)
        if not np.any(some):
            return ahead, None
        one = np.ones_like(first)
        return ahead, _Passed(
            some, first, (one, one), np.exp(-low)[:, None] * one
        )

    @staticmethod
    def _parts(
        d: _Array, q: _Array, ahead: _Array
    ) -> "tuple[_Array, _Array, _Array]":
        v = np.exp(-q)[:, None]
        apart = ahead & (d != 0)
        w = np.where(apart, d + v, 1.0)
        r = np.where(d == 0, 1.0, np.where(apart, v / w, 0.0))
        y = np.where(d == 0, -q[:, None], np.log(w))
        return y, r, r * (1.0 - r)

    @classmethod
    def ages(cls, d: _Array, low: _Array, high: _Array) -> _Ages:
        ahead = cls.reached(d, low, high)[0]
        y0, r0, b0 = cls._parts(d, low, ahead)
        y1, r1, b1 = cls._parts(d, high, ahead)
        # (r falls with q for a later age than the first failure's and rises
        # for an earlier one; r (1 - r) is highest where r is a half)
        r0, r1 = np.maximum(r0, r1), np.minimum(r0, r1)
        most = np.where((r0 > 0.5) & (r1 < 0.5), 0.25, np.maximum(b0, b1))
        return _Ages(_sorted(y0, y1), (-r0, -r1), (np.minimum(b0, b1), most))

    @classmethod
    def own(
        cls, d: _Array, n: _Array, low: _Array, high: _Array
    ) -> "tuple[_Array, _Array, _Array, _Array]":
        ages = cls.ages(d, low, high)
        return (
            -ages.y1[1] @ n,
            -ages.y1[0] @ n,
            -ages.y2[1] @ n,
            -ages.y2[0] @ n,
        )


class _Corner:
    """The offset ``exp(-1 / e)`` before the first failure, ``e`` from 0 on:
    ``y = e log(d + exp(-1 / e))``, which at ``e = 0`` is -1 for the first
    failure and 0 for every other. (Those that were running at an earlier age
    are behind the offset.)"""

    @staticmethod
    def reached(d: _Array, low: _Array, high: _Array) -> tuple:
        return np.broadcast_to(d >= 0, (len(low), len(d))), None

    @staticmethod
    def ages(d: _Array, low: _Array, high: _Array) -> _Ages:
        def at(e: _Array) -> "tuple[_Array, ...]":
            e = e[:, None]
            q = 1.0 / np.maximum(e, 1e-300)
            v = np.exp(-q)
            others = np.where(d <= 0, 1.0, d)
            r = v / (others + v)
            y = np.log(others + v)
            # (the bounds of the two derivatives rise with e below a third)
            first = np.where(d == 0, 0.0, y)
            grow = np.where(d == 0, 0.0, np.where(v > 0, r * q, 0.0))
            bent = np.where(d == 0, 0.0, np.where(v > 0, r * q * q * q, 0.0))
            return (
                np.where(d == 0, -1.0, e * y),
                first,
                np.maximum(grow, 0.0),
                bent,
            )

        a, b = at(low), at(high)
        y1 = a[1], b[1] + b[2]
        return _Ages(_sorted(a[0], b[0]), y1, (np.zeros_like(b[3]), b[3]))

    @staticmethod
    def own(
        d: _Array, n: _Array, low: _Array, high: _Array
    ) -> "tuple[_Array, _Array, _Array, _Array]":
        """(Left out: they have no limit at 0.)"""
        nothing = np.zeros(len(low))
        return nothing, nothing, nothing, nothing


class _Rows(NamedTuple):
    law: _Law
    mirror: _Law
    d: _Array
    n: _Array
    #: 0 a failure, 1 a unit still running, -1 one found failed
    kind: _Array

    @property
    def failed(self) -> float:
        return float(np.sum(self.n[self.kind == 0]))

    def first(self, z: _Array) -> _Array:
        """The slope of each row's term in ``z``, which falls with it. (A
        running unit behind the offset has none, nor a second derivative: the
        callers leave it out.)"""
        k = self.kind
        out = np.empty_like(z)
        for kind, slope in (
            (0, self.law.rho),
            (1, lambda v: -self.mirror.hazard(-v)),
            (-1, self.law.hazard),
        ):
            out[:, k == kind] = slope(z[:, k == kind])
        return out

    def bend(self, low: _Array, high: _Array) -> "tuple[_Array, _Array]":
        """The least and the most of minus the second derivative."""
        k = self.kind
        least, most = np.empty_like(low), np.empty_like(low)
        a, b = low[:, k == 0], high[:, k == 0]
        least[:, k == 0], most[:, k == 0] = self.law.kappa(a, b)
        for kind, law, a, b in (
            (1, self.mirror, -high, -low),
            (-1, self.law, low, high),
        ):
            a, b = a[:, k == kind], b[:, k == kind]
            least[:, k == kind] = law.hazard(b) * law.excess(a)
            most[:, k == kind] = law.hazard(a) * law.excess(b)
        return least, most


def _times(
    a: "tuple[_Array, _Array]", b: "tuple[_Array, _Array]"
) -> "tuple[_Array, _Array]":
    all_ = np.stack([a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]])
    return all_.min(axis=0), all_.max(axis=0)


def _plus(*parts: "tuple[Any, Any]") -> "tuple[Any, Any]":
    return sum(p[0] for p in parts), sum(p[1] for p in parts)


def _by(c: _Array, a: "tuple[_Array, _Array]") -> "tuple[_Array, _Array]":
    """``c`` (one for each cell, or a number for each) times a range."""
    c = np.asarray(c)[:, None]
    return _sorted(c * a[0], c * a[1])


def _point(
    rows: _Rows, chart: Any, t: _Array, s: _Array, use: Any = None
) -> tuple:
    """At points ``t`` (a, b) and ``s``: the slopes of the log-likelihood in
    ``(a, b)`` and minus its second derivative; its slope in ``s`` and the
    mixed second derivatives; and the sizes of the slopes' terms. Of the rows
    that the offset is not past, or of ``use``."""
    if use is None:
        use = chart.reached(rows.d, s, s)[0]
    ages = chart.ages(rows.d, s, s)
    y, y1 = ages.y[0], ages.y1[0]
    a, b = t[:, :1], t[:, 1:]
    z = a + b * y
    G1 = np.where(use, rows.first(z), 0.0)
    K = np.where(use, rows.bend(z, z)[0], 0.0)
    n, R = rows.n, rows.failed
    b = b[:, 0]
    F = np.stack([G1 @ n, (G1 * y) @ n + R / b], axis=1)
    M = np.empty((len(s), 2, 2))
    M[:, 0, 0] = K @ n
    M[:, 0, 1] = M[:, 1, 0] = (K * y) @ n
    M[:, 1, 1] = (K * y * y) @ n + R / b**2
    own = chart.own(rows.d[rows.kind == 0], n[rows.kind == 0], s, s)
    slope = b * ((G1 * y1) @ n) + own[0]
    cross = np.stack(
        [-b * ((K * y1) @ n), (-(K * y * b[:, None]) * y1 + G1 * y1) @ n],
        axis=1,
    )
    size = np.stack(
        [
            np.abs(G1) @ n,
            np.abs(G1 * y) @ n + R / b,
            b * (np.abs(G1 * y1) @ n) + np.abs(own[0]),
        ],
        axis=1,
    )
    return F, M, slope, cross, size


def _solved(rows: _Rows, chart: Any, t: _Array, s: _Array) -> _Array:
    """The best ``(a, b)`` at each ``s``, by Newton's method from ``t``."""
    t = t.copy()
    use = chart.reached(rows.d, s, s)[0][:, rows.kind == 1]

    def value(t: _Array) -> _Array:
        y = chart.ages(rows.d, s, s).y[0]
        z = t[:, :1] + t[:, 1:] * y
        k = rows.kind
        out = rows.law.log_g(z[:, k == 0]) @ rows.n[k == 0]
        running = np.where(use, rows.mirror.log_G(-z[:, k == 1]), 0.0)
        out += running @ rows.n[k == 1]
        out += rows.law.log_G(z[:, k == -1]) @ rows.n[k == -1]
        return out + rows.failed * np.log(t[:, 1])

    f = value(t)
    for _ in range(60):
        F, M = _point(rows, chart, t, s)[:2]
        step = np.linalg.solve(M, F[..., None])[..., 0]
        gain = np.sum(step * F, axis=1)
        if np.all(~(gain > 1e-22)):
            break
        size = np.ones(len(s))
        for _ in range(40):
            to = t + size[:, None] * step
            g = np.where(
                to[:, 1] > 0, value(np.where(to > -np.inf, to, 0)), -np.inf
            )
            bad = ~(g >= f + 1e-4 * size * gain - 1e-13 * np.abs(f))
            if not np.any(bad):
                break
            size = np.where(bad, 0.5 * size, size)
        ok = ~bad
        t = np.where(ok[:, None], to, t)
        f = np.where(ok, g, f)
        if not np.any(ok):
            break
    return t


class _Found(NamedTuple):
    #: The slope of the profile on each cell and its second derivative
    slope: "tuple[_Array, _Array]"
    bend: "tuple[_Array, _Array]"
    ok: _Array


def _cells(
    rows: _Rows, chart: Any, low: _Array, high: _Array, t: _Array
) -> _Found:
    """The profile's slope and second derivative over each cell ``(low,
    high)``, with ``t`` its best ``(a, b)`` at the middle."""
    k = len(low)
    ok, out = np.zeros(k, bool), np.full((4, k), np.nan)
    todo, r = np.arange(k), np.full(k, _RADII[0])
    parts = _Middle(rows, chart, low, high, t)
    for turn in range(_PASSES):
        some, need = _within(rows, chart, parts, todo, r)
        now = need < r
        at = todo[now]
        ok[at], out[:, at] = True, some[:, now]
        # Nearer, where it is known to be, and further where it is not
        sharper = now & (need < 0.25 * r)
        if turn == _PASSES - 1:
            break
        settled = (some[0] > 0) | (some[1] < 0) | (some[2] > 0) | (some[3] < 0)
        sharper &= ~settled
        further = ~now & (r < _RADII[1])
        r = np.where(
            now, np.maximum(1.5 * need, 1e-12), np.minimum(4 * r, _RADII[1])
        )
        go = sharper | further
        todo, r = todo[go], r[go]
        if not todo.size:
            break
    return _Found((out[0], out[1]), (out[2], out[3]), ok)


class _Middle:
    """What :func:`_cells` works out once: the middles of the cells and the
    lines along which the best ``(a, b)`` is followed from them."""

    def __init__(
        self, rows: _Rows, chart: Any, low: _Array, high: _Array, t: _Array
    ) -> None:
        self.t, self.low, self.high = t, low, high
        self.half = 0.5 * (high - low)
        s = 0.5 * (low + high)
        F, M, slope, cross, size = _point(rows, chart, t, s)
        fine = np.all(np.isfinite(M), axis=(1, 2)) & (t[:, 1] > 0)
        M = np.where(fine[:, None, None], M, np.eye(2))
        try:
            L = np.linalg.cholesky(M)
        except np.linalg.LinAlgError:
            fine &= np.linalg.eigvalsh(M)[:, 0] > 0
            M = np.where(fine[:, None, None], M, np.eye(2))
            L = np.linalg.cholesky(M)
        #: One standard error in every direction
        self.S = np.linalg.inv(L).transpose(0, 2, 1)
        #: How the best (a, b) moves with s
        self.T = np.linalg.solve(M, cross[..., None])[..., 0]
        T, S = self.T, self.S
        self.fine = fine
        self.ahead, self.passed = chart.reached(rows.d, low, high)
        self.ages = chart.ages(rows.d, low, high)
        if self.passed is not None:
            # (what follows is of the others)
            F0 = F
            F, _, slope, _, size = _point(rows, chart, t, s, self.ahead)
        self.z = t[:, :1] + t[:, 1:] * chart.ages(rows.d, s, s).y[0]
        failed = rows.kind == 0
        self.own = chart.own(rows.d[failed], rows.n[failed], low, high)[2:]
        self.slope = slope + np.sum(T * F, axis=1)
        sizes = size[:, 2] + np.sum(np.abs(T) * size[:, :2], axis=1)
        self.lost = _ROUNDING * sizes
        if self.passed is not None:
            F = F0
        self.start = np.linalg.norm(np.einsum("kji,kj->ki", S, F), axis=1)
        self.start += _ROUNDING * np.einsum(
            "kji,kj->k", np.abs(S), size[:, :2]
        )


def _within(
    rows: _Rows, chart: Any, parts: _Middle, at: _Array, r: _Array
) -> "tuple[_Array, _Array]":
    """For the cells ``at``: the ranges of the profile's slope and of its
    second derivative, if the best ``(a, b)`` is within ``r`` standard errors
    of the line all along the cell; and how far from it it is at most, on that
    condition (infinite where that is not known)."""
    n, R = rows.n, rows.failed
    t, S, T = parts.t[at], parts.S[at], parts.T[at]
    half, middle = parts.half[at], parts.z[at]
    y, y1, y2 = (
        (v[0][at], v[1][at])
        for v in (parts.ages.y, parts.ages.y1, parts.ages.y2)
    )
    off = np.abs(T[:, 1]) * half + r * np.linalg.norm(S[:, 1], axis=1)
    b = t[:, 1] - off, t[:, 1] + off
    fine = parts.fine[at] & (b[0] > 0)
    b = np.where(fine, b[0], t[:, 1]), np.where(fine, b[1], t[:, 1])
    B = b[0][:, None], b[1][:, None]
    over = 1.0 / b[1] ** 2, 1.0 / b[0] ** 2
    # How z moves along the line, and twice
    along = _plus(_by(T[:, 1], y), _times(B, y1))
    z1 = along[0] + T[:, :1], along[1] + T[:, :1]
    z2 = _plus(_by(2.0 * T[:, 1], y1), _times(B, y2))
    # How it moves with a standard error either way
    U = []
    for i in range(2):
        ends = (S[:, :1, i] + S[:, 1:, i] * v for v in y)
        U.append(_sorted(*ends))
    reach = np.maximum(np.hypot(U[0][0], U[1][0]), np.hypot(U[0][1], U[1][1]))
    reach = np.maximum(
        reach,
        np.maximum(np.hypot(U[0][0], U[1][1]), np.hypot(U[0][1], U[1][0])),
    )
    far = half[:, None] * np.maximum(np.abs(z1[0]), np.abs(z1[1]))
    sizes = np.abs(t[:, :1]) + np.abs(t[:, 1:] * y[0])
    far = far + r[:, None] * reach + 1e-14 * sizes
    low, high = middle - far, middle + far
    ahead = parts.ahead[at]
    G1, K = (rows.first(high), rows.first(low)), rows.bend(low, high)
    # (for the rounding of each)
    G1 = G1[0] - 1e-12 * np.abs(G1[0]), G1[1] + 1e-12 * np.abs(G1[1])
    K = K[0] * (1.0 - 1e-9), K[1] * (1.0 + 1e-9)
    G1, K = (
        (np.where(ahead, v[0], 0.0), np.where(ahead, v[1], 0.0))
        for v in (G1, K)
    )
    late = _as_it_passes(rows, parts, at, r, b)
    # Minus the second derivative in (a, b), in standard errors
    curved = np.empty((2, len(at), 2, 2))
    for i in range(2):
        for j in range(i, 2):
            m = _times(K, _times(U[i], U[j]))
            own = R * S[:, 1, i] * S[:, 1, j]
            e = _sorted(own * over[0], own * over[1])
            for side in range(2):
                total = m[side] @ n + e[side]
                curved[side, :, i, j] = curved[side, :, j, i] = total
    # (a unit that the offset passes only adds to it: its term is concave)
    mid, wide = 0.5 * (curved[0] + curved[1]), 0.5 * (curved[1] - curved[0])
    fine &= np.all(np.isfinite(mid), axis=(1, 2))
    mid = np.where(fine[:, None, None], mid, 0.0)
    least = np.linalg.eigvalsh(mid)[:, 0] - np.linalg.norm(wide, axis=(1, 2))
    fine &= least > 0
    # The mixed one
    KZ = _times(K, z1)
    mixed = np.zeros(len(at))
    for i in range(2):
        p, q = _times(KZ, U[i]), _times(G1, _by(S[:, 1, i], y1))
        own = -R * T[:, 1] * S[:, 1, i]
        e = _sorted(own * over[0], own * over[1])
        sides = (q[0] - p[1]) @ n + e[0], (q[1] - p[0]) @ n + e[1]
        mixed += np.maximum(np.abs(sides[0]), np.abs(sides[1])) ** 2
    mixed = np.sqrt(mixed)
    start = parts.start[at]
    # And that along the line
    lowest = np.where((z1[0] < 0) & (z1[1] > 0), 0.0, 1.0)
    square = _sorted(z1[0] ** 2, z1[1] ** 2)
    p, q = _times(K, (square[0] * lowest, square[1])), _times(G1, z2)
    own = R * T[:, 1] ** 2
    bend = (
        (q[0] - p[1]) @ n - own * over[1] + parts.own[0][at],
        (q[1] - p[0]) @ n - own * over[0] + parts.own[1][at],
    )
    bend = bend[0], bend[1] + mixed**2 / least
    slope = parts.slope[at]
    err = parts.lost[at] + mixed * start / least
    most = np.maximum(np.abs(bend[0]), np.abs(bend[1]))
    need = (start + mixed * half) / least
    if late is not None:
        any_ = np.any(parts.passed.some[at], axis=1)
        need = need + np.where(any_, 2.0 * late.first / least, 0.0)
        # The slope at the middle of the line, and what ``need`` and half a
        # cell from there add
        own = parts.lost[at] + mixed * need + half * (most + mixed**2 / least)
        err = np.where(any_, own, err)
        # (there is no second derivative)
        bend = (
            np.where(any_, -1e300, bend[0]),
            np.where(any_, 1e300, bend[1]),
        )
        most = np.where(any_, 0.0, most)
    err = err + half * most
    lower, upper = slope - err, slope + err
    if late is not None:
        lower = lower - np.where(any_, late.along, 0.0)
        upper = upper + np.where(any_, late.along + late.rise, 0.0)
    some = np.stack([lower, upper, *bend])
    fine &= np.all(np.isfinite(some[[0, 2]]), axis=0)
    fine &= np.isfinite(upper) | (upper == np.inf)
    return some, np.where(fine, need, np.inf)


class _Late(NamedTuple):
    """The most that the running units that the offset passes on a cell can
    add: to the slopes in ``(a, b)``, in standard errors; and to the slope
    along the line, either way by its ``(a, b)``, and upwards by the
    offset."""

    first: _Array
    along: _Array
    rise: _Array


def _as_it_passes(
    rows: _Rows,
    parts: _Middle,
    at: _Array,
    r: _Array,
    b: "tuple[_Array, _Array]",
) -> "_Late | None":
    """Such a unit's term is ``log S(z)``, whose slope is ``-H(z)``. With ``w``
    the time to it and ``W`` the most that is, ``H`` is at most ``H(Z) (w / W)
    ** p``, ``Z`` the most that ``z`` is and ``p = k b`` for ``k = H' / H`` at
    ``Z``, as ``H' / H`` falls with ``z``. And ``(w / W) ** p`` times ``c + d
    |log w|`` is at most ``c + d (|log W| + 1 / (e p))``."""
    passed = parts.passed
    if passed is None or not np.any(passed.some[at]):
        return None
    some = passed.some[at]
    n = np.where(some, rows.n, 0.0)
    W = np.where(some, passed.w[at], 1.0)
    small, large = (np.where(some, v[at], 1.0) for v in passed.scale)
    speed = np.where(some, passed.speed[at], 0.0)
    t, S, T, half = parts.t[at], parts.S[at], parts.T[at], parts.half[at]
    off = np.abs(T[:, 0]) * half + r * np.linalg.norm(S[:, 0], axis=1)
    least, most = b[0][:, None], b[1][:, None]
    # (log W is at most 0)
    size = np.maximum(-np.log(W), 0.0)
    Z = (t[:, 0] + off)[:, None] - least * small * size
    H = np.where(some, rows.mirror.hazard(-Z), 0.0)
    p = np.where(some, rows.mirror.excess(-Z), 1.0) * least * small
    y = large * (size + 1.0 / (np.e * p))
    first = np.hypot(
        *(
            np.sum(n * H * (np.abs(S[:, :1, i]) + np.abs(S[:, 1:, i]) * y), 1)
            for i in range(2)
        )
    )
    along = np.abs(T[:, :1]) + np.abs(T[:, 1:]) * y
    # (w ** (p - 1) is at most W ** (p - 1) only for p of 1 or more)
    rise = np.where(some & (p < 1.0), np.inf, n * H * most * speed / W)
    return _Late(
        first,
        np.sum(n * H * along, axis=1),
        np.sum(rise, axis=1),
    )


#: The least and the most standard errors to look within
_RADII = 0.03, 1.0
_PASSES = 5


def _signs(found: _Found) -> _Array:
    """1 where the profile rises all over a cell, -1 where it falls, 2 and -2
    where its slope only rises or only falls, 0 where none is shown."""
    (a, b), (c, d) = found.slope, found.bend
    with np.errstate(all="ignore"):
        out = np.select([a > 0, b < 0, c > 0, d < 0], [1, -1, 2, -2], 0)
    return np.where(found.ok, out, 0)


def _covered(
    rows: _Rows, chart: Any, edges: _Array, start: _Array, budget: list
) -> "tuple[_Array, _Array, _Array, _Array] | None":
    """``(low, high, sign, best (a, b) at the middle)`` of cells that cover
    ``edges``, each with a sign (:func:`_signs`); ``None`` where the work
    runs out."""
    low, high = edges[:-1], edges[1:]
    t = start
    done: list = []
    turn = 0
    while low.size:
        # (a cell of few rows takes no less time than one of 100)
        budget[0] -= low.size * max(rows.d.size, 100)
        if budget[0] < 0:
            return None
        middle = 0.5 * (low + high)
        t = _solved(rows, chart, t, middle)
        found = _cells(rows, chart, low, high, t)
        sign = _signs(found)
        ok = sign != 0
        turn += 1
        if turn >= _HALVED and not np.all(ok):
            return None
        done.append((low[ok], high[ok], sign[ok], t[ok]))
        low, high, middle, t = low[~ok], high[~ok], middle[~ok], t[~ok]
        if np.any(high - low < 1e-6 * (1.0 + high)):
            return None
        low, high = np.r_[low, middle], np.r_[middle, high]
        t = np.r_[t, t]
    parts = [np.concatenate([one[i] for one in done]) for i in range(4)]
    order = np.argsort(parts[0])
    return tuple(part[order] for part in parts)  # type: ignore


def _path(rows: _Rows, chart: Any, s: _Array, t: _Array) -> _Array:
    """The best ``(a, b)`` at each of ``s``, each from the one before."""
    out = np.empty((len(s), 2))
    for i in range(len(s)):
        t = _solved(rows, chart, t[None], s[i : i + 1])[0]
        out[i] = t
    return out


#: The most times that a cell is halved
_HALVED = 14
#: The most rows times cells worked through
_WORK = 4_000_000


class _Data(NamedTuple):
    """The rows, with their ages measured from the first failure, ``first``,
    in units of ``unit``. ``shift`` is what a known hazard ratio adds to the
    ``a`` of an extreme value law."""

    rows: _Rows
    first: float
    unit: float
    shift: float
    #: The way from the family's parameters to ``a + b log(age)`` and back
    to: Callable
    back: Callable


def _read(dist: Any, data: Any, hr: float) -> "_Data | None":
    """The data, where the module's argument is for them."""
    family = family_of(dist)
    if family not in ("Weibull_", "LogNormal_", "LogLogistic_"):
        return None
    kinds = kinds_of_data(data, (-np.inf, np.inf))
    if not {"exact"} <= kinds <= {"exact", "right", "left"}:
        return None
    failed, running, by = (
        np.asarray(n, dtype=float) for n in (data.n_o, data.n_r, data.n_l)
    )
    ages = [data.x_o, data.x_r, data.x_l]
    counts, kind, shift = [failed, running, by], [0, 1, -1], 0.0
    if hr != 1 and family == "Weibull_":
        shift = float(np.log(hr))
    elif hr != 1:
        # A failure adds the hazard and hr times the log survival: as itself
        # and hr - 1 units still running
        if hr < 1 or by.size:
            return None
        ages.append(data.x_o)
        counts = [failed, hr * running, by, (hr - 1.0) * failed]
        kind.append(1)
    first = float(np.min(data.x_o))
    d = np.concatenate(ages) - first
    kinds_ = np.repeat(kind, [v.size for v in ages])
    unit = float(np.max(d))
    if not unit > 0 or np.any(d[kinds_ == -1] <= 0):
        return None
    # One failure age that explains every row, as those still running stopped
    # by it: a law can gather there, whatever the offset
    exact = kinds_ == 0
    if not np.any(d[exact] > 0) and not np.any(d[kinds_ == 1] > 0):
        return None
    name, _, to, back = _FAMILIES[family]
    law = _LAWS[name]
    rows = _Rows(
        law, _LAWS[law.mirror], d / unit, np.concatenate(counts), kinds_
    )
    return _Data(rows, first, unit, shift, to, back)


class _Turn(NamedTuple):
    """A stretch of offsets on which the profile turns once."""

    chart: Any
    low: float
    high: float
    #: The best ``(a, b)`` at its middle
    t: _Array
    peak: bool


def _cover(rows: _Rows) -> "tuple[list[_Turn], int] | None":
    """Every place where the profile turns, from the furthest offset to the
    first failure, and 1 where it rises as the offset comes in from minus
    infinity, or -1; ``None`` where that is not settled."""
    exact = rows.kind == 0
    R = rows.failed
    n1 = float(np.sum(rows.n[exact & (rows.d == 0)]))
    budget = [_WORK]
    # Far out, to an offset one unit before the first failure
    s = np.linspace(0.0, 1.0, 9)
    ages, n = rows.d[exact], rows.n[exact]
    mean = float(np.average(ages, weights=n))
    sd = float(np.sqrt(np.average((ages - mean) ** 2, weights=n)))
    if not sd > 0:
        # (one failure age: only a start, from every row)
        mean, sd = float(np.mean(rows.d)), float(np.std(rows.d))
    path = _path(
        rows, _Far, 0.5 * (s[1:] + s[:-1]), np.array([-mean / sd, 1.0 / sd])
    )
    far = _covered(rows, _Far, s, path, budget)
    if far is None:
        return None
    # (log(1 + d) is log(d + exp(0)): the two charts are the same there)
    t = _path(rows, _Far, np.array([1.0]), path[-1])[0]
    q = [0.0]
    for _ in range(12):
        most = max(1.5 * q[-1], 1.5 * R / n1, 6.0, q[-1] + 4.0)
        while q[-1] < most:
            q.append(q[-1] + max(0.25, 0.08 * q[-1]))
        if _corner_rises(rows, R, n1, q[-1]):
            break
    else:
        return None
    at = np.array(q)
    path = _path(rows, _Near, 0.5 * (at[1:] + at[:-1]), t)
    near = _covered(rows, _Near, at, path, budget)
    if near is None:
        return None
    found = _turns(rows, _Far, far), _turns(rows, _Near, near)
    if found[0] is None or found[1] is None:
        return None
    return found[0][0] + found[1][0], found[0][1]


def _turns(
    rows: _Rows, chart: Any, cells: tuple
) -> "tuple[list[_Turn], int] | None":
    """The turns on ``cells`` (:func:`_covered`) of a chart, and the sign of
    the slope at its start."""
    low, high, sign, t = cells
    at = np.append(low, high[-1])
    where = _solved(rows, chart, np.r_[t, t[-1:]], at)
    ends = _signs(_cells(rows, chart, at, at, where))
    # (beside a cell on which the slope has a sign, so it has at its end)
    known = np.abs(sign) == 1
    ends[:-1][known] = sign[known]
    ends[1:][known] = sign[known]
    if np.any(np.abs(ends) != 1):
        return None
    turned = np.flatnonzero(ends[1:] != ends[:-1])
    # (between two different signs the slope passes 0, and only once where it
    # only falls, or only rises; between two that are the same it does not)
    return [
        _Turn(chart, float(low[i]), float(high[i]), t[i], bool(ends[i] > 0))
        for i in turned
    ], int(ends[0])


def _corner_rises(rows: _Rows, R: float, n1: float, q: float) -> bool:
    """Whether the profile rises all the way from the offset ``exp(-q)``
    before the first failure to it."""
    others = np.abs(rows.d[rows.d != 0])
    e = 1.0 / q
    if q < 4.0 or np.exp(-q) > 1e-3 * np.min(others):
        return False
    low, high = np.array([0.0]), np.array([e])
    t = _solved(rows, _Corner, np.array([[0.0, 1.0]]), 0.5 * high)
    found = _cells(rows, _Corner, low, high, t)
    if not found.ok[0]:
        return False
    return bool(e * R - n1 + e * e * max(float(found.slope[1][0]), 0.0) < 0)


class Verdict(NamedTuple):
    """What :func:`highest_peak` found."""

    #: How many peaks the likelihood has away from the first failure
    peaks: int
    #: Whether the likelihood rises as the offset comes in from minus
    #: infinity: some member is then above the family's limit there
    rises_from_the_limit: bool
    #: The offset and the parameters of the highest peak, if there is one
    gamma: "float | None" = None
    params: "npt.NDArray | None" = None
    log_likelihood: "float | None" = None
    #: The most that the given fit is below the highest peak, in
    #: log-likelihood; ``None`` where it is not known to be next to it
    short_by: "float | None" = None


def _at_the_top(rows: _Rows, turn: _Turn) -> "tuple[float, _Array]":
    """Where on a peak's stretch the slope is 0, and the best ``(a, b)``."""
    low, high, t = turn.low, turn.high, turn.t[None]
    s = 0.5 * (low + high)
    for _ in range(60):
        at = np.array([s])
        t = _solved(rows, turn.chart, t, at)
        F, M, slope, cross, _ = _point(rows, turn.chart, t, at)
        if slope[0] > 0:
            low = s
        else:
            high = s
        s = 0.5 * (low + high)
        if high - low <= 1e-15 * (1.0 + abs(high)):
            break
    return s, _solved(rows, turn.chart, t, np.array([s]))[0]


def _height(rows: _Rows, chart: Any, s: float, t: _Array) -> float:
    """The log-likelihood at a point of a chart (ages in ``rows``'s unit)."""
    at = np.array([s])
    y = chart.ages(rows.d, at, at).y[0][0]
    z, k, n = t[0] + t[1] * y, rows.kind, rows.n
    use = chart.reached(rows.d, at, at)[0][0]
    out = rows.failed * float(np.log(t[1]))
    out += float(rows.law.log_g(z[k == 0]) @ n[k == 0])
    now = (k == 1) & use
    out += float(rows.mirror.log_G(-z[now]) @ n[now])
    out += float(rows.law.log_G(z[k == -1]) @ n[k == -1])
    d, n = rows.d[k == 0], n[k == 0]
    if chart is _Far:
        # (b here is the shape over s, and the density over the age 1 + s d)
        return out - float(np.log1p(s * d) @ n)
    return out - float(y[k == 0] @ n)


def highest_peak(
    dist: Any,
    data: Any,
    fitted: "tuple[float, npt.ArrayLike] | None" = None,
    hr: float = 1.0,
) -> "Verdict | None":
    """The peaks of the likelihood of ``dist`` with an offset on ``data``, all
    parameters free, and how far below the highest of them the ``fitted``
    offset and parameters can be; ``None`` where that is not settled, or the
    data are not among those of the module.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters.offset_profile import (
    ...     highest_peak,
    ... )
    >>> data = SurpyvalData([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 35])
    >>> found = highest_peak(Weibull, data)
    >>> found.peaks, round(found.gamma, 3), found.params.round(3).tolist()
    (1, 10.539, [12.76, 1.807])
    >>> data = SurpyvalData([12, 12.1, 12.3, 12.8, 14, 16, 20, 31])
    >>> highest_peak(Weibull, data).peaks
    0
    """
    known = _read(dist, data, hr)
    if known is None:
        return None
    rows = known.rows
    with np.errstate(all="ignore"):
        try:
            covered = _cover(rows)
        except np.linalg.LinAlgError:
            return None
        if covered is None:
            return None
        turns, starts = covered
        tops = [
            (turn, *_at_the_top(rows, turn)) for turn in turns if turn.peak
        ]
        if not tops:
            return Verdict(0, starts > 0)
        heights = [_height(rows, one[0].chart, *one[1:]) for one in tops]
        order = np.argsort(heights)[::-1]
        turn, s, t = tops[order[0]]
        gap, a, b = _from_chart(turn.chart, s, t)
        # In the data's own unit
        gamma = known.first - known.unit * gap
        params = known.back(a - b * np.log(known.unit) - known.shift, b)
        top = heights[order[0]] - rows.failed * float(np.log(known.unit))
        short = None
        if fitted is not None:
            short = _short_by(known, turn, fitted)
            # (a second one as high is no lower for rounding)
            size = 1e-12 * float(np.sum(rows.n)) + 1e-12 * abs(top)
            if short is not None and len(order) > 1:
                if heights[order[1]] > heights[order[0]] - size:
                    short = None
    return Verdict(
        len(tops),
        starts > 0,
        float(gamma),
        np.array(params),
        float(top) + _constant(known, hr),
        short,
    )


def _constant(known: _Data, hr: float) -> float:
    """What the rows leave out of the log-likelihood."""
    if hr == 1 or known.shift:
        return 0.0
    return known.rows.failed * float(np.log(hr))


def _from_chart(
    chart: Any, s: float, t: _Array
) -> "tuple[float, float, float]":
    """The offset's distance from the first failure and ``a`` and ``b`` of
    ``a + b log(age)``, from a point of a chart."""
    if chart is _Far:
        # (a + b log(1 + s d) / s, and log(1 + s d) = log(age) + log(s))
        shape = float(t[1]) / s
        return 1.0 / s, float(t[0]) + shape * float(np.log(s)), shape
    return float(np.exp(-s)), float(t[0]), float(t[1])


def _short_by(
    known: _Data, turn: _Turn, fitted: "tuple[float, npt.ArrayLike]"
) -> "float | None":
    """The most that the fit is below the peak on the stretch ``turn``, where
    it is on it: by the slope of the profile there and the least that the
    profile curves, and by how far its ``(a, b)`` is from the best."""
    gamma, params = fitted
    gap = (known.first - float(gamma)) / known.unit
    if not gap > 0:
        return None
    a, b = known.to(*(float(v) for v in np.asarray(params, dtype=float)))
    a = a + b * float(np.log(known.unit)) + known.shift
    if turn.chart is _Far:
        s = 1.0 / gap
        t = np.array([[a - b * np.log(s), b * s]])
    else:
        s, t = -float(np.log(gap)), np.array([[a, b]])
    # (the stretch, and the fit where it is a little to its side)
    low, high = min(turn.low, s), max(turn.high, s)
    rows, chart = known.rows, turn.chart
    if high - low > 3.0 * (turn.high - turn.low):
        return None
    middle = np.array([0.5 * (low + high)])
    all_ = _cells(
        rows,
        chart,
        np.array([low]),
        np.array([high]),
        _solved(rows, chart, turn.t[None], middle),
    )
    at = np.array([s])
    parts = _Middle(rows, chart, at, at, t)
    some, need = _within(
        rows, chart, parts, np.array([0]), np.array([_RADII[0]])
    )
    if not (all_.ok[0] and all_.bend[1][0] < 0 and need[0] < _RADII[0]):
        return None
    slope = float(np.max(np.abs(some[:2, 0])))
    along = 0.5 * slope**2 / -float(all_.bend[1][0])
    # (need is the slope over the least curvature)
    across = 0.5 * float(parts.start[0] * need[0])
    return along + across
