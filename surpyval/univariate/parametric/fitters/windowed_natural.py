r"""Proof that a Gamma, Beta or InverseGaussian fit to units seen through
windows is the maximum of its likelihood: a ceiling over every member.

It takes some five times as long as a fit, so no fit runs it: it is there to
be asked (:func:`check_natural`).

The setting
-----------
With ``y`` the log of the age (for a Beta its logit) all three have the log
density

.. math:: \psi(y) = u P(y) - v N(y) + w(y), \qquad u, v > 0,

with ``P`` and ``N`` rising in ``y``: a Gamma's ``u`` is its shape, ``v`` its
rate, ``P = y`` and ``N = e^y``; a Beta's are its two shapes, with ``P = log
x`` and ``N = -log(1 - x)``; and an InverseGaussian has ``u = lam / 2``, ``v =
lam / (2 mu^2)``, ``P = -e^(-y)``, ``N = e^y`` and ``w = -y / 2``. The other
two have no ``w``. A row's share is ``A(range) - A(window)``, ``A(S)`` being
the log of the integral of ``e^psi`` over ``S``; a failure at a known age has
``psi`` there in the place of the first.

1. Triangles
------------
``A`` is convex in ``(u, v)``, as the log of any sum of exponentials of linear
functions is. On a triangle ``A(range)`` is therefore at most the plane
through its values at the corners, and ``A(window)`` at least its tangent
plane at the centre. The height of that at a corner is at least ``A`` at the
centre plus what ``A`` falls by from there to a point a little to the other
side, times the ratio of the distances: a convex function is steeper farther
on. The difference of the two planes is a plane, so the sum over the rows is
highest at a corner. A range counts as 0 where that is lower. The units
without a window that were found failed by some age, or still running at one,
have together at most their best split of the failures between the two, and
what fails in both. Triangles whose ceiling is not under what is asked are
halved. All of it holds on the edges ``u = 0`` and ``v = 0``, where the
family's limits are: ``A`` is finite there but over a stretch without an end
on the side that the mass runs off to, and such a range counts as 0.

2. Beyond the triangles
-----------------------
A larger ``u`` moves every failure later and a larger ``v`` earlier, inside
any window (the likelihood ratios are monotone).

- ``v >= V``, ``u <= U``. A range that starts at ``p``, after its window, has
  at most the chance to fail after ``p`` in the window, which is greatest at
  ``(U, V)``. So is a failure's density over its window up to it.
- ``u >= U``. Let ``c = v / u``, so that ``psi = u (P - c N) + w``. That
  bracket has one highest point, the mode ``m`` (but for ``w``), which falls
  with ``c``. Take the modes in a stretch ``[m1, m2]`` and a row above it
  (below it is the mirror image). Of the stretch from ``m2``, or its window's
  start, up to the end of its range the row has a share that falls with
  ``u``, and as the mode moves away: ``P - c N`` falls along that stretch, by
  ever more. So its value at ``U`` and ``m2`` bounds it. Another bound falls
  with ``u`` at a known rate: with ``a`` half-way to the range and ``d`` what
  ``P - c N`` falls by from ``a`` to it, at most ``log(J / k) - u d``, ``J``
  being the integral of ``e^(psi - psi(p))`` over the range (1 for a failure)
  at ``U`` and ``k`` that of ``e^w`` over the first half. Where the mode may
  be at a failure, that has room for a stretch of ``1 / sqrt(u C)`` towards
  it on which the density falls by ``e^(1/2)`` at most, ``C`` bounding the
  second derivative of ``P - c N`` there, so its share grows as half the log
  of ``u``. A failure at the very end of its window has at most the log of
  the steepest rise there, ``u P' + 1/2``. The ``u d`` have to be more than
  what grows.

3. Ranges that only touch at one age
------------------------------------
They have at most their best split, ``k log(k / n)`` summed over the two
sides, and what their windows lack: the mass before the nearest age below and
after the nearest above, which falls with ``u`` as in section 2.

4. There is a maximum
---------------------
As ``u`` grows some row loses without end unless one age explains them all
(``_truncated_maximum`` refuses those) or they touch, and the edges ``u = 0``
and ``v = 0`` are gone over again, alone, with the fit itself as the level.
The corner of the two has, besides, any split of the units without a window
for the Gamma and the Beta.

The integrals are differences of the incomplete gamma, beta and normal
functions where those keep their digits, and else by Gauss-Legendre quadrature
from the highest point of the stretch outwards, on pieces that grow with the
distance. They are taken to be right to 1e-11 (:data:`_QUADRATURE`; the tests
compare them with 30 digits).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.own_law import known_class

from ._truncated_maximum import (
    Rows,
    _shared_age,
    _shares,
    settled,
    truncated_rows,
    windows_prove_none,
)
from .windowed_proof import (
    _ROUNDING,
    WITHIN,
    NotBelow,
    Verdict,
    _doubling,
    spend,
)

Array = npt.NDArray

#: How far off the log of an integral may be, beside the last digits of its
#: terms.
_QUADRATURE = 1e-11
_AT, _WEIGHT = np.polynomial.legendre.leggauss(16)
_AT, _WEIGHT = (_AT + 1.0) / 2.0, _WEIGHT / 2.0
#: The pieces on either side of the highest point, and how far down (in logs)
#: they go: what is beyond is below ``e^-46`` of the rest, times its length.
_PIECES, _DOWN = 20, 46.0


class _Family(NamedTuple):
    """One of the three: its name, whether ``N`` is as ``e^y`` and ``P`` as
    ``y`` (a Gamma), and whether the mass runs off as ``v`` falls to 0."""

    name: str
    runs_off: bool

    def positive(self, y: Array) -> Array:
        """``P(y)``."""
        if self.name == "Gamma_":
            return y
        if self.name == "Beta_":
            return -np.logaddexp(0.0, -y)
        return -np.exp(-y)

    def negative(self, y: Array) -> Array:
        """``N(y)``."""
        return np.logaddexp(0.0, y) if self.name == "Beta_" else np.exp(y)

    def other(self, y: Array) -> Array:
        """``w(y)``."""
        return -y / 2.0 if self.name == "InverseGaussian_" else 0.0 * y

    def mode(self, u: Array, v: Array) -> Array:
        """Where ``psi`` is highest."""
        if self.name == "InverseGaussian_":
            return np.log(4.0 * u / (1.0 + np.sqrt(1.0 + 16.0 * u * v)))
        # (level with both at 0)
        level = (u == 0) & (v == 0)
        return np.where(level, 0.0, np.log(u) - np.log(v))

    def ratio(self, m: Array) -> Array:
        """The ``c`` at which ``P - c N`` is highest at ``m``."""
        if self.name == "InverseGaussian_":
            return np.exp(-2.0 * m)
        return np.exp(-m)

    def fall(self, u: Array, v: Array, y: Array, t: Array) -> Array:
        """``psi(y) - psi(y + t)``."""
        up, down = np.expm1(t), np.expm1(-t)
        if self.name == "Gamma_":
            return v * np.exp(y) * up - u * t
        if self.name == "Beta_":
            x = np.exp(-np.logaddexp(0.0, -y))
            rest = np.exp(-np.logaddexp(0.0, y))
            near = np.abs(t) < 30.0
            first = np.where(
                near,
                np.log1p(rest * down),
                np.logaddexp(0.0, -y - t) - np.logaddexp(0.0, -y),
            )
            second = np.where(
                near,
                np.log1p(x * up),
                np.logaddexp(0.0, y + t) - np.logaddexp(0.0, y),
            )
            return u * first + v * second
        return u * np.exp(-y) * down + v * np.exp(y) * up + t / 2.0

    def steepest(self, y: Array) -> Array:
        """``P'(y)``, the most that ``P - c N`` rises by."""
        if self.name == "InverseGaussian_":
            return np.exp(-y)
        return np.ones_like(y)

    def bend(self, m: Array) -> Array:
        """The most of ``-(P - c N)''`` within a half of a mode at ``m`` or
        later."""
        if self.name == "InverseGaussian_":
            return 2.0 * np.exp(0.5 - m)
        return np.full_like(m, np.exp(0.5))


FAMILIES = {
    "Gamma_": _Family("Gamma_", True),
    "Beta_": _Family("Beta_", True),
    "InverseGaussian_": _Family("InverseGaussian_", False),
}


def _one_side(
    f: _Family, u: Array, v: Array, y: Array, length: Array, sign: float
) -> Array:
    """The integral of ``exp(psi - psi(y))`` from ``y``, where ``psi`` is
    highest, over ``length`` to one side; infinite where it is."""
    # How far it is worth going: by halving the log of the distance
    low, high = np.full(y.shape, -45.0), np.full(y.shape, 45.0)
    for _ in range(14):
        middle = (low + high) / 2.0
        deep = ~(f.fall(u, v, y, sign * np.exp(middle)) < _DOWN)
        low, high = np.where(deep, low, middle), np.where(deep, middle, high)
    far = np.where(high > 44.0, np.inf, np.exp(high))
    end = np.minimum(length, far)
    endless = np.isinf(end)
    end = np.where(endless, 1.0, end)
    # Pieces that grow away from y, the first no longer than 1
    power = np.maximum(1.0, np.log(np.maximum(end, 1.0)) / np.log(_PIECES))
    at = np.arange(_PIECES + 1) / _PIECES
    ends = end[..., None] * at ** power[..., None]
    wide = np.diff(ends, axis=-1)
    points = ends[..., :-1, None] + wide[..., None] * _AT
    height = np.exp(
        -f.fall(
            u[..., None, None],
            v[..., None, None],
            y[..., None, None],
            sign * points,
        )
    )
    total = np.sum((height @ _WEIGHT) * wide, axis=-1)
    return np.where(endless, np.inf, total)


#: How much of the larger of two probabilities their difference has to be for
#: it to be taken: it then keeps all but two digits.
_KEPT = 1e-2


def _shares_beside(
    f: _Family, u: Array, v: Array, y: Array
) -> "tuple[Array, Array, Array]":
    """The probabilities before and after ``y`` where ``u`` and ``v`` are
    above 0, and the log of the integral of ``e^psi`` over the whole line."""
    if f.name == "Gamma_":
        x = v * np.exp(y)
        whole = special.gammaln(u) - u * np.log(v)
        return special.gammainc(u, x), special.gammaincc(u, x), whole
    if f.name == "Beta_":
        x, rest = special.expit(y), special.expit(-y)
        before = special.betainc(u, v, x)
        after = special.betainc(v, u, rest)
        return before, after, special.betaln(u, v)
    up, down = np.sqrt(2.0 * v) * np.exp(y / 2.0), np.sqrt(2.0 * u)
    down = down * np.exp(-y / 2.0)
    z, other = up - down, up + down
    # (both terms of the second kind have the density of z in them)
    second = np.exp(-0.5 * z * z) * special.erfcx(other / np.sqrt(2.0)) / 2.0
    before = special.ndtr(z) + second
    after = special.ndtr(-z) - second
    after = np.where(after > 0.1 * special.ndtr(-z), after, np.nan)
    ends = np.isinf(y)
    before = np.where(ends, np.where(y > 0, 1.0, 0.0), before)
    after = np.where(ends, np.where(y > 0, 0.0, 1.0), after)
    whole = 0.5 * np.log(np.pi / u) - 2.0 * np.sqrt(u * v)
    return before, after, whole


def log_mass(f: _Family, u: Array, v: Array, a: Array, b: Array) -> Array:
    """``A``: the log of the integral of ``e^psi`` from ``a`` to ``b``,
    infinite where that is."""
    u, v, a, b = np.broadcast_arrays(u, v, a, b)
    with np.errstate(all="ignore"):
        before, after, whole = _shares_beside(f, u, v, a)
        before_b, after_b, _ = _shares_beside(f, u, v, b)
        m = f.mode(u, v)
        inside = np.where(
            m <= a,
            after - after_b,
            np.where(m >= b, before_b - before, 1.0 - before - after_b),
        )
        larger = np.where(m <= a, after, np.where(m >= b, before_b, 1.0))
        out = np.asarray(whole + np.log(inside))
        good = (inside > _KEPT * larger) & (larger > 1e-280)
        good &= (u > 0) & (v > 0) & np.isfinite(out)
        rest = np.asarray(~good)
        if rest.any():
            out[rest] = _by_quadrature(f, u[rest], v[rest], a[rest], b[rest])
    return out


#: An integral by quadrature is as much work as this many entries.
_A_QUADRATURE = 17


def _by_quadrature(
    f: _Family, u: Array, v: Array, a: Array, b: Array
) -> Array:
    spend(_A_QUADRATURE * u.size)
    top = np.clip(f.mode(u, v), a, b)
    lost = ~np.isfinite(top)
    at = np.where(lost, 0.0, top)
    left = _one_side(f, u, v, at, at - a, -1.0)
    right = _one_side(f, u, v, at, b - at, 1.0)
    height = u * f.positive(at) - v * f.negative(at) + f.other(at)
    return np.where(lost, np.inf, height + np.log(left + right))


class _Units(NamedTuple):
    """The rows on ``y``: from ``p`` to ``q`` in the window from ``l`` to
    ``r``, or at ``p`` where they are ``exact``."""

    p: Array
    q: Array
    l: Array  # noqa: E741
    r: Array
    n: Array
    exact: Array


def _units(f: _Family, rows: Rows) -> "tuple[_Units, float]":
    """``rows`` on ``y``, those alike put together, and the age that is at
    ``y = 0`` (1 for a Beta)."""
    ends = np.concatenate(rows[:4])
    ends = ends[np.isfinite(ends)]
    unit = 1.0 if f.name == "Beta_" else float(np.max(ends))

    def on_y(x: Array) -> Array:
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.log(x / unit)
            if f.name == "Beta_":
                y = y - np.log1p(-x)
        return np.where(np.isinf(x), x, y)

    table = np.column_stack([*(on_y(v) for v in rows[:4]), rows.exact])
    table, which = np.unique(table, axis=0, return_inverse=True)
    n = np.bincount(np.ravel(which), weights=rows.n)
    p, q, l, r, exact = table.T  # noqa: E741
    return _Units(p, q, l, r, n, exact > 0), unit


#: How far to the other side of a triangle's centre ``A`` is looked at, as a
#: share of the distance to the corner.
_ASIDE = 0.1


class _Look:
    """The bounds of section 1 and 2 for one family on one set of rows."""

    def __init__(self, f: _Family, u: _Units) -> None:
        self.f, self.u = f, u
        # The units without a window that were found failed by some age, or
        # still running at one: no split does better than theirs, but for
        # what fails between the two ages (a row of its own, of no units)
        free = np.isinf(u.l) & np.isinf(u.r) & ~u.exact
        self.before, self.after = free & np.isinf(u.p), free & np.isinf(u.q)
        self.split, self.between = 0.0, False
        counts = [float(np.sum(u.n[v])) for v in (self.before, self.after)]
        if min(counts) > 0:
            self.split = _shares(*counts)
            first = np.min(u.p[self.after])
            last = np.max(u.q[self.before])
            self.between = bool(first < last)
            if self.between:
                more = (first, last, -np.inf, np.inf, 0.0, False)
                u = _Units(*(np.append(v, w) for v, w in zip(u, more)))
                self.u = u
                self.before = np.append(self.before, False)
                self.after = np.append(self.after, False)
        ages = np.concatenate(u[:4])
        ages = ages[np.isfinite(ages)]
        self.some = [(np.min(ages), np.max(ages))]
        windows = np.unique(np.column_stack([u.l, u.r]), axis=0)
        for k in {0, len(windows) // 2, len(windows) - 1}:
            self.some.append((windows[k, 0], windows[k, 1]))

    def at(self, u: Array, v: Array) -> "tuple[Array, Array]":
        """``A(range)`` (``psi`` at a failure) and ``A(window)``."""
        U, f = self.u, self.f
        at = np.where(U.exact, U.p, 0.0)
        psi = u * f.positive(at) - v * f.negative(at) + f.other(at)
        part = np.empty(np.broadcast_shapes(u.shape, U.p.shape))
        e = U.exact
        part[..., e] = psi[..., e]
        if (~e).any():
            part[..., ~e] = log_mass(f, u, v, U.p[~e], U.q[~e])
        return part, log_mass(f, u, v, U.l, U.r)

    def value(self, u: float, v: float) -> "tuple[float, float]":
        """The log-likelihood of a member, and how far off it may be."""
        part, whole = self.at(np.array([[u]]), np.array([[v]]))
        return float((part - whole)[0] @ self.u.n), self.off(part, whole)[0]

    def off(self, part: Array, whole: Array) -> Array:
        sizes = np.where(np.isfinite(part), np.abs(part), 0.0) + np.abs(whole)
        return (_QUADRATURE + _ROUNDING * (1.0 + sizes)) @ self.u.n

    def ceilings(self, corners: Array) -> "tuple[Array, Array]":
        """The ceilings of triangles, or of stretches of a line, by their
        ``corners`` (``(k, 3, 2)``, or ``(k, 2, 2)``), and the log-likelihood
        at their centres."""
        U = self.u
        centre = corners.mean(axis=1)
        u, v = centre[:, 0, None], centre[:, 1, None]
        part, whole = self.at(u, v)
        rows = []
        for i in range(corners.shape[1]):
            to = corners[:, i] - centre
            back = centre - _ASIDE * to
            there = log_mass(
                self.f, back[:, 0, None], back[:, 1, None], U.l, U.r
            )
            # A(window) at the corner is this or more
            least = whole + (whole - there) / _ASIDE
            at = corners[:, i, 0, None], corners[:, i, 1, None]
            rows.append(self.range_at(*at) - least)
        row = np.stack(rows)
        unknown = np.isnan(row).any(axis=0)
        flat = ~U.exact & (unknown | ~(np.mean(row, axis=0) < 0))
        kept = np.where(flat, 0.0, row)
        top = np.max(kept @ U.n, axis=0)
        if self.split < 0:
            n = np.where(self.before | self.after, U.n, 0.0)
            both = np.full(len(top), self.split)
            if self.between:
                share = np.minimum(np.max(row[:, :, -1], axis=0), 0.0)
                share = np.where(np.isnan(share), 0.0, share)
                both += np.sum(n) * np.log1p(np.exp(share))
            top = np.minimum(top, np.max(kept @ (U.n - n), axis=0) + both)
        off = self.off(part, whole)
        top = np.where(np.isnan(top), np.inf, top) + 3.0 / _ASIDE * off
        value = np.where(np.isfinite(part), part - whole, -np.inf) @ U.n
        return top, value - off

    def bends(self, start: Array, end: Array) -> Array:
        """How far ``A`` over the ages, and over a few of the windows, is from
        a line between two points. It only says which side to halve."""
        middle = (start + end) / 2.0
        total = np.zeros(len(start))
        for a, b in self.some:
            ends = [
                log_mass(self.f, w[:, 0], w[:, 1], a, b)
                for w in (start, middle, end)
            ]
            gap = ends[0] + ends[2] - 2.0 * ends[1]
            total += np.where(np.isfinite(gap), gap, 0.0)
        return total

    def range_at(self, u: Array, v: Array) -> Array:
        U, f, e = self.u, self.f, self.u.exact
        at = np.where(e, U.p, 0.0)
        psi = u * f.positive(at) - v * f.negative(at) + f.other(at)
        out = np.empty(np.broadcast_shapes(u.shape, U.p.shape))
        out[..., e] = psi[..., e]
        if (~e).any():
            out[..., ~e] = log_mass(f, u, v, U.p[~e], U.q[~e])
        return out

    def early(self, u: float, v: float) -> float:
        """A ceiling where the first is at most ``u`` and the second at least
        ``v``."""
        f, late = self.f, self.u.p > self.u.l
        # (nothing is known of a failure at the start of its window)
        if (self.u.exact & ~late).any():
            return np.inf
        U = _Units(*(w[late] for w in self.u))
        first, second = np.array(u), np.array(v)
        up_to = log_mass(f, first, second, U.l, U.p)
        after = log_mass(f, first, second, U.p, U.r)
        psi = u * f.positive(U.p) - v * f.negative(U.p) + f.other(U.p)
        row = np.where(
            U.exact, psi - up_to, after - np.logaddexp(up_to, after)
        )
        sizes = 1.0 + np.abs(row) + np.abs(psi) + np.abs(up_to)
        return float((row + _QUADRATURE + _ROUNDING * sizes) @ U.n)

    def late(self, u: float, modes: Array) -> Array:
        """A ceiling where the first is at least ``u``, for each stretch of
        ``modes``."""
        m1, m2 = modes[:, 0, None], modes[:, 1, None]
        U = self.u
        shape = np.broadcast_shapes(m1.shape, U.p.shape)
        # (every bound: value, how it grows, how it falls; and without the
        # first, which has no rate)
        best, sure = np.zeros(shape), np.zeros(shape)
        grows, sinks = np.zeros(shape), np.zeros(shape)
        for sign, near, close, open_ in (
            (1.0, m2, U.p, U.l),
            (-1.0, m1, U.q, U.r),
        ):
            on = (sign * (close - near) > 0) & (sign * (close - open_) > 0)
            on &= np.isfinite(close) & np.isfinite(near)
            if not on.any():
                continue
            n_ = np.broadcast_to(near, shape)[on]
            c_ = np.broadcast_to(close, shape)[on]
            o_ = np.broadcast_to(open_, shape)[on]
            far = np.broadcast_to(U.q if sign > 0 else U.p, shape)[on]
            e = np.broadcast_to(U.exact, shape)[on]
            both = self._apart(u, sign, n_, c_, o_, far, e)
            best[on], sure[on], sinks[on] = both
        # A failure that the mode may be at, or that has no room towards it
        above, below = U.p > m2, U.q < m1
        held = U.exact & ~(above & (U.p > U.l)) & ~(below & (U.q < U.r))
        room = np.minimum(U.p - U.l, U.r - U.q)
        own = room == 0
        room = np.where(own, np.maximum(U.p - U.l, U.r - U.q), room)
        near = np.where(np.isfinite(m1), m1, np.min(U.p[np.isfinite(U.p)]))
        near = np.maximum(near, np.min(np.where(U.exact, U.p, np.inf)) - 0.5)
        C = self.f.bend(near)
        # (w falls or rises by a quarter over the stretch)
        at_mode = 0.75 + np.log(
            np.maximum(np.maximum(1.0 / room, np.sqrt(u * C)), 2.0)
        )
        at = np.where(U.exact, U.p, 0.0)
        rate = u * self.f.steepest(at) + 0.5
        length = np.where(np.isfinite(U.l), U.p - U.l, np.inf)
        at_end = np.log(rate) - np.log(-np.expm1(-rate * length))
        at_end = np.where(U.q == U.r, at_end, np.inf)
        level = np.where(own, np.maximum(at_mode, at_end), at_mode)
        best, sure = (np.where(held, level, w) for w in (best, sure))
        grows = np.where(held, np.where(own, 1.0, 0.5), 0.0)
        growth = grows @ U.n
        with_rate = np.where(growth <= u * (sinks @ U.n), sure @ U.n, np.inf)
        top = np.where(growth > 0, with_rate, best @ U.n)
        top = np.where(np.isnan(top), np.inf, top)
        size = (1.0 + np.minimum(np.abs(sure), 1e9)) @ U.n
        return (
            top + 10.0 * _QUADRATURE * float(np.sum(U.n)) + (_ROUNDING * size)
        )

    def _apart(
        self,
        u: float,
        sign: float,
        near: Array,
        close: Array,
        open_: Array,
        far: Array,
        exact: Array,
    ) -> "tuple[Array, Array, Array]":
        """For rows beyond the mode, at ``near``, on the side of ``sign``:
        the value at ``u`` of the share of the stretch from there, that of the
        bound with a rate, and the rate."""
        f = self.f
        cut = np.maximum(near, open_) if sign > 0 else np.minimum(near, open_)
        c = f.ratio(near)
        v = u * c
        u_ = np.full(near.shape, u)

        def ordered(a: Array, b: Array) -> "tuple[Array, Array]":
            return (a, b) if sign > 0 else (b, a)

        def psi(y: Array) -> Array:
            return u_ * f.positive(y) - v * f.negative(y) + f.other(y)

        first = log_mass(f, u_, v, *ordered(cut, close))
        end = np.where(exact, close, far)
        rest = np.where(
            exact,
            psi(close),
            log_mass(f, u_, v, *ordered(close, np.where(exact, cut, end))),
        )
        # (for a failure ``cut`` in the place of its range: not used)
        whole = np.where(exact, first, np.logaddexp(first, rest))
        best = rest - whole
        half = (cut + close) / 2.0
        d = (f.positive(half) - f.positive(close)) - c * (
            f.negative(half) - f.negative(close)
        )
        d = np.maximum(d, 0.0) * (1.0 - 1e-9)
        over = np.where(exact, 0.0, rest - psi(close))
        # The integral of e^w over the first half, over e^w at the range
        length = np.abs(half - cut)
        less = np.minimum(f.other(cut), f.other(half)) - f.other(close)
        sure = over - np.log(length) - less - u * d
        best = np.where(np.isnan(best), np.inf, best)
        sure = np.where(np.isnan(sure), np.inf, sure)
        return np.minimum(best, sure), sure, d

    def lacking(self, u: float, c: float, near: float) -> float:
        """The most of the mass beyond the ages that are ``near`` or farther
        from ``c``, for a first of ``u`` or more and a mode within half of
        that of ``c``."""
        f, lost = self.f, 0.0
        for sign in (-1.0, 1.0):
            m = np.array(c + sign * near / 2.0)
            v = u * f.ratio(m)
            edge = np.array(c + sign * near)
            ends = (-np.inf, edge) if sign < 0 else (edge, np.inf)
            inner = (edge, m) if sign < 0 else (m, edge)
            beyond = log_mass(f, np.array(u), v, *ends)
            within = log_mass(f, np.array(u), v, *inner)
            lost += float(np.exp(beyond - within))
        return lost * (1.0 + 1e-9)


#: A parameter below this is as good as 0 for which side to halve.
_BESIDE = 1e-4
#: The most entries (triangles times rows) at once.
_AT_ONCE = 20_000


def _side(look: _Look, todo: Array, sides: list) -> Array:
    """Which side of each triangle to halve: the one that ``A`` bends the most
    along. ``A`` can be infinite on an edge of the parameters, and bends
    without end next to it, which is not worth following far: a corner there
    is looked at a little inside."""
    if len(sides) == 1:
        return np.zeros(len(todo), int)
    far = np.max(todo, axis=1, keepdims=True)
    inside = np.maximum(todo, np.maximum(0.02 * far, _BESIDE))
    bend = [look.bends(inside[:, i], inside[:, j]) for i, j in sides]
    long = [np.abs(todo[:, i] - todo[:, j]).sum(axis=1) for i, j in sides]
    return np.argmax(np.stack(bend) + 1e-9 * np.stack(long), axis=0)


def _cover(look: _Look, corners: Array, below: float, budget: int) -> int:
    """Halve triangles, or stretches of a line, until each has a ceiling
    under ``below``, or raise :class:`NotBelow`."""
    todo, count = corners, 0
    sides = [(0, 1), (1, 2), (2, 0)] if corners.shape[1] == 3 else [(0, 1)]
    each = max(_AT_ONCE // look.u.p.size, 1)
    while len(todo):
        count += len(todo)
        if count > budget:
            raise NotBelow("too many triangles")
        left = []
        for k in range(0, len(todo), each):
            some = todo[k : k + each]
            spend(len(some) * look.u.p.size)
            top, centre = look.ceilings(some)
            j = int(np.argmax(centre))
            if centre[j] > below:
                at = some[j].mean(axis=0)
                raise NotBelow("higher", (float(at[0]), float(at[1])))
            left.append(some[~(top < below)])
        todo = np.concatenate(left)
        if not len(todo):
            break
        i, j = np.array(sides)[_side(look, todo, sides)].T
        rows = np.arange(len(todo))
        middle = (todo[rows, i] + todo[rows, j]) / 2.0
        same = (middle == todo[rows, i]) | (middle == todo[rows, j])
        if (same.all(axis=1)).any():
            raise NotBelow("out of digits")
        one, two = todo.copy(), todo.copy()
        one[rows, i], two[rows, j] = middle, middle
        todo = np.concatenate([one, two])
    return count


def _late_is_under(
    look: _Look, u: float, below: float, without: "tuple | None"
) -> bool:
    """Whether every member with a first of ``u`` or more, and its mode not
    in ``without``, is under ``below``."""
    U = look.u
    ages = np.concatenate(U[:4])
    ages = np.unique(ages[np.isfinite(ages)])
    low, high = ages[0], ages[-1]
    wide = max(high - low, 0.1)
    cuts = np.r_[
        -np.inf, low - 3 * wide, low - wide, np.linspace(low, high, 13),
        high + wide, high + 3 * wide, np.inf,
    ]  # fmt: skip
    if without is not None:
        cuts = np.unique(np.r_[cuts, without])
    cells = np.column_stack([cuts[:-1], cuts[1:]])
    if without is not None:
        apart = (cells[:, 1] <= without[0]) | (cells[:, 0] >= without[1])
        cells = cells[apart]
    each, count = max(4 * _AT_ONCE // U.p.size, 1), 0
    while len(cells):
        count += len(cells)
        top = np.concatenate(
            [
                look.late(u, cells[k : k + each])
                for k in range(0, len(cells), each)
            ]
        )
        cells = cells[~(top < below)]
        x, y = cells[:, 0], cells[:, 1]
        endless = np.isinf(x) | np.isinf(y)
        if endless.any() or count > 1500 or (y - x < 0.02 / u**0.5).any():
            return False
        m = (x + y) / 2.0
        cells = np.column_stack([np.r_[x, m], np.r_[m, y]])
    return True


def below_everywhere(
    look: _Look,
    below: float,
    at_most: float,
    touching: "tuple[float, float, float] | None",
    budget: int = 30_000,
) -> int:
    """Show that the log-likelihood is under ``below`` at every member, or
    raise :class:`NotBelow`; and under ``at_most``, a lower level, in the
    limits and in what lies beyond the triangles, where some of them are.
    ``touching`` is the age that ranges touch at, how far the nearest
    other is, and the units' best split."""
    f, U = look.f, look.u
    without, first = None, 8.0
    if touching is not None:
        c, near, split = touching
        without = (c - near / 2.0, c + near / 2.0)
        if not split < at_most:
            raise NotBelow("no higher than a limit")
    while True:
        if first > 1e7:
            raise NotBelow("steep members")
        done = True
        if touching is not None:
            lost = look.lacking(first, c, near)
            units = float(np.sum(U.n))
            done = lost < 0.5 and split - units * np.log1p(-lost) < at_most
        if done and _late_is_under(look, first, at_most, without):
            break
        first *= 2.0
    second = 8.0
    while not look.early(first, second) < at_most:
        second *= 2.0
        if second > 1e12:
            raise NotBelow("early members")
    ends_u = _doubling(0.0, first, 2.0**-4)
    ends_v = _doubling(0.0, second, 2.0**-4)
    count = 0
    # The limits: the edges, where no row has no chance at all there
    lived, failed = np.isfinite(U.p), np.isfinite(U.q)
    from_start, no_end = np.isinf(U.l), np.isinf(U.r)
    early = not (from_start & lived).any()
    late = not (f.runs_off and (no_end & failed).any())
    if early:
        strips = np.array(
            [((0.0, x), (0.0, y)) for x, y in zip(ends_v[:-1], ends_v[1:])]
        )
        count += _on_an_edge(look, strips, at_most, budget, ~from_start)
    if late:
        strips = np.array(
            [((x, 0.0), (y, 0.0)) for x, y in zip(ends_u[:-1], ends_u[1:])]
        )
        some = ~no_end if f.runs_off else np.ones(U.p.size, bool)
        count += _on_an_edge(look, strips, at_most, budget, some)
    if f.runs_off and not (lived & failed & (from_start ^ no_end)).any():
        free = from_start & no_end
        inside = ~from_start & ~no_end
        if not (free & lived & failed).any():
            wide = np.where(U.exact, 1.0, U.q - U.p)[inside]
            value = float(
                np.log(wide / (U.r - U.l)[inside]) @ U.n[inside]
            ) + _shares(
                float(np.sum(U.n[free & failed])),
                float(np.sum(U.n[free & lived])),
            )
            if not value < at_most:
                raise NotBelow("no higher than a limit")
    # The members
    triangles = [
        corners
        for a, b in zip(ends_u[:-1], ends_u[1:])
        for c, d in zip(ends_v[:-1], ends_v[1:])
        for corners in (
            ((a, c), (b, c), (b, d)),
            ((a, c), (a, d), (b, d)),
        )
    ]
    return count + _cover(look, np.array(triangles), below, budget)


def _on_an_edge(
    look: _Look, strips: Array, below: float, budget: int, some: Array
) -> int:
    """:func:`_cover` for a limit of the family, under which the rows that
    are not ``some`` are certain."""
    if not some.any():
        if not 0.0 < below:
            raise NotBelow("no higher than a limit")
        return 0
    there = _Look(look.f, _Units(*(v[some] for v in look.u)))
    try:
        return _cover(there, strips, below, budget)
    except NotBelow as short:
        if short.at is None:
            raise
        raise NotBelow("no higher than a limit") from None


def _natural(name: str, params: npt.ArrayLike, unit: float) -> "tuple":
    first, second = (float(v) for v in np.asarray(params, dtype=float))
    if name == "InverseGaussian_":
        mu, lam = first / unit, second / unit
        return lam / 2.0, lam / (2.0 * mu * mu)
    return first, second * (1.0 if name == "Beta_" else unit)


def _back(name: str, u: float, v: float, unit: float) -> npt.NDArray:
    if name == "InverseGaussian_":
        return np.array([np.sqrt(u / v), 2.0 * u]) * unit
    return np.array([u, v / (1.0 if name == "Beta_" else unit)])


def check_natural(
    dist: Any, data: Any, params: npt.ArrayLike, budget: int = 30_000
) -> Verdict:
    """Whether ``params`` maximise the likelihood of ``dist``, a Gamma, Beta
    or InverseGaussian, on truncated ``data`` (a ``SurpyvalData``), over every
    parameter value there is.

    Examples
    --------
    >>> from surpyval import Gamma, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.windowed_natural import (
    ...     check_natural,
    ... )
    >>> data = SurpyvalData([3, 5, 8, 9], c=[0, 0, 1, 0], tl=[0, 2, 2, 4])
    >>> model = Gamma.fit(data)
    >>> check_natural(Gamma, data, model.params).gap
    5e-07
    """
    name = known_class(dist)
    f, rows = FAMILIES.get(name), truncated_rows(dist, data)
    if f is None or rows is None:
        return Verdict(None, None, "not such data")
    if windows_prove_none(dist, data) or settled(rows) is False:
        return Verdict(None, None, "no maximum")
    units, unit = _units(f, rows)
    look = _Look(f, units)
    u, v = _natural(name, params, unit)
    if not (0 < u < np.inf and 0 < v < np.inf):
        return Verdict(None, None, "no member")
    latest, earliest = _shared_age(rows)
    touching = None
    with np.errstate(all="ignore"):
        try:
            value, off = look.value(u, v)
            value -= float(off)
            if not np.isfinite(value):
                return Verdict(None, None, "out of digits")
            if latest == earliest:
                touching = _touching(f, rows, units, unit, latest)
            below_everywhere(look, value + WITHIN, value, touching, budget)
        except NotBelow as short:
            higher = None
            if short.at is not None:
                higher = _back(name, *short.at, unit)
            return Verdict(None, higher, short.why)
    assert WITHIN <= PROVEN_WITHIN
    return Verdict(WITHIN, None, "")


def _touching(
    f: "_Family | None", rows: Rows, units: _Units, unit: float, age: float
) -> "tuple[float, float, float]":
    """For :func:`below_everywhere`: the age on ``y``, the nearest other, and
    the best split of the units whose ranges touch there."""
    before = (rows.end < rows.tr) & (rows.end == age)
    after = (rows.start > rows.tl) & (rows.start == age)
    split = _shares(float(rows.n[before].sum()), float(rows.n[after].sum()))
    # (the ages as given tell which of them are another, however near)
    ages = np.concatenate(rows[:4])
    ages = ages[np.isfinite(ages) & (ages > 0) & (ages != age)]

    def on_y(x: Any) -> Any:
        y = np.log(x / unit)
        beta = f is not None and f.name == "Beta_"
        return y - np.log1p(-x) if beta else y

    c = float(on_y(age))
    return c, float(np.min(np.abs(on_y(ages) - c), initial=np.inf)), split
