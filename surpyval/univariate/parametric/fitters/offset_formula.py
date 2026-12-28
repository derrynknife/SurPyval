r"""Every peak of the likelihood of a Gamma or an InverseGaussian with an
offset on complete data. With the other two parameters at their best the
likelihood is a formula in the offset alone, so that all its turns can be found
from bounds on one function of one number.

Let ``m`` be the mean age, ``d`` an age less ``m``, in units of ``m`` less the
first age, and ``s = 1 / (m - offset)`` in the same units: from 0, where the
offset has run off, to 1, the first age. An age from the offset is then ``(1 +
s d) / s``. With means over the units (so that of ``d`` is 0),

    ``D = -mean log(1 + s d)``, ``C = mean d^2 / (1 + s d)``, ``D' = s C``,

and the mean of ``1 / (1 + s d)`` is ``1 + s^2 C``.

InverseGaussian
---------------
The best ``mu`` is the mean age from the offset and ``1 / lam`` the mean of one
over the ages from it less ``1 / mu``, which is ``s^3 C``. That leaves the
log-likelihood of a unit, but for a constant, as ``P = 3 D / 2 - log(C) / 2``,
of which the slope is

    ``K = 3 s C / 2 - C' / (2 C)``.

At ``s = 0``, where the law is a Normal, that has the sign of the skewness.
Next to the first age, which ``n1`` of ``n`` units share, ``P`` falls without
end where ``3 n1 < n``: with ``e = 1 - s``, ``f = n1 / n`` and ``c`` the part
of ``C`` of the others, ``C = f / e + c`` and ``C' = f / e^2 + c'``, so

    ``e K = 3 s (f + e c) / 2 - (f + e^2 c') / (2 (f + e c))``,

which is bounded over a whole range of ``e`` down to 0. The likelihood then has
a highest point exactly where ``P`` has a peak that is above its value at ``s =
0``, and that is it.

Gamma
-----
The best rate is the shape ``k`` over the mean, and ``log k - psi(k) = D``. The
slope of the log-likelihood in the offset has the sign of ``k / A - (k - 1) /
H``, ``A`` and ``H`` the arithmetic and harmonic means of the ages from it. So
it is above 0 where ``k < 1 / t`` for ``t = 1 - H / A = s^2 C / (1 + s^2 C)``
(and where ``k <= 1``), and, as ``l(k) = log k - psi(k)`` falls with ``k``,
exactly where ``D > l(1 / t)``. Divided by ``s^2`` that is ``J > 0`` for

    ``J = D / s^2 - L(t) B``, ``B = C / (1 + s^2 C)``, ``L(t) = l(1 / t) / t``.

``J`` is 0 at ``s = 0``, with a slope there of a sixth of the third moment. By
Binet's formula ``L(t) = 1/2 + 2 t`` times the integral over ``x > 0`` of ``x /
((1 + t^2 x^2) (e^(2 pi x) - 1))``. So ``L'`` is at most 1/12, and, as ``(1 -
u) / (1 + u)^2 >= 1 - 3 u``, at least ``1/12 - t^2 / 40``.

Next to the first age, let ``v`` be the distance to it, ``q = -log v`` and
``f`` the share of the units there. ``D`` rises with ``q`` by ``v (1 / H - 1 /
A)``, at least ``f - v / A``. ``1 - t = H / A`` changes with ``q`` by a share
of itself of at most ``1 + v / A``, and ``l(1 / t)`` with ``t`` by ``k^2
(psi'(k) - 1 / k)``, below 0.7 for ``k`` from 1 to 4/3. So where ``v / A``
and ``H / A`` are at most ``f / 4``, ``D - l(1 / t)`` rises with ``q`` by ``f /
4`` or more: it is above 0 in the end, and passes 0 once at most on the way.
There is no peak there, and the likelihood rises without end.

Cells
-----
``0 <= s <= 1`` is cut into cells. On each the terms of the sums ``C``, ``C'``,
``C''``, ``D / s^2`` and its derivative are bounded by their values at the two
ends, as each is monotone in ``s``. These bound the slope of ``K`` or ``J``.
Either that shows that it has one sign on the cell, or that it only rises or
only falls, so that the signs at the ends say whether it passes 0; or the cell
is halved. All are ranges that hold the exact numbers whatever the rounding
(:mod:`surpyval.utils.enclosures`), from the ages as they are stored.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from numpy.polynomial.polynomial import polyval
from scipy.optimize import brentq
from scipy.special import digamma

from surpyval.utils.enclosures import (
    HALF_LOG_2PI,
    Iv,
    digamma_at,
)
from surpyval.utils.enclosures import gammaln as lgamma
from surpyval.utils.enclosures import iv_log, log1p_ratio_at, monotone, trusted
from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .concave import family_of, kinds_of_data

_Array = npt.NDArray

#: The most times that the cells are halved
_HALVED = 24
#: The most cells times ages worked through
_WORK = 3_000_000

_ratio_1 = log1p_ratio_at(1)
_ratio_2 = log1p_ratio_at(2)


def _pick(where: _Array, a: Iv, b: Iv) -> Iv:
    return Iv(np.where(where, a.lo, b.lo), np.where(where, a.hi, b.hi))


def _q(t: Iv, w: Iv) -> "tuple[Iv, Iv]":
    """``(t - log w) / t^2`` for ``w = 1 + t`` and its slope: the means over
    ``r`` in ``(0, 1)`` of ``(1 - r) / (1 + r t)^2`` and of ``-2 r (1 - r) /
    (1 + r t)^3``. With ``R = log(1 + t) / t`` they are ``1 / w + R'`` and
    ``R'' - 1 / w^2``, of which nothing is lost for a small ``t``."""
    far = t.lo < -0.5
    s, v = _pick(far, t, Iv(-1.0)), _pick(far, w, Iv(1.0))
    one = (s - iv_log(v)) / s.square()
    two = (1.0 - v.inverse()) / s.square() - 2.0 * one / s
    t = _pick(far, Iv(0.0), t)
    over = _pick(far, Iv(1.0), w).inverse()
    return (
        _pick(far, one, over + monotone(_ratio_1, t)),
        _pick(far, two, monotone(_ratio_2, t, False) - over.square()),
    )


def _shape_gap_at(k: _Array) -> Iv:
    """``(log k - psi(k)) k`` at single numbers."""
    at = Iv(k)
    t = at.inverse()
    odd = t * t.square()
    # (its asymptotic series is alternately above and below it)
    left = (odd.square() * t * t.square() / 132.0).hi
    series = 0.5 + t / 12.0 - odd / 120.0
    series = series + odd * t.square() / 252.0 - odd * odd * t / 240.0
    series = series + Iv(0.0 * left, left)
    near = Iv(np.minimum(k, 30.0))
    return _pick(k > 20.0, series, near * (iv_log(near) - digamma_at(near)))


def _shape_gap(t: Iv) -> Iv:
    """``L(t) = (log k - psi(k)) k`` at ``k = 1 / t``, which rises with
    ``t``; for ``0 <= t < 1``."""
    k = Iv(np.maximum(t.lo, 1e-300), np.maximum(t.hi, 1e-300)).inverse()
    return Iv(_shape_gap_at(k.hi).lo, _shape_gap_at(np.maximum(k.lo, 1.0)).hi)


class _Ages(NamedTuple):
    """The ages, as ranges that hold the exact numbers."""

    #: From the first, in units of the mean of that
    g: Iv
    #: The same less 1: from the mean
    d: Iv
    #: The share of the units at each
    share: Iv
    #: That at the first age
    first: Iv

    def sums(self, s: _Array, logs: bool = True) -> "tuple[Iv, ...]":
        """At each ``s``, the terms of ``C``, ``C'``, ``C''`` and, for
        ``logs``, of ``D / s^2`` and its slope."""
        s = s[:, None]
        # (1 + s d, of which two terms above 0 lose no digits)
        w = (1.0 - Iv(s)) + s * self.g
        d = self.d / w
        some = self.share * self.d.square()
        first = some / w
        second = -first * d
        third = 2.0 * first * d.square()
        if not logs:
            return first, second, third
        q, q1 = _q(s * self.d, w)
        return first, second, third, some * q, some * self.d * q1


class _Slope(NamedTuple):
    """A function whose sign is that of the profile's slope, at points, and
    its own slope on cells."""

    ages: _Ages
    gamma: bool

    def sums(self, s: _Array) -> "tuple[Iv, ...]":
        return self.ages.sums(s, self.gamma)

    def at(self, s: _Array, sums: "tuple[Iv, ...] | None" = None) -> Iv:
        sums = self.sums(s) if sums is None else sums
        C, s_ = sums[0].sum(), Iv(s)
        if self.gamma:
            whole = 1.0 + s_.square() * C
            t = (1.0 - whole.inverse()).clip(0.0)
            return sums[3].sum() - _shape_gap(t) * (C / whole)
        return 1.5 * s_ * C - 0.5 * sums[1].sum() / C

    def bend(
        self, low: _Array, high: _Array, ends: "tuple | None" = None
    ) -> Iv:
        ends = ends or (self.sums(low), self.sums(high))
        C, C1, C2, *rest = (_hull(a, b).sum() for a, b in zip(*ends))
        s = Iv(low, high)
        if not self.gamma:
            ratio = C1 / C
            return 1.5 * C + 1.5 * s * C1 - 0.5 * C2 / C + 0.5 * ratio.square()
        whole = 1.0 + s.square() * C
        # (B rises with C and falls with s; t = s^2 B rises with both)
        B = Iv(
            (Iv(C.lo) / (1.0 + Iv(high).square() * C.lo)).lo,
            (Iv(C.hi) / (1.0 + Iv(low).square() * C.hi)).hi,
        )
        t = (1.0 - whole.inverse()).clip(0.0)
        slope = Iv(
            (Iv(1.0) / 12.0 - Iv(t.hi).square() / 40.0).lo,
            (Iv(1.0) / 12.0).hi + 0.0 * t.hi,
        )
        B1 = (C1 - 2.0 * s * C.square()) / whole.square()
        t1 = 2.0 * s * B + s.square() * B1
        return rest[1] - slope * t1 * B - _shape_gap(t) * B1


def _hull(a: Iv, b: Iv) -> Iv:
    return Iv(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


class _Turns(NamedTuple):
    #: Where the profile turns, once each: from, to, and whether at a peak
    found: "list[tuple[float, float, bool]]"
    #: The sign of its slope next to ``s = 0``
    starts: int


def _signs(value: Iv) -> _Array:
    """The sign, where it is known; else 0."""
    return np.where(value.lo > 0, 1.0, np.where(value.hi < 0, -1.0, 0.0))


def _turns(f: _Slope, end: float) -> "_Turns | None":
    """Every turn of the profile for ``s`` up to ``end``."""
    low = np.linspace(0.0, end, 13)[:-1]
    high = np.linspace(0.0, end, 13)[1:]
    done = []
    work = 0
    for _ in range(_HALVED):
        work += low.size * max(f.ages.d.lo.size, 100)
        if work > _WORK:
            return None
        middle = 0.5 * (low + high)
        half = np.maximum((Iv(high) - middle).hi, (Iv(middle) - low).hi)
        value = f.at(middle)
        sums = f.sums(low), f.sums(high)
        bend = f.bend(low, high, sums)
        room = np.maximum(value.lo, -value.hi)
        clear = room > (Iv(half) * bend.size).hi
        one_way = _signs(bend) != 0
        ends = np.stack(
            [_signs(f.at(low, sums[0])), _signs(f.at(high, sums[1]))]
        )
        if f.gamma:
            # J is 0 at s = 0, and has the sign of its slope beside it
            at_0 = low == 0
            ends[0] = np.where(at_0, _signs(bend), ends[0])
            ends[1] = np.where(at_0, _signs(bend), ends[1])
            clear &= ~at_0
        ends = np.where(clear, _signs(value), ends)
        ok = clear | (one_way & np.all(ends != 0, axis=0))
        done.append(np.stack([low, high, *ends])[:, ok])
        low, high, middle = low[~ok], high[~ok], middle[~ok]
        if not low.size:
            break
        low, high = np.r_[low, middle], np.r_[middle, high]
    else:
        return None
    all_ = np.concatenate(done, axis=1)
    all_ = all_[:, np.argsort(all_[0])]
    return _Turns(
        [
            (float(a), float(b), bool(first > 0))
            for a, b, first, last in all_.T
            if first != last
        ],
        int(all_[2, 0]),
    )


def _falls_to_the_first(ages: _Ages, e: float) -> bool:
    """Whether the InverseGaussian's profile falls all the way from ``s = 1 -
    e`` to the first age."""
    f, rest = ages.first, ages.g.lo > 0
    others = ages._replace(
        g=ages.g[rest], d=ages.d[rest], share=ages.share[rest]
    )
    ends = (
        others.sums(np.array([1.0 - e]), False),
        others.sums(np.array([1.0]), False),
    )
    c, c1 = (_hull(a, b).sum() for a, b in list(zip(*ends))[:2])
    whole = f + e * Iv(c.hi)
    top = f + Iv(np.minimum((Iv(e).square() * c1).lo, 0.0))
    fall = 1.5 * whole - 0.5 * Iv(top.lo) / whole
    return bool(np.all(top.lo > 0) and np.all(fall.hi < 0))


def _ages_of(dist: Any, data: Any) -> "tuple[_Ages, float, Iv] | None":
    """The ages, the first, and their mean distance from it."""
    if family_of(dist) not in ("Gamma_", "InverseGaussian_"):
        return None
    if kinds_of_data(data, (-np.inf, np.inf)) != {"exact"}:
        return None
    x = np.asarray(data.x_o, dtype=float)
    n = np.asarray(data.n_o, dtype=float)
    first = float(np.min(x))
    if not (np.all(np.isfinite(x)) and np.max(x) > first):
        return None
    share = Iv(n) / Iv(n).sum()
    after = Iv(x) - first
    at_first = x == first
    after = _pick(at_first, Iv(0.0), after)
    mean = (share * after).sum()
    g = _pick(at_first, Iv(0.0), after / mean)
    d = _pick(at_first, Iv(-1.0), g - 1.0)
    return _Ages(g, d, share, share[at_first].sum()), first, mean


class Found(NamedTuple):
    """What :func:`formula_peak` found."""

    #: How many peaks there are away from the first failure
    peaks: int
    #: Whether the profile rises as the offset comes in from minus infinity
    rises_from_the_limit: bool
    #: Whether the likelihood is nowhere above its highest peak: ``True`` only
    #: for an InverseGaussian. ``False``: it is, and has no highest point.
    highest: "bool | None"
    gamma: "float | None" = None
    params: "npt.NDArray | None" = None
    #: The most that the log-likelihood is at any peak, which is anywhere for
    #: an InverseGaussian with a highest point
    ceiling: "float | None" = None
    #: Offsets about the highest peak from which the likelihood only rises to
    #: it
    about: "tuple[float, float] | None" = None


def formula_peak(dist: Any, data: Any) -> "Found | None":
    """The peaks of the likelihood of ``dist``, a Gamma or an InverseGaussian,
    with an offset on complete ``data``, and the highest of them; ``None``
    where that is not settled, and for anything else.

    Examples
    --------
    >>> from surpyval import Gamma, InverseGaussian, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.offset_formula import (
    ...     formula_peak,
    ... )
    >>> data = SurpyvalData([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 38])
    >>> found = formula_peak(InverseGaussian, data)
    >>> found.peaks, found.highest, round(found.gamma, 3)
    (1, True, 2.814)
    >>> found = formula_peak(Gamma, data)
    >>> found.peaks, found.highest, round(found.gamma, 3)
    (1, False, 9.241)
    >>> formula_peak(Gamma, SurpyvalData([1, 14, 17, 18, 19, 20])).peaks
    0
    """
    read = _ages_of(dist, data) if trusted() else None
    if read is None:
        return None
    ages, first, unit = read
    f = _Slope(ages, family_of(dist) == "Gamma_")
    ceiling = None
    with np.errstate(all="ignore"):
        end = _end(ages, f.gamma)
        turns = None if end is None else _turns(f, end)
        if turns is None:
            return None
        peaks = [(low, high) for low, high, peak in turns.found if peak]
        if not peaks:
            return Found(0, turns.starts > 0, False)
        tops = [_top(f, low, high) for low, high in peaks]
        heights = [_height_at(ages, s, f.gamma) for s in tops]
        k = int(np.argmax([h.lo[0] for h in heights]))
        s, (low, high) = tops[k], peaks[k]
        above = max(
            _above(f, one, *cell, float(h.hi[0]))
            for h, one, cell in zip(heights, tops, peaks)
        )
        highest: "bool | None" = False
        if not f.gamma:
            highest = True
            if turns.starts <= 0:
                limit = _height_at(ages, 0.0, False)
                if not max(h.lo[0] for h in heights) > limit.hi[0]:
                    highest = False if above < limit.lo[0] else None
        N = Iv(np.asarray(data.n_o, dtype=float)).sum()
        per = Iv(above) - iv_log(unit)
        if not f.gamma:
            per = per - HALF_LOG_2PI - 0.5
        ceiling = float(np.max((N * per).hi))
        params = _best(ages, s, float(unit.mid), f.gamma)

    # (the mean age is ``1 / s`` from it, and the first ``1 / s - 1``)
    def offset(s: float) -> float:
        return first - float(unit.mid) * (1.0 - s) / s if s else -np.inf

    return Found(
        len(tops),
        turns.starts > 0,
        highest,
        offset(s),
        params,
        ceiling if np.isfinite(ceiling) else None,
        (offset(low), offset(high)),
    )


def peak_in_sight(dist: Any, data: Any) -> "tuple[float, npt.NDArray] | None":
    """The offset, and the shape and rate, of a Gamma at a peak of its
    likelihood on complete ``data``: the highest of those between two of a few
    offsets at which the profile is proven to rise and then to fall. ``None``
    where it does so at none of them, which says nothing. It takes a tenth of
    the time of :func:`formula_peak`.

    Examples
    --------
    >>> from surpyval import Gamma, SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.offset_formula import (
    ...     peak_in_sight,
    ... )
    >>> data = SurpyvalData([12, 15, 17, 18, 20, 21, 22, 25, 26, 30, 38])
    >>> round(peak_in_sight(Gamma, data)[0], 3)
    9.241
    """
    seen = _sighted(dist, data)
    if seen is None or not seen[-1]:
        return None
    ages, first, unit, turns = seen
    f = _Slope(ages, True)
    with np.errstate(all="ignore"):
        tops = [_top(f, *turn) for turn in turns]
        heights = [_height_at(ages, one, True).lo[0] for one in tops]
        top = tops[int(np.argmax(heights))]
        params = _best(ages, top, float(unit.mid), True)
    return first - float(unit.mid) * (1.0 - top) / top, params


def a_peak_is_in_sight(dist: Any, data: Any) -> bool:
    """Whether :func:`peak_in_sight` finds a peak: ``True`` is a proof that
    there is one, and ``False`` says nothing."""
    seen = _sighted(dist, data)
    return seen is not None and bool(seen[-1])


def _sighted(
    dist: Any, data: Any
) -> "tuple[_Ages, float, Iv, list[tuple[float, float]]] | None":
    """The ages as :func:`_ages_of` has them, and the pairs of offsets, of a
    few, between which a Gamma's profile rises and then falls."""
    if family_of(dist) != "Gamma_" or not trusted():
        return None
    read = _ages_of(dist, data)
    if read is None:
        return None
    s = np.r_[np.linspace(0.02, 0.9, 23), 1.0 - 0.05 * 0.5 ** np.arange(12)]
    f, none = _Slope(read[0], True), np.zeros(1)
    with np.errstate(all="ignore"):
        # (``J`` is 0 at ``s = 0``, and beside it has the sign of its slope)
        signs = np.r_[_signs(f.bend(none, none)), _signs(f.at(s))]
    s = np.r_[0.0, s]
    known = np.flatnonzero(signs)
    turns = [
        (float(s[i]), float(s[j]))
        for i, j in zip(known[:-1], known[1:])
        if signs[i] > 0 > signs[j]
    ]
    return *read, turns


def _end(ages: _Ages, gamma: bool) -> "float | None":
    """An ``s`` from which on the profile is known to have no peak: a Gamma's
    rises in the end and turns to that once at most, and an InverseGaussian's
    falls."""
    if not gamma:
        if not np.all((3.0 * ages.first).hi < 1.0):
            return None
        for k in range(2, 45):
            if _falls_to_the_first(ages, 0.5**k):
                return 1.0 - 0.5**k
        return None

    share = float(np.min((0.25 * ages.first).lo))
    for k in range(2, 45):
        e = 0.5**k
        C = ages.sums(np.array([1.0 - e]), False)[0].sum()
        whole = 1.0 + Iv(1.0 - e).square() * C
        if e <= share and np.all(whole.inverse().hi <= share):
            return 1.0 - e
    return None


#: ``(t - log(1 + t)) / t^2`` in powers of ``t``, to its last digit for
#: ``|t| < 0.1``
_GAP_SERIES = (-1.0) ** np.arange(17) / np.arange(2.0, 19.0)


def _top(f: _Slope, low: float, high: float) -> float:
    """Where the slope passes 0 between ``low`` and ``high``, as a number to
    start from: what is claimed of it is worked out in ranges."""
    g, d, share = f.ages.g.mid, f.ages.d.mid, f.ages.share.mid

    def slope(s: float) -> float:
        w = (1.0 - s) + s * g
        each = share * d * d / w
        C = float(np.sum(each))
        if not f.gamma:
            return 1.5 * s * C + 0.5 * float(np.sum(each * d / w)) / C
        # (t - log(1 + t)) / t^2, for a small t by its series: the two nearly
        # cancel, and the offset is far off where every t is small
        t = s * d
        small = np.abs(t) < 0.1
        some = np.where(small, 1.0, t)
        # (1 + t is w, which keeps the digits of an age next to the first)
        q = (some - np.log(np.where(small, 1.0, w))) / some**2
        q = np.where(small, polyval(np.where(small, t, 0.0), _GAP_SERIES), q)
        B = C / (1.0 + s * s * C)
        k = 1.0 / max(s * s * B, 1e-300)
        gap = 0.5 + 1.0 / (12.0 * k) - 1.0 / (120.0 * k**3)
        if k < 50.0:
            gap = k * float(np.log(k) - digamma(k))
        return float(np.sum(share * d * d * q)) - gap * B

    for _ in range(40 if f.gamma and low == 0 else 0):
        # (it is 0 there)
        low = 0.5 * (low or high)
        if slope(low) > 0:
            break
    if not slope(low) > 0 > slope(high):
        return 0.5 * (low + high)
    return float(brentq(slope, low, high, xtol=1e-15, rtol=1e-14))


def _shape(D: float) -> float:
    """The shape ``k`` with ``log k - psi(k) = D``."""
    # (between 1 / (2 k) and 1 / k)
    low, high = 0.5 / D, 1.0 / D
    for _ in range(80):
        middle = 0.5 * (low + high)
        t = 1.0 / middle
        gap = t * (0.5 + t / 12.0 - t**3 / 120.0 + t**5 / 252.0)
        if middle < 50.0:
            gap = float(np.log(middle) - digamma(middle))
        if gap > D:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _above(
    f: _Slope, s: float, low: float, high: float, height: float
) -> float:
    """The most that the profile is, for a unit, at the peak between ``low``
    and ``high``, from its ``height`` at the point ``s`` next to it."""
    for wide in (1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1.0):
        # (its slope is above 0 before the peak and below 0 after it)
        a, b = max(low, s * (1.0 - wide)), min(high, s * (1.0 + wide))
        signs = _signs(f.at(np.array([a, b])))
        if (a == low or signs[0] > 0) and (b == high or signs[1] < 0):
            break
    ends = f.sums(np.array([a])), f.sums(np.array([b]))
    C, C1 = (_hull(p, q).sum() for p, q in list(zip(*ends))[:2])
    at = Iv(a, b)
    if f.gamma:
        # That of ``log s - (k - 1) D`` at the best ``k``, ``D' = s C``
        D = at.square() * _hull(ends[0][3], ends[1][3]).sum()
        k = Iv(_shapes(Iv(D.hi)).lo, _shapes(Iv(D.lo)).hi)
        slope = 1.0 / at - (k - 1.0) * at * C
    else:
        slope = 1.5 * at * C - 0.5 * C1 / C
    return float((Iv(height) + Iv(slope.size) * (Iv(b) - a)).hi[0])


def _shapes(D: Iv) -> Iv:
    """A range that holds the shape ``k`` with ``log k - psi(k) = D``, which
    falls with ``k``."""
    k = _shape(float(np.max(D.mid)))
    for wide in (1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-3):
        ends = np.array([k * (1.0 - wide), k * (1.0 + wide)])
        gap = _shape_gap_at(ends) / Iv(ends)
        if gap.lo[0] > np.max(D.hi) and gap.hi[1] < np.min(D.lo):
            return Iv(ends[:1], ends[1:])
    return Iv((0.5 / D).lo, (1.0 / D).hi)


def _height_at(ages: _Ages, s: float, gamma: bool) -> Iv:
    """The log-likelihood of a unit at its best, but for a constant."""
    if not gamma:
        w = (1.0 - Iv(np.array([[s]]))) + s * ages.g
        C = ages.sums(np.array([s]), False)[0].sum()
        return -1.5 * (ages.share * iv_log(w)).sum() - 0.5 * iv_log(C)
    D = Iv(s).square() * ages.sums(np.array([s]))[3].sum()
    # (k log k - k - log Gamma(k) - (k - 1) D, the mean age from it 1 / s: it
    # is highest at the best k, and falls short of that at another by no more
    # than its slope there times the way)
    k = _shapes(D)
    at = Iv(k.mid)
    value = at * iv_log(at) - at - lgamma(at) - (at - 1.0) * D + iv_log(Iv(s))
    slope = _shape_gap_at(k.mid) / at - D
    way = np.maximum((Iv(k.hi) - at).hi, (at - Iv(k.lo)).hi)
    return Iv(value.lo, (value + Iv(slope.size) * way).hi)


def _best(ages: _Ages, s: float, unit: float, gamma: bool) -> _Array:
    """The other two parameters at their best, in the data's unit."""
    sums = [float(v.sum().mid[0]) for v in ages.sums(np.array([s]), gamma)]
    if gamma:
        k = _shape(s * s * sums[3])
        return np.array([k, k * s / unit])
    return np.array([unit / s, unit / (s**3 * sums[0])])


def _least(data: Any, gamma: float, params: _Array, of_gamma: bool) -> float:
    """The least that the log-likelihood at the offset and parameters given
    can be, whatever the rounding."""
    one, two = (Iv(float(v)) for v in params)
    w = Iv(np.asarray(data.x_o, dtype=float)) - float(gamma)
    if not (np.all(w.lo > 0) and one.lo > 0 and two.lo > 0):
        return -np.inf
    if of_gamma:
        each = one * iv_log(two) - lgamma(one)
        each = each + (one - 1.0) * iv_log(w) - two * w
    else:
        off = two * (w - one).square() / (2.0 * one.square() * w)
        each = 0.5 * iv_log(two) - HALF_LOG_2PI - 1.5 * iv_log(w) - off
    return float((Iv(np.asarray(data.n_o, dtype=float)) * each).sum().lo)


def short_of_the_peak(
    dist: Any, data: Any, gamma: float, params: npt.ArrayLike
) -> "float | None":
    """The most that the log-likelihood of ``dist`` at the offset and
    parameters given is below its highest peak, where the offset is one from
    which the likelihood only rises to that; else ``None``."""
    found = formula_peak(dist, data)
    if found is None or found.about is None or found.ceiling is None:
        return None
    if not found.about[0] <= gamma <= found.about[1]:
        return None
    given = np.asarray(params, dtype=float)
    with np.errstate(all="ignore"):
        least = _least(data, gamma, given, family_of(dist) == "Gamma_")
    short = found.ceiling - least
    return max(short * (1.0 + 1e-15), 0.0) if np.isfinite(short) else None


def prove_formula(
    dist: Any, data: Any, gamma: float, params: npt.ArrayLike
) -> "tuple[float, npt.NDArray, float] | None":
    """The offset, ``mu`` and ``lam`` of an InverseGaussian proven to maximise
    its likelihood on complete ``data``, and the most that the log-likelihood
    there can be below its maximum: those given, where they are near enough,
    or the best. ``None`` where there is no proof."""
    if family_of(dist) != "InverseGaussian_":
        return None
    found = formula_peak(dist, data)
    if found is None or not found.highest or found.params is None:
        return None
    if found.ceiling is None or found.gamma is None:
        return None
    given = np.asarray(params, dtype=float)
    with np.errstate(all="ignore"):
        for at, those in ((gamma, given), (found.gamma, found.params)):
            short = found.ceiling - _least(data, at, those, False)
            if short <= PROVEN_WITHIN * (1.0 - 1e-15):
                return at, those, max(short, 0.0)
    return None


def higher_by_formula(
    dist: Any, data: Any, neg_ll: float
) -> "tuple[float, npt.NDArray] | None":
    """The offset, and the shape and rate, of a Gamma at the highest peak of
    its likelihood on complete ``data``, where that is above a fit with
    ``neg_ll`` by more than rounding, or that fit ran onto the first failure;
    else ``None``."""
    if family_of(dist) != "Gamma_":
        return None
    seen = peak_in_sight(dist, data)
    if seen is None:
        found = formula_peak(dist, data)
        if found is None or found.params is None or found.gamma is None:
            return None
        seen = found.gamma, found.params
    with np.errstate(all="ignore"):
        at = float(dist._neg_ll_func(data, *seen[1], seen[0], 0.0, 1.0))
    # (what the rounding of the two can hide)
    N, k = float(np.sum(data.n_o)), float(seen[1][0])
    # (far out each unit's is a difference of terms of the size k log k)
    lost = 1e-12 * (N + abs(at)) + 1e-15 * N * k * float(np.log1p(k))
    if np.isfinite(neg_ll) and not at < neg_ll - max(lost, 1e-9):
        return None
    return seen if np.isfinite(at) else None
