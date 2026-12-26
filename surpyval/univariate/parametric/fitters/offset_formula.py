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
is halved. A sign has to be clear of 1e-12 of the sizes of its terms.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import digamma, gammaln

from surpyval.utils.maximum_proof import PROVEN_WITHIN

from .concave import family_of, kinds_of_data

_Array = npt.NDArray
_Range = tuple[_Array, _Array]

_ROUNDING = 1e-12
#: The most times that the cells are halved
_HALVED = 24
#: The most cells times ages worked through
_WORK = 3_000_000


def _q(t: _Array) -> "tuple[_Array, _Array]":
    """``(t - log(1 + t)) / t^2`` and its slope: the means over ``r`` in
    ``(0, 1)`` of ``(1 - r) / (1 + r t)^2`` and of ``-2 r (1 - r) / (1 + r
    t)^3``."""
    small = np.abs(t) < 0.02
    u = np.where(small, 1.0, t)
    first = (u - np.log1p(u)) / u**2
    second = 1.0 / (u * (1.0 + u)) - 2.0 * first / u
    if np.any(small):
        k = np.arange(9)
        powers = (-t[small][:, None]) ** k
        first[small] = powers @ (1.0 / (k + 2.0))
        second[small] = powers @ (-(k + 1.0) / (k + 3.0))
    return first, second


def _shape_gap(t: _Array) -> _Array:
    """``L(t) = (log k - psi(k)) k`` at ``k = 1 / t``."""
    small = t < 0.02
    k = 1.0 / np.where(small, 1.0, t)
    series = 0.5 + t / 12.0 - t**3 / 120.0 + t**5 / 252.0
    return np.where(small, series, k * (np.log(k) - digamma(k)))


def _mul(a: _Range, b: _Range) -> _Range:
    all_ = np.stack([x * y for x in a for y in b])
    return all_.min(axis=0), all_.max(axis=0)


def _add(*parts: _Range) -> _Range:
    return (
        np.sum([p[0] for p in parts], axis=0),
        np.sum([p[1] for p in parts], axis=0),
    )


def _less(a: _Range) -> _Range:
    return -a[1], -a[0]


class _Ages(NamedTuple):
    #: From the mean, in units of the distance from it to the first
    d: _Array
    #: The share of the units at each
    share: _Array
    #: That at the first age
    first: float

    def sums(self, s: _Array, logs: bool = True) -> "tuple[_Array, ...]":
        """At each ``s``, the terms of ``C``, ``C'``, ``C''`` and, for
        ``logs``, of ``D / s^2`` and its slope."""
        t = s[:, None] * self.d
        d = self.d / (1.0 + t)
        first = self.share * self.d * d
        second = -first * d
        third = -2.0 * second * d
        if not logs:
            return first, second, third
        q, q1 = _q(t)
        some = self.share * self.d**2
        return first, second, third, some * q, some * self.d * q1


class _Slope(NamedTuple):
    """A function whose sign is that of the profile's slope: at points, with
    the sizes of its terms, and its own slope's range on cells."""

    ages: _Ages
    gamma: bool

    def sums(self, s: _Array) -> "tuple[_Array, ...]":
        return self.ages.sums(s, self.gamma)

    def at(
        self, s: _Array, sums: "tuple[_Array, ...] | None" = None
    ) -> "tuple[_Array, _Array]":
        sums = self.sums(s) if sums is None else sums
        C, C1 = np.sum(sums[0], axis=1), np.sum(sums[1], axis=1)
        if self.gamma:
            A = np.sum(sums[3], axis=1)
            B = C / (1.0 + s * s * C)
            part = _shape_gap(s * s * B) * B
            return A - part, A + part
        size = np.sum(np.abs(sums[1]), axis=1)
        return (
            1.5 * s * C - 0.5 * C1 / C,
            1.5 * s * C + 0.5 * size / C,
        )

    def bend(
        self, low: _Array, high: _Array, ends: "tuple | None" = None
    ) -> _Range:
        ends = ends or (self.sums(low), self.sums(high))
        ranges = [
            (
                np.sum(np.minimum(a, b), axis=1),
                np.sum(np.maximum(a, b), axis=1),
            )
            for a, b in zip(*ends)
        ]
        C, C1, C2 = ranges[:3]
        over = 1.0 / C[1], 1.0 / C[0]
        if not self.gamma:
            ratio = _mul(C1, over)
            square = _mul(ratio, ratio)
            both = (ratio[0] < 0) & (ratio[1] > 0)
            square = np.where(both, 0.0, square[0]), square[1]
            half = 0.5 * np.ones_like(low)
            return _add(
                _mul((1.5 * C[0], 1.5 * C[1]), (half * 2.0, half * 2.0)),
                _mul((1.5 * low, 1.5 * high), C1),
                _less(_mul(_mul(C2, over), (half, half))),
                _mul(square, (half, half)),
            )
        A1 = ranges[4]
        s2 = low**2, high**2
        whole = 1.0 + s2[0] * C[0], 1.0 + s2[1] * C[1]
        # (B rises with C and falls with s; t = s^2 B rises with both)
        B = C[0] / (1.0 + s2[1] * C[0]), C[1] / (1.0 + s2[0] * C[1])
        t = 1.0 - 1.0 / whole[0], 1.0 - 1.0 / whole[1]
        gap = _shape_gap(t[0]), _shape_gap(t[1])
        slope = 1.0 / 12.0 - t[1] ** 2 / 40.0, 1.0 / 12.0 + 0.0 * t[1]
        B1 = _mul(
            _add(
                C1,
                _less(_mul((2.0 * low, 2.0 * high), (C[0] ** 2, C[1] ** 2))),
            ),
            (1.0 / whole[1] ** 2, 1.0 / whole[0] ** 2),
        )
        t1 = _add(_mul((2.0 * low, 2.0 * high), B), _mul(s2, B1))
        return _add(A1, _less(_mul(_mul(slope, t1), B)), _less(_mul(gap, B1)))


class _Turns(NamedTuple):
    #: Where the profile turns, once each: from, to, and whether at a peak
    found: "list[tuple[float, float, bool]]"
    #: The sign of its slope next to ``s = 0``
    starts: int


def _signs(f: _Slope, s: _Array, sums: Any = None) -> _Array:
    value, size = f.at(s, sums)
    return np.where(np.abs(value) > _ROUNDING * size, np.sign(value), 0.0)


def _turns(f: _Slope, end: float) -> "_Turns | None":
    """Every turn of the profile for ``s`` up to ``end``."""
    low = np.linspace(0.0, end, 13)[:-1]
    high = np.linspace(0.0, end, 13)[1:]
    done = []
    work = 0
    for _ in range(_HALVED):
        work += low.size * max(f.ages.d.size, 100)
        if work > _WORK:
            return None
        middle, half = 0.5 * (low + high), 0.5 * (high - low)
        value, size = f.at(middle)
        sums = f.sums(low), f.sums(high)
        bend = f.bend(low, high, sums)
        room = np.abs(value) - _ROUNDING * size
        clear = room > half * np.maximum(np.abs(bend[0]), np.abs(bend[1]))
        # (the slope's own rounding)
        least = 1e-9 * (np.abs(bend[0]) + np.abs(bend[1]))
        one_way = (bend[0] > least) | (bend[1] < -least)
        ends = np.stack([_signs(f, low, sums[0]), _signs(f, high, sums[1])])
        if f.gamma:
            # J is 0 at s = 0, and has the sign of its slope beside it
            at_0 = low == 0
            beside = np.where(bend[0] > 0, 1.0, -1.0)
            ends[:, at_0 & one_way] = beside[at_0 & one_way]
            clear &= ~at_0
        ends = np.where(clear, np.sign(value), ends)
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
    f = ages.first
    rest = ages.d > -1.0
    others = ages._replace(d=ages.d[rest], share=ages.share[rest])
    ends = (
        others.sums(np.array([1.0 - e]), False),
        others.sums(np.array([1.0]), False),
    )
    c, c1 = (
        (float(np.sum(np.minimum(a, b))), float(np.sum(np.maximum(a, b))))
        for a, b in list(zip(*ends))[:2]
    )
    most = 1.5 * (f + e * c[1])
    top = f + min(e * e * c1[0], 0.0)
    return bool(top > 0 and most - 0.5 * top / (f + e * c[1]) < -1e-9)


def _ages_of(dist: Any, data: Any) -> "tuple[_Ages, float, float] | None":
    """The ages, their mean and its distance from the first."""
    if family_of(dist) not in ("Gamma_", "InverseGaussian_"):
        return None
    if kinds_of_data(data, (-np.inf, np.inf)) != {"exact"}:
        return None
    x = np.asarray(data.x_o, dtype=float)
    n = np.asarray(data.n_o, dtype=float)
    first = float(np.min(x))
    # (from the first, for the digits of dates)
    mean = float(np.average(x - first, weights=n))
    if not mean > 0:
        return None
    share = n / np.sum(n)
    d = (x - first - mean) / mean
    at_first = x == first
    d[at_first] = -1.0
    # (what rounding left of their mean)
    d[~at_first] -= float(share @ d) / float(np.sum(share[~at_first]))
    return _Ages(d, share, float(np.sum(share[at_first]))), first + mean, mean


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
    read = _ages_of(dist, data)
    if read is None:
        return None
    ages, mean, unit = read
    f = _Slope(ages, family_of(dist) == "Gamma_")
    with np.errstate(all="ignore"):
        end = _end(ages, f.gamma)
        turns = None if end is None else _turns(f, end)
        if turns is None:
            return None
        tops = [_top(f, low, high) for low, high, peak in turns.found if peak]
        if not tops:
            return Found(0, turns.starts > 0, False)
        heights = np.array([_height(ages, s, f.gamma) for s in tops])
        s = tops[int(np.argmax(heights))]
        highest: "bool | None" = False
        if not f.gamma:
            highest = turns.starts > 0
            if not highest:
                limit = _height(ages, 0.0, False)
                apart = float(np.max(heights)) - limit
                clear = abs(apart) > 1e-11 * (1.0 + abs(limit))
                highest = apart > 0 if clear else None
    return Found(
        len(tops),
        turns.starts > 0,
        highest,
        mean - unit / s,
        _best(ages, s, unit, f.gamma),
    )


def _end(ages: _Ages, gamma: bool) -> "float | None":
    """An ``s`` from which on the profile is known to have no peak: a Gamma's
    rises in the end and turns to that once at most, and an InverseGaussian's
    falls."""
    if not gamma:
        if not 3.0 * ages.first < 1.0 - 1e-9:
            return None
        for k in range(2, 45):
            if _falls_to_the_first(ages, 0.5**k):
                return 1.0 - 0.5**k
        return None

    for k in range(2, 45):
        e = 0.5**k
        C = np.sum(ages.sums(np.array([1.0 - e]), False)[0])
        if e <= 0.25 * ages.first and 1.0 / (1.0 + (1.0 - e) ** 2 * C) <= (
            0.25 * ages.first
        ):
            return 1.0 - e
    return None


def _top(f: _Slope, low: float, high: float) -> float:
    """Where the slope passes 0 between ``low`` and ``high``."""
    for _ in range(80):
        middle = 0.5 * (low + high)
        if not low < middle < high:
            break
        if f.at(np.array([middle]))[0][0] > 0:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _shape(D: float) -> float:
    """The shape ``k`` with ``log k - psi(k) = D``."""
    # (between 1 / (2 k) and 1 / k)
    low, high = 0.5 / D, 1.0 / D
    for _ in range(80):
        middle = 0.5 * (low + high)
        gap = float(_shape_gap(np.array([1.0 / middle]))[0]) / middle
        if gap > D:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _height(ages: _Ages, s: float, gamma: bool) -> float:
    """The log-likelihood of a unit at its best, but for a constant."""
    C, _, _, A, _ = (float(np.sum(v)) for v in ages.sums(np.array([s])))
    D = s * s * A
    if not gamma:
        return 1.5 * D - 0.5 * float(np.log(C))
    k = _shape(D)
    # (k log k - k - log Gamma(k) - (k - 1) D, the mean age from it 1 / s)
    ends = k * np.log(k) - k - gammaln(k) - (k - 1.0) * D
    return float(ends + np.log(s))


def _best(ages: _Ages, s: float, unit: float, gamma: bool) -> _Array:
    """The other two parameters at their best, in the data's unit."""
    C, _, _, A, _ = (float(np.sum(v)) for v in ages.sums(np.array([s])))
    if gamma:
        k = _shape(s * s * A)
        return np.array([k, k * s / unit])
    return np.array([unit / s, unit / (s**3 * C)])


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
    given = np.asarray(params, dtype=float)

    def value(gamma: float, params: _Array) -> float:
        with np.errstate(all="ignore"):
            return -float(dist._neg_ll_func(data, *params, gamma, 0.0, 1.0))

    top = value(float(found.gamma or 0.0), found.params)
    at = value(gamma, given)
    # What the rounding of the two can hide
    lost = _ROUNDING * (float(np.sum(data.n_o)) + abs(top))
    if not (np.isfinite(top) and lost <= 0.5 * PROVEN_WITHIN):
        return None
    if top - at + lost <= PROVEN_WITHIN:
        return gamma, given, max(top - at, 0.0) + lost
    return float(found.gamma or 0.0), found.params, lost


def higher_by_formula(
    dist: Any, data: Any, neg_ll: float
) -> "tuple[float, npt.NDArray] | None":
    """The offset, and the shape and rate, of a Gamma at the highest peak of
    its likelihood on complete ``data``, where that is above a fit with
    ``neg_ll`` by more than rounding, or that fit ran onto the first failure;
    else ``None``."""
    if family_of(dist) != "Gamma_":
        return None
    found = formula_peak(dist, data)
    if found is None or found.params is None or found.gamma is None:
        return None
    with np.errstate(all="ignore"):
        at = float(
            dist._neg_ll_func(data, *found.params, found.gamma, 0.0, 1.0)
        )
    lost = _ROUNDING * (float(np.sum(data.n_o)) + abs(at))
    if np.isfinite(neg_ll) and not at < neg_ll - max(lost, 1e-9):
        return None
    return (found.gamma, found.params) if np.isfinite(at) else None
