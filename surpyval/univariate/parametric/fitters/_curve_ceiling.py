r"""A ceiling on the one curve of :mod:`._one_curve`: a proof that no member of
the family is more than a stated amount above a fit
(``docs/proofs/counting_peaks.rst``, Theorems 10a, 10b, 11 and 12).

The curve is the highest log-likelihood over ``k`` at each ``b``. Over a strip
of ``b`` take a line :math:`c(b)` for the log of ``k``, close to the best. The
log-likelihood along the line is bounded by its value and slope at the middle
and the largest second derivative over the strip. In ``k`` itself, in units of
the line's, the log-likelihood is concave. With the slope there at most ``s``
in size, and the second derivative at most ``-m`` for ``k`` from ``1 - f`` to
``1 + f``, a better ``k`` adds no more than :math:`s^2 / 2m` where :math:`s / m
\le f`; and a smaller one never more than ``s``. Strips whose ceiling is not
below the fit are cut. The line is a guess in plain numbers, and a bad one
gives a ceiling that is too high, never one too low.

*The derivatives.* With :math:`\zeta = c + \log E(p, q)` for a stretch of ages,
the slope of :math:`\log E` in ``b`` is the mean of ``y`` over it under the
weight :math:`e^{b y}` and its second derivative the variance. For
:math:`v = e^\zeta` and :math:`\eta = v / (e^v - 1)`, :math:`\log(1 - e^{-v})`
has the slope :math:`\eta` in :math:`\zeta` and the second derivative
:math:`\eta (1 - v - \eta)`; in ``v`` it has the second derivative
:math:`(\chi(v) - 1) / v^2`, :math:`\chi(v) = 1 - ((v / 2) / \sinh(v / 2))^2`.
The mean rises with ``b`` and the variance falls with its size, so the ranges
over a strip are those of its ends.

The ages on the law's own scale, as doubles, are taken for the data.
"""

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters import (
    _logistic_ceiling,
    _normal_ceiling,
)
from surpyval.univariate.parametric.fitters._one_curve import (
    _NORMAL,
    Curve,
    _some_rows,
    curve_of,
    follow,
    likelihood,
    member_at,
)
from surpyval.univariate.parametric.fitters._strips import edges_about
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    FAR_FOR_A_PROOF,
    best_limit,
    likelihood_at,
    limits_bound,
    number_to_beat,
    rounding_share,
    rows_of,
)
from surpyval.utils.enclosures import (
    Iv,
    choose,
    exp,
    exp_ratio_at,
    log,
    log1mexp,
    trusted,
)
from surpyval.utils.own_law import known_class

Array = npt.NDArray

#: The log of a cumulative hazard that is next to none, the least looked at
_LEAST = -6.9


class _Stretches(NamedTuple):
    """Stretches of ages, one for each row: where they end, how long they are,
    whether they run from the start of time, and whether there is one at
    all."""

    top: Array
    span: Array
    whole: Array
    there: Array


class _At(NamedTuple):
    """What is known of the logs of the ``E`` of some stretches at some ``b``:
    the log, its slope and its second derivative."""

    log: Iv
    mean: Iv
    varies: Iv


class Side(NamedTuple):
    """The rows for ``b`` of one sign, on ages from the one that most units
    speak of: the stretches before each range, across it and across its window,
    and the exact failures. For ``b`` below 0 the ages are turned round."""

    before: _Stretches
    across: _Stretches
    window: _Stretches
    exact: Array
    ages: Array
    n: Array
    density: float
    middle: float
    curve: Curve
    sign: int


def side_of(curve: Curve, sign: int = 1) -> Side:
    """The rows of ``curve`` for ``b`` above 0 or, with a ``sign`` of -1,
    below."""
    # (a unit of age for which the size of a large b does not matter)
    ends = np.concatenate(curve[:4])
    known = np.isfinite(ends)
    ages, at = np.unique(ends[known], return_inverse=True)
    weight = np.bincount(at, weights=np.tile(curve.n, 4)[known])
    middle = float(ages[np.argmax(weight)])
    opens, start, end, closes = (v - middle for v in curve[:4])
    if sign < 0:
        opens, start, end, closes = -opens, -start, -end, -closes

    def stretch(
        low: Array, high: Array, span: Array, there: Array
    ) -> _Stretches:
        # (its end is where the integrand is the largest)
        first, last = (low, high) if sign > 0 else (high, low)
        whole = np.isneginf(first)
        return _Stretches(
            np.where(there, last, 0.0),
            np.where(there & ~whole, span, 1.0),
            whole & there,
            there,
        )

    ended = ~curve.exact & np.isfinite(end)
    return Side(
        stretch(opens, start, curve.before, curve.before > 0),
        stretch(start, end, curve.across, ended),
        stretch(opens, closes, curve.window, np.isfinite(closes)),
        curve.exact.astype(float),
        np.where(curve.exact, start, 0.0),
        curve.n,
        curve.density,
        middle,
        curve,
        sign,
    )


_RATIO = [exp_ratio_at(k) for k in range(3)]
_ULP = float(np.finfo(float).eps)


def known_at(some: _Stretches, b: Array) -> _At:
    """The logs of the ``E`` at the numbers ``b``, a column."""
    at = Iv(b)
    top, span = Iv(some.top), Iv(some.span)
    # The product is rounded. The size of the j-th derivative R_j of the mean
    # of e^{-s u} over s from 0 to 1 is the mean of s^j e^{-s u}, and u |R_j'|
    # is at most (j + 1) |R_j|: half a unit in the last place of u is at most
    # as many of R_j
    u = b * some.span
    r0, r1, r2 = (
        f(Iv(u)) * Iv(1.0 - 4 * _ULP, 1.0 + 4 * _ULP) for f in _RATIO
    )
    whole = some.whole
    size = at * top + choose(whole, -log(at), log(r0) + log(span))
    mean = r1 / r0
    varies = (r2 / r0 - mean.square()).clip(low=0.0, high=0.25)
    one = at.inverse()
    return _At(
        size,
        top + choose(whole, -one, span * mean),
        choose(whole, one.square(), span.square() * varies),
    )


def etas_of(v: Iv) -> "tuple[Iv, Iv]":
    """The first two derivatives of ``log(1 - e^{-v})`` in ``log v``: ``eta =
    v / (e^v - 1)``, which falls from 1 to 0, and ``eta (1 - v - eta)``, whose
    second factor falls from 0."""

    def at(x: Iv) -> Iv:
        # (e^{-x} over the mean of e^{-s x} over s from 0 to 1)
        near = Iv(np.minimum(x.lo, 700.0))
        out = exp(-near) / _RATIO[0](near)
        return choose(x.lo > 700.0, Iv(np.zeros(()), np.full((), 1e-300)), out)

    eta = _falls(at, v).clip(low=0.0, high=1.0)
    rest = _falls(lambda x: 1.0 - x - at(x), v).clip(high=0.0)
    two = eta * rest
    # Its size is at most v eta, which falls from v = 2 on
    start = Iv(np.clip(v.lo, 2.0, 700.0))
    most = np.where(v.lo > 700.0, 1e-290, (start * at(start)).hi)
    return eta, Iv(
        np.where(v.lo >= 2.0, np.maximum(two.lo, -most), two.lo), two.hi
    )


def _falls(f: "Callable[[Iv], Iv]", x: Iv) -> Iv:
    a, b = f(Iv(x.lo)), f(Iv(x.hi))
    return Iv(b.lo, a.hi)


def sizes_of(z: Iv) -> Iv:
    """``e^z``."""
    out = exp(Iv(np.minimum(z.lo, 600.0), np.minimum(z.hi, 600.0)))
    return Iv(out.lo, np.where(z.hi > 600.0, np.inf, out.hi))


class _Strip(NamedTuple):
    """The three kinds of stretch at the middles of the strips and at both
    their ends, and how far the ends are."""

    middle: "Sequence[_At]"
    mean: "Sequence[Iv]"
    varies: "Sequence[Iv]"
    step: Iv


def stretches_of(side: Side, lo: Array, mid: Array, hi: Array) -> _Strip:
    kinds = (side.before, side.across, side.window)
    middle = [known_at(one, mid) for one in kinds]
    low = [known_at(one, lo) for one in kinds]
    high = [known_at(one, hi) for one in kinds]
    return _Strip(
        middle,
        [Iv(a.mean.lo, b.mean.hi) for a, b in zip(low, high)],
        [Iv(b.varies.lo, a.varies.hi) for a, b in zip(low, high)],
        Iv((Iv(lo) - Iv(mid)).lo, (Iv(hi) - Iv(mid)).hi),
    )


def only_rows(some: _Stretches, x: Iv) -> Iv:
    """``x``, and 0 for the rows that have no such stretch."""
    return Iv(np.where(some.there, x.lo, 0.0), np.where(some.there, x.hi, 0.0))


def _aside(side: Side, sizes: "Sequence[Iv]") -> Iv:
    """The slope in the log of ``k``, a number for each strip, from the
    hazards over the stretches."""
    before, across, window = sizes
    gain = side.exact + only_rows(side.across, etas_of(across)[0])
    loss = only_rows(side.window, etas_of(window)[0]) + only_rows(
        side.before, before
    )
    return (side.n * (gain - loss)).sum()


def value_at(side: Side, b: Array, c: Array, logs: "Sequence[Iv]") -> Iv:
    """The log-likelihood at the middles: ``logs`` are those of the hazards."""

    def chance(z: Iv) -> Iv:
        # log(1 - e^{-v}), also where v is next to nothing
        small = z.hi < 0.0
        low = Iv(np.where(small, z.lo, 0.0), np.where(small, z.hi, 0.0))
        ratio = _falls(_RATIO[0], exp(low))
        return choose(
            small,
            low + log(ratio),
            log1mexp(sizes_of(choose(small, Iv(1.0), z))),
        )

    before, across, window = logs
    exact = side.exact * (Iv(c) + Iv(b) * Iv(side.ages))
    terms = exact + only_rows(side.across, chance(across))
    terms = terms - only_rows(side.window, chance(window))
    terms = terms - only_rows(side.before, sizes_of(before))
    return (side.n * terms).sum() + side.density


class _Numbers(NamedTuple):
    """Of the three kinds of stretch in plain numbers at the middles: the
    log-likelihood's slope and second derivative in the log of ``k``, and the
    derivative of that slope in ``b``."""

    slope: Array
    bend: Array
    across: Array


def _numbers(side: Side, c: Array, middle: "Sequence[_At]") -> _Numbers:
    slope = side.exact
    bend = turn = np.zeros(1)
    kinds = (side.before, side.across, side.window)
    for j, (some, one) in enumerate(zip(kinds, middle)):
        v = np.exp(np.minimum(one.log.mid + c, 600.0))
        if j:
            low = np.maximum(v, 1e-8)
            eta = np.where(v < 1e-8, 1.0 - 0.5 * v, low / np.expm1(low))
            two = np.where(v < 1e-6, -0.5 * v, eta * (1.0 - v - eta))
            sign = 1.0 if j == 1 else -1.0
            first, two = sign * eta, sign * two
        else:
            first = two = -v
        slope = slope + np.where(some.there, first, 0.0)
        bend = bend + np.where(some.there, two, 0.0)
        turn = turn + np.where(some.there, two * one.mean.mid, 0.0)
    return _Numbers(
        *(
            np.sum(side.n * x, axis=1, keepdims=True)
            for x in (slope, bend, turn)
        )
    )


def _line(
    side: Side, b: Array, middle: "Sequence[_At]", small: float = _LEAST
) -> "tuple[Array, Array]":
    """The line at the middles and its slope: close to the best ``k``, or
    where that is next to 0, at a ``small`` one."""
    signed = side.sign * b[:, 0]
    c = follow(side.curve, signed).log_k + signed * side.middle
    logs = [
        np.where(some.there, one.log.hi, -np.inf)
        for some, one in zip((side.before, side.across, side.window), middle)
    ]
    # (the largest hazard of any stretch, over all of them)
    every = np.concatenate(logs, axis=1)
    largest = np.argmax(every, axis=1)[:, None]
    least = small - np.take_along_axis(every, largest, axis=1)[:, 0]
    means = np.concatenate(
        [np.broadcast_to(one.mean.mid, one.log.shape) for one in middle],
        axis=1,
    )
    held = -np.take_along_axis(means, largest, axis=1)
    c = np.where(np.isfinite(c), np.maximum(c, least), least)[:, None]
    for _ in range(2):
        at = _numbers(side, c, middle)
        step = -at.slope / at.bend
        good = (at.bend < 0) & (np.abs(step) < 0.1) & (c > least[:, None])
        c = np.where(good, c + step, c)
    at = _numbers(side, c, middle)
    turn = -at.across / at.bend
    good = (at.bend < 0) & (np.abs(at.slope) < 1e-3 * np.sum(side.n))
    good &= np.isfinite(turn) & (c > least[:, None])
    # (at the small one, the line along which that hazard stays as it is)
    return c, np.where(good, turn, np.where(c <= least[:, None], held, 0.0))


def second_derivative(
    side: Side,
    sizes: "Sequence[Iv]",
    rates: "Sequence[Iv]",
    varies: "Sequence[Iv]",
) -> "tuple[Iv, Iv]":
    """Over the strips: the second derivative along the line, and the
    derivative along it of the slope in the log of ``k``."""
    v, b, w = sizes
    whole = -only_rows(side.before, v * (rates[0].square() + varies[0]))
    cross = -only_rows(side.before, v * rates[0])
    for some, size, rate, vary, sign in (
        (side.across, b, rates[1], varies[1], 1.0),
        (side.window, w, rates[2], varies[2], -1.0),
    ):
        eta, two = etas_of(size)
        whole = whole + sign * only_rows(
            some, two * rate.square() + eta * vary
        )
        cross = cross + sign * only_rows(some, two * rate)
    return (side.n * whole).sum(), (side.n * cross).sum()


def _chi(v: Array) -> "tuple[Array, Array]":
    """Below and above ``1 - ((v / 2) / sinh(v / 2))^2`` at numbers ``v``. It
    rises from 0 to 1, and over ``v^2`` it falls from 1 / 12."""
    x = Iv(np.minimum(v, 700.0))
    size = 1.0 - exp(-x) / _RATIO[0](x).square()
    small = Iv(np.minimum(v, 0.1)).square()
    # (v^2 / 12 - v^4 / 240 + ..., of falling terms of either sign)
    low = (small * (1.0 - small / 20.0) / 12.0).lo
    high = (small / 12.0).hi
    near = v <= 0.1
    return (
        np.where(near, low, np.clip(size.lo, 0.0, 1.0)),
        np.where(near, high, np.clip(size.hi, 0.0, 1.0)),
    )


def _bend_by_rows(side: Side, sizes: "Sequence[Iv]", far: Array) -> Array:
    """:func:`_bend_in_k` with each range beside its own window: no row's part
    is below 0 then (``docs/proofs/solved_many_peaks.rst``, Lemma 4 (a))."""
    _, across, window = sizes
    up = Iv(1.0 + far[:, None])
    down = Iv(np.maximum(1.0 - far[:, None], 0.0))
    exact, ranged = side.exact > 0, side.across.there
    shut = side.window.there
    seen = Iv(_chi((Iv(window.lo) * up).lo)[0]) / up.square()
    given = np.where(shut, seen.lo, (1.0 / up.square()).lo)
    longest = np.where(ranged, across.hi, 0.0)
    whole = Iv(_chi((Iv(longest) * down).hi)[1]) / down.square()
    most = (Iv(longest).square() / 12.0).hi
    # (the first is no bound where k can go to 0)
    most = np.where(far[:, None] < 1.0, np.minimum(whole.hi, most), most)
    apart = (Iv(given) - Iv(most)).lo
    left = 1.0 - Iv(_chi((Iv(longest) * up).hi)[1])
    beside = np.where(shut, 0.0, np.maximum((left / up.square()).lo, 0.0))
    terms = np.where(exact, given, 0.0)
    terms = np.where(ranged, np.maximum(apart, beside), terms)
    return (side.n * Iv(terms)).sum().lo


def _bend_in_k(side: Side, sizes: "Sequence[Iv]", far: Array) -> Array:
    """The least that minus the second derivative in ``k`` is over the strips,
    for ``k`` in units of the line's from ``1 - far``, or 0, to ``1 + far``. In
    those units it is the count of the failures in no shut window over ``k^2``,
    and for each shut window :func:`_chi` over ``k^2``, less the same for a
    range."""
    if side.curve.by_rows:
        return _bend_by_rows(side, sizes, far)
    _, across, window = sizes
    up = Iv(1.0 + far[:, None])
    down = Iv(np.maximum(1.0 - far[:, None], 0.0))
    failed = side.exact + side.across.there
    # (a shut window is of a unit that failed)
    alone = float(np.sum(side.n * failed) - np.sum(side.n * side.window.there))
    if np.any(side.n != np.rint(side.n)):
        # (sums of whole numbers are exact, and those of weights are not)
        alone -= 4.0 * _ULP * len(side.n) * float(np.sum(side.n))
    # Each of the others is v^2 times a function of k v that falls
    seen = Iv(_chi((Iv(window.lo) * up).lo)[0]) / up.square()
    longest = np.where(side.across.there, across.hi, 0.0)
    whole = Iv(_chi((Iv(longest) * down).hi)[1]) / down.square()
    most = (Iv(longest).square() / 12.0).hi
    # (the first is no bound where k can go to 0)
    most = np.where(far[:, None] < 1.0, np.minimum(whole.hi, most), most)
    terms = Iv(np.where(side.window.there, seen.lo, 0.0)) - Iv(most)
    least = (Iv(max(alone, 0.0)) / up.square()).lo[:, 0]
    return ((side.n * terms).sum() + Iv(least)).lo


def highest_step(slope: Iv, bend: Array, step: Iv) -> Array:
    """The most that ``s t + m t^2 / 2`` is over the ``t`` of ``step``, for
    slopes ``s`` in ``slope`` and ``m`` at most ``bend``."""
    out = np.zeros(len(bend))
    for a, far in ((slope.hi, step.hi[:, 0]), (-slope.lo, -step.lo[:, 0])):
        a, m = np.maximum(a, 0.0), bend
        top = (Iv(a).square() / (2.0 * Iv(np.where(m < 0, -m, 1.0)))).hi
        end = (Iv(far) * (Iv(a) + 0.5 * Iv(far) * Iv(m))).hi
        # (where the top is inside, or may be, by rounding)
        inside = (m < 0) & (a <= -m * far * (1.0 + 1e-12))
        out = np.maximum(out, np.where(inside, top, end))
    return out


def _better(side: Side, sizes: "Sequence[Iv]", off: Iv) -> Array:
    """What a better ``k`` can add to the line, whose slope in the log of
    ``k`` is in ``off``: that is the slope in ``k`` in units of the line's."""
    up, down = np.maximum(off.hi, 0.0), np.maximum(-off.lo, 0.0)
    slope = np.maximum(up, down)
    # The log-likelihood is concave in k, and k can go to 0
    out = np.where(up == 0, down, np.inf)
    far = np.full(len(up), 1.0)
    for _ in range(3):
        bend = _bend_in_k(side, sizes, far)
        some = Iv(np.where(bend > 0, bend, 1.0))
        # (the best is then no further than that)
        reach = (Iv(slope) / some).hi
        holds = (bend > 0) & (1.001 * reach <= far)
        top = (Iv(slope).square() / (2.0 * some)).hi
        out = np.where(holds, np.minimum(out, top), out)
        # Again with a range that is as wide as need be
        far = np.where(bend > 0, 2.0 * reach, 0.1 * far)
        far = np.clip(far, 1e-12, 1e6)
    return out


#: How much larger each ``k`` is than the last on the way to one at which the
#: likelihood falls, and how many there are at most
_LARGER, _WAYS = 4.0, 40


def _better_far_on(
    side: Side,
    at: "Sequence[Iv]",
    sizes: "Sequence[Iv]",
    rates: "Sequence[Iv]",
    varies: "Sequence[Iv]",
    step: "Iv | None",
    off: Iv,
) -> Array:
    """What a better ``k`` can add, by the slope at some ``k`` ever larger, up
    to one at which it is shown to be below 0
    (``docs/proofs/solved_many_peaks.rst``, Lemma 4 (b)). The curvature can be
    next to nothing, with every hazard very large or very small, and
    :func:`_better` shows nothing then. ``at`` are the hazards at the middle
    of each strip and ``sizes`` those all over it, or with no ``step`` both
    are."""
    up = Iv(np.maximum(off.hi, 0.0))
    gain, down = np.zeros(len(off.lo)), np.maximum(-off.lo, 0.0)
    falls, x = up.hi == 0, 1.0
    # (what adds more than that is of no use)
    units = float(np.sum(side.n))
    for _ in range(_WAYS):
        # (from one k to the next the slope in k is at most what it is at the
        # first)
        gain = np.where(falls, gain, (Iv(gain) + (_LARGER - 1.0) * up).hi)
        x *= _LARGER
        there = _aside(side, [one * x for one in at])
        if step is not None:
            larger = [one * x for one in sizes]
            drift = second_derivative(side, larger, rates, varies)[1]
            there = there + step * drift
        falls = falls | (there.hi < 0)
        up = Iv(np.maximum(there.hi, 0.0))
        if np.all(falls | ~np.isfinite(up.hi) | (gain > units)):
            break
    out = np.where(falls, np.maximum(gain, down), np.inf)
    return np.where(np.isnan(out), np.inf, out)


class _Along(NamedTuple):
    """Over strips: the log-likelihood on the line at the middle, its slope
    there, its second derivative along the line, how far the ends are, and
    what a better ``k`` adds."""

    value: Iv
    slope: Iv
    bend: Iv
    step: Iv
    more: Iv


def over_strips(side: "Side | Sequence[Side]", lo: Array, hi: Array) -> Array:
    """For each strip from ``lo`` to ``hi`` of ``b`` (of its size, for a side
    below 0) a number that the log-likelihood does not pass at any ``k``;
    infinite where none is shown. For several sides that of their sum, each
    with a ``k`` of its own and ``b`` in common: what one gains along ``b``
    another loses."""
    sides = [side] if isinstance(side, Side) else side
    each = [_along(one, lo, hi) for one in sides]
    with np.errstate(all="ignore"):
        first = each[0]
        value, slope, bend, more = (
            first.value,
            first.slope,
            first.bend,
            first.more,
        )
        for one in each[1:]:
            value, slope = value + one.value, slope + one.slope
            bend, more = bend + one.bend, more + one.more
        out = (value + Iv(highest_step(slope, bend.hi, first.step)) + more).hi
    return np.where(np.isnan(out), np.inf, out)


def _lines(some: Iv, left: Array) -> Iv:
    """The lines ``left`` of ``some``, one for each strip, or the one that is
    the same for all of them."""
    lo, hi = np.atleast_2d(some.lo), np.atleast_2d(some.hi)
    return some if len(lo) == 1 else Iv(lo[left], hi[left])


def _along(side: Side, lo: Array, hi: Array) -> _Along:
    lo, hi = (np.asarray(v, dtype=float)[:, None] for v in (lo, hi))
    mid = 0.5 * (lo + hi)
    with np.errstate(all="ignore"):
        middle, mean, varies, h = stretches_of(side, lo, mid, hi)
        c, turn = _line(side, mid, middle)
        # (all the ages are within 1 of 0, so the line is no steeper than that
        # but where the best k leaves 0, and its log has no end: a line as
        # steep as that says little of a strip of some length)
        steep = (np.abs(turn) > _STEEP) & (np.abs(turn) * (hi - lo) > _FAR)
        turn = np.where(steep, 0.0, turn)
        a0, a1, a2 = (one.log + Iv(c) for one in middle)
        value = value_at(side, mid, c, (a0, a1, a2))
        # Along the line: the slope at the middle and the second derivative
        d = Iv(turn)
        g0, g1, g2 = (one.mean + d for one in middle)
        s0, s1, s2 = (sizes_of(one) for one in (a0, a1, a2))
        slope = side.exact * (Iv(side.ages) + d) - only_rows(
            side.before, s0 * g0
        )
        slope = slope + only_rows(side.across, etas_of(s1)[0] * g1)
        slope = slope - only_rows(side.window, etas_of(s2)[0] * g2)
        r0, r1, r2 = (one + d for one in mean)
        z = (a0 + h * r0, a1 + h * r1, a2 + h * r2)
        sizes = (sizes_of(z[0]), sizes_of(z[1]), sizes_of(z[2]))
        bend, drift = second_derivative(side, sizes, (r0, r1, r2), varies)
        # What a better k adds
        step = Iv(h.lo[:, 0], h.hi[:, 0])
        off = _aside(side, (s0, s1, s2)) + step * drift
        more = _better(side, sizes, off)
        left = np.flatnonzero(~np.isfinite(more))
        if side.curve.by_rows and len(left):
            at, all_over, turns, spread = (
                [_lines(one, left) for one in some]
                for some in ((s0, s1, s2), sizes, (r0, r1, r2), varies)
            )
            step = Iv(step.lo[left], step.hi[left])
            off = Iv(off.lo[left], off.hi[left])
            more[left] = _better_far_on(
                side, at, all_over, turns, spread, step, off
            )
        return _Along(
            value,
            (side.n * slope).sum(),
            bend,
            h,
            Iv(np.zeros(len(more)), more),
        )


# The two ends, and the walk between them
# ---------------------------------------


def ceiling_to(side: Side, v: float) -> float:
    """A number that the log-likelihood does not pass at any ``b`` from 0 to
    ``v`` (Theorem 11 (a))."""
    if side.curve.by_rows:
        # (where the best k goes to 0 with v, so does the one that is held)
        way = min(np.log(v), 0.0)
        whole = np.isneginf(side.curve.opens)
        if not np.any(side.before.whole) and np.any(whole):
            # Units watched from the start of time of which none is known to
            # have been running at some age: they add at most 0, and are left
            # out, as their hazards are infinite at a slope of 0
            keep = np.flatnonzero(~whole)
            some = _some_rows(side.curve, keep, side.n[keep])
            side = side_of(some, side.sign)
        held = (_LEAST, _LEAST + way, _LEAST + 2.0 * way)
        return min(_ceiling_to(side, v, small) for small in held)
    return _ceiling_to(side, v)


def _ceiling_to(side: Side, v: float, small: float = _LEAST) -> float:
    """:func:`ceiling_to` with the log of ``k`` held at the best one's at
    ``v``, or at a ``small`` one."""
    at, b = np.array([[v]]), Iv(np.zeros((1, 1)), np.full((1, 1), v))
    kinds = (side.before, side.across, side.window)
    with np.errstate(all="ignore"):
        top = [known_at(one, at) for one in kinds]
        c = _line(side, at, top, small)[0]
        # In the scale of k / b where a unit was watched from the start of
        # time and did not simply fail
        by_rate = bool(np.any(side.before.whole))
        c = c - np.log(v) * by_rate
        # (log b, from minus infinity)
        log_b = Iv(np.full((1, 1), -np.inf), log(Iv(at)).hi)
        logs, ratios = [], []
        for some, one in zip(kinds, top):
            # Those without a log b: E over 1 / b, or E
            middle = Iv(some.top) - 0.5 * Iv(some.span)
            mean = Iv(middle.lo, np.maximum(one.mean.hi, middle.hi))
            plain = choose(
                some.whole, b * Iv(some.top), log(Iv(some.span)) + b * mean
            )
            ratios.append(plain)
            if by_rate:
                size = choose(some.whole, plain, plain + log_b)
            else:
                size = choose(some.whole, plain - log_b, plain)
            logs.append(size + Iv(c))
        sizes = [sizes_of(one) for one in logs]
        value = most_at_0(side, b, c, log_b, by_rate, sizes, ratios)
        off = _aside(side, sizes)
        more = _better(side, sizes, off)
        if side.curve.by_rows and not np.isfinite(more[0]):
            # (over all of the strip at once)
            more = _better_far_on(side, sizes, sizes, (), (), None, off)
        out = float((Iv(value) + Iv(more[0])).hi)
    return np.inf if np.isnan(out) else out


def most_at_0(
    side: Side,
    b: Iv,
    c: Array,
    log_b: Iv,
    by_rate: bool,
    sizes: "Sequence[Iv]",
    ratios: "Sequence[Iv]",
) -> float:
    """The most that the log-likelihood is over the ``b`` from 0 on, with the
    log of ``k`` (or of ``k / b``, ``by_rate``) at ``c``. In the chance of a
    range given a shut window the ``k`` cancels, and so does what goes to 0 or
    infinity with ``b``."""
    before, across, window = sizes
    _, inside, all_of_it = ratios
    exact = side.exact > 0

    def shares(v: Iv) -> Iv:
        # log of (1 - e^{-v}) / v, which falls from 0
        x = Iv(np.minimum(v.lo, 700.0), np.minimum(v.hi, 700.0))
        return log(_falls(_RATIO[0], x))

    zero = Iv(np.zeros(()))
    rate = Iv(c) + b * Iv(side.ages) + (log_b if by_rate else zero)
    alone = np.where(exact, rate.hi, 0.0)
    # (an exact failure is a range of the length 1 in this)
    whole_b, whole_w = side.across.whole, side.window.whole
    seen = choose(exact, b * Iv(side.ages), inside + shares(across))
    ratio = seen - all_of_it - shares(window)
    off = whole_w.astype(int) - (whole_b & ~exact).astype(int)
    ratio = choose(off == 1, ratio + log_b, ratio)
    ratio = choose(off == -1, ratio - log_b, ratio)
    chance = log1mexp(across).hi
    alone = np.where(side.across.there, np.fmin(chance, 0.0), alone)
    # (a unit still running in a shut window has a range up to its end, which
    # is a row with an end)
    shut = side.window.there & (exact | side.across.there)
    given = np.where(exact, ratio.hi, np.minimum(ratio.hi, 0.0))
    lived = np.where(side.before.there, before.lo, 0.0)
    terms = (Iv(np.where(shut, given, alone)) - Iv(lived)).hi
    terms = np.where(np.isnan(terms), np.inf, terms)
    return float(((side.n * Iv(terms)).sum() + side.density).hi[0])


def _worse_rows(side: Side) -> "Side | None":
    """For rows without exact failures, others whose curve falls from any
    ``b`` on and is above theirs there (Theorem 11 (b)); ``None`` where there
    are none."""
    curve = side.curve
    opens, start, end, closes = curve[:4]
    early, late = end < closes, start > opens
    if curve.exact.any() or not (early.any() and late.any()):
        return None
    q, p = float(np.min(end[early])), float(np.max(start[late]))
    if q > p:
        # (one age explains every row)
        return None
    age = 0.5 * (q + p)
    one = early & (end <= age)
    two = ~one & late & (start >= age)
    some, low = one | two, np.full(len(end), -np.inf)
    far = np.full(len(end), np.inf)
    return side_of(
        curve._replace(
            opens=np.where(one, low, opens)[some],
            start=np.where(one, low, start)[some],
            end=np.where(one, end, far)[some],
            closes=np.where(one, closes, far)[some],
            before=np.where(one, 0.0, curve.before)[some],
            across=far[some],
            window=far[some],
            exact=curve.exact[some],
            n=curve.n[some],
        )
    )


def ceiling_from(side: Side, B: float) -> float:
    """A number that the log-likelihood does not pass at any ``b`` from ``B``
    up; infinite where none is shown (Theorem 11 (b) and (c))."""
    curve = side.curve
    opens, start, end, closes = curve[:4]
    if not curve.exact.any():
        worse = _worse_rows(side)
        at = np.array([B])
        return (
            np.inf if worse is None else float(over_strips(worse, at, at)[0])
        )
    early, late = end < closes, start > opens
    if not (early.any() and late.any()):
        return np.inf
    q, p = float(np.min(end[early])), float(np.max(start[late]))
    exact, n = curve.exact, curve.n
    if not q < p:
        # (one age explains every row)
        return np.inf
    if not np.all(curve.before[exact] > 0):
        # (the theorem has each known age after the start of its window)
        return np.inf
    # Plain numbers, and a margin far beyond their rounding
    first, last = early & (end == q), late & (start == p)
    G, N = 0.5 * (p - q), float(np.sum(n[exact]))

    def kappa(x: Array) -> Array:
        return -np.expm1(-B * x)

    with np.errstate(all="ignore"):
        room = curve.closes[first] - q
        each: float = N * np.log(B) - float(
            np.sum(n[exact] * np.log(kappa(curve.before[exact])))
        )
        g = min(0.5 * G, float(np.min(room)))
        one_way = each + float(
            np.sum(
                n[first]
                * (np.log(1.6) - B * g - np.log(kappa(curve.window[first])))
            )
        )
        holds = B * g * float(np.sum(n[first])) > N
        zeta = float(np.min(kappa(curve.before[last])))
        zeta *= float(np.exp(min(1.5 * B * G, 700.0)))
        many = float(np.sum(n[last]))
        holds &= zeta >= 2.0 and 1.5 * G * B * (zeta - 1.0) * many > N
        other = each - many * (zeta - np.log(zeta) - 0.46)
    top = max(one_way, other)
    if not holds or not np.isfinite(top):
        return np.inf
    top += curve.density
    return top + 1e-9 * (1.0 + abs(top) + abs(each) + abs(curve.density))


def _falling(side: Side, B: float, age: "float | None" = None) -> float:
    """A number that the log-likelihood of a Gompertz does not pass at any
    ``b`` from ``-B`` down; infinite where none is shown (Theorem 12). With an
    ``age`` the units that had failed by then or were running are weighed as
    of that age, and not of the first (``docs/proofs/solved_gompertz.rst``,
    Lemma 2)."""
    curve = side.curve
    opens, start, end, closes = curve[:4]
    n, exact = curve.n, curve.exact
    first = float(np.min(opens))
    inside = (start > opens) & np.isfinite(end)
    if np.any(exact & (B * curve.before < 1.0)):
        return np.inf
    total = Iv(np.zeros(1))
    with np.errstate(all="ignore"):
        if inside.any():
            gone = B * Iv(curve.before[inside])
            terms = -gone - log1mexp(gone)
            terms = terms + log(Iv(B)) * exact[inside].astype(float)
            total = total + (n[inside] * terms).sum()
        failed = (start == opens) & np.isposinf(closes) & np.isfinite(end)
        running = (start > opens) & np.isposinf(end) & (opens == first)
        if age is not None:
            first = age
            failed &= opens >= age
            running = (start > opens) & np.isposinf(end) & (opens <= age)
        if failed.any() and running.any():
            total = total + Iv(
                np.zeros(1), _most_of_all(side, B, first, failed, running)
            )
        out = float((total + side.density).hi[0])
    return np.inf if np.isnan(out) else out


def _most_of_all(
    side: Side, B: float, first: float, failed: Array, running: Array
) -> Array:
    """The most that the units ``failed`` and those still ``running`` add, over
    the hazard ``x`` that is to come from the ``first`` age on: a concave
    function, below its tangent anywhere."""
    curve = side.curve
    left = exp(-B * (Iv(curve.opens[failed]) - first))
    lived = 1.0 - exp(-B * (Iv(curve.start[running]) - first))
    before = curve.opens[running] < first
    if before.any():
        # (more was to come for those that entered before; a part of it, where
        # it is out of the range of the numbers, gives a ceiling as well)
        more = (B * (first - Iv(curve.opens[running]))).lo
        more = np.clip(np.where(before, more, 0.0), 0.0, 600.0)
        own = 1.0 - exp(-B * Iv(curve.before[running]))
        lived = choose(before, exp(Iv(more)) * own, lived)
    lost = (curve.n[running] * lived).sum()
    n = curve.n[failed]

    def slope(x: float) -> Iv:
        return (n * etas_of(x * left)[0]).sum() / x - lost

    # (where the slope is 0 is looked for in plain numbers, and then enclosed)
    near, weights, gone = left.mid, np.asarray(n, float), float(lost.mid)
    low, high = -690.0, 690.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        z = np.maximum(np.exp(middle) * near, 1e-300)
        with np.errstate(all="ignore"):
            eta = np.where(z < 700.0, z / np.expm1(np.minimum(z, 700.0)), 0.0)
        up = float(np.sum(weights * eta)) / np.exp(middle) > gone
        low, high = (middle, high) if up else (low, middle)
    a, b = float(np.exp(low - 1e-6)), float(np.exp(high + 1e-6))
    if not (slope(a).lo > 0 and slope(b).hi < 0):
        # (each adds at most 0)
        return np.zeros(1)
    value = (n * log1mexp(a * left)).sum() - a * lost
    top = (value + slope(a) * (Iv(b) - a)).hi
    return np.minimum(np.atleast_1d(top), 0.0)


#: Into how many a strip that is not settled is cut
_CUT = 3
#: A line steeper than this, that changes by more than that over a strip, is
#: replaced by a level one
_STEEP, _FAR = 2.0, 0.3
#: The strips worked out at once: this many, or as many as these numbers hold
_AT_ONCE, _NUMBERS = 64, 10_000
#: What such a step costs besides, in strips times rows
_A_STEP = 1_000


class Proof(NamedTuple):
    """How far above a fit any member can be at most, or ``None`` and ``why``
    not; the ``work``, in strips times rows (and :data:`_A_STEP`); and, for a
    Gompertz, the most that the log-likelihood is where the hazard falls ever
    more steeply."""

    gap: "float | None"
    why: str
    work: int
    falling: float = -np.inf


def _first_strips(
    side: Side, near: float, aim: float
) -> "tuple[Array, float] | str":
    """The edges of the first strips of one side, and the most that the
    log-likelihood is beyond them, below ``aim``; or why there are none."""
    ends, top = [], -np.inf
    gompertz = side.curve.family == "Gompertz_"
    out = ceiling_from if side.sign > 0 else _falling
    for bound, by, b, where in (
        (ceiling_to, 0.1, min(0.05, near / 20.0), "small"),
        (out, 2.0, max(8.0, 2.0 * near), "large"),
    ):
        if gompertz and bound is ceiling_to:
            # (0 is a slope like any other)
            ends.append(b)
            continue
        worse = _worse_rows(side) if bound is ceiling_from else None
        found = np.inf
        for _ in range(60):
            if worse is None:
                before, found = found, bound(side, b)
                if bound is _falling and before - found < 1e-9 * abs(found):
                    # (it falls all the way: here to a limit above the fit)
                    return "no ceiling is shown at large slopes"
            else:
                # (several at once, as one costs as much as eight)
                at = b * by ** np.arange(8.0)
                tops = over_strips(worse, at, at)
                first = int(np.argmax(tops < aim))
                b, found = float(at[first]), float(tops[first])
            if found < aim:
                break
            b *= by if worse is None else by**8
        else:
            return f"no ceiling is shown at {where} slopes"
        ends.append(b)
        top = max(top, found)
    edges = edges_about(ends[0], ends[1], near)
    return (np.append(0.0, edges) if gompertz else edges), top


def prove(
    curve: Curve,
    level: float,
    near: float,
    within: float = 1e-6,
    most: int = 2_000_000,
) -> Proof:
    """Whether no member is more than ``within`` above ``level``, the
    log-likelihood of a fit with ``b`` at ``near``. ``most`` is the work that
    it may take: where more is to be expected, none is done."""
    if not trusted():
        return Proof(None, "numpy is less exact here than is needed", 0)
    if curve.family not in ("Weibull_", "Gumbel_", "GumbelLEV_", "Gompertz_"):
        return Proof(None, "no ceiling is known for this family", 0)
    aim, top, work, falling = level + within, -np.inf, 0, -np.inf
    signs = (1, -1) if curve.family == "Gompertz_" else (1,)
    if _expected(curve) > most:
        return Proof(None, "the proof takes too much work", 0)
    for sign in signs:
        side = side_of(curve, sign)
        first = _first_strips(side, max(abs(near), 1e-3), aim)
        if isinstance(first, str):
            return Proof(None, first, work)
        edges, beyond = first
        top = max(top, beyond)
        falling = beyond if sign < 0 else falling
        done = _walk(
            curve,
            partial(over_strips, side),
            sign * edges,
            aim,
            _SLACK * most - work,
        )
        work += done.work
        if done.top is None:
            return Proof(None, done.why, work)
        top = max(top, done.top)
    gap = max(float(np.nextafter(top - level, np.inf)), 0.0)
    return Proof(gap, "", work, falling)


class _Walked(NamedTuple):
    """The highest ceiling of the strips, or ``None`` and ``why`` one could not
    be shown to be low enough; and the ``work``."""

    top: "float | None"
    why: str
    work: int


def _walk(
    curve: Curve,
    over: "Callable[[Array, Array], Array]",
    edges: Array,
    aim: float,
    most: float,
    size: "int | None" = None,
    step: int = _A_STEP,
) -> _Walked:
    """Every strip between two ``edges`` is cut until its ceiling, by ``over``,
    is below ``aim``. The edges are the ``b`` of the strips, or all the same
    below 0 where ``over`` takes their sizes. A strip is as much work as
    ``size``, or as the rows, and those worked out at once ``step`` more."""
    size = len(curve.n) if size is None else size
    many = max(_AT_ONCE, _NUMBERS // size)
    sign = -1.0 if edges[-1] < 0 else 1.0
    lo, hi = sign * edges[:-1], sign * edges[1:]
    top, work = -np.inf, 0
    while len(lo):
        steps = int(np.ceil(len(lo) / many))
        work += len(lo) * size + steps * step
        if work > most:
            return _Walked(None, "the proof takes too much work", work)
        tops = np.concatenate(
            [
                over(lo[i : i + many], hi[i : i + many])
                for i in range(0, len(lo), many)
            ]
        )
        done = tops < aim
        top = max(top, float(np.max(tops[done], initial=-np.inf)))
        lo, hi = lo[~done], hi[~done]
        if len(lo):
            found = follow(curve, sign * 0.5 * (lo + hi)).value
            if np.max(found) > aim:
                return _Walked(None, "another member is higher", work)
        if np.any(hi - lo <= 1e-12 * hi):
            return _Walked(None, "a strip could not be settled", work)
        part = np.linspace(lo, hi, _CUT + 1)
        part[0], part[-1] = lo, hi
        lo, hi = part[:-1].ravel(), part[1:].ravel()
    return _Walked(top, "", work)


#: A stretch of a Normal in one strip is as much work as this many rows here,
#: and the two ends as this many strips times rows
_A_STRETCH, _TWO_ENDS = 0.6, 1_000
#: The strips that a proof for data with one peak is expected to take: it
#: was enough for three in four of some 80 samples of 6 to 40 rows
_STRIPS = 130


def prove_normal(
    curve: Curve,
    level: float,
    near: float,
    within: float = 1e-6,
    most: int = 2_000_000,
) -> Proof:
    """:func:`prove` for a Normal and a LogNormal, by the ceilings of
    :mod:`._normal_ceiling`."""
    if not trusted():
        return Proof(None, "numpy is less exact here than is needed", 0)
    side = _normal_ceiling.side_of(curve)
    size = int(np.ceil(_A_STRETCH * len(side.rows.stretches.n)))
    if _STRIPS * size + _TWO_ENDS > most:
        return Proof(None, "the proof takes too much work", 0)
    aim = level + within
    first = _normal_ceiling.first_strips(side, near, aim)
    if isinstance(first, str):
        return Proof(None, first, 0)
    edges, beyond = first
    done = _walk(
        curve,
        partial(_normal_ceiling.over_strips, side, aim=aim),
        edges,
        aim,
        _SLACK * most - _TWO_ENDS,
        size,
        0,
    )
    work = done.work + _TWO_ENDS
    if done.top is None:
        return Proof(None, done.why, work)
    gap = float(np.nextafter(max(beyond, done.top) - level, np.inf))
    return Proof(max(gap, 0.0), "", work)


#: What is started may take this many times the work allowed, as it is near its
#: end where it was only a little more than expected
_SLACK = 1.25


def _expected(curve: Curve) -> int:
    """About the most work of a proof for data with one peak, by trying: few
    of some 300 samples of 10 to 120 rows took more. A Gompertz is followed on
    both sides of 0, and a GumbelLEV in windows that open late is cut finer."""
    if curve.family in ("Gompertz_", "GumbelLEV_"):
        return 100 * len(curve.n) + 3 * _A_STEP
    return 60 * len(curve.n) + 2 * _A_STEP


#: The boxes times ages of a Logistic or LogLogistic (``_logistic_ceiling``)
#: that take as long as a strip times a row here, about
_CELLS = 200


def ceiling_above(
    dist: Any, data: Any, params: npt.ArrayLike, neg_ll: float, most: int
) -> Proof:
    """How far any member of ``dist`` can be above the fit ``params``, whose
    negative log-likelihood is ``neg_ll``, on truncated ``data``
    (:func:`prove`)."""
    curve = curve_of(dist, data, FAR_FOR_A_PROOF)
    if curve is None:
        fit = dist, data, params, neg_ll
        found = _logistic_ceiling.ceiling_above(*fit, _CELLS * most)
        if found is not None:
            return Proof(found.gap, found.why, found.work // _CELLS)
        return Proof(None, "no ceiling is known for this family", 0)
    b, log_k = member_at(curve, params)
    # (far out the two are apart by the rounding of either)
    level = min(-neg_ll, float(likelihood(curve, b, log_k)[0]))
    if curve.family in _NORMAL:
        return prove_normal(curve, level, b, most=most)
    return prove(curve, level, b, most=most)


def an_end_is_far_off(dist: Any, data: Any) -> bool:
    """Whether some finite end of the rows is so far beyond the ages that it
    is no part of their scale (``_truncated_maximum.FAR_FOR_A_PROOF``)."""
    curve = curve_of(dist, data, FAR_FOR_A_PROOF)
    if curve is None:
        return False
    ends = np.concatenate(curve[:4])
    return bool(np.any(np.abs(ends[np.isfinite(ends)]) > 1.0))


def is_there_a_best(
    dist: Any, data: Any, params: npt.ArrayLike, proof: Proof
) -> bool:
    """Whether some member of ``dist`` is shown to be the best on truncated
    ``data``, by the fit ``params`` with the ceiling ``proof``.

    The ceiling alone does not show that. Where the likelihood rises towards a
    law that no member is, a spike at one age, say, a fit can be within the
    gap of the highest value and no member reach it. So the rows have to rule
    out every such limit, or the fit to be more likely than the best of them,
    beyond the rounding.

    Examples
    --------
    >>> from surpyval import SurpyvalData, Weibull
    >>> from surpyval.univariate.parametric.fitters._curve_ceiling import (
    ...     ceiling_above,
    ...     is_there_a_best,
    ... )
    >>> data = SurpyvalData([4, 7, 9, 12, 15], tr=40)
    >>> model = Weibull.fit(data)
    >>> fit = (Weibull, data, model.params)
    >>> proof = ceiling_above(*fit, model.neg_ll(), 9000)
    >>> is_there_a_best(*fit, proof)
    True
    """
    if known_class(dist) != "Gompertz_":
        limit = best_limit(dist, data)
        if limit is None or not limits_bound(dist, data):
            return False
        value = likelihood_at(dist, data, params)
        return bool(limit.passed or limit.beaten_by(value))
    # A Gompertz whose hazard rises is a Gumbel seen from the age 0 on, and
    # has its limits; so has one whose hazard is low at all ages. One that
    # falls has another, with every failure right after its entry.
    curve = curve_of(dist, data, FAR_FOR_A_PROOF)
    if curve is None:
        return False
    rows = rows_of(data, dist.support, rounding=rounding_share("age"))
    rows = rows._replace(
        start=np.maximum(rows.start, 0.0), tl=np.maximum(rows.tl, 0.0)
    )
    limit = number_to_beat(rows, False)
    value = float(likelihood(curve, *member_at(curve, params))[0])
    return limit.beaten_by(value) and limit._replace(
        log_likelihood=proof.falling
    ).beaten_by(value)
