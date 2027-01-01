"""The fit by moments (``how="MOM"``) of a Weibull with an offset to units seen
through windows.

The three equations are those of the mean, the spread and the skewness of the
ages, each given its window (``moments_in_windows``). At a held offset a
Weibull has two parameters, and the first two equations have one answer at
most, where the windows have an order in which their starts and ends both rise.
So the answers are where the third moment of that Weibull, a function of the
offset alone, is that of the ages.

*One window for all units* (Theorems 1 to 4 of
``docs/proofs/moments_offset_windows.rst``). Two offset Weibulls with the same
mean and mean square inside a window cross three times at least if they have
the same third moment too, and hardly any do:

- of the offsets that are not after the start of the window there is one answer
  at most;
- an answer with a shape of 1 or more is the only one;
- but for a shape of exactly 1: an Exponential loses no time by waiting, so
  each offset up to the start gives the same ages, and the offset can not be
  told.

With a late entry ``a`` and no end, whether there is an answer on either side
of ``a`` can be read off the ages: with ``c`` their standard deviation over
their mean, both from ``a`` on, and ``S(c)`` the skewness of the Weibull with
that ``c``, there is one that starts at ``a`` or later exactly if they are
skewed by ``S(c)`` or more, and one that starts earlier exactly if their
skewness is between ``S(c)`` and that of a limit: the Gompertz law with this
``c`` if it is below 1, and the Lomax law if it is above. So with ``c`` above 1
both can be: two answers.

*One window with an end* (Theorems 6 to 9). The skewness of the Weibulls with
the mean and the spread of the ages goes one way in the offset up to the start
of the window, and rises from there on. So there are two answers at most, one
on either side, and each is looked for between two offsets. Ages can be spread
wider than any offset Weibull with their mean, or skewed further to either side
than any with their mean and spread, and each of the three limits is the number
of a law that can be worked out: so that there is none is read off the ages.

*Windows of their own.* The offsets are looked along, at the starts of the
windows, between them, and where the third moment turns. That this finds all
the answers is not proven.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import optimize

from . import moments_in_windows as plain
from .moments_proof import _SHAPES as _OF_SHAPES
from .moments_proof import _offset_of

_Array = npt.NDArray[np.float64]

#: The offsets that are looked at are no further than this many standard
#: deviations before the mean of the ages
_FAR = 1e6
#: ... and for an offset Weibull that is only the nearest, than this
_NOT_SO_FAR = 1e3
#: The nearest that an offset comes to the age that it has to be below, as a
#: share of the distance of that age to the mean
_NEXT_TO = 1e-12
#: How many offsets are looked at, over all the stretches between starts, and
#: in each at the least
_LOOKS, _LEAST = 36, 5
#: A standard deviation over the mean is told from 1, and a skewness from a
#: limit's, if it is further from it than this
_TOLD = 1e-9
#: The share of the widest spread that the Weibull given for ages with a wider
#: one has (that with all of it has a shape of 0, or an offset without bound)
_NEARLY = 0.99
#: An answer's mean, spread and skewness, in standard deviations, are no
#: further from those of the ages than this, squared and added up
SAME = 1e-12
#: How far past the offset a window that starts at it can come out by rounding,
#: as a share of the distance to the mean
_ROUNDED = 4.5e-16


class Ages(NamedTuple):
    """The ages, measured from their mean in standard deviations."""

    #: The different windows, and the share of the units in each
    start: _Array
    end: _Array
    share: _Array
    #: The skewness of the ages
    skew: float
    #: The age that an offset has to be below
    first: float
    #: The mean and the standard deviation
    mean: float
    sd: float
    #: Whether the windows have an order in which starts and ends both rise
    ordered: bool


def ages_of(x: Any, n: Any, t: Any, first: float) -> "Ages | None":
    """The ages ``x``, which ``n`` units each had, seen through the windows
    ``t``, for offsets below ``first``; ``None`` where they have no spread."""
    x, n, t = (np.asarray(v, dtype=float) for v in (x, n, t))
    units = math.fsum(n)
    power = math.frexp(np.max(np.abs(x)))[1]
    mean = math.ldexp(math.fsum(n * np.ldexp(x, -power)) / units, power)
    away = np.ldexp(x - mean, -power)
    spread = math.fsum(n * away**2) / units
    if not spread > 0 or not first < mean:
        return None
    sd = math.sqrt(spread)
    skew = math.fsum(n * (away / sd) ** 3) / units
    sd = math.ldexp(sd, power)
    pairs, which = np.unique(t, axis=0, return_inverse=True)
    held = np.bincount(which.ravel(), weights=n)
    return Ages(
        (pairs[:, 0] - mean) / sd,
        (pairs[:, 1] - mean) / sd,
        held / units,
        skew,
        (first - mean) / sd,
        mean,
        sd,
        bool(np.all(pairs[1:, 1] >= pairs[:-1, 1])),
    )


# -- along the offsets --------------------------------------------------------


class _At(NamedTuple):
    """The Weibull of one offset with the mean and the spread of the ages."""

    #: ``1 / (mean - offset)``, in standard deviations
    s: float
    shape: float
    #: The scale over ``mean - offset``
    scale: float
    #: How far its skewness is above that of the ages
    over: float


def _windows(seen: Ages, s: float) -> plain.Windows:
    """The windows as the age past the offset has them, over its mean."""
    start = 1.0 + s * seen.start
    return plain.Windows(
        # (a low shape puts many ages between 0 and the rounding of it)
        np.where(start > _ROUNDED, start, 0.0),
        1.0 + s * seen.end,
        seen.share,
        s**2,
        1.0,
        seen.ordered,
        False,
    )


def _third(windows: plain.Windows, s: float, one: plain.Solved) -> float:
    """The mean cube of the distance to the mean, in standard deviations."""
    eta = -one.beta * np.log(one.alpha)
    at = plain._inside(windows, one.beta, eta)
    with np.errstate(all="ignore"):
        near = (np.expm1(at.logs) / s) ** 3 * at.weight
        # (the age alone can be past the largest number)
        far = np.exp(3.0 * (at.logs - np.log(s)) + at.log_weight)
        each = np.where(at.logs < 40.0, near, far).sum(axis=1)
    return float(windows.share @ each)


def _at(seen: Ages, s: float, shape: float = 1.0) -> "list[_At]":
    """Every Weibull found with the offset of ``s`` and the mean and the
    spread of the ages."""
    windows = _windows(seen, s)
    passed = bool(np.any(windows.end <= windows.start))
    if passed or windows.share @ windows.start >= 1.0:
        # (no data have this: an offset is before every age, and ages have a
        # later mean than the starts of their windows)
        return []
    if seen.ordered:
        if s**2 >= plain.widest(windows).spread:
            # (the ages are spread wider than any Weibull's: Theorem 38 of
            # other_measures.rst)
            return []
        one = plain.weibull_in_windows(windows, shape)
        found = [] if one is None or not one.off < 1e-9 else [one]
    else:
        found = plain.all_in_windows(windows, shape)
    out = []
    for one in found:
        if not plain.within_reach(one):
            continue
        over = _third(windows, s, one) - seen.skew
        if np.isfinite(over):
            out.append(_At(s, one.beta, one.alpha, over))
    return out


def _last(seen: Ages) -> float:
    return -1.0 / seen.first * (1.0 - _NEXT_TO)


def _stretches(seen: Ages, least: float) -> "list[_Array]":
    """The values of ``s`` to look at from ``least`` on, from one start of a
    window to the next."""
    last = _last(seen)
    before = seen.start[np.isfinite(seen.start) & (seen.start < seen.first)]
    cuts = np.unique([least, *(-1.0 / before), last])
    cuts = cuts[(cuts >= least) & (cuts <= last)]
    most = _LOOKS // _LEAST
    if cuts.size > most + 1:
        # (the first start, and some of the others)
        kept = np.linspace(1, cuts.size - 1, most).round().astype(int)
        cuts = cuts[np.unique([0, *kept])]
    each = max(_LEAST, _LOOKS // max(cuts.size - 1, 1))
    share = 0.5 - 0.5 * np.cos(np.pi * np.arange(each + 1) / each)
    return [a + (b - a) * share for a, b in zip(cuts[:-1], cuts[1:])]


def _nearest_to(found: "list[_At]", near: "_At | None") -> _At:
    """The one whose shape is nearest to that of ``near``."""
    if near is None:
        return found[-1]
    apart = [abs(np.log(one.shape / near.shape)) for one in found]
    return found[int(np.argmin(apart))]


def _one_at(seen: Ages, s: float, near: _At) -> "_At | None":
    """The one of those at ``s`` that goes on from ``near``."""
    found = _at(seen, s, near.shape)
    return _nearest_to(found, near) if found else None


def _root(seen: Ages, low: _At, high: _At) -> "_At | None":
    """The answer between two offsets, at one of which the skewness is above
    that of the ages and at the other below."""
    met = [low, high]

    def over(s: float) -> float:
        one = _one_at(seen, s, min(met, key=lambda each: abs(each.s - s)))
        if one is None:
            raise ArithmeticError
        met.append(one)
        return one.over

    if low.over * high.over < 0:
        try:
            optimize.brentq(over, low.s, high.s, xtol=1e-300, rtol=1e-14)
        except (ArithmeticError, RuntimeError):
            return None
        except ValueError:
            # (an end with the skewness of the ages but for rounding, which
            # came out on the other side when it was worked out again)
            pass
    return min(met, key=lambda each: abs(each.over))


def _turn(seen: Ages, a: _At, b: _At, c: _At) -> "_At | None":
    """The offset between ``a`` and ``c`` at which the skewness comes nearest
    to that of the ages, or the first that is met on its other side."""
    side = np.sign(b.over)
    best = b
    low, high = a.s, c.s
    for _ in range(40):
        to = (
            0.5 * (low + best.s)
            if best.s - low > high - best.s
            else 0.5 * (best.s + high)
        )
        one = _one_at(seen, to, best)
        if one is None:
            return None
        if one.over * side < best.over * side:
            low, high = (low, best.s) if to < best.s else (best.s, high)
            best = one
        elif to < best.s:
            low = to
        else:
            high = to
        if best.over * side <= 0 or high - low < 1e-9 * high:
            break
        # (a parabola through the three would end this close to the ages'
        # only if it is nearly there)
        if abs(one.over - best.over) < 1e-3 * abs(best.over):
            break
    return best


def _edge(seen: Ages, known: _At, none: float) -> _At:
    """The last offset, from ``known`` towards ``none``, that has a Weibull
    with the mean and the spread of the ages."""
    for _ in range(35):
        middle = 0.5 * (known.s + none)
        one = _one_at(seen, middle, known)
        if one is None:
            none = middle
        else:
            known = one
    return known


def _path(seen: Ages, least: float) -> "list[list[_At]]":
    """The Weibulls of the offsets looked at, from the one of ``least`` on, in
    runs with no gap: an offset without one ends a run."""
    shape = 1.0
    last: "_At | None" = None
    path: "list[_At]" = []
    runs = [path]
    gap: "float | None" = None
    for s in np.unique(np.concatenate(_stretches(seen, least))):
        found = _at(seen, float(s), shape)
        if not found:
            if last is not None:
                path.append(_edge(seen, last, float(s)))
                path = []
                runs.append(path)
            last, gap = None, float(s)
            continue
        one = _nearest_to(found, last)
        if last is None and gap is not None:
            path.append(_edge(seen, one, gap))
        path.append(one)
        last, shape = one, one.shape
    return runs


def _along(seen: Ages, least: float = 1.0 / _FAR) -> "list[_At]":
    """The answers found by a look along the offsets, from the one of
    ``least`` on."""
    answers: "list[_At | None]" = []
    for path in _path(seen, least):
        answers += [one for one in path if one.over == 0]
        answers += [
            _root(seen, a, b)
            for a, b in zip(path, path[1:])
            if a.over * b.over < 0
        ]
        for a, b, c in zip(path, path[1:], path[2:]):
            nearest = abs(b.over) < min(abs(a.over), abs(c.over))
            if not nearest or min(a.over * b.over, b.over * c.over) <= 0:
                continue
            turn = _turn(seen, a, b, c)
            if turn is not None and turn.over * b.over < 0:
                for two in (a, c):
                    ends = sorted((two, turn), key=lambda each: each.s)
                    answers.append(_root(seen, *ends))
    return [one for one in answers if one is not None]


# -- one window for all units -------------------------------------------------


class Limits(NamedTuple):
    """What one late entry for all units, without an end, leaves open to an
    offset Weibull with the mean and the spread of the ages."""

    #: The standard deviation over the mean of the time from the entry on
    ratio: float
    #: The skewness of the one that starts at the entry
    at_entry: float
    #: That of the law that those which start earlier tend to: a Gompertz law
    #: where ``ratio`` is below 1, and a Lomax law where it is above
    limit: float


def _gompertz(ratio: float) -> float:
    """The skewness of the time ``y`` with the chance ``exp{-e (exp(y) - 1)}``
    to outlive it, whose standard deviation is ``ratio`` times its mean."""
    wait = -np.log(plain._Q)

    def moments(log_v: float) -> "tuple[float, float]":
        y = np.log1p(np.exp(log_v) * wait)
        y = y / (plain._W @ y)
        two = float(plain._W @ (y - 1.0) ** 2)
        return math.sqrt(two), float(plain._W @ (y - 1.0) ** 3) / two**1.5

    low, high = -1.0, 1.0
    while moments(low)[0] < ratio and low > -40.0:
        low *= 2.0
    while moments(high)[0] > ratio and high < 600.0:
        high *= 2.0
    if not moments(high)[0] < ratio < moments(low)[0]:
        return 2.0 if ratio > 0.5 else -np.inf
    at = optimize.brentq(lambda v: moments(v)[0] - ratio, low, high)
    return moments(float(at))[1]


def _lomax(ratio: float) -> float:
    """The skewness of a Lomax law whose standard deviation is ``ratio`` times
    its mean, ``ratio`` being above 1."""
    a = 2.0 * ratio**2 / (ratio**2 - 1.0)
    if a <= 3.0:
        return np.inf
    return 2.0 * (1.0 + a) / (a - 3.0) * math.sqrt((a - 2.0) / a)


def limits_of(ratio: float) -> Limits:
    """The limits of Theorem 4 for ages whose standard deviation is ``ratio``
    times their mean, both from the entry on.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_offset_windows as moments,
    ... )
    >>> [round(v, 3) for v in moments.limits_of(0.6)]
    [0.6, 0.85, 0.359]
    >>> [round(v, 3) for v in moments.limits_of(1.3)]
    [1.3, 2.944, 4.78]
    """
    moments, low, high = _OF_SHAPES["Weibull_"][:3]
    off = lambda u: moments(u)[0] - ratio**2  # noqa: E731
    at_entry = moments(optimize.brentq(off, low, high, xtol=1e-15))[1]
    if ratio == 1.0:
        return Limits(ratio, 2.0, 2.0)
    limit = _gompertz(ratio) if ratio < 1.0 else _lomax(ratio)
    return Limits(ratio, float(at_entry), limit)


# -- one window with an end ---------------------------------------------------


def _even(start: float, end: float) -> "tuple[float, float]":
    """The ``c`` and the variance of the law from ``start`` to ``end`` whose
    density goes as ``exp(c x)`` and whose mean is 0."""
    less, more = sorted((-start, end))
    if np.isinf(more):
        c, spread = 1.0 / less, less**2
    else:
        # (the mean is ``length (1 / w - 1 / (e^w - 1))`` from the one end)
        length, share = less + more, less / (less + more)

        def off(w: float) -> float:
            if w < 1e-2:
                return 0.5 - w / 12.0 + w**3 / 720.0 - share
            return 1.0 / w - 1.0 / math.expm1(min(w, 700.0)) - share

        w = 0.0
        if off(0.0) > 0:
            w = float(optimize.brentq(off, 0.0, 2.0 / share))
        each = 1.0 / 12.0 - w**2 / 240.0
        if w > 1e-2:
            each = 1.0 / w**2 - 0.25 / math.sinh(min(0.5 * w, 350.0)) ** 2
        c, spread = w / length, each * length**2
    return (c if -start > end else -c), spread


def widest_of(start: float, end: float) -> float:
    """What the variance of every offset Weibull is below whose mean is 0
    given the window from ``start`` to ``end`` (Theorem 6).

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_offset_windows as moments,
    ... )
    >>> [round(moments.widest_of(*w), 4) for w in ((-1, 1), (-1, 2), (-2, 1))]
    [0.3333, 0.8, 0.6041]
    """
    if -start < end:
        return np.inf if np.isinf(end) else -start * end**2 / (2 * end - start)
    return _even(start, end)[1]


def _gumbel(start: float, end: float) -> "float | None":
    """The skewness of the Gumbel with the mean 0 and the variance 1 given the
    window; ``None`` if none was found."""
    with np.errstate(all="ignore"):
        # (its hazard is that of a Weibull of ``exp(x)``)
        window = plain.Windows(
            np.exp([start]), np.exp([end]), np.ones(1), 1.0, 1.0, True, False
        )

        def law(k: float, eta: float) -> "tuple[_Array, _Array]":
            at = plain._inside(window, k, eta)
            return at.logs, at.weight

        def mean(eta: float, k: float) -> float:
            x, weight = law(k, eta)
            return float((x * weight).sum())

        def held(k: float) -> "float | None":
            low, high = -1.0, 0.0
            for _ in range(60):
                if mean(low, k) > 0:
                    break
                low, high = 2.0 * low, low
            else:
                return None
            step = 1.0
            while mean(high, k) > 0:
                low, high, step = high, high + step, 2.0 * step
                if step > 1e6:
                    return None
            return float(optimize.brentq(mean, low, high, (k,), xtol=1e-14))

        def over(k: float) -> float:
            eta = held(k)
            if eta is None:
                return np.nan
            x, weight = law(k, eta)
            return float((x**2 * weight).sum()) - 1.0

        # (a window makes its spread less, and without one it is this)
        most = math.pi / math.sqrt(6.0) * (1.0 + 1e-9)
        c = _even(start, end)[0]
        least = c * (1.0 + 1e-4) if c > 0 else 1e-4 / (end - start)
        if not (least < most and over(least) > 0 > over(most)):
            return None
        k = float(optimize.brentq(over, least, most, xtol=1e-13))
        eta = held(k)
        if eta is None:
            return None
        x, weight = law(k, eta)
        return float((x**3 * weight).sum())


# -- the answers --------------------------------------------------------------


class Offset(NamedTuple):
    """An offset Weibull with the three moments of the ages."""

    gamma: float
    alpha: float
    beta: float
    #: How far its mean, spread and skewness are from those of the ages, in
    #: standard deviations to their powers, squared and added up
    off: float


def _given_back(seen: Ages, one: _At) -> Offset:
    away = seen.sd / one.s
    windows = _windows(seen, one.s)
    eta = -one.shape * np.log(one.scale)
    at = plain._inside(windows, one.shape, eta)
    own = float(windows.share @ at.off(1).sum(axis=1)) / one.s
    two = float(windows.share @ at.off(2).sum(axis=1)) / one.s**2
    off = own**2 + (two - 1.0) ** 2 + one.over**2
    return Offset(seen.mean - away, one.scale * away, one.shape, off)


def is_endless(seen: Ages) -> bool:
    """Whether an Exponential that starts before every window has the three
    moments of the ages: then it has them with each such offset.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_offset_windows as moments,
    ... )
    >>> one = moments.Ages(
    ...     np.array([-1.0]), np.array([np.inf]), np.array([1.0]), 2.0, -0.9,
    ...     6.0, 1.0, True,
    ... )
    >>> moments.is_endless(one), moments.is_endless(one._replace(skew=2.1))
    (True, False)
    """
    start = float(np.min(seen.start))
    if not np.isfinite(start) or not start < seen.first:
        return False
    with np.errstate(all="ignore"):
        found = _at(seen, -1.0 / start)
    return any(
        abs(one.shape - 1.0) <= _TOLD and abs(one.over) <= 10 * _TOLD
        for one in found
    )


def _between(seen: Ages, far: float, near: float) -> "list[_At]":
    """The answer with an offset between two, given as their ``s``, between
    which the skewness goes one way."""
    low, high = _at(seen, far), _at(seen, near)
    if not low and not high:
        return []
    ends = (
        low[0] if low else _edge(seen, high[0], far),
        high[0] if high else _edge(seen, low[0], near),
    )
    if ends[0].over * ends[1].over > 0:
        return []
    found = _root(seen, *ends)
    return [] if found is None else [found]


def _from_the_entry(seen: Ages) -> "list[_At]":
    """The answer that starts at the one late entry of all units or later:
    the window changes nothing of it."""
    gamma = _offset_of("Weibull_", 0.0, 1.0, seen.skew)
    if gamma is None or not seen.start[0] < gamma < seen.first:
        return []
    return _at(seen, -1.0 / gamma)


def _every(seen: Ages) -> "list[_At]":
    start, end = float(seen.start[0]), float(seen.end[0])
    if seen.share.size > 1:
        return _along(seen)
    # (the skewness goes one way up to the start of the window, by Theorem 7,
    # and one way after it, by Theorem 8)
    if not np.isfinite(start):
        return _between(seen, 1.0 / _FAR, _last(seen))
    found = _between(seen, 1.0 / _FAR, -1.0 / start)
    if found and found[0].shape >= 1.0:
        # (the only one: Theorem 3)
        return found
    if np.isinf(end):
        return found + _from_the_entry(seen)
    return found + _between(seen, -1.0 / start, _last(seen))


def answers(seen: Ages) -> "list[Offset]":
    """Every offset Weibull found with the mean, the spread and the skewness
    of the ages, each given its window, from the earliest offset to the last.

    Examples
    --------
    Nine units that came under observation at 10:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_offset_windows as moments,
    ... )
    >>> x = np.array([12, 13, 15, 16, 17, 19, 21, 24, 28])
    >>> late = np.array([[10, np.inf]] * 9)
    >>> seen = moments.ages_of(x, np.ones(9), late, 12)
    >>> for one in moments.answers(seen):
    ...     print([round(v, 3) for v in one[:3]])
    [6.512, 12.829, 2.305]
    """
    with np.errstate(all="ignore"):
        found = [_given_back(seen, one) for one in _every(seen)]
    found.sort()
    return [
        one
        for i, one in enumerate(found)
        if one.off < SAME
        and (i == 0 or one.gamma > found[i - 1].gamma + 1e-9 * seen.sd)
    ]


def nearest(seen: Ages) -> "Offset | None":
    """The offset Weibull with the mean and the spread of the ages whose
    skewness is nearest to theirs, of those looked at, for ages whose three
    moments none was found with; ``None`` where none has the first two.

    Examples
    --------
    An offset Weibull is never skewed as far to the left as these ages:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_offset_windows as moments,
    ... )
    >>> late = np.array([[10, np.inf]] * 5)
    >>> seen = moments.ages_of([12, 30, 31, 33, 34], np.ones(5), late, 12)
    >>> moments.answers(seen)
    []
    >>> one = moments.nearest(seen)
    >>> bool(one.gamma < -5000)
    True
    """
    with np.errstate(all="ignore"):
        # (not so far out that the numbers of the fit lose their digits)
        met = [one for run in _path(seen, 1.0 / _NOT_SO_FAR) for one in run]
        if not met:
            wide = _wide(seen)
            return None if wide is None else _given_back(seen, wide)
        return _given_back(seen, min(met, key=lambda each: abs(each.over)))


def _wide(seen: Ages) -> "_At | None":
    """For ages that are spread wider than each Weibull with an offset looked
    at and their mean: at the offset with the widest of them, one with the
    mean and nearly that spread."""
    most, best = 0.0, None
    for s in np.unique(np.concatenate(_stretches(seen, 1.0 / _NOT_SO_FAR))):
        windows = _windows(seen, float(s))
        if np.any(windows.end <= windows.start):
            continue
        spread = plain.widest(windows).spread
        if np.isfinite(spread) and spread / s**2 > most:
            most, best = spread / s**2, float(s)
    if best is None:
        return None
    windows = _windows(seen, best)._replace(spread=_NEARLY * most * best**2)
    one = plain.weibull_in_windows(windows, 1.0)
    if one is None or not plain.within_reach(one):
        return None
    over = _third(windows, best, one) - seen.skew
    return _At(best, one.beta, one.alpha, over) if np.isfinite(over) else None


# -- what is known of them ----------------------------------------------------


class Known(NamedTuple):
    """Whether some offset Weibull has the three moments of the ages."""

    exists: "bool | None"
    why: str
    #: The theorem of ``docs/proofs/moments_offset_windows.rst`` that says so
    theorem: int = 0


def _skewed(seen: Ages, than: str) -> str:
    return (
        f"the ages are skewed by {seen.skew:.3g}, and every offset Weibull "
        "that starts before the first failure, with their mean and spread in "
        f"the window, is skewed by {than}"
    )


def _of_one_entry(seen: Ages) -> Known:
    """Theorem 4."""
    start, skew = float(seen.start[0]), seen.skew
    limits = limits_of(-1.0 / start)
    near = _TOLD * (1.0 + abs(skew))
    if any(abs(skew - v) < near for v in limits[1:]):
        return Known(None, "the skewness of the ages is at a limit")
    low, high = sorted(limits[1:])
    before = low < skew < high and abs(limits.ratio - 1.0) > _TOLD
    gamma = None
    if skew > limits.at_entry:
        gamma = _offset_of("Weibull_", 0.0, 1.0, skew)
        if gamma is None:
            return Known(None, "the shape is past those looked at")
    after = gamma is not None and gamma < seen.first
    if gamma is not None and abs(gamma - seen.first) < 1e-9:
        return Known(None, "one starts at the first failure, to rounding")
    if before or after:
        both = (
            "two offset Weibulls have"
            if before and after
            else ("just one offset Weibull has")
        )
        why = f"{both} the mean, the spread and the skewness of the ages"
        return Known(True, why, 4)
    if gamma is not None:
        at = seen.mean + gamma * seen.sd
        first = seen.mean + seen.first * seen.sd
        return Known(
            False,
            "the one offset Weibull with the mean, the spread and the "
            f"skewness of the ages starts at {at:.4g}, after the first "
            f"failure ({first:.4g})",
            4,
        )
    return Known(False, _skewed(seen, f"no less than {low:.3g}"), 4)


def _power_end(start: float, end: float) -> "float | None":
    """The skewness of the law on the window whose density is a power of the
    distance to a place before it, with the mean 0 and the variance 1
    (Theorem 9, 2); ``None`` if none was found."""

    def law(s: float) -> "tuple[plain.Windows, plain.Widest]":
        window = plain.Windows(
            np.array([1.0 + s * start]),
            np.array([1.0 + s * end]),
            np.ones(1),
            s**2,
            1.0,
            True,
            False,
        )
        return window, plain.widest(window)

    def over(log: float) -> float:
        s = math.exp(log)
        return law(s)[1].spread / s**2 - 1.0

    with np.errstate(all="ignore"):
        low, high = math.log(1.0 / _FAR), math.log(-1.0 / start) - 1e-12
        if not over(low) * over(high) < 0:
            return None
        s = math.exp(optimize.brentq(over, low, high, xtol=1e-13))
        window, widest = law(s)
        if widest.power is None or not np.isfinite(widest.power):
            return None
        logs, weight = plain._power_nodes(window, widest.power)
        return float(((np.expm1(logs) / s) ** 3 * weight).sum())


class _Most(NamedTuple):
    """Numbers that the skewness is below of every offset Weibull with the
    mean and the spread of the ages and an offset before the start of the
    window, and of those with one after it (Theorem 9). ``-inf`` where there
    is none, and ``inf`` where no number was found."""

    before: float
    after: float


def _most_skewed(seen: Ages, start: float, end: float, even: float) -> _Most:
    from_start = end**2
    if np.isfinite(start):
        from_start *= start / (start - 2.0 * end)
    if min(abs(from_start - 1.0), abs(even - 1.0)) <= _TOLD:
        return _Most(np.inf, np.inf)
    before = after = -np.inf
    if from_start > 1.0:
        k = 2.0 / (end**2 - 1.0)
        after = 2.0 * (1.0 - k) / (k + 3.0) * math.sqrt((k + 2.0) / k)
        with np.errstate(all="ignore"):
            last = _at(seen, _last(seen))
        if last:
            after = min(after, seen.skew + last[0].over)
        before = after if even > 1.0 else before
    if (from_start > 1.0) != (even > 1.0):
        most = _power_end(start, end)
        before = np.inf if most is None else most
    return _Most(before, after)


def _none_of_one_window(seen: Ages) -> "Known | None":
    """That no offset Weibull has the moments of ages whose one window has an
    end, by Theorem 9; ``None`` where that does not say it."""
    start, end = float(seen.start[0]), float(seen.end[0])
    widest = widest_of(start, end)
    if widest <= 1.0 - _TOLD:
        return Known(
            False,
            f"the ages have a standard deviation of {seen.sd:.4g}, and every "
            "offset Weibull with their mean in the window has one below "
            f"{seen.sd * math.sqrt(widest):.4g}",
            9,
        )
    near = 10 * _TOLD * (1.0 + abs(seen.skew))
    even = _even(start, end)[1]
    least = None
    if even > 1.0 + _TOLD:
        least = _gumbel(start, end)
    elif even < 1.0 - _TOLD:
        with np.errstate(all="ignore"):
            first = _at(seen, -1.0 / start)
        least = seen.skew + first[0].over if first else None
    if least is not None and seen.skew < least - near:
        return Known(False, _skewed(seen, f"no less than {least:.3g}"), 9)
    most = max(_most_skewed(seen, start, end, even))
    if seen.skew > most + near:
        return Known(False, _skewed(seen, f"less than {most:.3g}"), 9)
    return None


def _how_many_in_one_window(seen: Ages) -> "int | None":
    """How many offset Weibulls have the moments of ages whose one window has
    an end, if that is known, for ages that some has them of."""
    start, end = float(seen.start[0]), float(seen.end[0])
    even = _even(start, end)[1]
    if even > 1.0 + _TOLD:
        # (two would both have a shape below 1, and one an offset before the
        # start: then the ages are spread wider than that, by Theorem 6)
        return 1
    found = answers(seen)
    if len(found) != 1:
        return len(found) or None
    most = _most_skewed(seen, start, end, even)
    there = seen.mean + start * seen.sd
    other = most.after if found[0].gamma < there else most.before
    near = 10 * _TOLD * (1.0 + abs(seen.skew))
    return 1 if seen.skew > other + near else None


def what_is_known(seen: Ages, found: "Offset | None" = None) -> Known:
    """Whether some offset Weibull has the three moments of the ages, where
    ``found`` is one that was seen to have them.

    Examples
    --------
    With one late entry for all units it can be read off the ages:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters import (
    ...     moments_offset_windows as moments,
    ... )
    >>> late = np.array([[10, np.inf]] * 5)
    >>> seen = moments.ages_of([12, 30, 31, 33, 34], np.ones(5), late, 12)
    >>> moments.what_is_known(seen).exists
    False
    """
    start, end = float(seen.start[0]), float(seen.end[0])
    alone = seen.share.size == 1
    if alone and np.isinf(end) and -np.inf < start < seen.first:
        return _of_one_entry(seen)
    if found is None:
        none = None
        if alone and np.isfinite(end):
            none = _none_of_one_window(seen)
        return none or Known(
            None, "none was found, and that there is none is not shown"
        )
    why = "has the mean, the spread and the skewness of the ages"
    if alone and found.beta >= 1.0:
        return Known(True, f"just one offset Weibull {why}", 3)
    many = _how_many_in_one_window(seen) if alone else None
    if many == 1:
        return Known(True, f"just one offset Weibull {why}", 9)
    if many == 2:
        why = why.replace("has", "have")
        return Known(True, f"two offset Weibulls {why}", 8)
    return Known(True, f"an offset Weibull {why}", 5)
