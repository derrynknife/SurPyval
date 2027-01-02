r"""How many peaks the one curve of :mod:`._one_curve` has, exactly
(``docs/proofs/counting_peaks.rst``, Theorems 16 to 18).

The peaks of the likelihood are those of the curve of the highest
log-likelihood over ``k`` at each ``b``. Its slope :math:`g(b)` is the slope of
the log-likelihood in ``b`` at the best ``k``. The ``b`` are cut into strips.
A strip is settled where :math:`g` is shown to be zero nowhere on it, or to
have a slope of one sign all over it and not to be zero at its ends. In the
second case it has one zero or none, and the signs at the ends say which.
Before the first strip and after the last one the two slopes of the
log-likelihood are shown not to be zero together at any ``k``.

*Over a strip* the best ``k`` is shut in about the line of
:mod:`._curve_ceiling`, by the slope along it and the curvature in ``k``. The
slopes are then bounded over all that lies between.

Some strips are never settled: one on which :math:`g` and its slope are both
next to zero, or that holds a peak whose best ``k`` is next to 0. Then the
answer is that the number is not known.
"""

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters._curve_ceiling import (
    _A_STEP,
    _AT_ONCE,
    _FAR,
    _NUMBERS,
    _STEEP,
    Side,
    _aside,
    _bend_in_k,
    _line,
    etas_of,
    only_rows,
    second_derivative,
    side_of,
    sizes_of,
    stretches_of,
)
from surpyval.univariate.parametric.fitters._curve_ends import (
    none_far_out,
    none_near_0,
)
from surpyval.univariate.parametric.fitters._curve_fine import by_fine_strips
from surpyval.univariate.parametric.fitters._curve_turns import (
    between,
)
from surpyval.univariate.parametric.fitters._curve_turns import (
    trusted as trusted_in_rings,
)
from surpyval.univariate.parametric.fitters._one_curve import (
    Curve,
    _finite,
    follow,
    params_at,
)
from surpyval.univariate.parametric.fitters._strips import edges_about
from surpyval.utils.enclosures import Iv, trusted

Array = npt.NDArray

#: The families that the two ends are shown for
FAMILIES = ("Weibull_", "Gumbel_", "GumbelLEV_")

#: What a number worked out in plain doubles can be off by, as a share of the
#: size of what was added up: far beyond their rounding
_MARGIN = 1e-9


class Counted(NamedTuple):
    """The number of peaks, or ``None`` and ``why`` it is not known; the
    ``work``, in strips times rows; and the strips that hold one peak each."""

    number: "int | None"
    why: str
    work: int
    strips: "tuple[tuple[float, float], ...]" = ()


class _Slope(NamedTuple):
    """Over some strips: the slope of the curve, and the slope of that; from
    minus infinity to infinity where nothing is shown."""

    slope: Iv
    bend: Iv


def _nearness(side: Side, sizes: "Any", off: Iv) -> "tuple[Array, Array]":
    """How far the best ``k`` can be from the line's, as a share of it, and
    the least curvature in ``k`` up to there, in units of the line's ``k``;
    infinite and 0 where neither is shown (Theorem 18 (a))."""
    slope = np.maximum(np.abs(off.lo), np.abs(off.hi))
    out, least = np.full(len(slope), np.inf), np.zeros(len(slope))
    far = np.full(len(slope), 0.5)
    for _ in range(4):
        bend = _bend_in_k(side, sizes, far)
        some = Iv(np.where(bend > 0, bend, 1.0))
        reach = (Iv(slope) / some).hi
        holds = (bend > 0) & (1.001 * reach <= far) & (reach < out)
        out = np.where(holds, reach, out)
        least = np.where(holds, bend, least)
        far = np.where(bend > 0, 2.0 * reach, 0.1 * far)
        far = np.clip(far, 1e-12, 0.9)
    return out, least


def slopes_over(side: Side, lo: Array, hi: Array) -> _Slope:
    """The slope of the curve over each strip from ``lo`` to ``hi``, and the
    slope of that (Theorem 18)."""
    lo, hi = (np.asarray(v, dtype=float)[:, None] for v in (lo, hi))
    mid = 0.5 * (lo + hi)
    with np.errstate(all="ignore"):
        middle, mean, varies, h = stretches_of(side, lo, mid, hi)
        c, turn = _line(side, mid, middle)
        steep = (np.abs(turn) > _STEEP) & (np.abs(turn) * (hi - lo) > _FAR)
        turn = np.where(steep, 0.0, turn)
        d = Iv(turn)
        at = [one.log + Iv(c) for one in middle]
        rates = [one + d for one in mean]
        # The slope in the log of k along the line, and the best k from that
        z = [a + h * r for a, r in zip(at, rates)]
        sizes = [sizes_of(one) for one in z]
        drift = second_derivative(side, sizes, rates, varies)[1]
        step = Iv(h.lo[:, 0], h.hi[:, 0])
        off = _aside(side, [sizes_of(one) for one in at]) + step * drift
        near, least = _nearness(side, sizes, off)
        known = np.isfinite(near)
        near = np.where(known, near, 0.0)[:, None]
        # (all k between, and all the b)
        about = Iv((1.0 - Iv(near)).lo, (1.0 + Iv(near)).hi)
        wide = [sizes_of(one) * about for one in z]
        whole, cross = second_derivative(side, wide, rates, varies)
        # At the middle of the line
        s0, s1, s2 = (sizes_of(one) for one in at)
        g0, g1, g2 = (one.mean + d for one in middle)
        slope = side.exact * (Iv(side.ages) + d) - only_rows(
            side.before, s0 * g0
        )
        slope = slope + only_rows(side.across, etas_of(s1)[0] * g1)
        slope = slope - only_rows(side.window, etas_of(s2)[0] * g2)
        first = (side.n * slope).sum() + step * whole
        # (the log of 1 - x is not below - x / (1 - x))
        n = Iv(near[:, 0])
        aside = Iv((-n / (1.0 - n)).lo, n.hi)
        first = first + aside * cross
        # The curvature in the log of k at the best one is k^2 times that in k
        round_k = ((1.0 - n).square() * Iv(np.where(known, least, 1.0))).lo
        most = np.maximum(np.abs(cross.lo), np.abs(cross.hi))
        second = whole + Iv(
            np.zeros(len(most)), (Iv(most).square() / Iv(round_k)).hi
        )
    return _Slope(_where_known(first, known), _where_known(second, known))


def next_to_no_rate(side: Side, lo: Array, hi: Array) -> Array:
    """For rows of which every failure is in a window that ends: the strips
    from ``lo`` to ``hi`` on which there is no level point, as the best ``k``
    is 0 all over them or next to it (Theorem 18 (d))."""
    lo, hi = (np.asarray(v, dtype=float)[:, None] for v in (lo, hi))
    mid = 0.5 * (lo + hi)
    n = side.n
    with np.errstate(all="ignore"):
        middle, mean, _, h = stretches_of(side, lo, mid, hi)
        kinds = (side.before, side.across, side.window)
        # (all lengths in units of the longest at the middle, and turned so
        # that this one stays as it is over the strip)
        logs = np.concatenate(
            [
                np.where(some.there, one.log.hi, -np.inf)
                for some, one in zip(kinds, middle)
            ],
            axis=1,
        )
        means = np.concatenate(
            [np.broadcast_to(one.mean.mid, one.log.shape) for one in middle],
            axis=1,
        )
        at = np.argmax(logs, axis=1)[:, None]
        unit = np.take_along_axis(logs, at, axis=1)
        turn = Iv(-np.take_along_axis(means, at, axis=1))
        rates = [one + turn for one in mean]
        sizes = [
            only_rows(some, sizes_of(one.log - Iv(unit) + h * rate))
            for some, one, rate in zip(kinds, middle, rates)
        ]
        # The slope in k at 0
        first = (n * (0.5 * (sizes[2] - sizes[1]) - sizes[0])).sum()
        none = first.hi < 0
        # A k at which it is below 0, and so beyond it
        bend = np.sum(n * (sizes[2].mid ** 2 - sizes[1].mid ** 2), axis=1) / 12
        tried = np.isfinite(first.hi) & (first.hi > 0) & (bend > 0)
        most = np.where(tried, 2.0 * first.hi / np.where(tried, bend, 1), 1.0)
        most = most[:, None]
        some = [Iv(most) * one for one in sizes]
        beyond = tried & (_aside(side, some).hi < 0)
        # And up to there
        up_to = [Iv(np.zeros(one.hi.shape), one.hi) for one in some]
        slope = side.exact * (Iv(side.ages) + turn)
        slope = slope - only_rows(side.before, up_to[0] * rates[0])
        slope = slope + only_rows(side.across, etas_of(up_to[1])[0] * rates[1])
        slope = slope - only_rows(side.window, etas_of(up_to[2])[0] * rates[2])
        total = (n * slope).sum()
        inside = (total.lo > 0) | (total.hi < 0)
    return none | (beyond & inside)


def _where_known(x: Iv, known: Array) -> Iv:
    known = known & ~np.isnan(x.lo) & ~np.isnan(x.hi)
    return Iv(np.where(known, x.lo, -np.inf), np.where(known, x.hi, np.inf))


# The two ends
# ------------


def _eta_of(z: Array) -> Array:
    """``z / (e^z - 1)`` in plain numbers."""
    z = np.asarray(z, dtype=float)
    some = np.where(z > 1e-8, np.minimum(z, 700.0), 1.0)
    return np.where(z > 1e-8, some / np.expm1(some), 1.0 - 0.5 * z)


def _is_below_0(terms: "list[Array]") -> bool:
    """Whether the sum of all ``terms`` is below 0, whatever the rounding."""
    every = np.concatenate([np.atleast_1d(v) for v in terms])
    size = float(np.sum(np.abs(every)))
    return bool(np.isfinite(size) and float(np.sum(every)) < -_MARGIN * size)


def _over(d: Array, B: float) -> Array:
    """``d / (e^{B d} - 1)`` for lengths ``d``."""
    return _eta_of(B * d) / B


def none_above(curve: Curve, B: float) -> bool:
    """Whether the two slopes of the log-likelihood are shown to be zero
    together at no ``b`` from ``B`` up, whatever ``k`` is (Theorem 16)."""
    p, q, r = curve.start, curve.end, curve.closes
    n, exact = curve.n, curve.exact
    late, ranged = curve.before > 0, ~exact & np.isfinite(q)
    if not late.any():
        return False
    P = float(np.max(p[late]))
    if not np.any((q < P) & (q < r)):
        # (one age explains every row)
        return False
    at_last = late & (p == P)
    failed = float(np.sum(n[exact | ranged]))
    gone = -np.expm1(-B * curve.before[at_last])
    # The most that the hazard up to P can be where the slope in k is 0
    most = failed / float(np.sum(n[at_last] * gone)) * (1.0 + _MARGIN)
    beyond = ranged & (q > P)
    after = np.isfinite(r) & (r > P)
    if after.any() and not B * float(np.min(r[after] - P)) > 1.0 + _MARGIN:
        return False
    g = float(np.min(q[beyond] - P, initial=np.inf))
    if not _from_the_last_age(curve, B, P, most, g):
        return False
    return not beyond.any() or _hardly_any_hazard(curve, B, P, g)


def _early_and_shut(
    curve: Curve, B: float, some: Array, least: Array
) -> "list[Array]":
    """What the ``some`` rows with a window that ends add at most to the slope
    in ``b`` from the last age on: ``least`` is the least of ``eta`` for the
    range."""
    exact, n = curve.exact, curve.n
    with np.errstate(invalid="ignore"):
        room = curve.closes - curve.end - 1.0 / B
    inside = some & (curve.end < curve.closes)
    share = np.where(room > 0, np.where(exact, 1.0, least), 1.0)
    at_end = some & ~inside & ~exact
    known = some & ~inside & exact
    return [
        -(n * share)[inside] * room[inside],
        n[at_end] * _over(curve.across[at_end], B),
        n[known] / B,
    ]


def _from_the_last_age(
    curve: Curve, B: float, P: float, most: float, g: float
) -> bool:
    """The slope in ``b`` with the hazard up to ``P`` held is below 0, for a
    hazard up to ``most`` and, where a range ends beyond ``P``, by ``g`` at
    least, from :math:`e^{- b g / 2}` on."""
    p, q, r = curve.start, curve.end, curve.closes
    n, exact, late = curve.n, curve.exact, curve.before > 0
    ranged = ~exact & np.isfinite(q)
    up_to = exact | (ranged & (q <= P))
    with np.errstate(all="ignore"):
        least = _eta_of(most * np.exp(-B * np.maximum(P - q, 0.0)))
        back = P - p[late]
        terms = [most * n[late] * np.exp(-B * back) * (back + 1.0 / B)]
        beyond = ranged & (q > P)
        out = q[beyond] - P
        z = np.exp(np.minimum(B * (out - 0.5 * g), 700.0))
        z = z * -np.expm1(-B * curve.across[beyond])
        terms.append(n[beyond] * out * np.exp(-0.5 * z))
        far = up_to & (r > P)
        share = np.where(exact, 1.0, least)
        terms.append(-(n * share)[far] * (P - q[far]))
        terms += _early_and_shut(curve, B, up_to & (r <= P), least)
    return _is_below_0(terms)


def _hardly_any_hazard(curve: Curve, B: float, P: float, g: float) -> bool:
    """No level point has a hazard up to ``P`` below :math:`e^{- b g / 2}`."""
    p, q, r = curve.start, curve.end, curve.closes
    n, exact, late = curve.n, curve.exact, curve.before > 0
    ranged = ~exact & np.isfinite(q)
    w = float(np.exp(-0.5 * B * g))
    eta = float(_eta_of(np.array(w)))
    # The slope in k is above 0
    open_end = np.isinf(r)
    gain = float(np.sum(n[open_end & exact]))
    gain += eta * float(np.sum(n[open_end & ranged & (q <= P)]))
    if gain > (1.0 + _MARGIN) * w * float(np.sum(n[late])):
        return True
    # Or the slope in b with the hazard up to the last end held is below 0
    ends = np.concatenate([q[ranged], r[~open_end], [P]])
    T = float(np.max(ends))
    back = P - p[late]
    terms = [w * n[late] * np.exp(-B * back) * (T - p[late] + 1.0 / B)]
    shut = (exact | ranged) & ~open_end
    least = np.where(q <= P, eta, 0.0)
    terms += _early_and_shut(curve, B, shut, least)
    return _is_below_0(terms)


def none_below(curve: Curve, b: float) -> bool:
    """Whether the two slopes of the log-likelihood are shown to be zero
    together at no ``b`` above 0 and up to this one, whatever ``k`` is
    (Theorem 17)."""
    low, p, q, r = curve[:4]
    n, exact = curve.n, curve.exact
    ranged = ~exact & np.isfinite(q)
    whole, passed = np.isneginf(low), np.isfinite(p)
    ran = whole & passed
    ages = np.concatenate([low, p, q, r])
    if not ran.any() or not b * np.max(np.abs(_finite(ages))) < 0.5:
        return False

    def size(x: Array) -> Array:
        return np.abs(_finite(x))

    def grown(x: Array) -> Array:
        return np.exp(b * np.maximum(_finite(x), 0.0))

    failed = float(np.sum(n[exact | ranged]))
    # The most that the hazard k / b at the age 0 can be
    alive = float(np.sum(n[ran] * np.exp(b * np.minimum(p[ran], 0.0))))
    most = failed / alive * (1.0 + _MARGIN)
    # A lower bound of the slope in log b with k / b held, a row at a time,
    # with its sign changed
    terms = [most * n[ran] * grown(p[ran]) * b * size(p[ran])]
    entered = ~whole & (curve.before > 0)
    longest = most * b * curve.before[entered] * grown(p[entered])
    terms.append(n[entered] * longest * (1.0 + b * size(p[entered])))
    shut = np.isfinite(r)
    # (found failed, seen from the start)
    found = whole & ~passed & ranged
    terms.append(n[found] * b * size(q[found]))
    terms.append((n * b * size(r))[whole & shut])
    # Known to have failed after an age: about one each, but for those in a
    # window with two ends
    both = ~whole & shut
    one = passed & (exact | ranged)
    terms.append((n * b * curve.window)[both & one & ranged])
    terms.append((n * b * curve.window)[both & one & exact])
    sure = one & ~both
    known = sure & exact
    terms.append(-n[known] * (1.0 - b * size(p[known])))
    between = sure & ranged
    z = most * b * curve.across[between] * grown(q[between])
    s = 1.0 - b * np.maximum(size(p[between]), size(q[between]))
    if np.any(z >= 2):
        return False
    terms.append(-n[between] * (1.0 - 0.5 * z) * s)
    return _is_below_0(terms)


# The walk between them
# ---------------------


def places(
    curve: Curve, counted: Counted, near: "list[float]"
) -> "list[int | None]":
    """For each of the peaks found at ``near`` the number of the strip in
    ``counted`` whose peak it is, or ``None`` where that is not shown. It is
    where the slope of the curve is above 0 a little before it and below 0 a
    little after it, by the enclosures that the strips are settled by, and just
    one strip is there: each such change was counted."""
    side, out = side_of(curve), []
    for b in near:
        place = None
        for room in _ROOMS:
            at = np.array([b * (1.0 - room), b * (1.0 + room)])
            slope = slopes_over(side, at, at).slope
            if slope.lo[0] > 0 and slope.hi[1] < 0:
                there = [
                    k
                    for k, (low, high) in enumerate(counted.strips)
                    if low < at[1] and at[0] < high
                ]
                place = there[0] if len(there) == 1 else None
                break
        out.append(place)
    return out


#: How far to each side of a peak that was found, as a share of its ``b``, its
#: slope is asked for
_ROOMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def is_at_none(curve: Curve, b: float) -> bool:
    """Whether the curve is shown to have no level point within 1 % of
    ``b``."""
    return is_level_nowhere(side_of(curve), 0.99 * b, 1.01 * b)


def missing(
    curve: Curve, counted: Counted, found: "list[int | None]"
) -> "list[Array]":
    """The family's parameters at the peaks that were ``counted`` and are none
    of those ``found`` (:func:`places`): where the slope of the curve changes
    its sign on a strip that holds one peak."""
    side, out = side_of(curve), []
    for k, (low, high) in enumerate(counted.strips):
        if k in found:
            continue
        for _ in range(60):
            middle = 0.5 * (low + high)
            if not low < middle < high:
                break
            at = np.array([middle])
            slope = slopes_over(side, at, at).slope
            # (the middle of its range, which can be all numbers)
            if slope.hi[0] > -slope.lo[0]:
                low = middle
            else:
                high = middle
        log_k = float(follow(curve, low).log_k[0])
        out.append(params_at(curve, low, log_k))
    return out


def _first(curve: Curve, near: "list[float]") -> "tuple[float, float] | str":
    """The two ends of what has to be walked; or why there are none."""
    top = max(8.0, 2.0 * max(near, default=1.0))
    for _ in range(40):
        if none_above(curve, top) or none_far_out(curve, top):
            break
        top *= 1.5
    else:
        return "large slopes are not ruled out"
    if np.all(np.isfinite(curve.opens)):
        # (0 is a slope like any other)
        return 0.0, top
    low = 0.2
    for _ in range(60):
        if none_below(curve, low) or none_near_0(curve, low):
            return low, top
        low *= 0.5
    return "slopes close to 0 are not ruled out"


def in_whole_numbers(n: Array) -> "Array | None":
    """The weights ``n`` times what makes whole numbers of them, whose sums
    are exact: a slope is 0 where they add up to 0, and the sign of a sum that
    is not is known. The peaks are the same. Weights with up to nine decimals,
    as they are here, are taken as they are; others to within 1e-15 of what
    they add up to. (Those of a fit with ``w`` have been divided by their mean
    by now, so 0.1 and 0.2 are of the second kind.) ``None`` where that says
    little of the smallest.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.parametric.fitters._curve_count import (
    ...     in_whole_numbers,
    ... )
    >>> in_whole_numbers(np.array([0.1, 2.0, 0.25]))
    array([ 10., 200.,  25.])
    """
    total = float(np.sum(n))
    if not (total > 0 and np.isfinite(total)):
        return None
    for places in range(10):
        whole = np.round(n * 10.0**places)
        if total * 10.0**places > _MOST_WHOLE:
            break
        if np.all(whole / 10.0**places == n):
            return whole
    whole = np.round(n * 2.0 ** np.floor(np.log2(_MOST_WHOLE / total)))
    return whole if np.all((whole >= _LEAST_WHOLE) | (n == 0)) else None


#: What whole weights add up to at most, so that all sums of them are exact,
#: and the least that says what a weight is to six digits
_MOST_WHOLE, _LEAST_WHOLE = 2.0**50, 1e6


def count(curve: Curve, near: "list[float]", most: int) -> Counted:
    """The number of peaks of the curve; ``near`` are the ``b`` of those that a
    search found, for the first strips, and ``most`` the work allowed, in
    strips times rows.

    The two ends are ruled out first. The rest is counted by the turning of
    the slope along a ring (:mod:`._curve_turns`), what this leaves by strips
    that know the sign of a slope of any size (:mod:`._curve_fine`), and what
    those leave, where the best ``k`` is next to 0, by the strips here."""
    if curve.family not in FAMILIES:
        return Counted(None, "no count is known for this family", 0)
    if not trusted():
        return Counted(None, "numpy is less exact here than is needed", 0)
    if np.any(curve.exact & ~(curve.before > 0)):
        # (the theorems are of failures after the start of their windows, as
        # the ages run here: a GumbelLEV's are turned round)
        return Counted(None, "a failure is at the end of its own window", 0)
    whole = in_whole_numbers(curve.n)
    if whole is None:
        return Counted(None, "some weights are too small beside others", 0)
    curve = curve._replace(n=whole)
    ends = _first(curve, near)
    if isinstance(ends, str):
        return Counted(None, ends, 0)
    low, high = ends
    side, work = side_of(curve), 0
    first: "list[tuple[float, float]]" = []
    if low == 0:
        # (what is next to 0 is for the strips here, which take that in)
        low = _FROM_0 * min([1.0, *near])
        if not is_level_nowhere(side, 0.0, low):
            first = [(0.0, low)]
    peaks: "list[tuple[float, float]]" = []
    left = [(low, high)]
    # (the last way is left with half of the work at least)
    for way, most_strips in _ways():
        rest: "list[tuple[float, float]]" = []
        for a, b in left:
            room = min(most_strips * len(curve.n), most // 4 // len(left))
            found = way(curve, a, b, room)
            work += found.work
            peaks += found.peaks
            rest += found.left
        left = rest
    for a, b in first + left:
        inside = [x for x in near if a < x < b]
        some = _by_strips(curve, side, (a, b), inside, most - work)
        work += some.work
        if some.number is None:
            return Counted(None, some.why, work)
        peaks += some.strips
    if work > most:
        return Counted(None, "the count takes too much work", work)
    return Counted(len(peaks), "", work, tuple(sorted(peaks)))


def _ways() -> "list[tuple[Any, int]]":
    """The ways to count, the fastest first, each for what those before it
    left; and the most work for each."""
    fine = (by_fine_strips, _STRIPS)
    return [(between, _ARCS), fine] if trusted_in_rings() else [fine]


#: The most arcs and points of the axis that rings about one stretch take, and
#: the most fine strips on one; and how far from 0 the count starts where 0 is
#: no end
_ARCS, _STRIPS, _FROM_0 = 2_500, 20_000, 0.05


def is_level_nowhere(side: Side, low: float, high: float) -> bool:
    """Whether the curve is shown to be level at no ``b`` between the two."""
    slope = slopes_over(side, np.array([low]), np.array([high])).slope
    return bool(slope.lo[0] > 0 or slope.hi[0] < 0)


def _by_strips(
    curve: Curve,
    side: Side,
    ends: "tuple[float, float]",
    near: "list[float]",
    most: int,
) -> Counted:
    """The peaks between the two ``ends``, at which the curve is not level,
    with strips (Theorem 18); those of the peaks known, ``near``, are inside
    them."""
    low, high = ends
    start = low if low > 0 else min(1e-3, 0.5 * high, *(0.1 * b for b in near))
    inside = [b for b in near if start < b < high]
    middle = 1.0 if start < 1.0 < high else float(np.sqrt(start * high))
    edges = np.concatenate(
        [edges_about(start, high, b) for b in inside or [middle]]
    )
    if low == 0:
        edges = np.append(edges, 0.0)
    if len(inside) > 1:
        # (of the edges about each peak those that are the nearest to it)
        edges = np.unique(edges)
        edges = edges[np.append(True, np.diff(edges) > 1e-3 * edges[1:])]
        edges[-1] = high
    edges = np.unique(edges)
    lo, hi = edges[:-1], edges[1:]
    failed = np.isfinite(curve.end)
    shut = bool(np.all(np.isfinite(curve.closes[failed])))
    many = max(_AT_ONCE, _NUMBERS // len(curve.n))
    work, peaks = 0, []
    while len(lo):
        steps = int(np.ceil(len(lo) / many))
        work += 3 * len(lo) * len(curve.n) + 3 * steps * _A_STEP
        if work > most:
            return Counted(None, "the count takes too much work", work)
        left = []
        for i in range(0, len(lo), many):
            a, b = lo[i : i + many], hi[i : i + many]
            found = slopes_over(side, a, b)
            free = (found.slope.lo > 0) | (found.slope.hi < 0)
            one = ~free & ((found.bend.hi < 0) | (found.bend.lo > 0))
            done = free.copy()
            if shut and np.any(~free & ~one):
                at = np.flatnonzero(~free & ~one)
                done[at] = next_to_no_rate(side, a[at], b[at])
            if one.any():
                at = np.flatnonzero(one)
                first = slopes_over(side, a[at], a[at]).slope
                last = slopes_over(side, b[at], b[at]).slope
                known = ((first.lo > 0) | (first.hi < 0)) & (
                    (last.lo > 0) | (last.hi < 0)
                )
                done[at] = known
                top = known & (first.lo > 0) & (last.hi < 0)
                peaks += [
                    (float(x), float(y))
                    for x, y in zip(a[at][top], b[at][top])
                ]
            left.append(np.column_stack([a[~done], b[~done]]))
        rest = np.concatenate(left)
        lo, hi = rest[:, 0], rest[:, 1]
        if np.any(hi - lo <= 1e-10 * hi):
            return Counted(None, "a strip could not be settled", work)
        # (not into equal parts: a zero in the middle would stay on an edge)
        cut = lo + 0.47 * (hi - lo)
        lo, hi = np.append(lo, cut), np.append(cut, hi)
    return Counted(len(peaks), "", work, tuple(sorted(peaks)))
