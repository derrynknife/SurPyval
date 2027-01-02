r"""That the one curve of :mod:`._one_curve` has no level point next to
``b = 0``, or none from some ``b`` on, where the rules of
:mod:`._curve_count` say nothing (``docs/proofs/turning_count.rst``, Theorems
5 and 6).

*Small* ``b``. Those rules need a failure in a window that is open at one end,
as such a failure makes the slope of the curve as large as one likes towards
0. With none the slope tends to a number, and the curve is level nowhere near
0 if that number is not 0.

*Large* ``b``. They need a failure that no single age explains. Where one age
explains every row the curve flattens out, and its slope is in the end that of
the slowest of a few exponentials.

A row is written as pieces: ``-k E`` for a stretch that the unit ran through,
and ``log(1 - e^{-k E})`` for one that it failed in, with a minus sign for its
window; ``E`` is the integral of ``e^{b y}`` over the stretch. Everything is
worked out with the enclosures of :mod:`surpyval.utils.enclosures`.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters._one_curve import Curve
from surpyval.utils.enclosures import (
    Iv,
    choose,
    iv_exp,
    iv_expm1,
    iv_log,
)

Array = npt.NDArray

#: The rates tried for a lower and an upper bound of the best one, and how
#: often each is then brought nearer to it by halving
_RATES, _NEARER = 2.0 ** np.arange(-40, 41), 8


class Pieces(NamedTuple):
    """The pieces of all rows, equal ones added up: whether one is a
    ``failed`` one (else it was run through), the ``start``, the ``end`` and
    the ``length`` of its stretch, minus infinity and infinity for one without
    a start, and its ``weight``; and the number of ``exact`` failures and the
    sum of their ``ages``."""

    failed: Array
    start: Array
    end: Array
    length: Array
    weight: Array
    exact: float
    ages: Iv


def pieces_of(curve: Curve) -> Pieces:
    """The pieces of the rows of ``curve``."""
    ran = curve.before > 0
    ranged = ~curve.exact & np.isfinite(curve.end)
    shut = np.isfinite(curve.closes)
    n = curve.n

    kinds = [
        (0, ran, curve.opens, curve.start, curve.before),
        (1, ranged, curve.start, curve.end, curve.across),
        (1, shut, curve.opens, curve.closes, curve.window),
    ]
    rows = np.concatenate(
        [
            np.column_stack(
                [
                    np.full(len(n), float(failed)),
                    start,
                    end,
                    np.where(np.isneginf(start), np.inf, length),
                ]
            )[there]
            for failed, there, start, end, length in kinds
        ]
    )
    weights = np.concatenate([n[ran], n[ranged], -n[shut]])
    each, at = np.unique(rows, axis=0, return_inverse=True)
    weight = np.bincount(at.ravel(), weights=weights, minlength=len(each))
    each, weight = each[weight != 0], weight[weight != 0]
    return Pieces(
        each[:, 0] == 1,
        each[:, 1],
        each[:, 2],
        each[:, 3],
        weight,
        float(np.sum(n[curve.exact])),
        (
            Iv(n) * Iv(np.where(curve.exact, curve.start, 0.0)) * curve.exact
        ).sum(),
    )


# Functions of a range
# --------------------


def _falling(at: "Callable[[Array], Iv]", x: Iv) -> Iv:
    """A function that falls, from its enclosure ``at`` single numbers."""
    return Iv(at(x.hi).lo, at(np.maximum(x.lo, 0.0)).hi)


def _eta_at(x: Array) -> Iv:
    small, large = x < 1e-5, x > 700.0
    v = Iv(np.where(small | large, 1.0, x))
    out = v / iv_expm1(v)
    lo = np.where(small, 1.0 - 0.5 * x, np.where(large, 0.0, out.lo))
    hi = np.where(small, 1.0 - 0.4999 * x, np.where(large, 1e-300, out.hi))
    # (a few units in the last place for what is written out here)
    return Iv(lo * (1.0 - 1e-15), hi * (1.0 + 1e-15))


def eta(x: Iv) -> Iv:
    """``x / (e^x - 1)``, which falls from 1 to 0."""
    return _falling(_eta_at, x).clip(0.0, 1.0)


def _share_at(x: Array) -> Iv:
    small = x < 1e-3
    v = Iv(np.where(small | np.isinf(x), 1.0, x))
    out = (1.0 - _eta_at(v.lo)) / v
    # (1/2 - x/12 + x^3/720 - ...)
    near = 0.5 - x / 12.0
    lo = np.where(small, near - 1e-15, np.where(np.isinf(x), 0.0, out.lo))
    hi = np.where(small, near + x**3 / 720.0 + 1e-15, out.hi)
    return Iv(lo, np.where(np.isinf(x), 0.0, hi))


def share(x: Iv) -> Iv:
    """``(1 - eta(x)) / x``, which falls from a half to 0."""
    return _falling(_share_at, x)


def _between(lo: "Iv | float", hi: "Iv | float") -> Iv:
    """All that is in the one or the other, or between them."""
    one, other = (x if isinstance(x, Iv) else Iv(x) for x in (lo, hi))
    return Iv(np.minimum(one.lo, other.lo), np.maximum(one.hi, other.hi))


def _best_between(slope: "Callable[[Iv], Iv]") -> "Iv | None":
    """Where the best rate is, for a ``slope`` in it that is enclosed at one
    rate at a time: it is above 0 below the best and below 0 beyond it. The
    sign is not known at the rates about the best one: the nearest with a known
    one are looked for from the middle of these to both sides, and brought
    nearer by halving."""
    seen: "dict[int, tuple[int, bool]]" = {}

    def look(rate: float) -> "tuple[int, bool]":
        """The sign, if it is known; and whether it is more likely above 0."""
        some = slope(Iv(rate))
        return int(some.lo > 0) - int(some.hi < 0), bool(some.lo + some.hi > 0)

    def at(i: int) -> "tuple[int, bool]":
        if i not in seen:
            seen[i] = look(float(_RATES[i]))
        return seen[i]

    i, j = 0, len(_RATES)
    while i < j:
        k = (i + j) // 2
        i, j = (k + 1, j) if at(k)[1] else (i, k)
    # (what is likely can be wrong, and a known sign on the wrong side counts)
    below = beyond = None
    for k in range(i, len(_RATES)):
        if at(k)[0] < 0:
            beyond = k
            break
        below = k if at(k)[0] > 0 else below
    for k in range(i - 1, -1, -1):
        if at(k)[0] > 0:
            below = k if below is None else below
            break
        beyond = k if at(k)[0] < 0 else beyond
    if below is None or beyond is None:
        return None
    # (each with the next one towards the other, whose sign is not known)
    low, above = float(_RATES[below]), float(_RATES[below + 1])
    under, high = float(_RATES[beyond - 1]), float(_RATES[beyond])
    for _ in range(_NEARER):
        middle = float(np.sqrt(low * above))
        low, above = (middle, above) if look(middle)[0] > 0 else (low, middle)
        middle = float(np.sqrt(under * high))
        under, high = (
            (under, middle) if look(middle)[0] < 0 else (middle, high)
        )
    return Iv(low, high)


def _not_0(total: Iv) -> bool:
    return bool(np.all(total.lo > 0) or np.all(total.hi < 0))


# Small b
# -------


class _Near(NamedTuple):
    """Of the pieces, for all ``b`` above 0 and up to ``B``: whether each has
    a start (``late``), ``e^{b y}`` at its end; for a late one ``E`` and the
    slope of ``log E``."""

    late: Array
    at_end: Iv
    size: Iv
    mean: Iv


def _near_0(some: Pieces, B: float) -> _Near:
    late = np.isfinite(some.length)
    d = Iv(np.where(late, some.length, 0.0))
    start = Iv(some.end) - d
    e = iv_exp(Iv(B) * Iv(some.end))
    at_end = Iv(np.minimum(e.lo, 1.0), np.maximum(e.hi, 1.0))
    s = iv_exp(Iv(B) * start)
    size = d * Iv(np.minimum(at_end.lo, s.lo), np.maximum(at_end.hi, s.hi))
    up_to = Iv(np.zeros(len(late)), (Iv(B) * d).hi)
    return _Near(late, at_end, size, Iv(some.end) - d * share(up_to))


def none_near_0(curve: Curve, B: float) -> bool:
    """Whether the curve is shown to be level at no ``b`` above 0 and up to
    this one (Theorem 5)."""
    some = pieces_of(curve)
    near = _near_0(some, B)
    failed = curve.exact | np.isfinite(curve.end)
    open_ = failed & np.isinf(curve.closes)
    if np.any(~some.failed & ~near.late):
        # (a unit was seen to run on from the start)
        if not np.any(open_):
            return _rate_0(some, near, B)
        ran = np.isfinite(curve.start) & (np.isneginf(curve.opens) | open_)
        rise = float(np.sum(curve.n[failed & ran]))
        return _seen_from_0(some, near, B, rise)
    if np.sum(some.weight[some.failed & near.late]) + some.exact == 0:
        if not np.any(open_):
            known = _rate_0(some, near, B) or _as_fast(some, near, B)
        else:
            n, end = curve.n[open_], curve.end[open_]
            known = _not_as_fast(some, near, B, n, end)
        if known:
            return True
    return _none_ran_from_0(some, near, B)


def _rate_0(some: Pieces, near: _Near, B: float) -> bool:
    """Every failure is in a window that ends: whether the best rate is 0."""
    # (minus the slope in k at 0, with a half of E for a failure; times b)
    weight = some.weight * np.where(some.failed, 0.5, 1.0)
    size = choose(near.late, _between(0.0, Iv(B) * near.size), near.at_end)
    if np.sum(weight[~near.late]) == 0:
        # (not times b: e^{b y} / b, less 1 / b, which adds up to 0)
        size = choose(near.late, near.size, near.at_end * some.end)
    return bool((Iv(weight) * size).sum().lo > 0)


def _slope_at(some: Pieces, near: _Near, B: float, u: Iv) -> Iv:
    """The slope in ``b`` with ``u = k / b``, the hazard up to the age 0,
    held; without the ``1 / b`` that each failure adds whose stretch has a
    start and whose window has not both ends."""
    late, failed = near.late, some.failed
    w = u * choose(late, _between(0.0, Iv(B) * near.size), near.at_end)
    # The slope of w in b: u y e^{b y}, or that of u b E
    up_to = Iv(np.zeros(1), np.full(1, B))
    moves = choose(
        late, u * near.size * (1.0 + up_to * near.mean), w * some.end
    )
    gain = choose(late, near.mean - share(w) * moves, eta(w) * some.end)
    each = Iv(some.weight) * choose(failed, gain, -moves)
    return each.sum() + some.ages


def _seen_from_0(some: Pieces, near: _Near, B: float, rise: float) -> bool:
    """A unit was seen to run on from the start: ``u`` stays."""
    size = choose(near.late, _between(0.0, Iv(B) * near.size), near.at_end)

    def slope(u: Iv) -> Iv:
        w = u * size
        each = choose(some.failed, eta(w), -w)
        return (Iv(some.weight) * each).sum() + some.exact

    u = _best_between(slope)
    if u is None:
        return False
    total = _slope_at(some, near, B, u)
    if rise > 0:
        total = Iv((total + Iv(rise) / Iv(B)).lo, np.inf)
    return _not_0(total)


def _as_fast(some: Pieces, near: _Near, B: float) -> bool:
    """No unit was, and every failure is in a window that ends: ``u`` stays,
    where the slope in ``log k`` divided by ``b`` is 0."""
    late, failed = near.late, some.failed

    def slope(u: Iv) -> Iv:
        w = u * choose(late, _between(0.0, Iv(B) * near.size), near.at_end)
        own = u * near.size * choose(failed, share(w), Iv(np.ones(len(late))))
        # (eta less that at u: its slope in log u somewhere between)
        x = _between(w, u)
        turns = eta(x) * x * (share(x) - 1.0) * some.end
        return (Iv(some.weight) * choose(late, -own, turns)).sum()

    u = _best_between(slope)
    return u is not None and _not_0(_slope_at(some, near, B, u))


def _not_as_fast(
    some: Pieces, near: _Near, B: float, n: Array, end: Array
) -> bool:
    """No unit was, and those that are known to have failed in a window
    without an end, ``n`` of them by ``end``, were not seen to run at any age:
    the best ``k`` goes to 0 with ``b``, and ``u`` out of all bounds."""
    late, failed = near.late, some.failed
    y, more = some.end[~late], np.maximum(some.weight[~late], 0.0)
    weight = Iv(np.where(late, some.weight, 0.0))
    least = iv_exp(-(Iv(B) * Iv(np.maximum(-y, 0.0)))) / Iv(B)
    most = iv_exp(Iv(B) * Iv(np.maximum(end, 0.0)))
    top = float(np.max(y, initial=0.0))
    for k in _RATES:
        # What the others take from the slope in k, for all k up to this one
        w = _between(0.0, Iv(k) * near.size)
        each = weight * choose(failed, share(w), Iv(np.ones(len(late))))
        each = each * near.size
        takes = each.sum()
        if not takes.lo > 0:
            return False
        if (eta(Iv((Iv(k) * least).lo)) * more).sum().hi < (takes * k).lo:
            break
    else:
        return False
    # (the best k is below this one; and u is above the last of these)
    low = [
        u
        for u in _RATES
        if (eta(Iv(u) * most) * n).sum().lo > (Iv(u) * Iv(B) * takes).hi
    ]
    if not low:
        return False
    up_to = Iv(np.zeros(1), np.full(1, B))
    falls = takes * (1.0 - up_to * top) + up_to * (each * near.mean).sum()
    others = (weight * np.where(failed, 1.0, 0.0) * near.mean).sum()
    total = others + some.ages - Iv(max(low)) * falls
    return bool(np.all(falls.lo > 0) and np.all(total.hi < 0))


def _none_ran_from_0(some: Pieces, near: _Near, B: float) -> bool:
    """With ``k`` itself held: a unit watched from the start is all but sure
    to have failed by any age."""
    late, failed = near.late, some.failed
    weight = Iv(np.where(late, some.weight, 0.0))
    first = ~late
    n, y = some.weight[first], some.end[first]
    more = np.maximum(n, 0.0)
    less = np.maximum(-n, 0.0)
    least = iv_exp(-(Iv(B) * Iv(np.abs(y)))) / Iv(B)

    def slope(k: Iv) -> Iv:
        w = k * near.size
        known = (weight * choose(failed, eta(w), -w)).sum() + some.exact
        left = eta(Iv((k * least).lo))
        return known + Iv(-(less * left).sum().hi, (more * left).sum().hi)

    k = _best_between(slope)
    if k is None:
        return False
    w = k * near.size
    gain = near.mean - share(w) * (w * near.mean)
    total = weight * choose(failed, gain, -(w * near.mean))
    total = total.sum() + some.ages
    if len(n):
        z = (Iv(k.lo) * least).lo
        if np.any(z < 2.0):
            # (from 2 on z eta(z) falls, and so what is left out does in b)
            return False
        rate = Iv(np.abs(y)) + Iv(1.0) / Iv(B)
        left = float((np.abs(n) * (eta(Iv(z)) * rate)).sum().hi)
        total = total + Iv(-left, left)
    return _not_0(total)


# Large b
# -------


class _Far(NamedTuple):
    """For all ``b`` from ``B`` on, with the slowest of the exponentials
    ``e^{-b (to - since)}``, that of two ages ``slowest``, taken out: the
    slope of the curve is a sum of these, each with a factor that stays.
    ``apart`` is what a gap between two ages can be off by."""

    B: float
    slowest: "tuple[float, float]"
    apart: float

    @property
    def d0(self) -> float:
        return self.slowest[0] - self.slowest[1]

    def fades(self, to: Any, since: Array) -> Iv:
        """``e^{-b (to - since - d0)}``, 0 where there is no ``since``. It is
        1 for the same two ages alone: two others can be as far apart to
        within rounding, and then either can be the slower one."""
        same = (to == self.slowest[0]) & (since == self.slowest[1])
        there = np.isfinite(since)
        gap = to - np.where(there, since, 0.0) - self.d0
        out = iv_exp(-(Iv(self.B) * Iv(np.maximum(gap - self.apart, 0.0))))
        high = np.where(there, np.where(same, 1.0, out.hi), 0.0)
        return Iv(np.where(same, 1.0, 0.0), high)

    def ends(self, to: Any, since: Array) -> Iv:
        """``x / (e^{b x} - 1)`` for ``x = to - since``."""
        there = np.isfinite(since)
        v = to - np.where(there, since, to - 1.0)
        x = Iv(v - self.apart, v + self.apart)
        return (
            x
            * self.fades(to, since)
            * _grown(np.maximum(v - self.apart, 0), self.B)
        )


def _off_by(some: Pieces, curve: Curve) -> float:
    """What the gap between two ages of the pieces can be off by: the last
    digits of the two, those they had before the curve's middle was taken off
    (much more, if the ages are all but the same), and what it differs by from
    the length of a piece, which is worked out from the ages themselves."""
    there = np.isfinite(some.length)
    start, end = some.start[there], some.end[there]
    size = np.max(np.abs(np.concatenate([start, some.end])), initial=1.0)
    off = np.max(np.abs(end - start - some.length[there]), initial=0.0)
    return float(4e-16 * (size + abs(curve.middle) / curve.wide) + 2.0 * off)


def _grown(d: Array, B: float) -> Iv:
    """``1 / (1 - e^{-b d})`` for all ``b`` from ``B`` on."""
    out = (-iv_expm1(-(Iv(B) * Iv(d)))).inverse()
    return Iv(np.ones(len(d)), out.hi)


def one_age(curve: Curve) -> "float | None":
    """The age that explains every row, if there is one, units were seen to
    run up to it, some failed by it, and none at a known age."""
    late = curve.before > 0
    if curve.exact.any() or not late.any():
        return None
    P = float(np.max(curve.start[late]))
    if np.any((curve.end < P) & (curve.end < curve.closes)):
        return None
    at = (curve.end == P) & (curve.closes > P)
    return P if at.any() else None


def none_far_out(curve: Curve, B: float) -> bool:
    """Whether the curve is shown to be level at no ``b`` from this one on,
    where one age explains every row (Theorem 6)."""
    P = one_age(curve)
    if P is None:
        return False
    some = pieces_of(curve)
    y, d, failed = some.end, some.length, some.failed
    fin = np.isfinite(d)
    v = np.where(fin, d, 1.0)
    before, since = P - y, Iv(P) - Iv(y)
    early, beyond = before > 0, before < 0
    whole = Iv((Iv(1.0) / _grown(v, B)).lo, np.ones(len(d)))
    whole = choose(fin, whole, Iv(np.ones(len(d))))
    fade = iv_exp(-(Iv(B) * choose(early, since, Iv(np.zeros(len(y))))))
    # The hazard over a stretch that ends by P, in units of that up to P; and
    # the least of one that ends beyond it
    size = whole * Iv(np.where(early, 0.0, 1.0), np.minimum(fade.hi, 1.0))
    far = np.where(beyond, np.minimum(-B * before * (1 - 1e-12), 600.0), 0.0)
    least = (iv_exp(Iv(far)) * whole).lo
    n = some.weight
    ends_early = early & failed

    def slope(rate: Iv) -> Iv:
        w = rate * size
        known = np.where(beyond | ends_early, 0.0, n)
        out = (Iv(known) * choose(failed, eta(w), -w)).sum()
        left = eta(Iv((rate * least).lo)).hi * beyond
        # (the failures up to an earlier age are those in windows up to it, so
        # that eta counts by what it is below 1 alone, at most w / 2)
        off = np.abs(n) * ends_early * w.hi * 0.5
        return out + Iv(
            -float(np.sum(np.maximum(-n, 0) * left + off)) * (1 + 1e-9),
            float(np.sum(np.maximum(n, 0) * left + off)) * (1 + 1e-9),
        )

    rate = _best_between(slope)
    if rate is None:
        return False
    apart = _off_by(some, curve)
    if not early.any() and len(np.unique(some.start[y == P])) == 1:
        return _only_beyond(some, P, rate, least, B, apart)
    # The exponentials that there are, by the two ages of each
    s_ = some.start
    P_ = np.full(len(y), P)
    pairs = np.concatenate(
        [
            np.column_stack([P_, y])[early & ~failed],
            np.column_stack([P_, s_])[~beyond],
            np.column_stack([y, s_])[ends_early],
        ]
    )
    pairs = np.unique(pairs[np.isfinite(pairs[:, 1])], axis=0)
    if not len(pairs):
        return False
    gaps = pairs[:, 0] - pairs[:, 1]
    known = set()
    for pair in pairs[gaps <= np.min(gaps) + max(_TIED, 4.0 * apart)]:
        far_on = _Far(B, (float(pair[0]), float(pair[1])), apart)
        late = _beyond(far_on, n[beyond], -before[beyond], rate, least[beyond])
        if late is None:
            return False
        known.add(_far_sign(some, P, far_on, rate, rate * size, late))
    return len(known) == 1 and 0 not in known


#: Two gaps between ages that differ by less can be the same, to within
#: rounding, or either the longer one
_TIED = 1e-12


def _far_sign(
    some: Pieces, P: float, far_on: _Far, rate: Iv, w: Iv, late: float
) -> int:
    """The sign of the slope of the curve for all ``b`` from ``B`` on, or 0
    where it is not shown; ``late`` bounds the part of the pieces that end
    beyond the age ``P``, and ``w`` are the hazards over the others."""
    y, start, n = some.end, some.start, some.weight
    at_P, early = y == P, y < P
    ran, gone = early & ~some.failed, early & some.failed
    before, apart = P - y, far_on.apart
    of_P = np.unique(start[at_P])
    for held in of_P if np.isneginf(of_P[0]) else [-np.inf, *of_P]:
        # (the hazard held is that from this age to P)
        own = far_on.ends(P, np.array([held]))
        total = Iv(-late, late)
        for since in of_P:
            if since == held:
                continue
            here = at_P & (start == since)
            failures = float(np.sum(n[here & some.failed]))
            others = float(np.sum(n[here & ~some.failed]))
            z = w[np.flatnonzero(here)[:1]]
            weight = Iv(failures) * eta(z) - Iv(others) * z
            ends = far_on.ends(P, np.array([since]))
            total = total + (weight * (ends - own)).sum()
        if ran.any():
            a = Iv(before[ran] - apart, before[ran] + apart)
            there = np.isfinite(start[ran])
            span = P - np.where(there, start[ran], P)
            c = Iv(span - apart, span + apart)
            stops = a * far_on.fades(P, y[ran])
            starts = c * far_on.fades(P, start[ran])
            each = rate * (stops - starts) + w[ran] * own
            total = total + (Iv(n[ran]) * each).sum()
        if gone.any():
            each = eta(w[gone]) * far_on.ends(y[gone], start[gone])
            tail = far_on.fades(P, start[gone])
            room = Iv(before[gone] + apart) + Iv(0.0, float(own.hi[0]))
            off = Iv(0.5 * np.abs(n[gone])) * rate * tail * room
            most = float(off.sum().hi)
            total = total + (Iv(n[gone]) * each).sum() + Iv(-most, most)
        if _not_0(total):
            return 1 if np.all(total.lo > 0) else -1
    return 0


def _only_beyond(
    some: Pieces, P: float, rate: Iv, least: Array, B: float, off: float
) -> bool:
    """No exponential is left, as all the pieces that end by ``P`` are of one
    stretch: the slope is that of the pieces that end beyond it, and in the
    end of those that end first. (Of each ``x e^{-x + r}`` is taken out, ``x``
    the hazard from ``P`` back to no start and on to the first of these ages,
    and ``r`` that up to the last start of those that end there.)"""
    beyond = some.end > P
    if not beyond.any():
        return False
    n, y, start = (x[beyond] for x in (some.weight, some.end, some.start))
    first = np.min(y)
    up_to, later = Iv(first) - Iv(P), Iv(y) - Iv(first)
    there = np.isfinite(start)
    d = np.where(there, y - np.where(there, start, 0.0), 1.0)
    least_d = Iv(np.maximum(d - off, 0.0))
    whole = Iv((-iv_expm1(-(Iv(B) * least_d))).lo, np.ones(len(y)))
    whole = choose(there, whole, Iv(np.ones(len(y))))
    w = (rate * least[beyond]).lo
    grows = (whole * iv_exp(Iv(B) * later)).lo
    x = Iv(rate.lo) * iv_exp(Iv(B) * up_to)
    if np.any(w < 1.0) or x.lo < 1.0 or np.any(grows[y > first] < 1.0):
        # (from there on what is taken for the later ones falls)
        return False

    def rest(end: Any, since: Array) -> Iv:
        """``d / (e^{b d} - 1)`` for the length ``d``, from ``B`` on."""
        there = np.isfinite(since)
        d = np.where(there, end - np.where(there, since, 0.0), 1.0) - off
        x = Iv(np.where(d > 0, d, 1.0))
        most = (x / iv_expm1(Iv(B) * x)).hi * (1.0 + 1e-12)
        # (at the length 0 it is 1 / b)
        most = np.where(d > 0, most, (Iv(1.0) / Iv(B)).hi)
        return Iv(np.zeros(len(since)), np.where(there, most, 0.0))

    # How much more hazard there is before the last start than before each
    last = float(np.max(start[y == first]))
    more = Iv(np.zeros(len(y)))
    if np.isfinite(last):
        apart = np.where(there, last - np.where(there, start, 0.0) - off, 1.0)
        some_ = -iv_expm1(-(Iv(B) * Iv(np.maximum(apart, 0.0))))
        some_ = choose(there, some_, Iv(np.ones(len(y))))
        size = iv_exp(Iv(B) * (Iv(last) - Iv(P)))
        if last > P:
            more = Iv((some_ * size).lo, np.full(len(y), np.inf))
        elif last == P:
            more = Iv(some_.lo, np.ones(len(y)))
        else:
            more = Iv(np.zeros(len(y)), np.full(len(y), size.hi))
        more = choose(start == last, Iv(np.zeros(len(y))), more)
    held = rest(P, some.start[some.end == P][:1])
    over = Iv(np.ones(len(y)), (Iv(1.0) / -iv_expm1(-Iv(w))).hi)
    away = Iv(y - P - off, y - P + off) + rest(y, start) - held
    fades = iv_exp(Iv(B) * later - x * (Iv(grows) - 1.0))
    each = whole * iv_exp(-(rate * more)) * over * away
    small = Iv(np.abs(n)) * over * away * fades
    each = choose(y == first, each * n, _between(-small, small))
    return _not_0(each.sum())


def _beyond(
    far_on: _Far, n: Array, gap: Array, rate: Iv, least: Array
) -> "float | None":
    """What the pieces add at most that end by a ``gap`` beyond the age."""
    if not len(n):
        return 0.0
    w = (rate * least).lo
    if np.any(w < 1.0 + (1 + 1e-9) * far_on.d0 / gap):
        # (from there on the product falls)
        return None
    # (eta(w) is at most 1.6 w e^{-w} for w from 1 on)
    log = Iv(far_on.B) * Iv(far_on.d0) - Iv(w) + iv_log(Iv(w))
    each = Iv(np.abs(n)) * Iv(1.6) * iv_exp(log)
    return float((each * (Iv(gap) + Iv(2.0) / Iv(far_on.B))).sum().hi)
