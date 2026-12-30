r"""The level points of the one curve of :mod:`._one_curve` on strips of ``b``,
with a slope that has a sign however small it is
(``docs/proofs/turning_count.rst``, Theorem 7).

A strip is that of :mod:`._curve_count` (``docs/proofs/counting_peaks.rst``,
Theorem 18): the best ``k`` is shown to be next to a line, and the slope of
the curve, and the slope of that, are enclosed with it. What is new is what is
enclosed. At a large ``b`` the slope is what is left once all has cancelled,
as small as :math:`e^{-b d}` with a ``d`` between two ages, or as
:math:`e^{-w}` with a large hazard ``w``: far below the rounding of the terms
it is made of. So

- the mean age over one of the pieces is held, that whose hazard is nearest to
  1: the terms in ``1 / b`` are gone then, and of those of the pieces that end
  with it the small exponentials are left;
- the failures up to an earlier age, each all but certain not to be there, are
  added up age by age first: with their windows they come to 0;
- all is multiplied by a number ``e^S``, one over the largest of what is left.
"""

from itertools import product
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters._curve_ends import (
    Pieces,
    _between,
    eta,
    pieces_of,
    share,
)
from surpyval.univariate.parametric.fitters._one_curve import Curve, follow
from surpyval.utils.enclosures import Iv, choose, iv_exp, iv_expm1, iv_log

Array = npt.NDArray

#: The strips to begin with, how often one is halved, and the strips times
#: pieces that are worked out at once
_FIRST, _HALVED, _AT_ONCE = 12, 40, 200_000
#: The strips times pieces up to which a strip is cut into more than two, and
#: into how many at most
_AT_LEAST, _PARTS = 6_000, 16
#: How far from the line the best log of ``k`` is looked for: as often as far
#: as it is seen to be at the ends, and at least
_REACH, _LEAST, _TRIES = 2.0, 1e-11, 3
#: How much more than the best that is seen, in its log, the best ``k`` can be
#: where it is shown to be next to 0
_ABOVE = 0.3
#: The slopes in the log of ``k``, as shares of the units, at the two lines
#: that the best ``k`` is shown to be between where it matters little
_LEVELS = 1e-2, 1e-7


class _Fixed(NamedTuple):
    """What is chosen for each strip: ``held``, the piece whose mean age is;
    ``S``; and which pieces are the held one (``here``), end with it
    (``same``), are failures by an earlier age (``small``), or failures with
    a ``large`` hazard."""

    held: Array
    S: Array
    here: Array
    same: Array
    small: Array
    large: Array


class _Slopes(NamedTuple):
    """The slope in the log of ``k`` and that in ``b`` with a mean age held,
    this one times ``e^S``; and the slopes of each in the log of ``k`` and in
    ``b``."""

    a: Iv
    f: Iv
    a_k: Iv
    a_b: Iv
    f_k: Iv
    f_b: Iv


def _column(x: Any, at: Array) -> Any:
    """One of the columns for each row."""
    row = np.arange(len(at))
    if isinstance(x, Iv):
        return Iv(x.lo[row, at][:, None], x.hi[row, at][:, None])
    return x[row, at][:, None]


def _taken(x: Iv, at: Any) -> Iv:
    return Iv(x.lo[:, at], x.hi[:, at])


class _Strips:
    """Strips of ``b``, with the lines ``log k = c - tau (b - m)`` on them,
    ``m`` in the middle of each."""

    def __init__(
        self, some: Pieces, lo: Array, hi: Array, c: Array, tau: Any = None
    ) -> None:
        self.some, self.lo, self.hi = some, lo[:, None], hi[:, None]
        self.b = 0.5 * (self.lo + self.hi)
        self.c = c[:, None]
        self.tau = 0.0 * self.c if tau is None else tau[:, None]
        self.order = np.argsort(some.end, kind="stable")
        ages, self.starts = np.unique(some.end[self.order], return_index=True)
        self.ages = ages
        self.late = np.isfinite(some.length)
        self.d = np.where(self.late, some.length, 1.0)
        # The log of the hazard over each piece in the middle
        b = Iv(self.b)
        x = b * self.d
        ratio = -iv_expm1(-x) / x
        size = choose(self.late, ratio * self.d, b.inverse())
        self.log = Iv(self.c) + b * some.end + iv_log(size)
        self.mean = self._mean(self.b)
        low, high = self._mean(self.lo), self._mean(self.hi)
        self.means = Iv(low.lo, high.hi)
        self.fixed = self._fixed()

    def _mean(self, b: Array) -> Iv:
        """The mean of ``y`` over each piece, which rises with ``b``."""
        y, at = Iv(self.some.end), Iv(b)
        started = y - share(at * self.d) * self.d
        return choose(self.late, started, y - at.inverse())

    def _fixed(self) -> _Fixed:
        some, late, d, y = self.some, self.late, self.d, self.some.end
        log = self.log.mid
        held = np.argmin(np.abs(log), axis=1)
        end, w = y[held][:, None], np.exp(np.minimum(log, 700.0))
        same = y == end
        here = same & (some.length == some.length[held][:, None])
        up_to = self.c + self.b * y - np.log(self.b)
        small = some.failed & ~same & (up_to < 0.0)
        large = some.failed & ~same & ~small & (w > 4.0)
        rates = np.where(late & ~here & (small | same), d, np.inf)
        rates = np.minimum(rates, np.where(y < end, end - y, np.inf))
        slowest = np.minimum(
            np.min(rates, axis=1), np.where(late, d, np.inf)[held]
        )
        S = np.minimum(
            slowest * self.b[:, 0], np.min(np.where(large, w, np.inf), axis=1)
        )
        plain = np.any(self._by_age(small) != 0, axis=1) | (some.exact > 0)
        plain |= np.any(some.failed & ~same & ~small & ~large, axis=1)
        S = np.where(plain | np.isinf(S), 0.0, S)
        return _Fixed(held, S[:, None], here, same, small, large)

    def _by_age(self, small: Array) -> Array:
        """The weights of these failures, added up for each age."""
        weight = np.where(small, self.some.weight, 0.0)[:, self.order]
        return np.add.reduceat(weight, self.starts, axis=1)

    def at_middle(self) -> _Slopes:
        return self._slopes(Iv(self.b), self.log, self.mean)

    def over(self, reach: Array) -> _Slopes:
        """All over each strip, and ``reach`` to each side of its line."""
        r, b = reach[:, None], Iv(self.lo, self.hi)
        log = self.log + (b - self.b) * (self.means - self.tau)
        return self._slopes(b, log + Iv(-r, r), self.means)

    def slope_in_k(self) -> Iv:
        """The slope in the log of ``k`` on the line, all over each strip.
        The failures by one age are added up as if all had been watched for
        as long as the longest of them, and what that is off by is bounded."""
        some, b = self.some, Iv(self.lo, self.hi)
        w = iv_exp(self.log + (b - self.b) * (self.means - self.tau))
        none = Iv(np.zeros((1, 1)))
        a = -choose(some.failed, none, w * some.weight).sum()
        # The share of the hazard from the start up to the age
        seen = choose(self.late, -iv_expm1(-(b * self.d)), _ONE)
        at = np.flatnonzero(some.failed)
        at = at[np.lexsort((-some.length[at], some.end[at]))]
        if not len(at):
            return a + some.exact
        new = np.append(True, np.diff(some.end[at]) != 0)
        starts, age = np.flatnonzero(new), np.cumsum(new) - 1
        n, longest = some.weight[at], at[starts]
        total, first = np.add.reduceat(n, starts), _taken(w, longest)
        small = first.hi < 1.0
        # (whole numbers, which add up without rounding)
        whole = np.sum(np.where(small, total, 0.0), axis=1) + some.exact
        value = choose(small, -(first * share(first)), eta(first))
        # (eta moves by its slope in the log of the hazard times how far that
        # is, between two hazards)
        x = _between(_taken(w, at), _taken(first, age))
        moves = choose(
            x.lo > 2.0, _large(x, none, 2), eta(x) * x * (1.0 - share(x))
        )
        far = iv_log(_taken(seen, longest[age]) / _taken(seen, at))
        far = choose(new, none, far * _between(0.0, moves))
        return a + (value * total).sum() + (far * n).sum() + whole

    def _slopes(self, b: Iv, log: Iv, mean: Iv) -> _Slopes:
        some, late, d, y = self.some, self.late, Iv(self.d), self.some.end
        held, S, here, same, small, large = self.fixed
        weight, failed, size = Iv(some.weight), some.failed, Iv(S)
        w = iv_exp(log)
        none = Iv(np.zeros(w.shape))
        # x / (e^{b x} - 1) for the length of each piece, times e^S; and
        # minus the slope of that in b
        x = b * d
        ends = same | small
        less = iv_exp(choose(ends, size, none) - x) * d / -iv_expm1(-x)
        less = choose(late, less, none)
        plain = choose(late, eta(x) / b, none)
        plus = plain + choose(late, d, Iv(np.zeros(len(self.d))))
        bend, bent = less * plus, plain * plus
        apart = choose(here, none, less - _column(less, held))
        bends = choose(here, none, _column(bend, held) - bend)
        # What the mean age is from the one held, times e^S for the pieces
        # that end with it
        far = mean - _column(mean, held)
        off = choose(same, apart, far)
        # eta and the slope of it in log w, times e^S where it is not in that
        # already (`small`: less 1, times e^S)
        e, s = eta(w), share(w)
        grown = iv_exp(log + size)
        raised = choose(large, _large(w, size, 1), e * iv_exp(size))
        we = choose(large, _large(w, size, 2), e * grown)
        raised = choose(same, e, choose(small, -(grown * s), raised))
        first = choose(same, e * w, we) * (s - 1.0)
        ran = -choose(same, w, grown)
        first = choose(failed, first, ran)
        raised = choose(failed, raised, ran)
        by_age = Iv(self._by_age(small))
        end = y[held][:, None]
        f = (weight * (raised * off + choose(small, apart, none))).sum()
        f = f + (by_age * (Iv(self.ages) - Iv(end))).sum()
        # (`small`: eta itself, not less 1, for the slope in b)
        most = choose(ends, bends, _column(bent, held) - bent)
        more = choose(small, e, raised)
        f_k = (weight * (first * off)).sum()
        tilt = mean - Iv(self.tau)
        f_b = (weight * (first * tilt * off + more * most)).sum()
        # In the log of k
        parts = choose(failed, choose(small, -(w * s), e), -w)
        slope = choose(large, _large(w, Iv(np.zeros((1, 1))), 2), e * w)
        slope = choose(failed, slope * (s - 1.0), -w)
        # (whole numbers, which add up without rounding)
        whole = np.sum(by_age.lo, axis=-1) + some.exact
        a = (weight * parts).sum() + whole
        if some.exact > 0:
            at = _column(mean, held)[:, 0]
            f = f + some.ages - Iv(some.exact) * at
            v = b.inverse().square() - _column(bent, held)
            f_b = f_b - Iv(some.exact) * v[:, 0]
        return _Slopes(
            a,
            f,
            (weight * slope).sum(),
            (weight * slope * tilt).sum(),
            f_k,
            f_b,
        )


def _large(w: Iv, size: Iv, power: int) -> Iv:
    """``w^power e^{S - w} / (1 - e^{-w})`` for ``w`` from 2 on, where it
    falls."""

    def at(x: Array) -> Iv:
        x = np.clip(x, 2.0, 1e300)
        v = Iv(x)
        return iv_exp(iv_log(v) * float(power) + size - v) / -iv_expm1(-v)

    known = w.lo >= 2.0
    low, high = at(w.hi).lo, at(w.lo).hi
    return Iv(np.where(known, low, -np.inf), np.where(known, high, np.inf))


class Found(NamedTuple):
    """For each peak a strip with that and no other level point; and the
    strips that nothing is known of."""

    peaks: "list[tuple[float, float]]"
    left: "list[tuple[float, float]]"
    work: int  # (in strips times rows)


def _look(some: Pieces, lo: Array, hi: Array, f: Array) -> Any:
    """For strips with the best logs of ``k`` ``f`` at the start, the middle
    and the end of each: the sign of the slope of the curve all over it, and
    that of the slope of its slope, 0 where they are not known; and whether
    the best ``k`` was found."""
    middle, long = 0.5 * (lo + hi), hi - lo
    first, best, last = f.T
    tau = np.where(long > 0, (first - last) / np.where(long > 0, long, 1), 0)
    strips = _Strips(some, lo, hi, best, tau)
    reach = _REACH * np.abs(0.5 * (first + last) - best) + _LEAST
    at, step = strips.at_middle(), Iv(lo, hi) - Iv(middle)
    for _ in range(_TRIES):
        # The best log of k is within `off` of the line
        over = strips.over(reach)
        fall = -over.a_k
        size = (at.a + over.a_b * step).size
        off = np.where(fall.lo > 0, size / fall.lo * (1 + 1e-15), np.inf)
        known = off < reach
        reach = np.where(known | np.isinf(off), reach, _REACH * off)
    fall = Iv(np.where(known, fall.lo, 1.0), np.where(known, fall.hi, 1.0))
    # (the slope of the best log of k in b is a_b over `fall`)
    ratio = over.f_k / fall
    bend = over.f_b + ratio * over.a_b
    one = at.f + over.f_b * step + over.f_k * Iv(-off, off)
    two = at.f + ratio * at.a + bend * step
    sign = np.sign(_sign(one) + _sign(two))
    return np.where(known, sign, 0), np.where(known, _sign(bend), 0), known


def _any_k(some: Pieces, lo: Array, hi: Array, f: Array) -> Any:
    """The same where the best ``k`` is known poorly, as the curve hardly
    depends on it: from the slope for all ``k`` between two lines, with one of
    either sign in the log of ``k``."""
    lines = []
    for up in (-1.0, 1.0):
        for level in _LEVELS:
            first = _crossed(some, lo, f[:, 0], up, level)
            last = _crossed(some, hi, f[:, 2], up, level)
            there = np.isfinite(first + last)
            first = np.where(there, first, 0.0)
            last = np.where(there, last, 0.0)
            tau = (first - last) / (hi - lo)
            a = _Strips(some, lo, hi, 0.5 * (first + last), tau).slope_in_k()
            lines.append((first, last, there & (_sign(a) == -up)))
    sign = np.zeros(len(lo), dtype=int)
    for below, above in product(lines[: len(_LEVELS)], lines[len(_LEVELS) :]):
        apart = [above[j] - below[j] for j in (0, 1)]
        ok = below[2] & above[2] & (apart[0] > 0) & (apart[1] > 0)
        at = np.flatnonzero(ok & (sign == 0))
        if not len(at):
            continue
        first, last = (0.5 * (below[j] + above[j])[at] for j in (0, 1))
        tau = (first - last) / (hi - lo)[at]
        strips = _Strips(some, lo[at], hi[at], 0.5 * (first + last), tau)
        # (and what the logs of k are rounded by)
        off = 1e-9 + 1e-15 * (np.abs(first) + np.abs(last))
        reach = 0.5 * np.maximum(*apart)[at] * (1 + 1e-9) + off
        sign[at] = _sign(strips.over(reach).f)
    return sign, 0, sign != 0


class _Floats:
    """The slope in the log of ``k`` in floating point, at one ``b`` for each
    row and logs of ``k`` that are ``r`` from ``f``."""

    def __init__(self, some: Pieces, b: Array, f: Array) -> None:
        late, d = np.isfinite(some.length), some.length
        b = b[:, None]
        size = np.where(late, -np.expm1(-b * np.where(late, d, 1.0)), 1.0)
        self.some = some
        self.log = f[:, None] + b * some.end + np.log(size / b)

    def at(self, r: Array) -> Array:
        n, failed = self.some.weight, self.some.failed
        w = np.exp(np.minimum(self.log + r[:, None], 700.0))
        small = failed & (w < 1.0)
        # eta, less 1 where the hazard is small: those add up without rounding
        whole = np.sum(np.where(small, n, 0.0), axis=1) + self.some.exact
        v = np.where(w < 1e-5, 1.0, w)
        eta_ = np.where(w < 1e-5, 0.0, v / np.expm1(v))
        less = np.where(w < 1e-5, -0.5 * w, eta_ - 1.0)
        each = np.where(failed, np.where(small, less, eta_), -w)
        return whole + np.sum(n * each, axis=1)

    def crossed(self, up: float, aim: float, nearer: int) -> Array:
        """How far from ``f``, on the side of ``up``, the slope has come to
        ``aim``; not a number where it does not."""

        def is_past(r: Array) -> Array:
            return up * self.at(up * r) <= up * aim

        many = len(self.log)
        low, high = np.zeros(many), np.full(many, np.nan)
        for r in 0.25 * 2.0 ** np.arange(-1, 20):
            there = np.isnan(high)
            if not there.any():
                break
            past = is_past(np.full(many, r))
            high = np.where(there & past, r, high)
            low = np.where(there & ~past, r, low)
        for _ in range(nearer):
            r = 0.5 * (low + high)
            past = is_past(r)
            low, high = np.where(past, low, r), np.where(past, r, high)
        return up * high


def _crossed(
    some: Pieces, b: Array, f: Array, up: float, level: float
) -> Array:
    """Where about the slope in the log of ``k`` has come to a small number,
    on the side of ``f`` that is given; not a number where it does not."""
    aim = -up * level * float(np.sum(np.abs(some.weight)) + some.exact)
    return f + _Floats(some, b, f).crossed(up, aim, 12)


def _nearer(some: Pieces, b: Array, f: Array) -> Array:
    """The best logs of ``k`` to all digits, from those of a search, which
    stops early where the curve hardly depends on them."""
    at = _Floats(some, b, f)
    up = np.where(at.at(np.zeros(len(f))) > 0, 1.0, -1.0)
    far = np.where(up > 0, at.crossed(1.0, 0.0, 50), at.crossed(-1.0, 0.0, 50))
    return np.where(np.isfinite(far), f + far, f)


def _look_again(some: Pieces, lo: Array, hi: Array, f: Array) -> Any:
    """:func:`_look` with these."""
    b = lo, 0.5 * (lo + hi), hi
    best = [_nearer(some, x, y) for x, y in zip(b, f.T)]
    return _look(some, lo, hi, np.column_stack(best))


def _next_to_0(some: Pieces, lo: Array, hi: Array, f: Array) -> Any:
    """The same where the best ``k`` is 0 (with any sign), or next to 0: below
    a ``K`` a little above the best that were seen."""
    failed, weight = some.failed, Iv(some.weight)
    if np.sum(some.weight[failed]) + some.exact != 0:
        return 0, 0, False
    high = np.max(f, axis=1)
    there = np.isfinite(high)
    # The hazards at K, and the mean ages
    strips = _Strips(some, lo, hi, np.where(there, high + _ABOVE, 0.0))
    b, step = Iv(strips.lo, strips.hi), Iv(strips.lo, strips.hi) - strips.b
    at, mean, means = iv_exp(strips.log), strips.mean, strips.means
    over = iv_exp(strips.log + step * means)
    step = step[:, 0]
    # The slope in k at k = 0
    half = weight * np.where(failed, 0.5, 1.0)
    moves = (half * over * means).sum() * step
    none = ((half * at).sum() + moves).lo > 0
    none |= _is_0_best(some, b)
    # x = k / K up to 1: the slope `a` in x, and `f` as in `_Slopes`
    x = np.where(there, np.exp(f[:, 1] - high - _ABOVE), 0.0)
    w, w_ = at * Iv(x[:, None]), Iv(np.zeros(over.shape), over.hi)
    e, s, e_, s_ = eta(w), share(w), eta(w_), share(w_)
    held = np.argmax(at.lo, axis=1)
    off, far = mean - _column(mean, held), means - _column(means, held)
    a = -(weight * choose(failed, s, _ONE) * at).sum()
    f_0 = (weight * choose(failed, e, -w) * off).sum()
    bend = _share_slope(w_)
    a_x = -(weight * failed * over.square() * bend).sum()
    a_b = -(weight * choose(failed, s_ + w_ * bend, _ONE) * over * means).sum()
    first = choose(failed, e_ * (s_ - 1.0), -_ONE)
    f_x = (weight * first * over * far).sum()
    less = choose(strips.late, eta(b * strips.d) / b, _ONE * 0.0)
    less = less * (less + np.where(strips.late, strips.d, 0.0))
    turned = choose(failed, e_, -w_) * (_column(less, held) - less)
    f_b = (weight * (first * w_ * means * far + turned)).sum()
    if some.exact > 0:
        v = b.inverse().square() - _column(less, held)
        f_0 = f_0 + some.ages - Iv(some.exact) * _column(mean, held)[:, 0]
        f_b = f_b - Iv(some.exact) * v[:, 0]
    ends = a + a_b * step + a_x * Iv(1.0 - x)
    known = there & (a_x.hi < 0) & (ends.hi < 0)
    known &= np.all(over.hi <= 1.0, axis=1)
    fall = Iv(np.where(known, a_x.lo, -1.0), np.where(known, a_x.hi, -1.0))
    ratio = f_x / fall
    slope = _sign(f_0 - ratio * a + (f_b - ratio * a_b) * step)
    slope = np.where(none, 1, np.where(known, slope, 0))
    return slope, 0, slope != 0


def _is_0_best(some: Pieces, b: Iv) -> Array:
    """Whether the slope in ``k`` at 0 is below 0, once the pieces are added
    up age by age, those that start at one with those that end there."""
    late = np.isfinite(some.length)
    half = some.weight * np.where(some.failed, 0.5, 1.0)
    start = np.where(late, some.start, 0.0)
    every = np.concatenate([some.end, start[late]])
    ages, at = np.unique(every, return_inverse=True)
    # (halves of whole numbers, which add up without rounding)
    n = np.bincount(at, weights=np.concatenate([half, -half[late]]))
    if not n.any():
        return np.zeros(len(b.lo), dtype=bool)
    # A start is the end less the length, which is not quite the same number
    off = (Iv(some.end) - np.where(late, some.length, 0.0) - start).size[late]
    lost = np.bincount(at[len(half) :], np.abs(half[late]), len(ages))
    size = iv_exp(b * (Iv(ages) - np.max(ages[n != 0])))
    more = (size * lost).sum() * iv_expm1(b * np.max(off, initial=0.0))[:, 0]
    return (size * n).sum().lo > more.hi


_ONE = Iv(np.ones((1, 1)))


def _share_slope(x: Iv) -> Iv:
    """The slope of ``share`` between 0 and 1, which rises there from -1/12:
    ``-1/12 + x^2/240 - x^4/6048 + ...``."""
    low, high = x.lo**2, x.hi**2
    lo = -1 / 12 + low / 240 - low**2 / 6048
    return Iv(lo - 1e-16, -1 / 12 + high / 240 + 1e-16)


def _sign(x: Iv) -> Array:
    return (x.lo > 0).astype(int) - (x.hi < 0).astype(int)


def by_fine_strips(curve: Curve, low: float, high: float, most: int) -> Found:
    """The peaks of the curve between two ``b``, with strips that take
    ``most`` work."""
    some = pieces_of(curve)
    m, rows = len(some.end), len(curve.n)
    peaks: "list[tuple[float, float]]" = []
    each = max(1, _AT_ONCE // m)
    edges = np.geomspace(low, high, _FIRST + 1)
    edges[0], edges[-1] = low, high
    lo, hi = edges[:-1], edges[1:]
    ends = follow(curve, edges).log_k
    first, last = ends[:-1], ends[1:]
    work, halved = 0, 0.0
    with np.errstate(all="ignore"):
        while True:
            work += len(lo) * rows
            middle = 0.5 * (lo + hi)
            best = follow(curve, middle).log_k
            f = np.column_stack([first, best, last])
            sign, bend = np.zeros((2, len(lo)), dtype=int)
            found = np.zeros(len(lo), dtype=bool)
            there = np.all(np.isfinite(f), axis=1)
            for look in (_look, _look_again, _any_k, _next_to_0):
                at = np.flatnonzero(~found & (there | (look is _next_to_0)))
                for i in range(0, len(at), each):
                    j = at[i : i + each]
                    sign[j], bend[j], found[j] = look(some, lo[j], hi[j], f[j])
            done = sign != 0
            one = np.flatnonzero(~done & (bend != 0))
            if len(one):
                # At most one level point: the signs at the two ends
                at = np.unique(np.concatenate([lo[one], hi[one]]))
                there = np.column_stack([follow(curve, at).log_k] * 3)
                known = _look(some, at, at, there)[0]
                j = np.flatnonzero((known == 0) & np.isfinite(there[:, 0]))
                if len(j):
                    known[j] = _look_again(some, at[j], at[j], there[j])[0]
                at_first = known[np.searchsorted(at, lo[one])]
                at_last = known[np.searchsorted(at, hi[one])]
                both = (at_first != 0) & (at_last != 0)
                done[one[both]] = True
                peaks += _spans(lo[one], hi[one], both & (at_first > at_last))
            lo, hi, middle = lo[~done], hi[~done], middle[~done]
            first, best, last = f[~done].T
            if not len(lo) or work > most:
                break
            # (into more than two while they are few: a round takes about as
            # long, and there are fewer on the way to an edge)
            parts = int(np.clip(_AT_LEAST // (len(lo) * m), 2, _PARTS))
            halved += np.log2(parts)
            if halved > _HALVED:
                break
            if parts == 2:
                cuts, at = middle[:, None], best[:, None]
            else:
                share = np.arange(1, parts) / parts
                cuts = lo[:, None] + (hi - lo)[:, None] * share
                at = follow(curve, cuts.ravel()).log_k.reshape(cuts.shape)
            lo = np.column_stack([lo, cuts]).ravel()
            hi = np.column_stack([cuts, hi]).ravel()
            first = np.column_stack([first, at]).ravel()
            last = np.column_stack([at, last]).ravel()
        left = _spans(lo, hi, np.ones(len(lo), dtype=bool))
    return Found(sorted(peaks), _joined(left), work)


def _spans(lo: Array, hi: Array, which: Array) -> "list[tuple[float, float]]":
    return [(float(a), float(b)) for a, b in zip(lo[which], hi[which])]


def _joined(
    spans: "list[tuple[float, float]]",
) -> "list[tuple[float, float]]":
    out: "list[tuple[float, float]]" = []
    for first, last in sorted(spans):
        if out and first <= out[-1][1]:
            last = max(last, out[-1][1])
            first = out.pop()[0]
        out.append((first, last))
    return out
