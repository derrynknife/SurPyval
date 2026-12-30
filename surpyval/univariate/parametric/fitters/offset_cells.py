r"""The range of the slope of a likelihood's profile over an offset, and of its
second derivative, on cells of offsets (:mod:`.offset_profile`, which has the
argument).

What is only a start or a direction (the best ``(a, b)`` at a middle, the line
it moves along, one standard error each way) is a number like any other: the
bounds hold whatever it is, and are of use where it is near enough. All that
is claimed is a range that holds the exact numbers, whatever the rounding
(:mod:`surpyval.utils.enclosures`), from the ages as they are stored.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import (
    HALF_LOG_2PI,
    Iv,
    iv_bump,
    iv_exp,
    iv_expit,
    iv_expm1,
    iv_log,
    iv_log1p,
    log1mexp,
    log1p_ratio_at,
    log_expit,
    log_ndtr,
    monotone,
    normal_bend_at,
    normal_hazard_at,
)

from . import offset_kinks, offset_late
from . import offset_pairs as _pairs
from .offset_pairs import Pairs
from .share_proof import _LAWS, _Law

_Array = npt.NDArray

_RATIO = tuple(log1p_ratio_at(order) for order in range(3))


def _pick(where: _Array, a: Iv, b: Iv) -> Iv:
    return Iv(np.where(where, a.lo, b.lo), np.where(where, a.hi, b.hi))


def _hull(a: Iv, b: Iv) -> Iv:
    return Iv(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def _root(x: _Array) -> _Array:
    """A number above the square root of ``x``."""
    return np.sqrt(np.maximum(x, 0.0)) * (1.0 + 1e-15)


# -- the law of z ------------------------------------------------------------


class _Kind(NamedTuple):
    """A row's term in ``z``, its slope, and minus its second derivative, each
    over ranges of ``z``."""

    value: Any
    first: Any
    bend: Any


def _failed_by_bend(z: Iv) -> Iv:
    """Minus the second derivative of ``log(1 - e^-w)``, ``w = e^z``: ``h (w
    + h - 1)`` for the slope ``h = w / (e^w - 1)``, which falls; the other
    rises, and is between ``w / 2`` and ``w / 2 + w^2 / 12``."""

    def rest(w: Iv) -> Iv:
        small = w.lo < 1e-3
        series = 0.5 * w + Iv(0.0 * w.lo, (w.square() / 12.0).hi)
        one = _pick(small, Iv(1.0), w)
        return _pick(small, series, w + one / iv_expm1(one) - 1.0)

    w = iv_exp(z)
    return _smallest_hazard(z) * monotone(rest, w)


def _smallest_hazard(z: Iv) -> Iv:
    """``w / (e^w - 1)``, which is 1 at 0"""

    def at(w: Iv) -> Iv:
        small = w.lo < 1e-3
        series = 1.0 - 0.5 * w + Iv(0.0 * w.lo, (w.square() / 12.0).hi)
        one = _pick(small, Iv(1.0), w)
        return _pick(small, series, one / iv_expm1(one))

    return monotone(at, iv_exp(z), False).clip(low=0.0)


def _normal_hazard(z: Iv) -> Iv:
    return monotone(normal_hazard_at, z, False)


def _normal_bend(z: Iv) -> Iv:
    return monotone(normal_bend_at, z, False)


def _one(z: Iv) -> Iv:
    one = np.ones(z.shape)
    return Iv(one, one)


#: Of a failure (less ``log b``), a unit still running and one found failed
_KINDS: "dict[str, dict[int, _Kind]]" = {
    "smallest": {
        0: _Kind(
            lambda z: z - iv_exp(z),
            lambda z: -iv_expm1(z),
            iv_exp,
        ),
        1: _Kind(lambda z: -iv_exp(z), lambda z: -iv_exp(z), iv_exp),
        -1: _Kind(
            lambda z: log1mexp(iv_exp(z)), _smallest_hazard, _failed_by_bend
        ),
    },
    "logistic": {
        0: _Kind(
            lambda z: log_expit(z) + log_expit(-z),
            lambda z: 1.0 - 2.0 * iv_expit(z),
            lambda z: 2.0 * iv_bump(z),
        ),
        1: _Kind(lambda z: log_expit(-z), lambda z: -iv_expit(z), iv_bump),
        -1: _Kind(log_expit, lambda z: iv_expit(-z), iv_bump),
    },
    "normal": {
        0: _Kind(
            lambda z: -0.5 * z.square() - HALF_LOG_2PI, lambda z: -z, _one
        ),
        1: _Kind(
            lambda z: log_ndtr(-z),
            lambda z: -_normal_hazard(-z),
            lambda z: _normal_bend(-z),
        ),
        -1: _Kind(log_ndtr, _normal_hazard, _normal_bend),
    },
}


class _Rows(NamedTuple):
    name: str
    #: The ages from the first failure, in the data's unit
    d: Iv
    #: The counts. That of an age at which units entered is below 0 (``kind``
    #: 1): what they add is less their chance to be running then.
    n: Iv
    #: 0 a failure, 1 a unit still running, -1 one found failed
    kind: _Array
    #: Units found failed between two ages
    pairs: "Pairs | None" = None
    #: Whether any unit was there from the start
    begun: bool = True

    @property
    def law(self) -> _Law:
        return _LAWS[self.name]

    @property
    def mirror(self) -> _Law:
        return _LAWS[self.law.mirror]

    @property
    def failures(self) -> Iv:
        return self.n[self.kind == 0].sum()

    @property
    def failed(self) -> float:
        return float(self.failures.mid)

    @property
    def late(self) -> bool:
        """Whether units entered late."""
        return bool(np.any(self.n.hi < 0))

    @property
    def can_fall(self) -> bool:
        """Whether a peak of a Weibull can have a shape below 1, a hazard that
        falls, and all were there from the start."""
        if self.name != "smallest" or self.late:
            return False
        return self.pairs is not None or bool(np.any(self.kind == -1))

    @property
    def bounded(self) -> bool:
        """Whether no failure at a known age is the first known."""
        return not np.any((self.kind == 0) & (self.d.hi == 0))

    def _each(self, what: str, z: Iv) -> Iv:
        shape = z.shape
        lo, hi = np.empty(shape), np.empty(shape)
        for kind, terms in _KINDS[self.name].items():
            at = self.kind == kind
            if not np.any(at):
                continue
            one = Iv(
                np.broadcast_to(z.lo, shape)[:, at],
                np.broadcast_to(z.hi, shape)[:, at],
            )
            found = getattr(terms, what)(one)
            lo[:, at], hi[:, at] = found.lo, found.hi
        return Iv(lo, hi)

    def value(self, z: Iv) -> Iv:
        """Each row's term, but for ``log b`` and the age of a failure."""
        return self._each("value", z)

    def first(self, z: Iv) -> Iv:
        """The slope of each row's term in ``z``."""
        return self._each("first", z)

    def bend(self, z: Iv) -> Iv:
        """Minus its second derivative."""
        return self._each("bend", z).clip(low=0.0)


# -- the charts --------------------------------------------------------------


class _Ages(NamedTuple):
    """An age's coordinate ``y`` on cells of a chart, and its first two
    derivatives there, cells by rows. (0 for an age that the offset passes on
    the cell, or comes near: ``_Passed`` has those.)"""

    y: Iv
    y1: Iv
    y2: Iv


class _Passed(NamedTuple):
    """The running units whose age the offset passes on a cell, or comes near:
    with ``w`` the time from the offset to it, in units of which there is at
    most 1, ``y`` is ``scale log w`` and the size of its derivative at most
    ``speed / w``."""

    some: _Array
    #: The most ``w`` is on the cell
    w: _Array
    scale: Iv
    speed: Iv


def _reached(first: Iv, last: Iv) -> "tuple[_Array, _Array]":
    """Which rows are ahead of the offset all over a cell, by a time that
    changes by no more than a half on it, and which ones it passes, or comes
    near; from the times on its two sides. (The others are behind it.)"""
    ahead = last.lo > 0.5 * first.hi
    return ahead & (first.hi > 0), ~ahead & (first.hi > 0)


def _means(t: Iv, w: Iv) -> "tuple[Iv, Iv, Iv]":
    """``log(w) / t`` for ``w = 1 + t``, and minus the first and half the
    second derivative of it in ``t``: the means over ``r`` in ``(0, 1)`` of
    ``(1 + t r) ** -1``, ``r (1 + t r) ** -2`` and ``r^2 (1 + t r) ** -3``."""
    far = t.lo < -0.5
    near = _pick(far, Iv(0.0), t)
    one, two, three = (
        monotone(ratio, near, bool(order % 2))
        for order, ratio in enumerate(_RATIO)
    )
    if np.any(far):
        # (``w`` has the digits that ``t`` next to -1 has not)
        s, v = _pick(far, t, Iv(-1.0)), _pick(far, w, Iv(1.0))
        over = v.inverse()
        first = iv_log(v) / s
        second = (over - first) / s
        third = (-over.square() - 2.0 * second) / s
        one = _pick(far, first, one)
        two = _pick(far, second, two)
        three = _pick(far, third, three)
    return one, -two, 0.5 * three


class _Spans(NamedTuple):
    """The pairs of :mod:`.offset_pairs` on cells of a chart: the later age's
    coordinate ``y`` with its derivatives, those of the way to it from the
    earlier one's, which pairs have both ages ahead of the offset (the way of
    the others is 0 here, and stands for one without end), and the earlier
    ages that the offset passes."""

    high: _Ages
    way: _Ages
    low: _Ages
    both: _Array
    passed: "_Passed | None"

    def width(self, b: Iv) -> Iv:
        """``b`` times the way."""
        return _pick(self.both, b * self.way.y, Iv(_NO_END))

    def earlier(self, a: Iv, b: Iv) -> "tuple[Iv, Iv]":
        """That, and ``z`` at the earlier age."""
        x = _pick(self.both, a + b * self.low.y, Iv(-_NO_END))
        return self.width(b), x


#: ``e^-w`` is 0 to 300 digits for this ``w``
_NO_END = 800.0


def _spans(pairs: Pairs, chart: Any, low: _Array, high: _Array) -> _Spans:
    both, passed = chart.reached(pairs.low, low, high)
    first = chart.ages(pairs.low, low, high)
    last = chart.ages(pairs.high, low, high)
    zero = Iv(0.0)

    def way(s: _Array) -> Iv:
        return _pick(both, chart.way(pairs, s, both), zero)

    a = way(low)
    y = a if low is high else _hull(a, way(high))
    # (between two ages on the two sides of the first failure's it need not
    # rise or fall all along: that is the way there and from there)
    apart = (last.y - first.y).clip(low=0.0)
    y = _pick(pairs.low.lo >= 0, y, apart)
    one, two = chart.bent(pairs, low, high, both)
    one = _both(y * one, last.y1 - first.y1)
    two = _both(y * two, last.y2 - first.y2)
    way_ = _Ages(*(_pick(both, v, zero) for v in (y, one, two)))
    first = _Ages(*(_pick(both, v, zero) for v in first))
    return _Spans(last, way_, first, both, passed)


def _both(a: Iv, b: Iv) -> Iv:
    """What two ranges of one number have in common."""
    return Iv(np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi))


class _Far:
    """The offset ``1 / s`` before the first failure, ``s`` from 0 on: ``y =
    log(1 + s d) / s``, which at ``s = 0`` is the age ``d`` itself, the limit
    as the offset runs off."""

    @staticmethod
    def reached(d: Iv, low: _Array, high: _Array) -> tuple:
        first, last = 1.0 + low[:, None] * d, 1.0 + high[:, None] * d
        # (a failure is never passed, however near)
        ahead, some = _reached(first, last)
        ahead, some = ahead | (d.lo >= 0), some & (d.lo < 0)
        if not np.any(some):
            return ahead, None
        # (|dy/ds| is |d| / (s w) at most, for a negative d)
        s = Iv(np.maximum(low, 1e-300)[:, None])
        scale = Iv((1.0 / Iv(high[:, None])).lo, (1.0 / s).hi)
        speed = Iv(d.size) / s
        return ahead, _Passed(some, first.hi, scale, speed)

    @staticmethod
    def ages(d: Iv, low: _Array, high: _Array) -> _Ages:
        ahead = _Far.reached(d, low, high)[0]
        zero = Iv(0.0)

        def at(s: _Array) -> "tuple[Iv, Iv, Iv]":
            t = _pick(ahead, s[:, None] * d, zero)
            one, two, three = _means(t, 1.0 + t)
            return (
                _pick(ahead, d * one, zero),
                _pick(ahead, -d.square() * two, zero),
                _pick(ahead, 2.0 * d.square() * d * three, zero),
            )

        a = at(low)
        b = a if low is high else at(high)
        return _Ages(*(_hull(u, v) for u, v in zip(a, b)))

    @staticmethod
    def own(d: Iv, n: Iv, low: _Array, high: _Array) -> "tuple[Iv, Iv]":
        """The first two derivatives of what the failures add beside ``log b
        + log g(z)``, ``-log(1 + s d)``."""
        a, b = (d / (1.0 + s[:, None] * d) for s in (low, high))
        # (falls with s, and is 0 or more)
        one = _hull(a, b)
        return -(one * n).sum(), (one.square() * n).sum()

    @staticmethod
    def logs(d: Iv, s: _Array) -> Iv:
        """The log of a failure's age, less ``log(1 / s)``."""
        return iv_log1p(s[:, None] * d)

    @staticmethod
    def way(pairs: Pairs, s: _Array, both: _Array) -> Iv:
        """``y`` at the later age less at the earlier, the mean of ``1 / (1 +
        s x)`` over the ages between times the time between."""
        at = _pick(both, 1.0 + s[:, None] * pairs.low, Iv(1.0))
        gap = pairs.gap / at
        return gap * _means(s[:, None] * gap, 1.0 + s[:, None] * gap)[0]

    @staticmethod
    def bent(
        pairs: Pairs, low: _Array, high: _Array, both: _Array
    ) -> "tuple[Iv, Iv]":
        """What the way is multiplied with for its two derivatives in ``s``:
        means of ``-c`` and ``2 c^2`` for ``c = x / (1 + s x)``."""

        def at(d: Iv, s: _Array) -> Iv:
            under = 1.0 + s[:, None] * d
            return _pick(both, d / _pick(both, under, Iv(1.0)), Iv(0.0))

        c = _hull(at(pairs.low, low), at(pairs.high, low))
        c = _hull(c, _hull(at(pairs.low, high), at(pairs.high, high)))
        return -c, 2.0 * c.square()


class _Near:
    """The offset ``exp(-q)`` before the first failure: ``y = log(d +
    exp(-q))``."""

    @staticmethod
    def reached(d: Iv, low: _Array, high: _Array) -> tuple:
        v = iv_exp(Iv(-low[:, None])), iv_exp(Iv(-high[:, None]))
        first, last = d + v[0], d + v[1]
        ahead, some = _reached(first, last)
        ahead, some = ahead | (d.lo >= 0), some & (d.lo < 0)
        if not np.any(some):
            return ahead, None
        return ahead, _Passed(
            some, first.hi, Iv(np.ones(first.shape)), v[0] * 1.0
        )

    @staticmethod
    def _parts(d: Iv, q: _Array, ahead: _Array) -> "tuple[Iv, Iv, Iv]":
        v = iv_exp(Iv(-q[:, None]))
        at_0 = d.hi == 0
        apart = ahead & ~at_0
        w = _pick(apart, d + v, Iv(1.0))
        r = _pick(at_0, Iv(1.0), _pick(apart, v / w, Iv(0.0)))
        # (r (1 - r), with 1 - r as it is)
        bent = _pick(apart, r * (d / w), Iv(0.0))
        y = _pick(at_0, Iv(-q[:, None]), iv_log(w))
        return y, r, bent

    @classmethod
    def ages(cls, d: Iv, low: _Array, high: _Array) -> _Ages:
        ahead = cls.reached(d, low, high)[0]
        a = cls._parts(d, low, ahead)
        b = a if low is high else cls._parts(d, high, ahead)
        # (r falls with q for a later age than the first failure's and rises
        # for an earlier one; r (1 - r) is highest where r is a half)
        y, r, bent = (_hull(u, v) for u, v in zip(a, b))
        across = (r.hi > 0.5) & (r.lo < 0.5)
        return _Ages(y, -r, Iv(bent.lo, np.where(across, 0.25, bent.hi)))

    @classmethod
    def own(cls, d: Iv, n: Iv, low: _Array, high: _Array) -> "tuple[Iv, Iv]":
        ages = cls.ages(d, low, high)
        return -(ages.y1 * n).sum(), -(ages.y2 * n).sum()

    @classmethod
    def logs(cls, d: Iv, s: _Array) -> Iv:
        return cls.ages(d, s, s).y

    @staticmethod
    def way(pairs: Pairs, q: _Array, both: _Array) -> Iv:
        v = iv_exp(Iv(-q[:, None]))
        # (from the first failure's age it is log(gap + v) + q too, which
        # stays in range where v does not)
        at_0 = both & (pairs.low.size == 0) & (q[:, None] > 30.0)
        at = _pick(both & ~at_0, pairs.low + v, Iv(1.0))
        near = iv_log1p(pairs.gap / at)
        if not np.any(at_0):
            return near
        return _pick(at_0, iv_log(pairs.gap + v) + Iv(q[:, None]), near)

    @classmethod
    def bent(
        cls, pairs: Pairs, low: _Array, high: _Array, both: _Array
    ) -> "tuple[Iv, Iv]":
        """Means of ``r`` and of ``-r (1 - 2 r)``, for ``r = v / (x + v)``."""
        r = -_hull(
            cls.ages(pairs.low, low, high).y1,
            cls.ages(pairs.high, low, high).y1,
        )
        bow = -r * (1.0 - 2.0 * r)
        # (its least is -1/8, at a quarter)
        return r, Iv(np.maximum(bow.lo, -0.125), bow.hi)


class _Corner:
    """The offset ``exp(-1 / e)`` before the first failure, ``e`` from 0 on:
    ``y = e log(d + exp(-1 / e))``, which at ``e = 0`` is -1 for the first
    failure and 0 for every other. (Those that were running at an earlier age
    are behind the offset.)"""

    @staticmethod
    def reached(d: Iv, low: _Array, high: _Array) -> tuple:
        return np.broadcast_to(d.lo >= 0, (len(low), d.lo.size)), None

    @staticmethod
    def ages(d: Iv, low: _Array, high: _Array) -> _Ages:
        at_0 = d.hi == 0
        others = _pick(d.lo > 0, d, Iv(1.0))
        zero = Iv(0.0)

        def at(e: _Array) -> "tuple[Iv, Iv, Iv, Iv]":
            inner = e[:, None] > 0
            e_ = Iv(e[:, None])
            q = 1.0 / Iv(np.where(inner, e[:, None], 1.0))
            v = _pick(inner, iv_exp(-q), zero)
            w = others + v
            y = iv_log(w)
            # (the bounds of the two derivatives rise with e below a third)
            grow = v / w * q
            bent = grow * q.square()
            return (
                _pick(at_0, Iv(-1.0), e_ * y),
                _pick(at_0, zero, y),
                _pick(at_0 | ~inner, zero, grow),
                _pick(at_0 | ~inner, zero, bent),
            )

        a, b = at(low), at(high)
        most = (b[1] + b[2]).hi
        # (y is convex in e, so highest at an end, and as the time to an age
        # is ``d`` or more it is at least ``e log d``)
        y = _hull(a[0], b[0])
        under = (Iv(high[:, None]) * iv_log(others)).lo
        y = Iv(np.where(at_0, y.lo, np.minimum(y.lo, under)), y.hi)
        return _Ages(
            y,
            Iv(np.broadcast_to(a[1].lo, most.shape), most),
            Iv(np.zeros(b[3].shape), b[3].hi),
        )

    @staticmethod
    def own(d: Iv, n: Iv, low: _Array, high: _Array) -> "tuple[Iv, Iv]":
        """(Left out: they have no limit at 0.)"""
        nothing = Iv(np.zeros(len(low)))
        return nothing, nothing


# -- the best (a, b) at a point, as a start ---------------------------------


def _solved(rows: _Rows, chart: Any, t: _Array, s: _Array) -> _Array:
    """The best ``(a, b)`` at each ``s``, by Newton's method from ``t``, as
    numbers."""
    t = t.copy()
    use = chart.reached(rows.d, s, s)[0]
    y = np.where(use, chart.ages(rows.d, s, s).y.mid, 0.0)
    if rows.late:
        return offset_late.best(rows, y, use)
    n, R, k = rows.n.mid, rows.failed, rows.kind
    law, mirror = rows.law, rows.mirror
    failed, running, by = k == 0, k == 1, k == -1
    between = _Between(rows.pairs, chart, s) if rows.pairs else None

    def value(t: _Array) -> _Array:
        z = t[:, :1] + t[:, 1:] * y
        out = law.log_g(z[:, failed]) @ n[failed]
        late = np.where(use[:, running], mirror.log_G(-z[:, running]), 0.0)
        out += late @ n[running]
        out += law.log_G(z[:, by]) @ n[by]
        if between is not None:
            out += between.value(t)
        return out + R * np.log(t[:, 1])

    def slopes(t: _Array) -> "tuple[_Array, _Array]":
        z = t[:, :1] + t[:, 1:] * y
        G, K = np.empty_like(z), np.empty_like(z)
        G[:, failed] = law.rho(z[:, failed])
        K[:, failed] = law.kappa(z[:, failed], z[:, failed])[0]
        h = mirror.hazard(-z[:, running])
        G[:, running], K[:, running] = -h, h * mirror.excess(-z[:, running])
        h = law.hazard(z[:, by])
        G[:, by], K[:, by] = h, h * law.excess(z[:, by])
        G, K = np.where(use, G, 0.0), np.where(use, K, 0.0)
        b = t[:, 1]
        F = np.stack([G @ n, (G * y) @ n + R / b], axis=1)
        M = np.empty((len(t), 2, 2))
        M[:, 0, 0] = K @ n
        M[:, 0, 1] = M[:, 1, 0] = (K * y) @ n
        M[:, 1, 1] = (K * y * y) @ n + R / b**2
        if between is not None:
            more = between.slopes(t)
            F, M = F + more[0], M + more[1]
        return F, M

    f = value(t)
    for _ in range(60):
        F, M = slopes(t)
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


class _Between:
    """What the pairs add at each of ``s``, as numbers."""

    def __init__(self, pairs: Pairs, chart: Any, s: _Array) -> None:
        spans = _spans(pairs, chart, s, s)
        self.n = pairs.n.mid
        self.y = spans.high.y.mid
        self.way = spans.way.y.mid
        self.both = spans.both

    def _at(self, t: _Array) -> "tuple[_Array, ...]":
        way = np.where(self.both, t[:, 1:] * self.way, _NO_END)
        return _pairs.numbers(t[:, :1] + t[:, 1:] * self.y, way)

    def value(self, t: _Array) -> _Array:
        with np.errstate(all="ignore"):
            return self._at(t)[0] @ self.n

    def slopes(self, t: _Array) -> "tuple[_Array, _Array]":
        y, way, n = self.y, self.way, self.n
        with np.errstate(all="ignore"):
            _, z, w, zz, zw, ww = self._at(t)
            F = np.stack([z @ n, (z * y + w * way) @ n], axis=1)
            M = np.empty((len(t), 2, 2))
            M[:, 0, 0] = zz @ n
            M[:, 0, 1] = M[:, 1, 0] = (zz * y + zw * way) @ n
            M[:, 1, 1] = (zz * y**2 + 2 * zw * y * way + ww * way**2) @ n
        return F, M


# -- cells -------------------------------------------------------------------


class _At(NamedTuple):
    """At points ``(a, b)`` and ``s``: the slopes of the log-likelihood in
    ``a``, ``b`` and ``s``, minus its second derivatives in ``(a, b)`` (of
    ``a`` twice, both, and ``b`` twice), and the mixed ones of ``s`` with
    each."""

    F: "tuple[Iv, Iv]"
    slope: Iv
    M: "tuple[Iv, Iv, Iv]"
    cross: "tuple[Iv, Iv]"
    z: Iv


def _point(
    rows: _Rows,
    chart: Any,
    t: _Array,
    s: _Array,
    use: Any = None,
    both: Any = None,
) -> _At:
    """Of the rows that the offset is not past, or of ``use``; and of the
    pairs, as units found failed by the later age where it is past the
    earlier, or not in ``both``."""
    if use is None:
        use = chart.reached(rows.d, s, s)[0]
    ages = chart.ages(rows.d, s, s)
    y, y1, zero = ages.y, ages.y1, Iv(0.0)
    a, b = Iv(t[:, :1]), Iv(t[:, 1:])
    z = a + b * y
    G = _pick(use, rows.first(z), zero) * rows.n
    K = _pick(use, rows.bend(z), zero) * rows.n
    b_, R = Iv(t[:, 1]), rows.failures
    failed = rows.kind == 0
    own = chart.own(rows.d[failed], rows.n[failed], s, s)[0]
    G1 = (G * y1).sum()
    out = _At(
        (G.sum(), (G * y).sum() + R / b_),
        b_ * G1 + own,
        (K.sum(), (K * y).sum(), (K * y.square()).sum() + R / b_.square()),
        (-b_ * (K * y1).sum(), G1 - b_ * (K * y * y1).sum()),
        z,
    )
    if rows.pairs is None:
        return out
    spans = _spans(rows.pairs, chart, s, s)
    if both is not None:
        zero = Iv(0.0)
        way, low = (
            _Ages(*(_pick(both, v, zero) for v in ages))
            for ages in (spans.way, spans.low)
        )
        spans = spans._replace(way=way, low=low, both=both)
    return _with_pairs(out, rows.pairs, spans, a, b)


def _with_pairs(at: _At, pairs: Pairs, spans: _Spans, a: Iv, b: Iv) -> _At:
    n, b_ = pairs.n, b[:, 0]
    g = _pairs.terms(a + b * spans.high.y, *spans.earlier(a, b))
    one = Iv(1.0), Iv(0.0), Iv(1.0)
    y = spans.high.y, spans.way.y, spans.low.y
    y1 = spans.high.y1, spans.way.y1, spans.low.y1
    G1 = (g.slope(*y1) * n).sum()
    return at._replace(
        F=(
            at.F[0] + (g.slope(*one) * n).sum(),
            at.F[1] + (g.slope(*y) * n).sum(),
        ),
        slope=at.slope + b_ * G1,
        M=(
            at.M[0] + (g.square(one) * n).sum(),
            at.M[1] + (g.bent(one, y) * n).sum(),
            at.M[2] + (g.square(y) * n).sum(),
        ),
        cross=(
            at.cross[0] - b_ * (g.bent(y1, one) * n).sum(),
            at.cross[1] + G1 - b_ * (g.bent(y1, y) * n).sum(),
        ),
    )


class _Found(NamedTuple):
    #: The slope of the profile on each cell and its second derivative
    slope: "tuple[_Array, _Array]"
    bend: "tuple[_Array, _Array]"
    ok: _Array
    #: What is known where the offset passes an age and the profile falls
    #: beyond it (:mod:`.offset_kinks`), else 0
    kink: _Array


#: The least and the most standard errors to look within
_RADII = 0.03, 1.0
_PASSES = 5


def _cells(
    rows: _Rows, chart: Any, low: _Array, high: _Array, t: _Array
) -> _Found:
    """The profile's slope and second derivative over each cell ``(low,
    high)``, with ``t`` its best ``(a, b)`` at the middle."""
    k = len(low)
    ok, out = np.zeros(k, bool), np.full((5, k), np.nan)
    parts = _Middle(rows, chart, low, high, t)
    todo, r = np.arange(k), parts.r
    passes = _PASSES + 2 * rows.late
    for turn in range(passes):
        some, need = _within(rows, parts, todo, r)
        now = need < r
        at = todo[now]
        ok[at], out[:, at] = True, some[:, now]
        # Nearer, where it is known to be, and further where it is not
        sharper = now & (need < 0.25 * r)
        if turn == passes - 1:
            break
        settled = (some[0] > 0) | (some[1] < 0) | (some[2] > 0) | (some[3] < 0)
        settled |= some[4] > 0
        sharper &= ~settled
        further = ~now & (r < _RADII[1])
        r = np.where(
            now, np.maximum(1.5 * need, 1e-12), np.minimum(4 * r, _RADII[1])
        )
        go = sharper | further
        todo, r = todo[go], r[go]
        if not todo.size:
            break
    return _Found((out[0], out[1]), (out[2], out[3]), ok, out[4])


class _Middle:
    """What :func:`_cells` works out once: the middles of the cells and the
    lines along which the best ``(a, b)`` is followed from them."""

    def __init__(
        self, rows: _Rows, chart: Any, low: _Array, high: _Array, t: _Array
    ) -> None:
        self.t = t
        self.far, self.low, self.high = chart is _Far, low, high
        s = 0.5 * (low + high)
        self.half = np.maximum((Iv(high) - s).hi, (Iv(s) - low).hi)
        self.ahead, self.passed = chart.reached(rows.d, low, high)
        self.ages = chart.ages(rows.d, low, high)
        at = _point(rows, chart, t, s)
        M = np.empty((len(s), 2, 2))
        M[:, 0, 0], M[:, 1, 1] = at.M[0].mid, at.M[2].mid
        M[:, 0, 1] = M[:, 1, 0] = at.M[1].mid
        cross = np.stack([v.mid for v in at.cross], axis=1)
        fine = np.all(np.isfinite(M), axis=(1, 2)) & (t[:, 1] > 0)
        fine &= np.all(np.isfinite(cross), axis=1)
        M = np.where(fine[:, None, None], M, np.eye(2))
        cross = np.where(fine[:, None], cross, 0.0)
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
        self.spans = None
        if rows.pairs is not None:
            self.spans = _spans(rows.pairs, chart, low, high)
            self.spans_y = chart.ages(rows.pairs.high, s, s).y
            self.spans_x = chart.ages(rows.pairs.low, s, s).y
        if self.passed is not None or (
            self.spans is not None and self.spans.passed is not None
        ):
            # (those that the offset passes are bounded apart)
            both = None if self.spans is None else self.spans.both
            at = _point(rows, chart, t, s, self.ahead, both)
        self.z = at.z
        failed = rows.kind == 0
        self.own = chart.own(rows.d[failed], rows.n[failed], low, high)[1]
        self.slope = at.slope + T[:, 0] * at.F[0] + T[:, 1] * at.F[1]
        ways = [S[:, 0, i] * at.F[0] + S[:, 1, i] * at.F[1] for i in (0, 1)]
        self.start = _root((ways[0].square() + ways[1].square()).hi)
        #: The standard errors to look within first
        self.r = np.full(len(s), _RADII[0])
        if rows.late:
            # (the entries take from the curvature most of what other rows
            # give it, so that it is known less far from here)
            y = chart.ages(rows.d, s, s).y.mid[:, None]
            U = S[:, 0, :, None] + S[:, 1, :, None] * y
            K = np.where(self.ahead, np.abs((rows.bend(at.z) * rows.n).mid), 0)
            far = np.sqrt(np.sum(U**2, axis=1))
            each = (K * far)[:, None] * U**2
            some = 0.1 / np.max(np.nansum(each, axis=2), axis=1)
            self.r = np.clip(some, 1e-9, _RADII[0])
        if self.passed is not None:
            # (the slope is level where a unit is passed only for a shape
            # above 1, so look no further than such are)
            some = self.passed.some
            scale = np.where(some, self.passed.scale.lo, np.inf).min(axis=1)
            over = t[:, 1] - 1.0 / scale
            near = np.any(some, axis=1) & (over > 0)
            most = 0.5 * over / np.sqrt(np.sum(S[:, 1] ** 2, axis=1))
            most = np.where(near, most, np.inf)
            self.r = np.maximum(np.minimum(self.r, most), 1e-9)


def _within(
    rows: _Rows, parts: _Middle, at: _Array, r: _Array
) -> "tuple[_Array, _Array]":
    """For the cells ``at``: the ranges of the profile's slope and of its
    second derivative, if the best ``(a, b)`` is within ``r`` standard errors
    of the line all along the cell; and how far from it it is at most, on that
    condition (infinite where that is not known)."""
    n, R, zero = rows.n, rows.failures, Iv(0.0)
    t, S, T = parts.t[at], parts.S[at], parts.T[at]
    half, r_ = Iv(parts.half[at]), Iv(r)
    y, y1, y2 = (v[at] for v in parts.ages)

    def column(v: Iv) -> Iv:
        return v[:, None]

    width = [
        _root((Iv(S[:, i, 0]).square() + Iv(S[:, i, 1]).square()).hi)
        for i in range(2)
    ]
    off = (Iv(np.abs(T[:, 1])) * half + r_ * width[1]).hi
    b = Iv(t[:, 1]) + Iv(-off, off)
    fine = parts.fine[at] & (b.lo > 0)
    b = _pick(fine, b, Iv(1.0))
    B, over = column(b), b.square().inverse()
    # How z moves along the line, and twice
    z1 = T[:, :1] + T[:, 1:] * y + B * y1
    z2 = (2.0 * Iv(T[:, 1:])) * y1 + B * y2
    # How it moves with a standard error either way
    U = [S[:, :1, i] + S[:, 1:, i] * y for i in range(2)]
    reach = Iv(_root((U[0].square() + U[1].square()).hi))
    far = (column(half) * Iv(z1.size) + column(r_) * reach).hi
    z = parts.z[at] + Iv(-far, far)
    ahead = parts.ahead[at]
    G, K = (_pick(ahead, v, zero) for v in (rows.first(z), rows.bend(z)))
    G, K = G * n, K * n
    late = _as_they_pass(rows, parts, at, r, b)
    # Minus the second derivative in (a, b), in standard errors: by its rows,
    # as a matrix near that with 1 across. (Of a unit that the offset passes
    # only its slopes are asked, among the errors: page, below Theorem 9)
    curved = [
        (K * U[i].square()).sum() + R * Iv(S[:, 1, i]).square() * over
        for i in range(2)
    ]
    both = (K * (U[0] * U[1])).sum() + R * (Iv(S[:, 1, 0]) * S[:, 1, 1]) * over
    more = None
    if rows.pairs is not None:
        more = _pairs_within(rows.pairs, parts, at, r, b)
        curved = [v + w for v, w in zip(curved, more.curved)]
        both = both + more.both
    least = np.minimum(*((v - Iv(both.size)).lo for v in curved))
    fine = fine & (least > 0)
    under = Iv(np.where(fine, least, 1.0))
    # The mixed one
    square = Iv(np.zeros(len(at)))
    for i in range(2):
        side = (G * (S[:, 1:, i] * y1) - K * (z1 * U[i])).sum()
        side = side - R * (Iv(T[:, 1]) * S[:, 1, i]) * over
        if more is not None:
            side = side + more.side[i]
        square = square + side.square()
    mixed = Iv(_root(square.hi))
    start = Iv(parts.start[at])
    # And that along the line
    bend = (G * z2 - K * z1.square()).sum() - R * Iv(T[:, 1]).square() * over
    bend = bend + parts.own[at]
    if more is not None:
        bend = bend + more.bend
    bend = Iv(bend.lo, (bend + mixed.square() / under).hi)
    slope = parts.slope[at]
    err = mixed * start / under
    most = Iv(bend.size)
    need = (start + mixed * half) / under
    lift = err + half * most
    kink = np.zeros(len(at))
    if late is not None and rows.can_fall:
        any_ = late.some
        # (with (a, b) held, not along the line: the second derivative of the
        # profile is of one with the mixed ones of the same)
        level = (G * (B * y2) - K * (B * y1).square()).sum() + parts.own[at]
        apart = [
            (G * (S[:, 1:, i] * y1) - K * ((B * y1) * U[i])).sum()
            for i in range(2)
        ]
        if more is not None:
            level = level + more.level
            apart = [v + w for v, w in zip(apart, more.apart)]
        held = Iv(_root((apart[0].square() + apart[1].square()).hi))
        a = Iv(np.abs(T[:, 0])) * half + r_ * width[0]
        a = Iv(t[:, 0]) + Iv(-a.hi, a.hi)
        falls = any_ & fine & ((slope + Iv(lift.hi)).hi < 0)
        kink = offset_kinks.claims(
            offset_kinks.Cells(a, b, S, level, held, under),
            _that_pass(rows, parts, at, r, b),
            parts.far,
            parts.low[at],
            parts.high[at],
        )
        kink = np.where(falls, kink, 0)
    if late is not None:
        any_ = late.some
        need = _pick(any_, need + late.first / under, need)
        # The slope at the middle of the line, and what ``need`` and half a
        # cell from there add
        own = mixed * need + half * (most + mixed.square() / under)
        lift = _pick(any_, own + late.along, lift)
        # (there is no second derivative)
        bend = Iv(
            np.where(any_, -1e300, bend.lo), np.where(any_, 1e300, bend.hi)
        )
    lower, upper = (slope - Iv(lift.hi)).lo, (slope + Iv(lift.hi)).hi
    if late is not None:
        upper = np.where(any_, (Iv(upper) + late.rise).hi, upper)
        lower = np.where(any_, (Iv(lower) - late.fall).lo, lower)
    some = np.stack([lower, upper, bend.lo, bend.hi, kink])
    fine = fine & np.all(np.isfinite(some[[0, 2]]), axis=0)
    fine &= np.isfinite(upper) | (upper == np.inf)
    return some, np.where(fine, need.hi, np.inf)


class _More(NamedTuple):
    """What the pairs add to the sums of :func:`_within`."""

    curved: "list[Iv]"
    both: Iv
    side: "list[Iv]"
    bend: Iv
    #: The last two with ``(a, b)`` held
    apart: "list[Iv]"
    level: Iv


def _pairs_within(
    pairs: Pairs, parts: _Middle, at: _Array, r: _Array, b: Iv
) -> _More:
    t, S, T = parts.t[at], parts.S[at], parts.T[at]
    half, r_ = Iv(parts.half[at][:, None]), Iv(r[:, None])
    B, n, slant = b[:, None], pairs.n, Iv(T[:, 1:])
    spans = parts.spans
    assert spans is not None
    both = spans.both[at]
    # At the later age, of the way to it, and at the earlier one: ``y``
    ages = [
        [v[at] for v in ages] for ages in (spans.high, spans.way, spans.low)
    ]
    # and how z moves there along the line, and twice, and with a standard
    # error
    once, twice, held = [], [], []
    U: list = [[], []]
    for (y, y1, y2), level in zip(ages, (1.0, 0.0, 1.0)):
        once.append(level * T[:, :1] + slant * y + B * y1)
        twice.append(2.0 * (slant * y1) + B * y2)
        held.append((B * y1, B * y2))
        for i in range(2):
            U[i].append(level * S[:, :1, i] + S[:, 1:, i] * y)

    def about(which: int, middle: Iv) -> Iv:
        reach = Iv(_root((U[0][which].square() + U[1][which].square()).hi))
        far = (half * Iv(once[which].size) + r_ * reach).hi
        return Iv(t[:, :1]) + t[:, 1:] * middle[at] + Iv(-far, far)

    w = _pick(both, B * ages[1][0], Iv(_NO_END))
    x = _pick(both, about(2, parts.spans_x), Iv(-_NO_END))
    g = _pairs.terms(about(0, parts.spans_y), w, x)
    first = held[0][0], held[1][0], held[2][0]

    def mixed(way: tuple) -> "list[Iv]":
        """The mixed derivatives, where the three move by ``way``."""
        slopes = [
            g.slope(*(S[:, 1:, i] * y1 for _, y1, _ in ages)) for i in range(2)
        ]
        return [
            ((slopes[i] - g.bent(way, tuple(U[i]))) * n).sum()
            for i in range(2)
        ]

    return _More(
        [(g.square((U[i][0], U[i][1], U[i][2])) * n).sum() for i in range(2)],
        (g.bent(tuple(U[0]), tuple(U[1])) * n).sum(),
        mixed(tuple(once)),
        ((g.slope(*twice) - g.square(tuple(once))) * n).sum(),
        mixed(first),
        ((g.slope(*(v[1] for v in held)) - g.square(first)) * n).sum(),
    )


def _that_pass(
    rows: _Rows, parts: _Middle, at: _Array, r: _Array, b: Iv
) -> "list[offset_kinks.Items]":
    """The rows whose ages the offset passes on the cells ``at``."""
    out = []
    if parts.passed is not None:
        out.append(
            offset_kinks.Items(
                parts.passed.some[at], rows.d, rows.n, parts.passed.w[at], None
            )
        )
    if parts.spans is not None and parts.spans.passed is not None:
        assert rows.pairs is not None
        passed = parts.spans.passed
        z, y, y1 = _later(parts, at, r, b)
        y2 = parts.spans.high.y2[at]
        later = z, Iv(y.size), Iv(y1.size), Iv(y2.size)
        items = passed.some[at], rows.pairs.low, rows.pairs.n, passed.w[at]
        out.append(offset_kinks.Items(*items, later))
    return out


def _later(
    parts: _Middle, at: _Array, r: _Array, b: Iv
) -> "tuple[Iv, Iv, Iv]":
    """``z`` at the later age of each pair, with ``y`` and its slope."""
    spans = parts.spans
    assert spans is not None
    t, S, T = parts.t[at], parts.S[at], parts.T[at]
    half, r_ = Iv(parts.half[at][:, None]), Iv(r[:, None])
    y, y1 = spans.high.y[at], spans.high.y1[at]
    slant, B = Iv(T[:, 1:]), b[:, None]
    U = [S[:, :1, i] + S[:, 1:, i] * y for i in range(2)]
    reach = Iv(_root((U[0].square() + U[1].square()).hi))
    z1 = T[:, :1] + slant * y + B * y1
    far = (half * Iv(z1.size) + r_ * reach).hi
    middle = Iv(t[:, :1]) + t[:, 1:] * parts.spans_y[at]
    return middle + Iv(-far, far), y, y1


class _Late(NamedTuple):
    """The most that the ages the offset passes on a cell can add: to the
    slopes in ``(a, b)``, in standard errors; and to the slope along the line,
    either way by its ``(a, b)``, and upwards and downwards by the offset. And
    on which cells there is one."""

    first: Iv
    along: Iv
    rise: Iv
    fall: Iv
    some: _Array


def _as_they_pass(
    rows: _Rows, parts: _Middle, at: _Array, r: _Array, b: Iv
) -> "_Late | None":
    """Of the units still running and the ages at which units entered, and of
    the earlier ages of pairs."""
    found = []
    if parts.passed is not None:
        n = Iv(rows.n.size)
        found.append(_as_it_passes(parts, parts.passed, n, at, r, b, rows))
    if parts.spans is not None and parts.spans.passed is not None:
        found.append(_as_a_pair_passes(rows.pairs, parts, at, r, b))
    some = [late for late in found if late is not None]
    if len(some) < 2:
        return some[0] if some else None
    one, two = some
    first = one.first + two.first
    along, rise = one.along + two.along, one.rise + two.rise
    fall = one.fall + two.fall
    return _Late(first, along, rise, fall, one.some | two.some)


def _as_a_pair_passes(
    pairs: "Pairs | None", parts: _Middle, at: _Array, r: _Array, b: Iv
) -> "_Late | None":
    """Of the pairs whose earlier age is passed: what a term is more than that
    of a unit found failed by the later age. With ``u`` the cumulative hazard
    at the earlier age, ``D`` that between the two and ``k = 1 / (1 - e^-D)``
    its slope in ``z`` at the earlier age is ``-k u``, and that in ``z`` at
    the later one from 0 to ``k u``."""
    assert pairs is not None and parts.spans is not None
    passed = parts.spans.passed
    if passed is None or not np.any(passed.some[at]):
        return None
    z, y, y1 = _later(parts, at, r, b)
    v = iv_exp(Iv(z.lo))
    return _as_it_passes(
        parts, passed, pairs.n, at, r, b, None, Iv(v.lo), (y, y1)
    )


def _as_it_passes(
    parts: _Middle,
    passed: _Passed,
    n: Iv,
    at: _Array,
    r: _Array,
    b: Iv,
    rows: "_Rows | None",
    later: "Iv | None" = None,
    ages: "tuple[Iv, Iv] | None" = None,
) -> "_Late | None":
    """Such a unit's term is ``log S(z)``, whose slope is ``-H(z)``. With ``w``
    the time to it and ``W`` the most that is, ``H`` is at most ``H(Z) (w / W)
    ** p``, ``Z`` the most that ``z`` is and ``p = k b`` for ``k = H' / H`` at
    ``Z``, as ``H' / H`` falls with ``z``. And ``(w / W) ** p`` times ``c + d
    |log w|`` is at most ``c + d (|log W| + 1 / (e p))``."""
    if not np.any(passed.some[at]):
        return None
    some = passed.some[at]
    shape = some.shape

    def those(v: Iv, other: float) -> Iv:
        lo, hi = (
            np.broadcast_to(u, passed.some.shape)[at] for u in (v.lo, v.hi)
        )
        return _pick(some, Iv(lo, hi), Iv(other))

    W = those(Iv(passed.w), 1.0)
    scale, speed = those(passed.scale, 1.0), those(passed.speed, 0.0)
    t, S, T, half = parts.t[at], parts.S[at], parts.T[at], parts.half[at]
    width = _root((Iv(S[:, 0, 0]).square() + Iv(S[:, 0, 1]).square()).hi)
    off = Iv(np.abs(T[:, 0])) * half + Iv(r) * width
    least, most = Iv(b.lo[:, None]), Iv(b.hi[:, None])
    small, large = Iv(scale.lo), Iv(scale.hi)
    # (log W is at most 0)
    size = (-iv_log(W)).clip(low=0.0)
    Z = Iv(((Iv(t[:, 0]) + off)[:, None] - least * small * size).hi)
    # H = -(log S)', and H' / H of the law: its bend over its slope
    unit = _KINDS["smallest" if rows is None else rows.name][1]
    H = -unit.first(Z)
    p = Iv((unit.bend(Z) / Iv(np.maximum(H.hi, 1e-300))).lo) * least * small
    known = p.lo > 0
    p = _pick(known, Iv(p.lo), Iv(1.0))
    if later is not None:
        # (the least that the hazard between the two ages is)
        least_apart = (later - Iv(H.hi)).lo
        known = known & (least_apart > 0)
        apart = Iv(np.where(known, least_apart, 1.0))
        H = H * (-iv_expm1(-apart)).inverse()
    y = large * (size + 1.0 / (Iv(np.e * (1.0 - 1e-15)) * p))
    nH = Iv(np.zeros(shape), (n * Iv(np.maximum(H.hi, 0.0))).hi)
    nH = _pick(some, nH, Iv(0.0))
    nH = _pick(known | ~some, nH, Iv(np.inf, np.inf))
    more = Iv(0.0)
    if ages is not None:
        # (that in ``z`` at the later age, too)
        y = y + Iv(ages[0].size)
        more = nH * most * Iv(ages[1].size)
    ways = [
        (nH * (np.abs(S[:, :1, i]) + np.abs(S[:, 1:, i]) * y)).sum()
        for i in range(2)
    ]
    first = Iv(_root((ways[0].square() + ways[1].square()).hi))
    along = np.abs(T[:, :1]) + np.abs(T[:, 1:]) * y
    # (w ** (p - 1) is at most W ** (p - 1) only for p of 1 or more)
    rise = Iv((nH * most * speed / W).hi)
    rise = Iv(np.where(some & (p.lo < 1.0), np.inf, rise.hi))
    along_ = Iv((nH * along + more).sum().hi)
    none = Iv(0.0)
    entry = np.zeros(1, bool) if rows is None else rows.n.hi < 0
    return _Late(
        first,
        along_,
        Iv(_pick(entry, none, rise).sum().hi),
        Iv(_pick(entry, rise, none).sum().hi),
        np.any(some, axis=1),
    )
