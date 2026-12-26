"""Interval arithmetic: ranges that a quantity is proven to be in, over a
whole cell of parameter values at once.

An :class:`Interval` is a pair of arrays, the least and the greatest a
quantity can be. Each operation gives a range that holds its result for
*every* value of its arguments in theirs, and widens it by
:data:`ROUNDING` of its size, so that rounding cannot make it too narrow:
an operation of IEEE arithmetic is within half a unit in the last place,
and numpy's ``exp``, ``log`` and their like within a few.

A :class:`Jet` is a function of one parameter over a cell: the ranges of
its value and of its first two derivatives. Built up by the rules of
calculus, it bounds the curvature of a log-likelihood over the cell.

Examples
--------
The square of a number between -1 and 2 is between 0 and 4:

>>> import numpy as np
>>> from surpyval.utils.intervals import Interval, square
>>> r = square(Interval(np.array([-1.0]), np.array([2.0])))
>>> bool(r.lo[0] <= 0 <= r.lo[0] + 1e-9), bool(4 <= r.hi[0] <= 4 + 1e-9)
(True, True)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

#: What each operation widens its range by, as a share of its size: 8
#: units in the last place.
ROUNDING = 16.0 * float(np.finfo(float).eps)
# ... and in absolute terms, for a result that underflows
_LEAST = 1e-300


class Interval:
    """The numbers from ``lo`` to ``hi`` (arrays that broadcast)."""

    __slots__ = ("hi", "lo")

    def __init__(self, lo: Any, hi: Any = None) -> None:
        self.lo = lo
        self.hi = lo if hi is None else hi

    def __add__(self, other: Interval | float) -> Interval:
        if isinstance(other, Interval):
            return widened(self.lo + other.lo, self.hi + other.hi)
        return widened(self.lo + other, self.hi + other)

    def __neg__(self) -> Interval:
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other: Interval | float) -> Interval:
        if isinstance(other, Interval):
            return widened(self.lo - other.hi, self.hi - other.lo)
        return widened(self.lo - other, self.hi - other)

    def __mul__(self, other: Interval | float) -> Interval:
        if not isinstance(other, Interval):
            a, b = self.lo * other, self.hi * other
            return widened(a, b) if other >= 0 else widened(b, a)
        if np.min(self.lo) >= 0 and np.min(other.lo) >= 0:
            return widened(self.lo * other.lo, self.hi * other.hi)
        p = self.lo * other.lo
        q = self.lo * other.hi
        r = self.hi * other.lo
        s = self.hi * other.hi
        return widened(
            np.minimum(np.minimum(p, q), np.minimum(r, s)),
            np.maximum(np.maximum(p, q), np.maximum(r, s)),
        )


def widened(lo: Any, hi: Any, by: float = ROUNDING) -> Interval:
    """The range from ``lo`` to ``hi``, widened by ``by`` of their size."""
    down, up = np.abs(lo), np.abs(hi)
    down *= by
    up *= by
    down += _LEAST
    up += _LEAST
    return Interval(np.subtract(lo, down), np.add(hi, up))


def rising(
    f: Callable[[Any], Any], a: Interval, by: float = ROUNDING
) -> Interval:
    """The range of ``f``, which rises, over ``a``; ``by`` is the most
    that its values are off by, as a share of their size."""
    return widened(f(a.lo), f(a.hi), by)


def square(a: Interval) -> Interval:
    """The range of the square."""
    p, q = a.lo * a.lo, a.hi * a.hi
    least = np.where((a.lo <= 0) & (a.hi >= 0), 0.0, np.minimum(p, q))
    return widened(least, np.maximum(p, q))


def reciprocal(a: Interval) -> Interval:
    """The range of ``1 / a``, for ``a`` that is known to be positive; no
    limits where the range of ``a`` does not show it."""
    shown = a.lo > 0
    return widened(
        np.where(shown, 1.0 / np.where(shown, a.hi, 1.0), -np.inf),
        np.where(shown, 1.0 / np.where(shown, a.lo, 1.0), np.inf),
    )


def _plus(a: Interval | None, b: Interval | None) -> Interval | None:
    if a is None or b is None:
        return b if a is None else a
    return a + b


def _times(a: Interval | None, b: Interval | None) -> Interval | None:
    return None if a is None or b is None else a * b


class Jet:
    """The ranges of a function's value ``v``, first derivative ``d`` and
    second derivative ``dd`` over a cell; ``None`` for a derivative that is
    0.

    Examples
    --------
    ``t log t`` for ``t`` from 1 to 1.1, whose second derivative is
    ``1/t``:

    >>> import numpy as np
    >>> from surpyval.utils.intervals import Interval, Jet, log
    >>> t = Jet(Interval(np.array([1.0]), np.array([1.1])), Interval(1.0))
    >>> f = t * log(t)
    >>> bool(f.dd.lo[0] <= 1 / 1.1) and bool(1.0 <= f.dd.hi[0] < 1.25)
    True
    """

    __slots__ = ("d", "dd", "v")

    def __init__(
        self,
        v: Interval,
        d: Interval | None = None,
        dd: Interval | None = None,
    ) -> None:
        self.v, self.d, self.dd = v, d, dd

    def __add__(self, other: Jet | float) -> Jet:
        if not isinstance(other, Jet):
            return Jet(self.v + other, self.d, self.dd)
        return Jet(
            self.v + other.v,
            _plus(self.d, other.d),
            _plus(self.dd, other.dd),
        )

    def __neg__(self) -> Jet:
        return Jet(
            -self.v,
            None if self.d is None else -self.d,
            None if self.dd is None else -self.dd,
        )

    def __sub__(self, other: Jet | float) -> Jet:
        return self + (-other)

    def __mul__(self, other: Jet | Interval | float) -> Jet:
        # (an Interval, or a number, does not depend on the parameter)
        if not isinstance(other, Jet):
            return Jet(
                self.v * other,
                None if self.d is None else self.d * other,
                None if self.dd is None else self.dd * other,
            )
        cross = _times(self.d, other.d)
        return Jet(
            self.v * other.v,
            _plus(_times(self.d, other.v), _times(self.v, other.d)),
            _plus(
                _plus(_times(self.dd, other.v), _times(self.v, other.dd)),
                None if cross is None else cross * 2.0,
            ),
        )


def composed(a: Jet, v: Interval, d: Interval, dd: Interval) -> Jet:
    """``f(a)``, from the ranges of ``f`` (``v``) and of its derivatives
    (``d``, ``dd``) over the range of ``a``."""
    return Jet(
        v,
        _times(d, a.d),
        _plus(
            _times(dd, None if a.d is None else square(a.d)),
            _times(d, a.dd),
        ),
    )


def exp(a: Jet) -> Jet:
    """``e^a``."""
    v = rising(np.exp, a.v)
    return composed(a, v, v, v)


def expm1(a: Jet) -> Jet:
    """``e^a - 1``."""
    d = rising(np.exp, a.v)
    return composed(a, rising(np.expm1, a.v), d, d)


def log(a: Jet) -> Jet:
    """``log a``, for ``a`` that is known to be positive."""
    r = reciprocal(a.v)
    v = rising(np.log, Interval(np.maximum(a.v.lo, 0.0), a.v.hi))
    return composed(a, v, r, -square(r))


def log1p(a: Jet) -> Jet:
    """``log(1 + a)``, for ``a`` that is known to be above -1."""
    r = reciprocal(a.v + 1.0)
    v = rising(np.log1p, Interval(np.maximum(a.v.lo, -1.0), a.v.hi))
    return composed(a, v, r, -square(r))


def inverse(a: Jet) -> Jet:
    """``1 / a``, for ``a`` that is known to be positive."""
    r = reciprocal(a.v)
    r2 = square(r)
    return composed(a, r, -r2, (r2 * r) * 2.0)
