r"""Enclosures: arithmetic on ranges of numbers, with their first and second
derivatives, for a proof that covers every value of the parameters in a box
(:mod:`surpyval.utils.box_proof`).

An :class:`Iv` is a range ``[lo, hi]`` (an array of them) that holds the
exact value of what was worked out, rounding included. A :class:`Jet` is a
quantity that depends on the parameters: the range of its value over a box,
and of each of its first and second derivatives. A likelihood written with
the functions here (:func:`log`, :func:`exp`, :func:`log_ndtr`, ...) in place
of numpy's is enclosed over a box with nothing more to work out.

**Rounding.** ``+``, ``-``, ``*`` and ``/`` are rounded to the nearest number
by the processor, so the exact result lies between the two neighbours of what
comes out. A range takes the neighbours (:func:`_down`, :func:`_up`; the
formula is that of Rump, Zimmermann, Boldo and Melquiond, 2009, "Computing
predecessor and successor in rounding to nearest", BIT 49, 419-431). One thing
is taken on trust: that ``exp``, ``expm1``, ``log`` and ``log1p`` as numpy has
them are within 8 units in the last place (:data:`_ALLOWED`; numpy's own tests
hold them to 1). The special functions are not scipy's: each is a series or a
continued fraction here, with a bound on what is left out.

The four are compared with stored exact values, once in a process, before
anything is called proven (:func:`trusted`).

**Outside its domain** a log-likelihood is minus infinity: ``log`` of 0 or
less is, here, and its slope over a range that reaches there is that of the
part above 0, from a finite end up to infinity. So a slope known to be above
0 says that the function rises wherever it is finite. And as it falls
*continuously* to minus infinity at the end of its domain, a path along which
it rises, from a point where it is finite, never leaves the domain. That step
is what lets a search conclude from such a slope. A function that does not
fall away like that at the end of its domain (``gammaln``, ``power``,
``log1p_ratio``) has no bound at all over a range that reaches past it, and
``1 / x`` has no bound on its derivatives over one that holds 0, where it
jumps from one infinity to the other.

**Numbers put in** are taken as exact, and have to be finite: one that is
not is refused. ``x / s`` worked out in numpy is another number than the
exact ratio; ``constant(x) / s`` holds the exact one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any, Union

import numpy as np
import numpy.typing as npt

Array = npt.NDArray

#: Half a unit in the last place of 1
_U = 2.0**-53
_PHI = _U * (1.0 + 2.0 * _U)
_TINY = 5e-324
_MAX = float(np.finfo(float).max)
#: The relative error allowed for in numpy's exp, expm1, log and log1p, and
#: what a range is widened by for it: two half units more, for the rounding
#: of the widening itself
_ALLOWED = 16.0 * _U
_TRUSTED = 18.0 * _U


def _down(r: Array) -> Array:
    """A number below everything that rounds to ``r``."""
    r = np.minimum(r, _MAX)
    out = np.asarray(r - (_PHI * np.abs(r) + _TINY))
    if out.size and np.isnan(np.min(out)):
        out = np.where(np.isnan(out), -np.inf, out)
    return out


def _up(r: Array) -> Array:
    """A number above everything that rounds to ``r``."""
    r = np.maximum(r, -_MAX)
    out = np.asarray(r + (_PHI * np.abs(r) + _TINY))
    if out.size and np.isnan(np.max(out)):
        out = np.where(np.isnan(out), np.inf, out)
    return out


def _down_sum(r: Array) -> Array:
    """:func:`_down` for a sum or a difference, which is exact where it is
    0."""
    r = np.minimum(r, _MAX)
    out = np.asarray(r - (_PHI * np.abs(r) + _TINY * (r != 0)))
    if out.size and np.isnan(np.min(out)):
        out = np.where(np.isnan(out), -np.inf, out)
    return out


def _up_sum(r: Array) -> Array:
    r = np.maximum(r, -_MAX)
    out = np.asarray(r + (_PHI * np.abs(r) + _TINY * (r != 0)))
    if out.size and np.isnan(np.max(out)):
        out = np.where(np.isnan(out), np.inf, out)
    return out


def _times(a: Array, b: Array) -> Array:
    """``a * b``, with 0 times infinity 0: an end at infinity stands for
    numbers as large as one likes, each of which gives 0."""
    r = np.asarray(a * b)
    if r.size and np.isnan(np.min(r)):
        # (a nan that came in stays one: it ends as no bound)
        known = ~(np.isnan(a) | np.isnan(b))
        r = np.where(np.isnan(r) & known, 0.0, r)
    return r


class Iv:
    """Ranges ``[lo, hi]`` of real numbers, one for each entry.

    Examples
    --------
    >>> from surpyval.utils.enclosures import Iv
    >>> third = Iv(1.0) / Iv(3.0)
    >>> bool(third.lo < third.hi), bool((third * 3.0).holds(1.0))
    (True, True)
    """

    __slots__ = ("lo", "hi")
    __array_ufunc__ = None

    def __init__(self, lo: Any, hi: Any = None) -> None:
        self.lo: Array = np.asarray(lo, dtype=float)
        if hi is None and self.lo.size and np.isnan(np.min(self.lo)):
            raise ValueError("a nan has no range: take the row out")
        self.hi: Array = self.lo if hi is None else np.asarray(hi, dtype=float)

    def __repr__(self) -> str:
        return f"Iv({self.lo!r}, {self.hi!r})"

    @property
    def shape(self) -> tuple[int, ...]:
        return np.broadcast_shapes(self.lo.shape, self.hi.shape)

    @property
    def mid(self) -> Array:
        return 0.5 * self.lo + 0.5 * self.hi

    @property
    def size(self) -> Array:
        """The largest absolute value in the range."""
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def holds(self, x: Any) -> Array:
        return (self.lo <= x) & (x <= self.hi)

    def __getitem__(self, key: Any) -> Iv:
        return Iv(self.lo[key], self.hi[key])

    def clip(self, low: float = -np.inf, high: float = np.inf) -> Iv:
        """The range, cut to where the exact value is known to be."""
        return Iv(np.clip(self.lo, low, high), np.clip(self.hi, low, high))

    def __neg__(self) -> Iv:
        return Iv(-self.hi, -self.lo)

    def __add__(self, other: Any) -> Iv:
        if isinstance(other, Jet):
            return NotImplemented
        b = _iv(other)
        return Iv(_down_sum(self.lo + b.lo), _up_sum(self.hi + b.hi))

    __radd__ = __add__

    def __sub__(self, other: Any) -> Iv:
        if isinstance(other, Jet):
            return NotImplemented
        b = _iv(other)
        return Iv(_down_sum(self.lo - b.hi), _up_sum(self.hi - b.lo))

    def __rsub__(self, other: Any) -> Iv:
        return _iv(other) - self

    def __mul__(self, other: Any) -> Iv:
        if isinstance(other, Jet):
            return NotImplemented
        a, b = self, _iv(other)
        if b.lo.size and np.min(b.lo) >= 0:
            a, b = b, a
        if a.lo.size and np.min(a.lo) >= 0:
            if b.lo.size and np.min(b.lo) >= 0:
                low = np.maximum(_down(_times(a.lo, b.lo)), 0.0)
                return Iv(low, _up(_times(a.hi, b.hi)))
            if b.hi.size and np.max(b.hi) <= 0:
                high = np.minimum(_up(_times(a.lo, b.hi)), 0.0)
                return Iv(_down(_times(a.hi, b.lo)), high)
            return Iv(
                _down(np.minimum(_times(a.lo, b.lo), _times(a.hi, b.lo))),
                _up(np.maximum(_times(a.lo, b.hi), _times(a.hi, b.hi))),
            )
        if a.lo is a.hi or b.lo is b.hi:
            if a.lo is not a.hi:
                a, b = b, a
            p, q = _times(a.lo, b.lo), _times(a.lo, b.hi)
            return Iv(_down(np.minimum(p, q)), _up(np.maximum(p, q)))
        p, q = _times(a.lo, b.lo), _times(a.lo, b.hi)
        r, s = _times(a.hi, b.lo), _times(a.hi, b.hi)
        return Iv(
            _down(np.minimum(np.minimum(p, q), np.minimum(r, s))),
            _up(np.maximum(np.maximum(p, q), np.maximum(r, s))),
        )

    __rmul__ = __mul__

    def inverse(self) -> Iv:
        """``1 / x``: no bound above where the range reaches 0, at which it
        is taken as infinity."""
        with np.errstate(divide="ignore", invalid="ignore"):
            low, high = 1.0 / self.hi, 1.0 / self.lo
        across = (self.lo < 0) & (self.hi > 0)
        low = np.where(across | (self.hi == 0), -np.inf, low)
        high = np.where(across | (self.lo == 0) | (self.hi == 0), np.inf, high)
        low, high = _down(low), _up(high)
        # (the sign is known, whatever the last digit)
        low = np.where((self.lo >= 0) & (low < 0) & (self.hi > 0), 0.0, low)
        high = np.where((self.hi < 0) & (high > 0), 0.0, high)
        return Iv(low, high)

    def __truediv__(self, other: Any) -> Iv:
        if isinstance(other, Jet):
            return NotImplemented
        return self * _iv(other).inverse()

    def __rtruediv__(self, other: Any) -> Iv:
        return _iv(other) * self.inverse()

    def square(self) -> Iv:
        a, b = np.abs(self.lo), np.abs(self.hi)
        across = (self.lo <= 0) & (self.hi >= 0)
        small = np.where(across, 0.0, np.minimum(a, b))
        large = np.maximum(a, b)
        return Iv(np.maximum(_down(small * small), 0.0), _up(large * large))

    def sum(self) -> Iv:
        """The sum over the last axis."""
        lo, hi = np.broadcast_arrays(self.lo, self.hi)
        return Iv(-_sum_up(-lo), _sum_up(hi))

    def groups(self, starts: Array) -> Iv:
        """The sums over runs of the last axis, which start at ``starts``."""
        lo, hi = np.broadcast_arrays(self.lo, self.hi)
        longest = float(np.max(np.diff(np.r_[starts, lo.shape[-1]])))
        return Iv(
            -_grouped_up(-lo, starts, longest),
            _grouped_up(hi, starts, longest),
        )


def _iv(x: Any) -> Iv:
    if isinstance(x, Iv):
        return x
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError(
            "a number put into a proof has to be finite: leave the row out, "
            "or write its limit"
        )
    return Iv(x)


#: A sum that leaves the numbers there are is taken again this much smaller
_SMALLER = 2.0**-40


def _with_error(
    x: Array, terms: float, add: Callable[[Array], Array]
) -> Array:
    """A number above the sums ``add(x)`` of at most ``terms`` terms each."""
    # ``terms - 1`` additions in any order are off by at most that many
    # half units of the sum of the sizes (Jeannerod and Rump, 2013). That sum
    # is itself rounded, which the few terms more allow for.
    share = (terms + 8.0) * 2.0 * _U
    with np.errstate(invalid="ignore", over="ignore"):
        total = add(x)
        out = total + share * add(np.abs(x))
        out = np.where(np.isnan(out), np.inf, out)
        low = total == -np.inf
        if np.any(low):
            # A term is minus infinity, or the running total only passed the
            # largest number, and may have come back
            small = x * _SMALLER
            again = add(small)
            top = again + share * add(np.abs(small))
            under = (again == -np.inf) | (top <= -2e300 * _SMALLER)
            out = np.where(low, np.where(under, -1e300, np.inf), out)
    return out


def _sum_up(x: Array) -> Array:
    n = x.shape[-1]
    if n > 4096:
        # Two levels, so that the allowance grows with the root of the rows
        k = 1024
        cut = n - n % k
        parts = [_sum_up(x[..., :cut].reshape(*x.shape[:-1], -1, k))]
        if cut < n:
            parts.append(_sum_up(x[..., cut:])[..., None])
        x = np.concatenate(parts, axis=-1)
    return _with_error(x, x.shape[-1], lambda t: np.sum(t, axis=-1))


def _grouped_up(x: Array, starts: Array, longest: float) -> Array:
    return _with_error(
        x, longest, lambda t: np.add.reduceat(t, starts, axis=-1)
    )


# -- values with their derivatives --------------------------------------------

Number = Union["Jet", Iv, float, Array]


class Jet:
    """The range over a box of a value (``v``), and of its first (``g``) and
    second (``h``) derivatives in the parameters: ``g[i]`` and ``h[i, j]``
    with ``i <= j``. One that is not there is 0. ``order`` is how many
    derivatives are kept."""

    __slots__ = ("v", "g", "h", "order")
    __array_ufunc__ = None

    def __init__(
        self,
        v: Iv,
        g: "dict[int, Iv] | None" = None,
        h: "dict[tuple[int, int], Iv] | None" = None,
        order: "int | None" = None,
    ) -> None:
        # (with no slope given none is known, which is not a slope of 0)
        if order is None:
            order = 0 if g is None else 2
        self.v = v
        self.g: dict[int, Iv] = {} if g is None else g
        self.h: dict[tuple[int, int], Iv] = {} if h is None else h
        self.order = order

    def __repr__(self) -> str:
        return f"Jet({self.v!r}, order={self.order})"

    def __getitem__(self, key: Any) -> Jet:
        """Rows of it (or, with an index such as ``[..., keep]``, some)."""
        shape = self.v.shape

        def take(x: Iv) -> Iv:
            return Iv(
                np.broadcast_to(x.lo, shape)[key],
                np.broadcast_to(x.hi, shape)[key],
            )

        return self._each(take)

    def _each(self, f: Callable[[Iv], Iv]) -> Jet:
        return Jet(
            f(self.v),
            {i: f(x) for i, x in self.g.items()},
            {k: f(x) for k, x in self.h.items()},
            self.order,
        )

    def _no_slope(self, none: Array) -> Jet:
        """This, with no bound on its derivatives in the parameters it
        depends on where ``none``."""
        return Jet(
            self.v,
            {i: _unless(none, x) for i, x in self.g.items()},
            {k: _unless(none, x) for k, x in self.h.items()},
            self.order,
        )

    def __neg__(self) -> Jet:
        return self._each(lambda x: -x)

    def __add__(self, other: Number) -> Jet:
        if not isinstance(other, Jet):
            return Jet(self.v + other, self.g, self.h, self.order)
        return Jet(
            self.v + other.v,
            _merged(self.g, other.g),
            _merged(self.h, other.h),
            min(self.order, other.order),
        )

    __radd__ = __add__

    def __sub__(self, other: Number) -> Jet:
        return self + (-other)

    def __rsub__(self, other: Number) -> Jet:
        return (-self) + other

    def __mul__(self, other: Number) -> Jet:
        if not isinstance(other, Jet):
            k = _iv(other)
            scaled = self._each(lambda x: x * k)
            jumps = _holds_0(self.v) & _unbounded(k)
            return scaled._no_slope(jumps) if np.any(jumps) else scaled
        if other is self:
            return self.square()
        a, b = self, other
        g = _merged(
            {i: x * b.v for i, x in a.g.items()},
            {i: x * a.v for i, x in b.g.items()},
        )
        h = _merged(
            {k: x * b.v for k, x in a.h.items()},
            {k: x * a.v for k, x in b.h.items()},
        )
        order = min(a.order, b.order)
        if order == 2:
            for i, x in a.g.items():
                for j, y in b.g.items():
                    term = x * y
                    if i == j:
                        term = 2.0 * term
                    _add_to(h, (min(i, j), max(i, j)), term)
        out = Jet(a.v * b.v, g, h, order)
        # (0 times infinity is 0, next to which there is any number)
        jumps = _holds_0(a.v) & _unbounded(b.v)
        jumps = jumps | (_holds_0(b.v) & _unbounded(a.v))
        return out._no_slope(jumps) if order and np.any(jumps) else out

    __rmul__ = __mul__

    def __truediv__(self, other: Number) -> Jet:
        if not isinstance(other, Jet):
            return self * _iv(other).inverse()
        return self * other.inverse()

    def __rtruediv__(self, other: Number) -> Jet:
        return self.inverse() * other

    def chain(
        self,
        f: Callable[[Iv], Iv],
        slope: Callable[[Iv], Iv],
        bend: Callable[[Iv], Iv],
    ) -> Jet:
        """A function of this, from the ranges of the function and of its
        first two derivatives over a range of its argument."""
        v = f(self.v)
        if not self.order or not self.g:
            return Jet(v, order=self.order)
        d1 = slope(self.v)
        g = {i: d1 * x for i, x in self.g.items()}
        if self.order < 2:
            return Jet(v, g, order=self.order)
        d2 = bend(self.v)
        h = {k: d1 * x for k, x in self.h.items()}
        for i, x in self.g.items():
            for j, y in self.g.items():
                if i <= j:
                    both = x.square() if i == j else x * y
                    _add_to(h, (i, j), d2 * both)
        return Jet(v, g, h, self.order)

    def square(self) -> Jet:
        return self.chain(
            Iv.square, lambda x: 2.0 * x, lambda x: Iv(np.asarray(2.0))
        )

    def inverse(self) -> Jet:
        return self.chain(
            Iv.inverse,
            lambda x: _unless_0(x, -x.inverse().square()),
            lambda x: _unless_0(x, 2.0 * x.inverse().square() * x.inverse()),
        )

    def sum(self) -> Jet:
        """The sum over the rows, the last axis (kept, with one entry)."""
        shape = self.v.shape

        def total(x: Iv) -> Iv:
            whole = Iv(
                np.broadcast_to(x.lo, shape), np.broadcast_to(x.hi, shape)
            ).sum()
            return whole[..., None]

        return self._each(total) if shape else self

    def groups(self, starts: npt.ArrayLike) -> Jet:
        """The sum over each run of rows; ``starts`` are the runs' first
        rows, from 0 and rising."""
        first, shape = np.asarray(starts, dtype=int), self.v.shape
        return self._each(
            lambda x: Iv(
                np.broadcast_to(x.lo, shape), np.broadcast_to(x.hi, shape)
            ).groups(first)
        )


def _holds_0(x: Iv) -> Array:
    return (x.lo <= 0) & (x.hi >= 0)


def _unbounded(x: Iv) -> Array:
    return np.isinf(x.lo) | np.isinf(x.hi)


def _unless_0(x: Iv, y: Iv) -> Iv:
    """``y``, and no bound where ``x`` can be 0."""
    return _unless(_holds_0(x), y)


def _unless(none: Array, y: Iv) -> Iv:
    return Iv(np.where(none, -np.inf, y.lo), np.where(none, np.inf, y.hi))


def _add_to(into: dict, key: Any, term: Iv) -> None:
    if key not in into:
        into[key] = term
        return
    into[key] = out = into[key] + term
    gone = (out.lo == 0) & (out.hi == 0) & ((term.lo != 0) | (term.hi != 0))
    if np.any(gone):
        # A derivative of 0 alone is one that is not there: not so where two
        # cancel (x - x)
        into[key] = choose(gone, Iv(-_TINY, _TINY), out)


def _merged(a: dict, b: dict) -> dict:
    out = dict(a)
    for key, term in b.items():
        _add_to(out, key, term)
    return out


# -- what is trusted ---------------------------------------------------------


@functools.lru_cache(maxsize=1)
def trusted() -> bool:
    """Whether numpy's ``exp``, ``expm1``, ``log`` and ``log1p`` are within
    half of what is allowed for them (:data:`_ALLOWED`) at the stored exact
    values, on this machine: as whole arrays and one number at a time, which
    can take different paths. Where they are not nothing is called proven.
    (It can find them wrong; it does not prove them right.)"""
    from surpyval.utils._exact_values import EXACT

    functions = {
        "exp": np.exp,
        "expm1": np.expm1,
        "log": np.log,
        "log1p": np.log1p,
    }
    for name, table in EXACT.items():
        # An argument, the exact value rounded, and what that leaves out
        x, value, rest = np.array(table).T
        f = functions[name]
        for found in (f(x), np.array([f(float(t)) for t in x])):
            # (exact, for numbers so close)
            off = np.abs((found - value) - rest)
            if not np.all(off <= 0.5 * _ALLOWED * np.abs(value)):
                return False
    return True


# -- functions of a range -----------------------------------------------------


def _trusted(lo: Array, hi: Array) -> Iv:
    """What numpy gives at the two ends, with what it can be off by."""
    low = np.minimum(lo, _MAX)
    high = np.maximum(hi, -_MAX)
    return Iv(
        low - (_TRUSTED * np.abs(low) + 16.0 * _TINY),
        high + (_TRUSTED * np.abs(high) + 16.0 * _TINY),
    )


def iv_exp(x: Iv) -> Iv:
    with np.errstate(over="ignore", under="ignore"):
        return _trusted(np.exp(x.lo), np.exp(x.hi)).clip(low=0.0)


def iv_expm1(x: Iv) -> Iv:
    with np.errstate(over="ignore", under="ignore"):
        return _trusted(np.expm1(x.lo), np.expm1(x.hi)).clip(low=-1.0)


def iv_log(x: Iv) -> Iv:
    with np.errstate(divide="ignore"):
        lo, hi = np.log(np.maximum(x.lo, 0.0)), np.log(np.maximum(x.hi, 0.0))
    out = _trusted(lo, hi)
    # (a range with nothing above 0 is minus infinity throughout)
    return Iv(out.lo, np.where(x.hi <= 0, -np.inf, out.hi))


def iv_log1p(x: Iv) -> Iv:
    with np.errstate(divide="ignore"):
        lo = np.log1p(np.maximum(x.lo, -1.0))
        hi = np.log1p(np.maximum(x.hi, -1.0))
    out = _trusted(lo, hi)
    return Iv(out.lo, np.where(x.hi <= -1, -np.inf, out.hi))


def monotone(f: Callable[[Iv], Iv], x: Iv, rises: bool = True) -> Iv:
    """The range of a function that only rises (or only falls), from ``f``,
    which encloses it at single numbers."""
    a = f(Iv(x.lo))
    b = a if x.lo is x.hi else f(Iv(x.hi))
    return Iv(a.lo, b.hi) if rises else Iv(b.lo, a.hi)


def choose(where: Array, a: Iv, b: Iv) -> Iv:
    """``a`` where ``where`` is true, and ``b`` elsewhere."""
    return Iv(np.where(where, a.lo, b.lo), np.where(where, a.hi, b.hi))


_choose = choose


#: More than log 2, and less
_LOG2 = Iv(0.6931471805599453, 0.6931471805599454)
#: Half the log of two pi
_HALF_LOG_2PI = Iv(0.9189385332046727, 0.9189385332046728)


def _log1mexp_at(x: Iv) -> Iv:
    near = x.lo <= 0.69
    small = Iv(np.where(near, x.lo, 1.0))
    large = Iv(np.where(near, 1.0, x.lo))
    return _choose(near, iv_log(-iv_expm1(-small)), iv_log1p(-iv_exp(-large)))


def _inverse_expm1_at(x: Iv) -> Iv:
    return iv_expm1(x).inverse()


def _log1mexp_second_at(x: Iv) -> Iv:
    # exp(x) / (exp(x) - 1)^2 = 1 / ((exp(x) - 1) (1 - exp(-x)))
    return (iv_expm1(x) * -iv_expm1(-x)).inverse()


def _softplus_at(x: Iv) -> Iv:
    a = np.abs(x.lo)
    tail = iv_log1p(iv_exp(Iv(-a)))
    return tail + Iv(np.maximum(x.lo, 0.0))


def _expit_at(x: Iv) -> Iv:
    a = iv_exp(Iv(-np.abs(x.lo)))
    big = (1.0 + a).inverse()
    return _choose(x.lo >= 0, big, a * big).clip(0.0, 1.0)


def _bump_at(x: Iv) -> Iv:
    """``expit(x) expit(-x)``"""
    a = iv_exp(Iv(-np.abs(x.lo)))
    return a * (1.0 + a).inverse().square()


def iv_expit(x: Iv) -> Iv:
    return monotone(_expit_at, x)


def _bump(x: Iv) -> Iv:
    # Even, and falls away from 0
    a, b = np.abs(x.lo), np.abs(x.hi)
    across = (x.lo <= 0) & (x.hi >= 0)
    near = np.where(across, 0.0, np.minimum(a, b))
    return Iv(_bump_at(Iv(np.maximum(a, b))).lo, _bump_at(Iv(near)).hi)


# -- the normal law -----------------------------------------------------------
#
# Mills' ratio R(t) = (1 - Phi(t)) / phi(t), t >= 0. From t = 2 it is Laplace's
# continued fraction 1/(t + 1/(t + 2/(t + 3/(t + ...)))), whose convergents lie
# in turn above and below it. Before, R(t) = 1 / (2 phi(t)) - S(t), with S the
# sum of t^(2k+1) / (2k+1)!!, all of one sign.

_DEEP = 70
_ROW = 40


def _fraction(t: Array, last: int) -> Array:
    x = t
    for k in range(last, 1, -1):
        x = t + k / x
    return x


def _mills(t: Array) -> tuple[Iv, Iv]:
    """``R(t)`` and ``1 / R(t) - t``, for ``t >= 0``."""
    far = t >= 2.0
    s = np.where(far, np.minimum(t, 1e150), 2.0)
    # The tail K = t + 2/(t + 3/(t + ...)) cut after two depths, one below
    # it and one above; 1/R - t = 1/K. Every step adds and divides numbers
    # above 0, so it adds at most two rounding errors to the relative one.
    one, two = _fraction(s, _DEEP), _fraction(s, _DEEP + 1)
    margin = 4.0 * (_DEEP + 4) * _U
    K = Iv(
        np.minimum(one, two) * (1.0 - margin),
        np.maximum(one, two) * (1.0 + margin),
    )
    over = K.inverse()
    ratio = (over + Iv(s)).inverse()
    beyond = t > 1e150
    if np.any(beyond):
        # Both fall as t grows, to 0
        ratio = Iv(np.where(beyond, 0.0, ratio.lo), ratio.hi)
        over = Iv(np.where(beyond, 0.0, over.lo), over.hi)
    if np.all(far):
        return ratio, over
    r = np.where(far, 0.0, t)
    term, total = r, r
    for k in range(1, _ROW):
        term = term * r * r / (2.0 * k + 1.0)
        total = total + term
    # The next term is at most a factor 4 / 81 smaller each time, so all that
    # are left out are below a tenth of the last
    margin = 6.0 * _ROW * _U
    S = Iv(total * (1.0 - margin), (total + 0.1 * term) * (1.0 + margin))
    density = iv_exp(-0.5 * Iv(r).square() - _HALF_LOG_2PI)
    near = 0.5 * density.inverse() - S
    return (
        _choose(far, ratio, near),
        _choose(far, over, near.inverse() - Iv(r)),
    )


def _log_pdf_at(z: Iv) -> Iv:
    return -0.5 * z.square() - _HALF_LOG_2PI


def _log_ndtr_at(z: Iv) -> Iv:
    ratio, _ = _mills(np.abs(z.lo))
    low = _log_pdf_at(z) + iv_log(ratio)
    return _choose(z.lo < 0, low, iv_log1p(-iv_exp(low)))


def _normal_hazard_at(z: Iv) -> Iv:
    """``phi / Phi``"""
    ratio, _ = _mills(np.abs(z.lo))
    density = iv_exp(_log_pdf_at(z))
    return _choose(
        z.lo < 0, ratio.inverse(), density / (1.0 - density * ratio)
    )


def _normal_bend_at(z: Iv) -> Iv:
    """Minus the second derivative of ``log Phi``: ``h (h + z)``."""
    ratio, over = _mills(np.abs(z.lo))
    density = iv_exp(_log_pdf_at(z))
    h = density / (1.0 - density * ratio)
    return _choose(z.lo < 0, ratio.inverse() * over, h * (h + z)).clip(
        0.0, 1.0
    )


# -- the gamma function -------------------------------------------------------
#
# Stirling's series at y = x + m >= 12, whose error is below the first term
# left out and has its sign (for y > 0), and the recurrence from x.

#: Bernoulli's numbers B_2, B_4, ... as fractions
_BERNOULLI = (
    (1, 6),
    (-1, 30),
    (1, 42),
    (-1, 30),
    (5, 66),
    (-691, 2730),
    (7, 6),
    (-3617, 510),
)
_SHIFT = 12
#: Where the gamma function is lowest, to either side, and below its log there
_LOWEST = (1.4616321449683622, 1.4616321449683625)
_LOWEST_LOG = -0.1214862905358497


def _shifted(x: Array) -> tuple[Iv, list[tuple[Array, Iv]]]:
    """``x + m >= 12`` for a whole ``m``, and the ``x + i`` passed."""
    y, passed = Iv(x), []
    for _ in range(_SHIFT):
        below = y.lo < _SHIFT
        if not np.any(below):
            break
        passed.append((below, y))
        y = _choose(below, y + 1.0, y)
    return y, passed


def _series(y: Iv, weight: Callable[[int], int], power: int) -> Iv:
    """The sum of ``B_2k / (weight(k) y^(2k - power))``, with its error."""
    over = y.inverse()
    square = over.square()
    # y^-(2k - power) at k = 1
    p = square
    if power == 1:
        p = over
    elif power == -1:
        p = square * over
    total = Iv(0.0)
    for k, (top, bottom) in enumerate(_BERNOULLI, start=1):
        term = p * (Iv(float(top)) / float(bottom * weight(k)))
        if k == len(_BERNOULLI):
            zero = np.zeros_like(term.lo)
            total = total + Iv(
                np.minimum(term.lo, zero), np.maximum(term.hi, zero)
            )
        else:
            total = total + term
        p = p * square
    return total


def _gammaln_at(x: Iv) -> Iv:
    y, passed = _shifted(x.lo)
    out = (
        (y - 0.5) * iv_log(y)
        - y
        + _HALF_LOG_2PI
        + _series(y, lambda k: 2 * k * (2 * k - 1), 1)
    )
    if passed:
        product = Iv(1.0)
        for below, step in passed:
            product = product * _choose(below, step, Iv(1.0))
        out = out - iv_log(product)
    return out


def _digamma_at(x: Iv) -> Iv:
    y, passed = _shifted(x.lo)
    out = iv_log(y) - 0.5 / y - _series(y, lambda k: 2 * k, 0)
    for below, step in passed:
        out = out - _choose(below, step.inverse(), Iv(0.0))
    return out


def _trigamma_at(x: Iv) -> Iv:
    y, passed = _shifted(x.lo)
    out = (
        y.inverse() + 0.5 * y.square().inverse() + _series(y, lambda k: 1, -1)
    )
    for below, step in passed:
        out = out + _choose(below, step.square().inverse(), Iv(0.0))
    return out


def _iv_gammaln(x: Iv) -> Iv:
    a = _gammaln_at(Iv(x.lo))
    b = a if x.lo is x.hi else _gammaln_at(Iv(x.hi))
    across = (x.lo <= _LOWEST[1]) & (x.hi >= _LOWEST[0])
    return Iv(
        np.where(across, _LOWEST_LOG, np.minimum(a.lo, b.lo)),
        np.maximum(a.hi, b.hi),
    )


# -- averages of a power and of an exponential --------------------------------
#
# log(1 + y) / y is the average of 1 / (1 + s y) over s from 0 to 1, and
# (1 - e^-y) / y that of e^(-s y). Both and all their derivatives keep their
# sign and shrink as y grows (y > -1 for the first), and both are smooth
# through y = 0, which their usual forms are not.


def _alternating(y: Array, coefficients: Sequence[Iv], tail: float) -> Iv:
    """The power series with these coefficients at ``|y| <= 1/16``, where
    what is left out is at most ``tail`` times the next power of ``|y|``."""
    total = np.zeros_like(y)
    size = 0.0
    for c in reversed(coefficients):
        total = total * y + c.mid
        size = size / 16.0 + float(c.size)
    # Horner's rule is off by at most twice as many half units as there are
    # terms, of the sum of the terms' sizes; the coefficients by one more
    power = np.ones_like(y)
    for _ in coefficients:
        power = power * np.abs(y)
    left = tail * power * (1.0 + 1e-12)
    left = left + 4.0 * (len(coefficients) + 2) * _U * size
    return Iv(total) + Iv(-left, left)


_NEAR = 1.0 / 16.0
_ORDER = 18


def _log1p_ratio_coefficients(order: int) -> list[Iv]:
    # d^order of the sum of (-y)^k / (k + 1)
    out = []
    for k in range(order, order + _ORDER):
        falling = 1.0
        for i in range(order):
            falling *= k - i
        out.append(Iv(-falling if k % 2 else falling) / float(k + 1))
    return out


def _exp_ratio_coefficients(order: int) -> list[Iv]:
    # d^order of the sum of (-y)^k / (k + 1)!, with (k - order)! cancelled
    out, factorial = [], Iv(1.0)
    for j in range(_ORDER):
        if j:
            factorial = factorial * float(j)
        k = j + order
        out.append(Iv(-1.0 if k % 2 else 1.0) / (factorial * float(k + 1)))
    return out


_LOG1P_RATIO = [_log1p_ratio_coefficients(j) for j in range(3)]
_EXP_RATIO = [_exp_ratio_coefficients(j) for j in range(3)]


def _log1p_ratio_at(order: int) -> Callable[[Iv], Iv]:
    def at(y: Iv) -> Iv:
        near = np.abs(y.lo) <= _NEAR
        far = Iv(np.where(near, 1.0, y.lo))
        value = iv_log1p(far) / far
        if order:
            # (y f)' = 1 / (1 + y), and again
            over = (1.0 + far).inverse()
            value = (over - value) / far
            if order == 2:
                value = (-over.square() - 2.0 * value) / far
        # The terms' coefficients are below (k + 1), and fall by at least
        # half with each power at |y| <= 1/16: (18 + 2) * 2
        small = np.where(near, y.lo, 0.0)
        close = _alternating(small, _LOG1P_RATIO[order], 64.0)
        return _choose(near, close, value)

    return at


def exp_ratio_at(order: int) -> Callable[[Iv], Iv]:
    """``(1 - e^-y) / y`` at a number, or its first or second derivative, for
    ``y`` of either sign."""

    def at(y: Iv) -> Iv:
        near = np.abs(y.lo) <= _NEAR
        far = Iv(np.where(near, 1.0, y.lo))
        fall = iv_exp(-far)
        value = -iv_expm1(-far) / far
        if order:
            # (y f)' = e^-y, and again
            value = (fall - value) / far
            if order == 2:
                value = (-fall - 2.0 * value) / far
        small = np.where(near, y.lo, 0.0)
        close = _alternating(small, _EXP_RATIO[order], 1.0)
        return _choose(near, close, value)

    return at


_exp_ratio_at = exp_ratio_at


# -- the functions a likelihood is written with -------------------------------


def chain_of(
    parts: Sequence[Any],
    value: Iv,
    slopes: Sequence[Iv],
    bends: "dict[tuple[int, int], Iv]",
) -> Any:
    """A function of several quantities, from the ranges of its value and of
    its derivatives in them: ``slopes[a]`` and ``bends[a, b]`` with ``a <=
    b``. A part that is not a :class:`Jet` is a constant."""
    jets = [(k, x) for k, x in enumerate(parts) if isinstance(x, Jet)]
    if not jets:
        return value
    order = min(x.order for _, x in jets)
    one: dict[int, Iv] = {}
    two: dict[tuple[int, int], Iv] = {}
    if order:
        for k, x in jets:
            for i, g in x.g.items():
                _add_to(one, i, slopes[k] * g)
    if order == 2:
        for k, x in jets:
            for key, h in x.h.items():
                _add_to(two, key, slopes[k] * h)
            for m, y in jets:
                if m < k or (k, m) not in bends:
                    continue
                for i, g in x.g.items():
                    for j, e in y.g.items():
                        if k == m and j < i:
                            continue
                        both = g.square() if k == m and i == j else g * e
                        if k != m and i == j:
                            both = 2.0 * both
                        key = (min(i, j), max(i, j))
                        _add_to(two, key, bends[k, m] * both)
    return Jet(value, one, two, order)


def constant(x: Any) -> Iv:
    """Numbers that do not depend on the parameters, taken as exact."""
    return _iv(x)


def _apply(
    x: Any,
    f: Callable[[Iv], Iv],
    slope: Callable[[Iv], Iv],
    bend: Callable[[Iv], Iv],
) -> Any:
    if isinstance(x, Jet):
        return x.chain(f, slope, bend)
    return f(_iv(x))


def _positive_inverse(x: Iv) -> Iv:
    # A log's slope: only the part of the range above 0 has one
    above = Iv(np.maximum(x.lo, 0.0), np.maximum(x.hi, 0.0))
    out = above.inverse()
    none = x.hi <= 0
    return Iv(np.where(none, -np.inf, out.lo), np.where(none, np.inf, out.hi))


def log(x: Any) -> Any:
    """The log; minus infinity from 0 down."""
    return _apply(
        x,
        iv_log,
        _positive_inverse,
        lambda t: -_positive_inverse(t).square(),
    )


def exp(x: Any) -> Any:
    return _apply(x, iv_exp, iv_exp, iv_exp)


def log1p(x: Any) -> Any:
    return _apply(
        x,
        iv_log1p,
        lambda t: _positive_inverse(1.0 + t),
        lambda t: -_positive_inverse(1.0 + t).square(),
    )


def expm1(x: Any) -> Any:
    return _apply(x, iv_expm1, iv_exp, iv_exp)


def _power_log(u: Iv, a: Iv, k: int) -> Iv:
    """The range of ``x^a log(x)^k`` for ``x >= 0``, from that of ``u =
    log(x)``, whose lower end is minus infinity where ``x`` reaches 0;
    ``k`` is 0, 1 or 2.

    In ``a`` it rises where ``u^(k + 1) > 0`` and falls where that is below
    0, so that each end of the range has its own ``a``. In ``u``, ``e^(a
    u)`` rises; ``u e^(a u)`` falls down to ``-1 / (e a)`` at ``u = -1 / a``
    and rises from there; ``u^2 e^(a u)`` rises to ``4 / (e a)^2`` at ``-2 /
    a``, falls to 0 at 0, and rises (``a > 0``).
    """
    shape = np.broadcast_shapes(u.shape, a.shape)
    u = Iv(np.broadcast_to(u.lo, shape), np.broadcast_to(u.hi, shape))
    a = Iv(np.broadcast_to(a.lo, shape), np.broadcast_to(a.hi, shape))

    def at(v: Array, low: bool) -> Array:
        # An end of the range at ``u = v``, with the ``a`` that is worst
        if k == 1:
            power = a.lo if low else a.hi
        else:
            power = np.where((v < 0) == low, a.hi, a.lo)
        nothing = v == -np.inf
        w = Iv(np.where(nothing, 0.0, v))
        out = iv_exp(Iv(power) * w)
        if k:
            out = out * (w if k == 1 else w.square())
        return np.where(nothing, 0.0, out.lo if low else out.hi)

    with np.errstate(all="ignore"):
        low = np.minimum(at(u.lo, True), at(u.hi, True))
        high = np.maximum(at(u.lo, False), at(u.hi, False))
        rises = a.lo > 0
        if k == 1:
            # The lowest point, for the smallest a; next to it as well
            over = Iv(a.lo).inverse()
            turn = Iv(-over.hi, -over.lo)
            least = -(over * iv_exp(Iv(-1.0))).hi
            inside = (turn.hi >= u.lo) & (turn.lo <= u.hi)
            low = np.where(rises & inside, np.minimum(low, least), low)
        elif k == 2:
            over = Iv(a.lo).inverse() * 2.0
            most = (over.square() * iv_exp(Iv(-2.0))).hi
            inside = (-over.lo >= u.lo) & (-over.hi <= u.hi)
            high = np.where(rises & inside, np.maximum(high, most), high)
            low = np.where((u.lo <= 0) & (u.hi >= 0), 0.0, low)
        # With an a that is not above 0 the shape in u is another one: all
        # that is said then is what the two factors' ranges say
        plain = iv_exp(a * u)
        if k:
            plain = plain * (u if k == 1 else u.square())
    return Iv(np.where(rises, low, plain.lo), np.where(rises, high, plain.hi))


def power(x: Any, p: Any) -> Any:
    """``x ** p`` for ``x >= 0``, either of which may depend on the
    parameters. Where ``x`` reaches 0 its derivatives have a bound as long
    as the power they come to is above 0."""
    xv = x.v if isinstance(x, Jet) else _iv(x)
    a = p.v if isinstance(p, Jet) else _iv(p)
    u, less = iv_log(xv), a - 1.0
    # Undefined below 0; and 0^p jumps at p = 0, and is infinite below. Where
    # one of the two can be as large as one likes nothing is said of the
    # slopes either
    below = xv.lo < 0
    jumps = below | ((xv.lo <= 0) & (a.lo <= 0))
    jumps = jumps | _unbounded(xv) | _unbounded(a)
    order = min((k.order for k in (x, p) if isinstance(k, Jet)), default=0)

    def part(power: Iv, k: int) -> Iv:
        return _unless(jumps, _power_log(u, power, k))

    slopes: list[Iv] = []
    bends: dict[tuple[int, int], Iv] = {}
    if order:
        slopes = [a * part(less, 0), part(a, 1)]
    if order == 2:
        bends = {
            (0, 0): _unless(jumps, a * less * part(a - 2.0, 0)),
            (0, 1): part(less, 0) + a * part(less, 1),
            (1, 1): part(a, 2),
        }
    value = _unless(below, _power_log(u, a, 0))
    return chain_of([x, p], value, slopes, bends)


def log1mexp(x: Any) -> Any:
    """``log(1 - exp(-x))`` for ``x > 0``; minus infinity from 0 down. Its
    slope only falls and its second derivative only rises."""

    def above(f: Callable[[Iv], Iv], rises: bool) -> Callable[[Iv], Iv]:
        def enclosed(t: Iv) -> Iv:
            part = Iv(np.maximum(t.lo, 0.0), np.maximum(t.hi, 0.0))
            out = monotone(f, part, rises)
            none = t.hi <= 0
            return Iv(
                np.where(none, -np.inf, out.lo),
                np.where(none, np.inf, out.hi),
            )

        return enclosed

    def value(t: Iv) -> Iv:
        out = monotone(_log1mexp_at, Iv(np.maximum(t.lo, 0.0), t.hi))
        return Iv(out.lo, np.where(t.hi <= 0, -np.inf, out.hi))

    second = above(_log1mexp_second_at, False)
    return _apply(
        x, value, above(_inverse_expm1_at, False), lambda t: -second(t)
    )


def softplus(x: Any) -> Any:
    """``log(1 + exp(x))``"""
    return _apply(x, lambda t: monotone(_softplus_at, t), iv_expit, _bump)


def logaddexp(a: Any, b: Any) -> Any:
    """``log(exp(a) + exp(b))``, for a mixture's two components."""
    return b + softplus(a - b)


def log_sum_exp(z: Any, starts: "npt.ArrayLike | None" = None) -> Any:
    """The log of the sum of ``exp(z)`` over the rows, the last axis (kept),
    or over each run of rows that begins at ``starts``.

    Much closer than ``log(exp(z).sum())``. With ``p`` the rows' shares of
    the sum, the slope is the ``p``-weighted mean of the rows' slopes, and the
    second derivative the mean of theirs and the variance of the slopes. Both
    are worked out about a number ``k`` close to the mean, which nothing
    depends on: what the rows' slopes have in common then does not count.
    """
    v = z.v if isinstance(z, Jet) else _iv(z)
    shape = v.shape
    first = np.zeros(1, int) if starts is None else np.asarray(starts, int)
    runs = np.repeat(np.arange(first.size), np.diff(np.r_[first, shape[-1]]))

    def whole(x: Iv) -> Iv:
        return Iv(np.broadcast_to(x.lo, shape), np.broadcast_to(x.hi, shape))

    def total(x: Iv) -> Iv:
        return x.sum()[..., None] if starts is None else x.groups(first)

    v = whole(v)
    # From the largest, so that nothing overflows
    top = np.maximum.reduceat(v.hi, first, axis=-1)
    top = np.where(np.isfinite(top), top, 0.0)
    e = iv_exp(v - Iv(top[..., runs]))
    S = total(e)
    value = iv_log(S) + Iv(top)
    if not isinstance(z, Jet) or not z.order or not z.g:
        return Jet(value, order=z.order) if isinstance(z, Jet) else value
    lo, hi = Iv(e.lo), Iv(e.hi)
    rest = (Iv(S.lo)[..., runs] - lo).clip(low=0.0)
    more = (Iv(S.hi)[..., runs] - hi).clip(low=0.0)
    with np.errstate(all="ignore"):
        share = Iv((lo / (lo + more)).lo, (hi / (hi + rest)).hi)
        share = Iv(
            np.where(np.isfinite(share.lo), share.lo, 0.0),
            np.where(np.isnan(share.hi), 1.0, share.hi),
        ).clip(0.0, 1.0)
        near = share.mid
        near = near / np.add.reduceat(near, first, axis=-1)[..., runs]
    centred: dict[int, Iv] = {}
    off: dict[int, Iv] = {}
    one: dict[int, Iv] = {}
    for i, g in z.g.items():
        g = whole(g)
        k = np.add.reduceat(near * g.mid, first, axis=-1)
        k = np.where(np.isfinite(k), k, 0.0)
        centred[i] = g - Iv(k[..., runs])
        off[i] = total(share * centred[i])
        one[i] = off[i] + Iv(k)
    two: dict[tuple[int, int], Iv] = {}
    if z.order == 2:
        for key, h in z.h.items():
            _add_to(two, key, total(share * whole(h)))
        for i, a in centred.items():
            for j, b in centred.items():
                if i < j:
                    _add_to(two, (i, j), total(share * (a * b)))
                    _add_to(two, (i, j), -(off[i] * off[j]))
                elif i == j:
                    spread = total(share * a.square()) - off[i].square()
                    _add_to(two, (i, i), spread.clip(low=0.0))
    return Jet(value, one, two, z.order)


def log_expit(x: Any) -> Any:
    """``-log(1 + exp(-x))``"""
    return -softplus(-x)


def log_ndtr(z: Any) -> Any:
    """The log of the normal distribution function. Its slope only falls,
    and its second derivative, the variance of a normal cut off above at
    ``z`` less 1, only rises."""
    return _apply(
        z,
        lambda t: monotone(_log_ndtr_at, t),
        lambda t: monotone(_normal_hazard_at, t, False),
        lambda t: -monotone(_normal_bend_at, t, False),
    )


def intersect(a: Any, b: Any) -> Any:
    """What two enclosures of the same quantity leave, each derivative
    included.

    The overlap of two ranges of a slope can be bounded though neither is, and
    then it does not show that there is a slope (``docs/proofs/
    general_prover.rst``, Lemma 5). So a derivative gets a bounded range only
    where both ways have one. Where one way has bounded ranges for all of
    them and the other has not, those of the first are taken as they are."""

    def cut(x: Iv, y: Iv) -> Iv:
        return Iv(np.maximum(x.lo, y.lo), np.minimum(x.hi, y.hi))

    if not isinstance(a, Jet) or not isinstance(b, Jet):
        return cut(_iv(a), _iv(b))
    order = min(a.order, b.order)

    def loose(x: Jet) -> Any:
        parts = [*x.g.values(), *(x.h.values() if order > 1 else ())]
        return sum((_unbounded(part) for part in parts), np.False_)

    first, second = loose(a), loose(b)
    only_a, only_b = second & ~first, first & ~second
    # (0, as wide as rounding makes any that is worked out)
    hardly = Iv(-_TINY, _TINY)

    def each(x: "Iv | None", y: "Iv | None") -> Iv:
        if x is None:
            assert y is not None
            return choose(only_a, hardly, y)
        if y is None:
            return choose(only_b, hardly, x)
        out = _unless(_unbounded(x) | _unbounded(y), cut(x, y))
        return choose(only_a, x, choose(only_b, y, out))

    return Jet(
        cut(a.v, b.v),
        {i: each(a.g.get(i), b.g.get(i)) for i in {*a.g, *b.g}},
        {k: each(a.h.get(k), b.h.get(k)) for k in {*a.h, *b.h}},
        order,
    )


def log_ndtr_between(a: Any, b: Any) -> Any:
    """``log(Phi(b) - Phi(a))`` for ``a < b``, from the left tail and from
    the right."""
    upper, lower = log_ndtr(b), log_ndtr(-a)
    return intersect(
        upper + log1mexp(upper - log_ndtr(a)),
        lower + log1mexp(lower - log_ndtr(-b)),
    )


def _only_from(least: float, f: Callable[[Iv], Iv]) -> Callable[[Iv], Iv]:
    """``f``, and no bound for a range that reaches below ``least``."""

    def enclosed(t: Iv) -> Iv:
        below = t.lo < least
        if not np.any(below):
            return f(t)
        inside = Iv(np.where(below, 1.0, t.lo), np.where(below, 1.0, t.hi))
        return _unless(below, f(inside))

    return enclosed


def gammaln(x: Any) -> Any:
    """The log of the gamma function, for ``x > 0``. It is convex, its slope
    rises and its second derivative falls."""
    return _apply(
        x,
        _only_from(0.0, _iv_gammaln),
        _only_from(0.0, lambda t: monotone(_digamma_at, t)),
        _only_from(0.0, lambda t: monotone(_trigamma_at, t, False)),
    )


def log1p_ratio(y: Any) -> Any:
    """``log(1 + y) / y``, which is 1 at 0; no bound is given for a range
    that reaches below -1."""
    return _apply(
        y,
        _only_from(-1.0, lambda t: monotone(_log1p_ratio_at(0), t, False)),
        _only_from(-1.0, lambda t: monotone(_log1p_ratio_at(1), t)),
        _only_from(-1.0, lambda t: monotone(_log1p_ratio_at(2), t, False)),
    )


def exp_ratio(y: Any) -> Any:
    """``(1 - exp(-y)) / y``, which is 1 at 0."""
    return _apply(
        y,
        lambda t: monotone(_exp_ratio_at(0), t, False),
        lambda t: monotone(_exp_ratio_at(1), t),
        lambda t: monotone(_exp_ratio_at(2), t, False),
    )


# -- for other proofs ---------------------------------------------------------
#
# Pieces that a proof with bounds of its own works with (``univariate.
# parametric.fitters.offset_cells``, ``offset_formula``): each encloses its
# function at single numbers, but ``iv_bump``, which takes ranges.

HALF_LOG_2PI = _HALF_LOG_2PI
iv_bump = _bump
log1p_ratio_at = _log1p_ratio_at
normal_bend_at = _normal_bend_at
normal_hazard_at = _normal_hazard_at
digamma_at = _digamma_at
