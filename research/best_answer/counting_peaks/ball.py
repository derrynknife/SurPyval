"""Interval arithmetic on arrays, rounded outwards.

Every operation is rounded outwards by one step of the last digit. exp, log,
expm1 and log1p of numpy are ASSUMED right to 4 units of the last digit.
"""

import math

import numpy as np


def _dn(x, n=1):
    # one unit of the last digit is between 1.11e-16 and 2.23e-16 of |x|
    return x - (np.abs(x) * (2.3e-16 * n) + 1e-300)


def _up(x, n=1):
    return x + (np.abs(x) * (2.3e-16 * n) + 1e-300)


class I:
    __array_priority__ = 100

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, float)
        self.hi = self.lo if hi is None else np.asarray(hi, float)

    def __getitem__(self, k):
        return I(self.lo[k], self.hi[k])

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __add__(self, o):
        o = as_i(o)
        return I(_dn(self.lo + o.lo), _up(self.hi + o.hi))

    __radd__ = __add__

    def __sub__(self, o):
        return self + (-as_i(o))

    def __rsub__(self, o):
        return as_i(o) + (-self)

    def __mul__(self, o):
        o = as_i(o)
        p = [
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        ]
        return I(
            _dn(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3]))),
            _up(np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3]))),
        )

    __rmul__ = __mul__

    def inv(self):
        """1 / self for self > 0 (nan, which passes no test, elsewhere)."""
        ok = self.lo > 0
        with np.errstate(all="ignore"):
            return I(
                np.where(ok, _dn(1 / self.hi), np.nan),
                np.where(ok, _up(1 / self.lo), np.nan),
            )

    def __truediv__(self, o):
        return self * as_i(o).inv()

    def __rtruediv__(self, o):
        return as_i(o) * self.inv()

    def sq(self):
        a, b = np.abs(self.lo), np.abs(self.hi)
        low = np.where((self.lo <= 0) & (self.hi >= 0), 0.0, np.minimum(a, b))
        high = np.maximum(a, b)
        return I(np.maximum(_dn(low * low), 0.0), _up(high * high))

    def exp(self):
        return I(
            np.maximum(_dn(np.exp(self.lo), 4), 0), _up(np.exp(self.hi), 4)
        )

    def expm1(self):
        return I(_dn(np.expm1(self.lo), 4), _up(np.expm1(self.hi), 4))

    def log(self):
        return I(_dn(np.log(self.lo), 4), _up(np.log(self.hi), 4))

    def meet(self, o):
        """Both hold."""
        o = as_i(o)
        return I(np.maximum(self.lo, o.lo), np.minimum(self.hi, o.hi))


def as_i(x):
    return x if isinstance(x, I) else I(x)


def hull(a, b):
    return I(np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi))


def rising(f, x):
    """The range of a rising f, with f(point array) -> I."""
    return I(f(x.lo).lo, f(x.hi).hi)


def falling(f, x):
    return I(f(x.hi).lo, f(x.lo).hi)


def _series(u, first, n=14):
    """sum_j u^j / (first + j)! at points |u| <= 1/2, as I (Horner)."""
    d = float(math.factorial(first + n - 1))
    s = I(np.full_like(u, 1 / d)) * I(1 - 1e-15, 1 + 1e-15)
    for j in range(n - 2, -1, -1):
        # 1 / (first + j)!, right to one unit of the last digit
        c = 1 / float(math.factorial(first + j))
        s = s * u + I(c * (1 - 3e-16), c * (1 + 3e-16))
    return s + I(-1e-16, 1e-16)


def phi1(u):
    """(e^u - 1) / u, rising, at points."""
    u = np.asarray(u, float)
    small = np.abs(u) <= 0.5
    v = np.where(small, 1.0, u)
    big = I(v).expm1()
    big = I(
        np.where(v > 0, _dn(big.lo / v), _dn(big.hi / v)),
        np.where(v > 0, _up(big.hi / v), _up(big.lo / v)),
    )
    s = _series(np.where(small, u, 0.0), 1)
    return I(np.where(small, s.lo, big.lo), np.where(small, s.hi, big.hi))


def phi2(u):
    """(e^u - 1 - u) / u^2, rising, at points."""
    u = np.asarray(u, float)
    small = np.abs(u) <= 0.5
    v = np.where(small, 1.0, u)
    big = (I(v).expm1() - v) / I(v).sq()
    s = _series(np.where(small, u, 0.0), 2)
    return I(np.where(small, s.lo, big.lo), np.where(small, s.hi, big.hi))


def P1(x):
    return rising(phi1, as_i(x))


def P2(x):
    return rising(phi2, as_i(x))


def Q1(x):
    """1 / (1 - e^-x) - 1 / x = phi2(-x) / phi1(-x), rising from 1/2 to 1."""
    x = as_i(x)
    return rising(lambda p: phi2(-p) / phi1(-p), x)


def ell(e):
    """k (log k - psi(k)), e = 1 / sqrt(k)."""
    e2 = as_i(e).sq()
    top = 0.5 + e2 / 12.0
    return I((top - e2 * e2 * e2 / 120.0).lo, top.hi)


def ess(e):
    """k^2 psi'(k) - k."""
    e2 = as_i(e).sq()
    top = 0.5 + e2 / 6.0
    return I((top - e2 * e2 * e2 / 30.0).lo, top.hi)
