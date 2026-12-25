"""How far a copula's log-likelihood can curve up over a cell of its
parameter, whatever the parameter in the cell.

A row's log-likelihood is ``log P(theta)``, ``P`` the density, an
h-function (or its complement) or the mass of a quadrant. For each family
this module gives, over a cell of ``theta`` and a box of ``(u, v)``, the
range of the slope and a ceiling on the second derivative of ``log P``
(:class:`Curvature`), by interval arithmetic
(:mod:`surpyval.utils.intervals`) on formulas written so that each term
appears as few times as it can. ``_proof`` adds them up over the rows.

They are not another copy of the likelihood: its values come from the
family's own functions. Only its curvature is bounded here, which needs
formulas whose range over a cell is not much wider than their values.

Two facts serve every family.

- *A quadrant's mass is monotone in the parameter* (each family here is
  positively ordered; Nelsen 2006, section 4.4; Slepian's inequality for the
  Gaussian), so its range over a cell is between its values at the ends.
  All four quadrants at a point have, up to its sign, the derivative of
  ``C`` in ``theta``.
- *An interval is a box.* The likelihood ``P`` of a row known to an
  interval in one series, or both, is the integral over it of the ``P_s``
  of the rows observed at each point ``s``. With ``p`` the share of each,
  ``(log P)'' = E_p[(log P_s)''] + Var_p[(log P_s)']``, at most the highest
  ``(log P_s)''`` in the box and a quarter of the square of the range of
  ``(log P_s)'`` there.
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import numpy as np
from scipy.special import expit, log_ndtr

from surpyval.utils.intervals import (
    Interval,
    Jet,
    composed,
    exp,
    expm1,
    inverse,
    log,
    log1p,
    reciprocal,
    rising,
    square,
    widened,
)

#: The most that the functions below with a series are off by, as a share.
_SERIES = 1e-11


class Curvature(NamedTuple):
    """Over a cell of ``theta`` and a box of ``(u, v)``: the range of the
    slope of ``log P`` and the range of its second derivative."""

    slope: Interval
    bend: Interval


class Points(NamedTuple):
    """Rows (or boxes of rows) in the unit square, with the distance to
    its far side, which a probability near 1 would lose."""

    u: Interval
    ubar: Interval
    v: Interval
    vbar: Interval

    def swapped(self) -> Points:
        return Points(self.v, self.vbar, self.u, self.ubar)

    def turned(self) -> Points:
        """Seen from the opposite corner."""
        return Points(self.ubar, self.u, self.vbar, self.v)


def _neglog(a: Interval) -> Interval:
    """``-log a`` for ``a`` in (0, 1]."""
    r = rising(np.log, a)
    return Interval(np.maximum(-r.hi, 0.0), -r.lo)


def _of_log(f: Jet) -> Curvature:
    """The curvature of a function given as its log."""
    zero = Interval(np.zeros_like(f.v.lo))
    return Curvature(f.d or zero, f.dd or zero)


def _of_mass(mass: Interval, d: Interval, dd: Interval) -> Curvature:
    """That of the log of a ``mass`` with derivatives ``d`` and ``dd``."""
    r = reciprocal(mass)
    slope = d * r
    return Curvature(slope, dd * r - square(slope))


def _tighter(a: Curvature, b: Curvature) -> Curvature:
    """Both hold, so the narrower of each range does."""

    def both(p: Interval, q: Interval) -> Interval:
        return Interval(np.fmax(p.lo, q.lo), np.fmin(p.hi, q.hi))

    return Curvature(both(a.slope, b.slope), both(a.bend, b.bend))


def _tightest(found: list) -> Curvature:
    return functools.reduce(_tighter, found)


# -- functions with a removable singularity ---------------------------------


def _mean_reciprocals(x: Any) -> tuple:
    """``h(x) = -log(1 - x) / x``, the integral of ``1 / (1 - x s)`` over
    ``s`` from 0 to 1, and its first two derivatives, for ``x < 1``. Each
    rises with ``x``: ``s^k / (1 - x s)^(k + 1)`` does."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 0.25
    y = np.where(small, 0.5, x)
    with np.errstate(all="ignore"):
        r = 1.0 / (1.0 - y)
        h = -np.log1p(-y) / y
        d = (r - h) / y
        dd = (r * r - 2.0 * d) / y
    if small.any():
        j = np.arange(26.0)
        s = np.where(small, x, 0.0)
        c = (1 / (j + 1), (j + 1) / (j + 2), (j + 1) * (j + 2) / (j + 3))
        h, d, dd = (
            np.where(small, np.polyval(a[::-1], s), b)
            for a, b in zip(c, (h, d, dd))
        )
    over = x >= 1.0
    if over.any():
        h, d, dd = (np.where(over, np.inf, a) for a in (h, d, dd))
    return h, d, dd


def _mean_reciprocal(x: Jet) -> Jet:
    """:func:`_mean_reciprocals` of a jet."""
    lo, hi = _mean_reciprocals(x.v.lo), _mean_reciprocals(x.v.hi)
    return composed(x, *(widened(a, b, _SERIES) for a, b in zip(lo, hi)))


def _discounts(x: Any) -> tuple:
    """The integrals of ``s^k e^(-x s)`` over ``s`` from 0 to 1, for ``k``
    = 0, 1 and 2, at any ``x``."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1.0
    y = np.where(small, 2.0, x)
    with np.errstate(all="ignore"):
        e = np.exp(-y)
        a = -np.expm1(-y) / y
        b = (a - e) / y
        c = (2.0 * b - e) / y
    if small.any():
        s = np.where(small, -x, 0.0)
        j = np.arange(20.0)
        f = np.cumprod(np.r_[1.0, j[1:]])
        a, b, c = (
            np.where(small, np.polyval((1 / (f * (j + k)))[::-1], s), z)
            for k, z in ((1, a), (2, b), (3, c))
        )
    return a, b, c


def _discount(lo: Any, hi: Any, t: Interval) -> Jet:
    """``g(theta) = (1 - e^(-theta t)) / theta``, the integral of
    ``e^(-theta s)`` over ``s`` from 0 to ``t``: it and its derivatives,
    those of ``(-s)^k e^(-theta s)``, are monotone in ``theta`` and in
    ``t``."""
    a = _discounts(hi * t.lo)
    b = _discounts(lo * t.hi)
    v, d, dd = (
        widened(p * t.lo**k, q * t.hi**k, _SERIES)
        for k, (p, q) in enumerate(zip(a, b), 1)
    )
    return Jet(v, -d, dd)


def _log_one_less(lo: Any, hi: Any, b: Interval) -> Jet:
    """``log(1 - e^(-theta b))``: its slope ``b / (e^(theta b) - 1)`` and
    its second derivative ``-(b / (2 sinh(theta b / 2)))^2`` are monotone in
    ``theta`` and in ``b``, so their ranges are exact."""
    x, y = lo * b.lo, hi * b.hi
    return Jet(
        widened(np.log(-np.expm1(-x)), np.log(-np.expm1(-y)), _SERIES),
        widened(b.hi / np.expm1(y), b.lo / np.expm1(x), _SERIES),
        widened(
            -((0.5 * b.lo / np.sinh(0.5 * x)) ** 2),
            -((0.5 * b.hi / np.sinh(0.5 * y)) ** 2),
            _SERIES,
        ),
    )


def _log_softplus(s: Jet) -> Jet:
    """``G(s) = log log(1 + e^s)``. It rises, its slope ``G' = p / log(1 +
    e^s)``, ``p = 1/(1 + e^-s)``, falls from 1 to 0, and ``G'' = G' (1 - p -
    G')`` is not positive: accurate however small ``e^s`` is."""

    def value(x: Any) -> Any:
        return np.where(x < -36.0, x, np.log(np.logaddexp(0.0, x)))

    def slope(x: Any) -> Any:
        return np.exp(-np.logaddexp(0.0, -x) - value(x))

    d = widened(slope(s.v.hi), slope(s.v.lo), _SERIES)
    q = widened(expit(-s.v.hi), expit(-s.v.lo), _SERIES)
    dd = d * (q - d)
    return composed(
        s,
        widened(value(s.v.lo), value(s.v.hi), _SERIES),
        d,
        Interval(dd.lo, np.minimum(dd.hi, 0.0)),
    )


def _log_chance(r: Jet) -> Jet:
    """``H(r) = log(1 - e^(-m))``, ``m = e^r``. It rises, its slope ``H' = m
    / (e^m - 1)`` falls from 1 to 0, and ``H'' = H' (1 - m - H')`` is not
    positive."""

    def value(x: Any) -> Any:
        return np.where(x < -36.0, x, np.log(-np.expm1(-np.exp(x))))

    def slope(x: Any) -> Any:
        m = np.exp(np.maximum(x, -36.0))
        return np.where(m > 700.0, 0.0, m / np.expm1(np.minimum(m, 700.0)))

    m = rising(np.exp, r.v)
    d = widened(slope(r.v.hi), slope(r.v.lo), _SERIES)
    dd = d * (-(m + d) + 1.0)
    return composed(
        r,
        widened(value(r.v.lo), value(r.v.hi), _SERIES),
        d,
        Interval(dd.lo, np.minimum(dd.hi, 0.0)),
    )


def _softplus(s: Jet) -> Jet:
    """``log(1 + e^s)``, with the slope ``p = 1/(1 + e^-s)`` and the second
    derivative ``p (1 - p)``."""
    d = widened(expit(s.v.lo), expit(s.v.hi), _SERIES)
    return composed(
        s,
        rising(lambda x: np.logaddexp(0.0, x), s.v, _SERIES),
        d,
        d * widened(expit(-s.v.hi), expit(-s.v.lo), _SERIES),
    )


def _mean_exp(a: Jet) -> Jet:
    """``(e^a - 1)/a``, the integral of ``e^(a s)`` over ``s`` from 0 to 1,
    whose derivatives, those of ``s^k e^(a s)``, rise too."""
    lo, hi = _discounts(-a.v.lo), _discounts(-a.v.hi)
    return composed(a, *(widened(p, q, _SERIES) for p, q in zip(lo, hi)))


# -- the families -----------------------------------------------------------


class Cells:
    """A family over cells of its parameter, from ``lo`` to ``hi`` (columns:
    one row per cell), each method taking :class:`Points` (one column
    each)."""

    #: Where a family has one form for cells below a parameter and another
    #: for those above it, that parameter: its cells are given a side at a
    #: time.
    SWITCH: float | None = None

    def __init__(self, lo: Any, hi: Any) -> None:
        self.lo, self.hi = lo, hi
        self.near = self.SWITCH is not None and lo.min() < self.SWITCH
        self.t = Jet(Interval(lo, hi), Interval(np.ones_like(lo)))

    def density(self, p: Points) -> Curvature:
        """Observed in both series."""
        raise NotImplementedError

    def below_given(self, p: Points) -> Curvature:
        """``P(V <= v | U = u)``."""
        raise NotImplementedError

    def above_given(self, p: Points) -> Curvature:
        """``P(V > v | U = u)``."""
        raise NotImplementedError

    def cdf_slopes(self, p: Points) -> tuple[Interval, Interval]:
        """``C'`` and ``C''``, in the parameter."""
        raise NotImplementedError

    def side(self, p: Points) -> Curvature | None:
        """``P(U <= u, V > v)``, for a family with a form that keeps its
        relative accuracy where it is small."""
        return None

    def quadrant(self, p: Points, sign: float, mass: Interval) -> Curvature:
        """A quadrant with the ``mass`` given, ``C`` times ``sign`` and
        what does not depend on the parameter."""
        d, dd = self.cdf_slopes(p)
        return _of_mass(mass, d * sign, dd * sign)


def _complement(f: Jet) -> Curvature:
    """The curvature of ``log(1 - e^f)``, for ``f`` below 0."""
    f = Jet(Interval(f.v.lo, np.minimum(f.v.hi, 0.0)), f.d, f.dd)
    g = exp(f)
    assert g.d is not None and g.dd is not None
    top = f.v.hi
    mass = widened(-np.expm1(top), -np.expm1(np.minimum(f.v.lo, 0.0)))
    return _of_mass(mass, -g.d, -g.dd)


def _not_above(f: Jet, g: Jet) -> Jet:
    """``f``, whose value is that of ``g`` too."""
    lo, hi = np.fmax(f.v.lo, g.v.lo), np.fmin(f.v.hi, g.v.hi)
    return Jet(Interval(lo, hi), f.d, f.dd)


def _slopes_of_exp(f: Jet) -> tuple[Interval, Interval]:
    """The first two derivatives of ``e^f``."""
    g = exp(f)
    assert g.d is not None and g.dd is not None
    return g.d, g.dd


def _both_slopes(a: tuple, b: tuple) -> tuple[Interval, Interval]:
    d, dd = (
        Interval(np.fmax(p.lo, q.lo), np.fmin(p.hi, q.hi))
        for p, q in zip(a, b)
    )
    return d, dd


def _least_most(a: Interval, b: Interval) -> tuple[Interval, Interval]:
    return (
        Interval(np.minimum(a.lo, b.lo), np.minimum(a.hi, b.hi)),
        Interval(np.maximum(a.lo, b.lo), np.maximum(a.hi, b.hi)),
    )


def _gap(least: Interval, most: Interval) -> Jet:
    """``most - least``, which is not negative."""
    d = most - least
    return Jet(Interval(np.maximum(d.lo, 0.0), d.hi))


class ClaytonCells(Cells):
    """With ``a = -log u``, ``b = -log v``, ``m`` the larger and ``E =
    e^(theta a) + e^(theta b) - 1``:

        log c  = log(1 + theta) + (1 + theta)(a + b) - (2 + 1/theta) log E
        log dC/du = (1 + theta) a - (1 + 1/theta) log E
        log C  = -(1/theta) log E

    where ``log E = theta m + q``, ``q = log(1 + e^(-theta |a - b|) -
    e^(-theta m))``; and near ``theta = 0``, ``log E = theta R``, with
    ``R = s h(-theta s)``, ``s`` the sum of ``(e^(theta a) - 1)/theta`` and
    the same of ``b``."""

    SWITCH = 1.0

    def _large(self, p: Points) -> tuple:
        a, b = _neglog(p.u), _neglog(p.v)
        least, most = _least_most(a, b)
        d = _gap(least, most)
        t = self.t
        q = log1p(exp(-(t * d)) - exp(-(t * Jet(most))))
        return a, b, d, most, q, inverse(t) * q

    def _near(self, a: Interval, b: Interval) -> Jet:
        """``R``."""
        lo, hi = -self.hi, -self.lo
        s = _discount(lo, hi, a) + _discount(lo, hi, b)
        # (as functions of -theta)
        assert s.d is not None
        s = Jet(s.v, -s.d, s.dd)
        return s * _mean_reciprocal(-(self.t * s))

    def _forms(self, p: Points, large: Any, near: Any) -> Curvature:
        out = large()
        if self.near:
            out = _tighter(out, near())
        return out

    def density(self, p: Points) -> Curvature:
        t = self.t
        rise = log(t + 1.0)

        def large() -> Curvature:
            _, _, d, _, q, r = self._large(p)
            return _of_log(rise - t * d - q * 2.0 - r)

        def near() -> Curvature:
            a, b = _neglog(p.u), _neglog(p.v)
            r = self._near(a, b)
            return _of_log(rise + t * Jet(a + b) - (t * 2.0 + 1.0) * r)

        return self._forms(p, large, near)

    def _log_h(self, p: Points) -> list:
        t = self.t
        a, b, _, most, q, r = self._large(p)
        short = a - most
        short = Interval(short.lo, np.minimum(short.hi, 0.0))
        out = [(t + 1.0) * Jet(short) - q - r]
        if self.near:
            out.append((t + 1.0) * (Jet(a) - self._near(a, b)))
        # The same as -(1 + 1/theta) log(1 + e^(theta (b - a)) (1 -
        # e^(-theta b))), which is below 0 however wide the cell
        out.append(-((t + 1.0) * self._over(a, b)))
        return out

    def _over(self, a: Interval, b: Interval) -> Jet:
        """``log(1 + e^(theta (b - a)) (1 - e^(-theta b))) / theta``, which
        has no singularity at 0."""
        t = self.t
        w = exp(t * Jet(b - a)) * _discount(self.lo, self.hi, b)
        return w * _mean_reciprocal(-(t * w))

    def side(self, p: Points) -> Curvature:
        # u (1 - (1 + w)^(-1/theta))
        w = self._over(_neglog(p.u), _neglog(p.v))
        small = self._log_over(p) - log(self.t)
        return _tighter(
            _complement(-w),
            _of_log(_log_chance(small)),
        )

    def below_given(self, p: Points) -> Curvature:
        return _tightest([_of_log(f) for f in self._log_h(p)])

    def _log_over(self, p: Points) -> Jet:
        """The log of ``log(1 + e^(theta (b - a)) (1 - e^(-theta b)))``."""
        a, b = _neglog(p.u), _neglog(p.v)
        return _log_softplus(
            self.t * Jet(b - a) + _log_one_less(self.lo, self.hi, b)
        )

    def above_given(self, p: Points) -> Curvature:
        f = self._log_h(p)
        small = self._log_over(p) + log(inverse(self.t) + 1.0)
        return _tightest(
            [_complement(_not_above(g, f[-1])) for g in f]
            + [_of_log(_log_chance(small))]
        )

    def cdf_slopes(self, p: Points) -> tuple[Interval, Interval]:
        a, b, _, most, _, r = self._large(p)
        out = _slopes_of_exp(-(Jet(most) + r))
        if self.near:
            out = _both_slopes(out, _slopes_of_exp(-self._near(a, b)))
        return out


class GumbelCells(Cells):
    """With ``x = -log u``, ``y = -log v``, ``m`` the larger, ``d`` the
    distance between their logs, and ``w = log(1 + e^(-theta d)) / theta``,
    so that ``A = m e^w``:

        log c = -A - (theta - 1) d + (1 - 2 theta) w + log(A + theta - 1)
                + terms without theta
        log dC/du = -A + x + (theta - 1)(log x - log m - w)
        C = e^(-A)"""

    def _parts(self, p: Points) -> tuple:
        x, y = _neglog(p.u), _neglog(p.v)
        least, most = _least_most(rising(np.log, x), rising(np.log, y))
        d = _gap(least, most)
        w = inverse(self.t) * log1p(exp(-(self.t * d)))
        return x, most, d, w, exp(Jet(most) + w)

    def density(self, p: Points) -> Curvature:
        _, _, d, w, A = self._parts(p)
        k = self.t + -1.0
        return _of_log(log(A + k) - A - k * d - (self.t * 2.0 + -1.0) * w)

    def _log_h(self, p: Points) -> list:
        x, most, _, w, A = self._parts(p)
        log_x = rising(np.log, x)
        short = log_x - most
        short = Interval(short.lo, np.minimum(short.hi, 0.0))
        k = self.t + -1.0
        out = [k * (Jet(short) - w) - A + Jet(x)]
        # The same as -x (e^W - 1) - (theta - 1) W, W = log(A/x), which
        # is below 0 however wide the cell
        W = self._over(p)
        out.append(-(Jet(x) * expm1(W)) - k * W)
        return out

    def _over(self, p: Points) -> Jet:
        """``log(A/x)``."""
        x, y = (rising(np.log, _neglog(s)) for s in (p.u, p.v))
        return inverse(self.t) * log1p(exp(self.t * Jet(y - x)))

    def side(self, p: Points) -> Curvature:
        # u (1 - e^(x - A))
        W, more = self._log_over(p)
        return _tighter(
            _complement(-(Jet(_neglog(p.u)) * expm1(self._over(p)))),
            _of_log(_log_chance(W + more)),
        )

    def below_given(self, p: Points) -> Curvature:
        return _tightest([_of_log(f) for f in self._log_h(p)])

    def _log_over(self, p: Points) -> tuple[Jet, Jet]:
        """The logs of ``W = log(A/x)`` and of ``x (e^W - 1)/W``."""
        x, y = (rising(np.log, _neglog(s)) for s in (p.u, p.v))
        W = _log_softplus(self.t * Jet(y - x)) - log(self.t)
        return W, log(_mean_exp(self._over(p))) + Jet(x)

    def above_given(self, p: Points) -> Curvature:
        f = self._log_h(p)
        W, more = self._log_over(p)
        small = W + log(exp(more) + self.t + -1.0)
        return _tightest(
            [_complement(_not_above(g, f[-1])) for g in f]
            + [_of_log(_log_chance(small))]
        )

    def cdf_slopes(self, p: Points) -> tuple[Interval, Interval]:
        return _slopes_of_exp(-self._parts(p)[4])


class JoeCells(Cells):
    """With ``x = -log(1 - u)``, ``y = -log(1 - v)``, ``n`` the smaller,
    ``m`` the larger, ``d`` their distance and ``q = log(1 + e^(-theta d) -
    e^(-theta m))``, so that ``A = e^(q - theta n)``:

        log c = -(theta - 1) d + (1/theta - 2) q + log(A + theta - 1)
                + terms without theta
        log dC/du = -(theta - 1)(x - n) + log(1 - e^(-theta y))
                    + (1/theta - 1) q
        1 - C = e^(q/theta - n)"""

    def _parts(self, p: Points) -> tuple:
        x, y = _neglog(p.ubar), _neglog(p.vbar)
        least, most = _least_most(x, y)
        d = _gap(least, most)
        t = self.t
        q = log1p(exp(-(t * d)) - exp(-(t * Jet(most))))
        return x, y, least, d, q, inverse(t)

    def density(self, p: Points) -> Curvature:
        _, _, least, d, q, r = self._parts(p)
        k = self.t + -1.0
        A = exp(q - self.t * Jet(least))
        return _of_log((r + -2.0) * q - k * d + log(A + k))

    def _log_h(self, p: Points) -> list:
        x, y, least, _, q, r = self._parts(p)
        over = x - least
        over = Interval(np.maximum(over.lo, 0.0), over.hi)
        t, k = self.t, self.t + -1.0
        # log(1 - e^(-theta y)) = log theta + log of a discount
        g = log(_discount(self.lo, self.hi, y)) + log(t)
        out = [g - k * Jet(over) + (r + -1.0) * q]
        # The same as log b - (1 - 1/theta) W, b = 1 - e^(-theta y), W =
        # log(1 + (1 - e^(-theta x)) e^(theta (x - y))): both are below 0
        # however wide the cell
        b = rising(lambda s: np.log(-np.expm1(-s)), t.v * y)
        g = Jet(Interval(b.lo, np.minimum(b.hi, 0.0)), g.d, g.dd)
        out.append(g + (r + -1.0) * self._over(x, y))
        return out

    def _over(self, x: Interval, y: Interval) -> Jet:
        t = self.t
        w = exp(t * Jet(x - y)) * t * _discount(self.lo, self.hi, x)
        return log1p(w)

    def side(self, p: Points) -> Curvature:
        # (1 - u) (e^(W/theta) - 1)
        x, y = _neglog(p.ubar), _neglog(p.vbar)
        w = inverse(self.t) * self._over(x, y)
        small = self._log_over(x, y) - log(self.t) + log(_mean_exp(w))
        return _tighter(_of_log(log(expm1(w))), _of_log(small))

    def below_given(self, p: Points) -> Curvature:
        return _tightest([_of_log(f) for f in self._log_h(p)])

    def _log_over(self, x: Interval, y: Interval) -> Jet:
        """The log of ``W``."""
        return _log_softplus(
            self.t * Jet(x - y) + _log_one_less(self.lo, self.hi, x)
        )

    def above_given(self, p: Points) -> Curvature:
        f = self._log_h(p)
        # e^(-theta y) + b (1 - e^(-(1 - 1/theta) W)), a sum of two chances
        x, y = _neglog(p.ubar), _neglog(p.vbar)
        t = self.t
        one = -(t * Jet(y))
        two = _log_one_less(self.lo, self.hi, y) + _log_chance(
            self._log_over(x, y) + log(-inverse(t) + 1.0)
        )
        return _tightest(
            [_complement(_not_above(g, f[-1])) for g in f]
            + [_of_log(one + _softplus(two - one))]
        )

    def cdf_slopes(self, p: Points) -> tuple[Interval, Interval]:
        _, _, least, _, q, r = self._parts(p)
        d, dd = _slopes_of_exp(r * q - Jet(least))
        return -d, -dd


class FrankCells(Cells):
    """For ``theta >= 0`` (a negative one is the family seen from the
    side, ``C_-theta(u, v) = u - C_theta(u, 1 - v)``). With ``g(t) = (1 -
    e^(-theta t))/theta`` and ``W = g(u) g(v)/g(1)``,

        C = W h(theta W)
        dC/du = e^(-theta u) g(v) / (g(1) (1 - theta W))

    and, from ``theta = 0.8`` on, with ``u`` the smaller of the two and ``q =
    e^(-theta (v - u)) - e^(-theta v) - e^(-theta (1 - u))``,

        C = u - (log(1 + q) - log(1 - e^(-theta))) / theta
        dC/du = (1 - e^(-theta v)) e^(-theta (u - v)^+) / (1 + q).

    The density's curvature is at most that of ``log(sinh(theta/2) /
    (theta/2))``, whatever ``(u, v)``: ``research/best_answer/copulas``."""

    SWITCH = 0.8

    def _w(self, p: Points) -> tuple:
        gu, gv, g1 = (
            _discount(self.lo, self.hi, s)
            for s in (p.u, p.v, Interval(np.ones(1)))
        )
        w = gu * gv * inverse(g1)
        return w, self.t * w, gv, g1

    def _q(self, p: Points) -> tuple:
        least, most = _least_most(p.u, p.v)
        # 1 less the smaller of the two is the larger of 1 - u and 1 - v
        _, far = _least_most(p.ubar, p.vbar)
        d = _gap(least, most)
        t = self.t
        q = exp(-(t * d)) - exp(-(t * Jet(most))) - exp(-(t * Jet(far)))
        return least, log1p(q)

    def density(self, p: Points) -> Curvature:
        t = self.t
        if self.near:
            _, x, _, g1 = self._w(p)
            out = _of_log(-log(g1) - t * Jet(p.u + p.v) - log(-x + 1.0) * 2.0)
        else:
            # c = theta (1 - e^-theta) e^(-theta |u - v|) / (1 + q)^2. The
            # second derivative of the log of the first two rises.
            _, q = self._q(p)
            assert q.d is not None and q.dd is not None
            slope = rising(
                lambda s: -(1.0 / s + 1.0 / np.expm1(s)), t.v, _SERIES
            )
            bend = rising(
                lambda s: -1.0 / s**2 - 0.25 / np.sinh(0.5 * s) ** 2,
                t.v,
                _SERIES,
            )
            gap = _gap(*_least_most(p.u, p.v)).v
            out = Curvature(-slope - gap - q.d * 2.0, bend - q.dd * 2.0)
        # -2 log(M/theta) is concave and log(sinh(theta/2)/(theta/2)) has
        # the curvature below, which falls as theta grows
        top = _log_sinhc_bend(self.lo)
        return Curvature(
            out.slope, Interval(out.bend.lo, np.fmin(out.bend.hi, top))
        )

    def _log_h(self, p: Points) -> Jet:
        t = self.t
        if self.near:
            _, x, gv, g1 = self._w(p)
            return log(gv) - log(g1) - t * Jet(p.u) - log(-x + 1.0)
        over = p.u - p.v
        over = Interval(np.maximum(over.lo, 0.0), np.maximum(over.hi, 0.0))
        gv = _discount(self.lo, self.hi, p.v)
        return log(gv) + log(t) - t * Jet(over) - self._q(p)[1]

    def below_given(self, p: Points) -> Curvature:
        return _of_log(self._log_h(p))

    def above_given(self, p: Points) -> Curvature:
        return self.below_given(p.turned())

    def side(self, p: Points) -> Curvature:
        # C at -theta, (u, 1 - v): W h(-theta W), with (e^(theta t) -
        # 1)/theta = e^(theta t) g(t) for each g(t)
        gu, gv, g1 = (
            _discount(self.lo, self.hi, s)
            for s in (p.u, p.vbar, Interval(np.ones(1)))
        )
        w = exp(self.t * Jet(p.u - p.v)) * gu * gv * inverse(g1)
        out = _of_log(log(w) + log(_mean_reciprocal(-(self.t * w))))
        # and log(1 + theta W)/theta
        one = Interval(np.ones(1))
        Y = self.t * Jet(p.u - p.v) - _log_one_less(self.lo, self.hi, one)
        for q in (p.u, p.vbar):
            Y = Y + _log_one_less(self.lo, self.hi, q)
        return _tighter(out, _of_log(_log_softplus(Y) - log(self.t)))

    def cdf_slopes(self, p: Points) -> tuple[Interval, Interval]:
        if self.near:
            w, x, _, _ = self._w(p)
            f = w * _mean_reciprocal(x)
        else:
            f = inverse(self.t) * (log1p(-exp(-self.t)) - self._q(p)[1])
        assert f.d is not None and f.dd is not None
        return f.d, f.dd


def _log_sinhc_bend(t: Any) -> Any:
    """The second derivative of ``log(sinh(t/2)/(t/2))``, ``1/t^2 - 1/(4
    sinh(t/2)^2)``, from above: the variance of a uniform tilted by ``e^(t
    s)``, 1/12 at 0 and falling."""
    t = np.asarray(t, dtype=float)
    small = t < 0.5
    y = np.where(small, 1.0, t)
    with np.errstate(over="ignore"):
        out = 1.0 / (y * y) - 0.25 / np.sinh(0.5 * y) ** 2
    # (1/12 - t^2/240 + t^4/6048 - ..., below its first and third terms)
    near = 1 / 12 - t * t / 240 + t**4 / 6048
    return np.where(small, near, out) * (1.0 + 1e-12)


class AMHCells(Cells):
    """With ``D = 1 - theta m``, ``m = (1 - u)(1 - v)``:

        c = (1 + theta (u + v + u v - 2) + theta^2 m) / D^3
        dC/du = v (1 - theta (1 - v)) / D^2
        1 - dC/du = (1 - v) (1 + theta (v - 2 (1 - u))
                             + theta^2 (1 - u)^2 (1 - v)) / D^2
        C = u v / D

    The slope of ``-log(1 - theta m)`` is ``1/(1/m - theta)``, and its
    second derivative the square of that, whose ranges are exact."""

    def _over(self, p: Points, k: float) -> tuple[Interval, Interval]:
        """The slope and the second derivative of ``-k log D``."""
        m = p.ubar * p.vbar
        r = reciprocal(reciprocal(m) - self.t.v)
        r = Interval(np.maximum(r.lo, 0.0), r.hi)
        return r * k, square(r) * k

    def _with(self, f: Curvature, p: Points, k: float) -> Curvature:
        d, dd = self._over(p, k)
        return Curvature(f.slope + d, f.bend + dd)

    def _quadratic(self, b: Interval, c: Interval, least: Any) -> Curvature:
        """The curvature of ``log N``, ``N = 1 + b theta + c theta^2``, a
        number that is not below ``least``."""
        t = self.t.v
        N = (b + t * c) * t + 1.0
        N = Interval(np.fmax(N.lo, least), N.hi)
        r = reciprocal(N)
        d = b + t * c * 2.0
        # N'' / N - (N'/N)^2, which is also (4 c - b^2)/N^2 - 2 c/N
        slope = d * r
        one = c * r * 2.0 - square(slope)
        two = (c * 4.0 - square(b)) * square(r) - c * r * 2.0
        return _tighter(Curvature(slope, one), Curvature(slope, two))

    def density(self, p: Points) -> Curvature:
        far, sbar = p.ubar * p.vbar, p.ubar + p.vbar
        # Its least: for theta >= 0 it is (1 - theta)(1 - theta + theta (u
        # + v)) + theta (1 + theta) u v, and for theta = -r it is (1 - r)(1 -
        # r m) + 2 r (2 - u - v)
        lo, hi = self.lo, self.hi
        s, q = p.u + p.v, p.u * p.v
        up = (1.0 - hi) * (1.0 - hi + np.maximum(lo, 0.0) * s.lo)
        up = up + np.maximum(lo, 0.0) * (1.0 + lo) * q.lo
        r = np.maximum(-hi, 0.0)
        down = (1.0 + lo) * (1.0 + lo * far.hi) + 2.0 * r * sbar.lo
        least = np.where(lo >= 0, up, np.where(hi <= 0, down, -np.inf))
        f = self._quadratic(s + q - 2.0, far, least * (1.0 - 1e-12))
        return self._with(f, p, 3.0)

    def below_given(self, p: Points) -> Curvature:
        r = reciprocal(reciprocal(p.vbar) - self.t.v)
        r = Interval(np.maximum(r.lo, 0.0), r.hi)
        return self._with(Curvature(-r, -square(r)), p, 2.0)

    def above_given(self, p: Points) -> Curvature:
        # The numerator is (1 - theta (1 - u))^2 + theta v (1 - theta (1 -
        # u)^2), for theta >= 0
        lo, hi = self.lo, self.hi
        a = 1.0 - hi * p.ubar.hi
        least = a * a + np.maximum(lo, 0.0) * p.v.lo * (
            1.0 - hi * p.ubar.hi**2
        )
        f = self._quadratic(
            p.v - p.ubar * 2.0,
            square(p.ubar) * p.vbar,
            np.where(lo >= 0, least * (1.0 - 1e-12), -np.inf),
        )
        return self._with(f, p, 2.0)

    def side(self, p: Points) -> Curvature:
        # u (1 - v) (1 - theta (1 - u)) / D
        r = reciprocal(reciprocal(p.ubar) - self.t.v)
        r = Interval(np.maximum(r.lo, 0.0), r.hi)
        return self._with(Curvature(-r, -square(r)), p, 1.0)

    def cdf_slopes(self, p: Points) -> tuple[Interval, Interval]:
        r, rr = self._over(p, 1.0)
        C = p.u * p.v * reciprocal(-(self.t.v * (p.ubar * p.vbar)) + 1.0)
        return C * r, C * rr * 2.0


class GaussianCells(Cells):
    """In ``z = atanh(rho)``, with ``a`` and ``b`` the normal scores and
    ``w = b cosh z - a sinh z`` (``(b - rho a)/sqrt(1 - rho^2)``), which is
    its own second derivative:

        log c = log cosh z - (a^2 + b^2) (cosh 2z - 1)/4 + a b sinh(2z)/2
        dC/du = Phi(w)
        dC/dz = e^(-(a^2 + w^2)/2) / (2 pi cosh z)

    (the last is Plackett's identity, 1954). The boxes of ``u`` and ``v``
    are of the scores here: ``Points.ubar`` and ``vbar`` are not used."""

    def __init__(self, lo: Any, hi: Any) -> None:
        super().__init__(lo, hi)
        c = np.cosh(lo), np.cosh(hi)
        self.sinh = rising(np.sinh, self.t.v)
        self.cosh = widened(
            np.where((lo <= 0) & (hi >= 0), 1.0, np.minimum(*c)),
            np.maximum(*c),
        )
        self.tanh = rising(np.tanh, self.t.v)

    def bend_of_sums(self, n: float, squares: float, cross: float) -> Any:
        """The most that ``n`` rows observed in both series curve up,
        together: from the sums of ``a^2 + b^2`` and of ``a b`` alone,
        ``n / cosh^2 z - squares cosh 2z + 2 cross sinh 2z``, the last two
        as ``-(p e^(2z) + q e^(-2z))/2`` with ``p`` the sum of ``(a -
        b)^2`` and ``q`` that of ``(a + b)^2``."""
        p = max(squares - 2.0 * cross, 0.0)
        q = max(squares + 2.0 * cross, 0.0)
        # convex in z, and least where e^(4z) = q/p
        with np.errstate(divide="ignore"):
            at = 0.25 * (np.log(q) - np.log(p)) if p + q > 0 else 0.0
        at = np.clip(at, self.lo, self.hi)
        down = 0.5 * (p * np.exp(2.0 * at) + q * np.exp(-2.0 * at))
        slack = 1e-12 * (n + down + squares)
        return n / self.cosh.lo**2 - down + slack

    def density(self, p: Points) -> Curvature:
        # log cosh z - ((a - b)^2 e^(2z) + (a + b)^2 e^(-2z))/8 + a constant
        t = self.t.v
        dbl = Interval(2.0 * t.lo, 2.0 * t.hi)
        less, more = square(p.u - p.v), square(p.u + p.v)
        up = rising(np.exp, dbl)
        down = rising(np.exp, -dbl)
        sech2 = reciprocal(square(self.cosh))
        return Curvature(
            self.tanh + (more * down - less * up) * 0.25,
            sech2 - (more * down + less * up) * 0.5,
        )

    def _w(self, p: Points) -> tuple[Interval, Interval]:
        w = p.v * self.cosh - p.u * self.sinh
        return w, p.v * self.sinh - p.u * self.cosh

    def below_given(self, p: Points) -> Curvature:
        w, dw = self._w(p)
        # The slope of log Phi falls from infinity to 0, and is above -w
        slope = widened(_mills(w.hi), _mills(w.lo), _SERIES)
        with np.errstate(invalid="ignore"):
            bend = -(slope * (slope + w))
        bend = Interval(np.maximum(bend.lo, -1.0), np.minimum(bend.hi, 0.0))
        return Curvature(slope * dw, bend * square(dw) + slope * w)

    def above_given(self, p: Points) -> Curvature:
        return self.below_given(Points(-p.u, p.ubar, -p.v, p.vbar))

    def cdf_slopes(self, p: Points) -> tuple[Interval, Interval]:
        w, dw = self._w(p)
        half = (square(p.u) + square(w)) * -0.5
        top = rising(np.exp, half)
        d = top * reciprocal(self.cosh * (2.0 * np.pi))
        return d, d * (-self.tanh - w * dw)


def _mills(w: Any) -> Any:
    """``phi(w) / Phi(w)``, the slope of ``log Phi``."""
    with np.errstate(over="ignore"):
        return np.exp(-0.5 * w * w - _LOG_ROOT_2PI - log_ndtr(w))


_LOG_ROOT_2PI = 0.5 * float(np.log(2.0 * np.pi))
