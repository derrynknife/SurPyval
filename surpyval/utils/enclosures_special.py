r"""Enclosures of the incomplete gamma and beta functions, with their
derivatives in every argument (:mod:`surpyval.utils.enclosures`).

**At a point.** With ``t`` from the gamma law of shape ``a`` cut off above
at ``x``, the derivatives of ``log P(a, x)`` in ``a`` are the mean and the
variance of ``log t``, less those of the whole law. The mean and the mean
square of ``-log(t / x)`` come with ``P`` itself from one series,

.. math::
    \gamma(a, x) = x^a e^{-x} \sum_n c_n, \quad
    c_n = \frac{x^n}{a (a + 1) \cdots (a + n)},

differentiated term by term: with ``h_n`` the sum of ``1 / (a + k)`` up to
``k = n``, and ``g_n`` that of its squares, they are the ``c``-weighted means
of ``h_n`` and of ``h_n^2 + g_n``. Every term is above 0, so nothing cancels,
the rounding is at most a few units in the last place for each term, and what
is left out is below a geometric series. The incomplete beta function has the
like, ``x^a (1 - x)^b / a`` times the sum of the products of ``x (a + b + k)
/ (a + 1 + k)``.

The other tail is 1 less this one while it is not small. Where it is small,
that of the beta function is the same series with its arguments exchanged.
That of the gamma function, for ``x >= 5`` and ``x >= a``, is the integral
over ``w = log(t / x)`` from 0 on of ``exp(a w - x (e^w - 1))``, by Gauss and
Legendre's rule on eight panels: the integrand is analytic, and the error of
the rule of ``n`` points is at most ``64/15 M rho^(2 - 2n) / (1 - rho^-2)``,
with ``M`` its largest absolute value on the ellipse of Bernstein with
parameter ``rho`` (Trefethen, 2013, "Approximation Theory and Approximation
Practice", theorem 19.3).

**Over a range of arguments.** As ``a`` or ``x`` grows, or ``b`` falls, the
truncated law's values move up: the ratio of the two densities rises with
``t`` (and a cut from above that moves up, or one from below, does the same).
So the mean of a function that only falls, or only rises, is largest at one
corner of the ranges and smallest at the opposite one. The means, the mean
squares, and for the beta law the mean product of ``-log(t / X)`` and
``log((1 - t) / (1 - X))`` (``X`` the largest ``x``) are all of that kind, and
the variances and the covariance follow from them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from surpyval.utils.enclosures import (
    _U,
    Iv,
    Jet,
    _choose,
    _digamma_at,
    _gammaln_at,
    _iv,
    _trigamma_at,
    chain_of,
    iv_exp,
    iv_log,
    iv_log1p,
    log,
)

Array = npt.NDArray

#: The most terms of a series
_TERMS = 20_000


def _between(low: Array, high: Array, margin: Array) -> Iv:
    """From computed sums of terms that are not below 0. One that overflows
    says nothing: of that sum it is known that it is not below 0, and no
    more (its terms can have overflowed on the way, times 0 even)."""
    low = np.where(np.isfinite(low), low * (1.0 - margin) - 1e-300, 0.0)
    high = high * (1.0 + margin) + 1e-300
    return Iv(np.maximum(low, 0.0), np.where(np.isnan(high), np.inf, high))


def _less_than(x: Iv, top: "float | Array") -> Iv:
    return Iv(np.minimum(x.lo, top), np.minimum(x.hi, top))


def _corner(low: Iv, high: Iv) -> Iv:
    """From the enclosures at the lowest and at the highest corner."""
    return Iv(low.lo, high.hi)


# -- the gamma function -------------------------------------------------------


class _Lower(NamedTuple):
    """What the law cut off above at ``x`` gives, at points."""

    log_p: Iv
    #: ``x`` times the density at ``x`` over the probability below it
    rate: Iv
    #: The means of ``-log(t / x)`` and of its square
    one: Iv
    two: Iv


#: How far above ``a`` the series is taken: its terms are below ``e^600``
_REACH = 600.0


def _gamma_series(a: Array, x: Array) -> tuple[Iv, Iv, Iv]:
    """The sum, and the two weighted means, for ``x <= a + 600``."""
    c = 1.0 / a
    h, g = 1.0 / a, 1.0 / a / a
    total, first, second = c.copy(), c * h, c * (h * h + g)
    n = 0
    while n < _TERMS:
        n += 1
        d = 1.0 / (a + n)
        c = c * x * d
        h = h + d
        g = g + d * d
        total += c
        first += c * h
        second += c * (h * h + g)
        if n % 8 == 0 and np.all(
            (x * d <= 0.5) & (c <= 1e-18 * total) | (x == 0)
        ):
            break
    d = 1.0 / (a + n)
    fine = x * d <= 0.5
    # Beyond, each term is below half the one before, h grows by at most d
    # and g by d^2 a step: sums of 2^-j, j 2^-j and j^2 2^-j are 1, 2 and 6
    rest = 1.01 * c
    rest_one = 1.01 * c * (h + 2.0 * d)
    rest_two = 1.01 * c * (h * h + 4.0 * h * d + 8.0 * d * d + g)
    margin = np.asarray((10.0 * n + 60.0) * _U)
    out = [
        _between(s, s + np.where(fine, r, np.inf), margin)
        for s, r in (
            (total, rest),
            (first, rest_one),
            (second, rest_two),
        )
    ]
    return out[0], out[1] / out[0], out[2] / out[0]


def _gamma_lower(a: Array, x: Array) -> _Lower:
    a, x = np.broadcast_arrays(a, x)
    cap = a + _REACH
    beyond = x > cap
    y = np.where(beyond, cap, x)
    S, one, two = _gamma_series(a, y)
    log_p = Iv(a) * iv_log(Iv(y)) - Iv(y) + iv_log(S) - _gammaln_at(Iv(a))
    log_p = _less_than(log_p, 0.0)
    rate = S.inverse()
    if np.any(beyond):
        # The probability and the two means rise with x, the rate falls. The
        # mean of log t rises too, and its variance stays below the whole
        # law's (its density is log-concave)
        shift = iv_log(Iv(x) / Iv(y))
        most = one + shift
        square = most.square() + _trigamma_at(Iv(a))
        log_p = Iv(log_p.lo, np.where(beyond, 0.0, log_p.hi))
        rate = Iv(np.where(beyond, 0.0, rate.lo), rate.hi)
        one = Iv(one.lo, np.where(beyond, most.hi, one.hi))
        two = Iv(two.lo, np.where(beyond, square.hi, two.hi))
    return _Lower(log_p, rate, one, two)


#: Gauss and Legendre's rule of 16 points, the half above 0
_GAUSS = (
    (0.09501250983763744, 0.1894506104550685),
    (0.2816035507792589, 0.18260341504492358),
    (0.45801677765722737, 0.16915651939500254),
    (0.6178762444026438, 0.14959598881657674),
    (0.755404408355003, 0.12462897125553388),
    (0.8656312023878318, 0.09515851168249279),
    (0.9445750230732326, 0.062253523938647894),
    (0.9894009349916499, 0.027152459411754096),
)
_PANELS = 8
_RHO = 8.0


def _gamma_upper_integrals(a: Array, x: Array) -> list[Iv]:
    """The integrals over ``w`` from 0 on of ``exp(a w - x (e^w - 1))`` times
    1, ``w`` and ``w^2``, for ``x >= 5`` and ``x >= a``."""
    # Up to where the exponent is below -50: it is at most -(x - a) w - x w^2/2
    slope = x - a
    end = 100.0 / (slope + np.sqrt(slope * slope + 100.0 * x))
    half = end / (2.0 * _PANELS)
    nodes = np.array([s * z for z, _ in _GAUSS for s in (-1.0, 1.0)])
    weights = np.array([v for _, v in _GAUSS for _ in (0, 1)])
    middles = 2.0 * np.arange(_PANELS) + 1.0
    at = (middles[:, None] + nodes).ravel()
    w = half[..., None] * at
    grown = x[..., None] * np.expm1(w)
    rise = a[..., None] * w
    f = np.exp(rise - grown) * np.tile(weights, _PANELS)
    # The nodes, the exponent's two parts and exp are each off by a few units
    # in the last place: of w, which moves the exponent by w (a + x e^w) of
    # them, of the parts, and of the result
    off = 16.0 * _U * (2.0 * rise + (1.0 + w) * grown + w * x[..., None] + 4.0)
    off = off + 256.0 * _U
    # The rule's own error on each panel, from the ellipse round it
    wide = 0.5 * (_RHO + 1.0 / _RHO)
    tall = 0.5 * (_RHO - 1.0 / _RHO)
    u0 = half[..., None] * (middles - wide)
    u1 = half[..., None] * (middles + wide)
    # (the cosine of b is at least 1 - b^2 / 2, and b at most 1.11)
    lost = 0.5 * np.square(half * tall)[..., None]
    x_, a_ = x[..., None], a[..., None]
    xt = x_ * (1.0 - lost)
    top = np.clip(np.log(a_ / xt), u0, u1)
    near = np.abs(top)
    # a top - xt e^top + x, with what the rounding of its parts can take
    # away, and of the place where it is highest
    slack = 16.0 * _U * (near * (a_ + x_ * np.exp(near)) + x_ * lost)
    slack = slack + 1e-30 * x_ + 1e-6
    most = np.exp(a_ * top - xt * np.expm1(top) + x_ * lost + slack)
    rule = 64.0 / 15.0 * 1.02 * _RHO**-30 * half
    # The rest: from the end on the exponent falls faster than its slope there
    grown_end = x * np.expm1(end)
    fall = slope + grown_end
    slack = 16.0 * _U * (a * end + (1.0 + end) * (x * end + grown_end)) + 1e-6
    last = np.exp(a * end - grown_end + slack)
    out = []
    terms, reach = f, np.ones_like(end)
    for k in range(3):
        if k:
            terms = terms * w
            reach = reach * (end + half * (wide + tall))
        total = half * np.sum(terms, axis=-1)
        error = half * np.sum(terms * off, axis=-1)
        error = error + rule * reach * np.sum(most, axis=-1)
        rest = [
            1.0 / fall,
            end / fall + 1.0 / fall / fall,
            end * end / fall
            + 2.0 * end / fall / fall
            + 2.0 / fall / fall / fall,
        ][k]
        out.append(
            _between(
                total - 1.01 * error,
                total + 1.01 * error + 1.01 * last * rest,
                np.asarray(1e-15),
            )
        )
    return out


def _gamma_upper(a: Array, x: Array) -> _Lower:
    """The same for the law cut off below at ``x``, with the means of
    ``log(t / x)``."""
    a, x = np.broadcast_arrays(a, x)
    small = (x >= 5.0) & (x >= a)
    parts: list[tuple[Array, _Lower]] = []
    if np.any(small):
        p, q = np.where(small, a, 1.0), np.where(small, x, 5.0)
        zero, one, two = _gamma_upper_integrals(p, q)
        log_q = (
            Iv(p) * iv_log(Iv(q)) - Iv(q) + iv_log(zero) - _gammaln_at(Iv(p))
        )
        parts.append(
            (small, _Lower(log_q, zero.inverse(), one / zero, two / zero))
        )
    if not np.all(small):
        p, q = np.where(small, 1.0, a), np.where(small, 1.0, x)
        below = _gamma_lower(p, q)
        P = iv_exp(below.log_p)
        Q = (1.0 - P).clip(low=0.0)
        whole = _digamma_at(Iv(p)) - iv_log(Iv(q))
        square = whole.square() + _trigamma_at(Iv(p))
        over = Q.inverse()
        parts.append(
            (
                ~small,
                _Lower(
                    iv_log1p(-P),
                    below.rate * P * over,
                    ((whole + P * below.one) * over).clip(low=0.0),
                    ((square - P * below.two) * over).clip(low=0.0),
                ),
            )
        )
    if len(parts) == 1:
        found = parts[0][1]
    else:
        found = _Lower(
            *(_choose(small, u, v) for u, v in zip(parts[0][1], parts[1][1]))
        )
    return found._replace(log_p=_less_than(found.log_p, 0.0))


def _in_domain(ok: Array, parts: Sequence[Iv]) -> list[Iv]:
    if np.all(ok):
        return list(parts)
    return [
        Iv(np.where(ok, p.lo, -np.inf), np.where(ok, p.hi, np.inf))
        for p in parts
    ]


def _log_gamma_tail(a: Any, x: Any, upper: bool) -> Any:
    # In y = log(x): the derivatives have no x in their denominators
    y = log(x)
    av = a.v if isinstance(a, Jet) else _iv(a)
    xv = x.v if isinstance(x, Jet) else _iv(x)
    shape = np.broadcast_shapes(av.shape, xv.shape)
    a0, a1, x0, x1 = (
        np.broadcast_to(e, shape) for e in (av.lo, av.hi, xv.lo, xv.hi)
    )
    ok = (a0 > 0) & (x0 > 0) & np.isfinite(a1) & np.isfinite(x1)
    a0, a1 = np.where(ok, a0, 1.0), np.where(ok, a1, 1.0)
    x0, x1 = np.where(ok, x0, 1.0), np.where(ok, x1, 1.0)
    point = not (np.any(a1 > a0) or np.any(x1 > x0))
    at = _gamma_upper if upper else _gamma_lower
    # The two corners where the law is highest, and lowest
    p = at(a1, x0) if upper else at(a0, x1)
    q = p if point else (at(a0, x1) if upper else at(a1, x0))
    # (below: means of -log(t / x), which fall with a and rise with x; above:
    # of log(t / x), which rise with a and fall with x. The probability goes
    # with the means, the rate against them.)
    value = _corner(q.log_p, p.log_p)
    order = min((k.order for k in (a, x) if isinstance(k, Jet)), default=0)
    if not order:
        return chain_of([a, y], _in_domain(ok, [value])[0], [], {})
    rate = _corner(p.rate, q.rate)
    one = _corner(q.one, p.one)
    A, X = Iv(a0, a1), Iv(x0, x1)
    whole = _trigamma_range(A)
    mean = iv_log(X) + (one if upper else -one) - _digamma_range(A)
    slopes = [mean, -rate if upper else rate]
    bends = {}
    if order == 2:
        two = _corner(q.two, p.two)
        spread = two - one.square()
        spread = Iv(
            np.maximum(spread.lo, 0.0), np.minimum(spread.hi, whole.hi)
        )
        # The law of log(t) is log-concave: so are both of its tails
        if upper:
            level = (A - X + rate).clip(low=0.0)
            bends[(1, 1)] = -(rate * level)
        else:
            bends[(1, 1)] = rate * (A - X - rate).clip(high=0.0)
        bends[(0, 0)] = spread - whole
        bends[(0, 1)] = rate * one
    names = list(bends)
    found = _in_domain(ok, [value, *slopes, *bends.values()])
    return chain_of([a, y], found[0], found[1:3], dict(zip(names, found[3:])))


def _digamma_range(a: Iv) -> Iv:
    return _corner(_digamma_at(Iv(a.lo)), _digamma_at(Iv(a.hi)))


def _trigamma_range(a: Iv) -> Iv:
    return _corner(_trigamma_at(Iv(a.hi)), _trigamma_at(Iv(a.lo)))


def log_gammainc(a: Any, x: Any) -> Any:
    """The log of the regularised lower incomplete gamma function ``P(a, x)``,
    the probability below ``x`` under a gamma law of shape ``a`` (``a, x >
    0``; no bound is given for a range that reaches 0).

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.enclosures import Iv
    >>> from surpyval.utils.enclosures_special import log_gammainc
    >>> out = log_gammainc(Iv(1.0), Iv(2.0))
    >>> bool(out.lo <= np.log1p(-np.exp(-2.0)) <= out.hi)
    True
    """
    return _log_gamma_tail(a, x, False)


def log_gammaincc(a: Any, x: Any) -> Any:
    """The log of ``1 - P(a, x)``, the probability above ``x``. (Close only
    while ``a`` is not very near 0, where it is 1 less a number near 1.)

    Examples
    --------
    >>> from surpyval.utils.enclosures import Iv
    >>> from surpyval.utils.enclosures_special import log_gammaincc
    >>> out = log_gammaincc(Iv(1.0), Iv(90.0))
    >>> bool(out.lo <= -90.0 <= out.hi), bool(out.hi - out.lo < 1e-11)
    (True, True)
    """
    return _log_gamma_tail(a, x, True)


# -- the beta function --------------------------------------------------------


class _Cut(NamedTuple):
    """What the beta law cut off above at ``x`` gives, at points."""

    log_p: Iv
    #: ``x (1 - x)`` times the density at ``x`` over the probability
    rate: Iv
    #: The means of ``log t``, ``log(1 - t)``, their squares and product
    means: tuple[Iv, Iv, Iv, Iv, Iv]


def _log_beta(a: Iv, b: Iv) -> Iv:
    return _gammaln_at(a) + _gammaln_at(b) - _gammaln_at(a + b)


def _beta_series(
    a: Array, b: Array, x: Array, xc: Array
) -> tuple[Iv, Iv, tuple[Iv, Iv, Iv, Iv, Iv]]:
    """The log of the beta function's part below ``x`` (``xc`` is ``1 -
    x``), the rate, and the means."""
    c = np.ones_like(a)
    s, s2, p, dp = (np.zeros_like(a) for _ in range(4))
    # c is a term, s and s2 the sums of 1 / (a + b + k) and of its square,
    # and p and dp those of
    #   |1 / (a + b + k) - 1 / (a + 1 + k)|
    #   |1 / (a + b + k)^2 - 1 / (a + 1 + k)^2|
    gap = np.abs(1.0 - b)
    total = c.copy()
    sums = [np.zeros_like(a) for _ in range(6)]
    n, d, e, ratio = 0, a, a, x
    while n < _TERMS:
        d, e = 1.0 / (a + b + n), 1.0 / (a + 1.0 + n)
        ratio = x * e * (a + b + n)
        c = c * ratio
        s, s2 = s + d, s2 + d * d
        p, dp = p + gap * d * e, dp + gap * d * e * (d + e)
        n += 1
        total += c
        for j, term in enumerate((p, s, p * p, dp, p * s, s * s)):
            sums[j] += c * term
        if n % 8 == 0:
            most = np.maximum(ratio, x)
            if np.all(
                (most < 1.0)
                & (
                    c
                    <= 1e-18
                    * total
                    * (1.0 - most)
                    * (1.0 - most)
                    * (1.0 - most)
                )
            ):
                break
    most = np.maximum(ratio, x) * (1.0 + 1e-12)
    with np.errstate(all="ignore"):
        # Beyond, each term is at most ``most`` times the one before, and
        # each sum grows by at most its last step
        g0 = most / (1.0 - most)
        g1 = g0 / (1.0 - most)
        g2 = g1 * (1.0 + most) / (1.0 - most)
        dq, ddq = gap * d * e, gap * d * e * (d + e)
        rests = [
            c * g0,
            c * (p * g0 + dq * g1),
            c * (s * g0 + d * g1),
            c * (p * p * g0 + 2.0 * p * dq * g1 + dq * dq * g2),
            c * (dp * g0 + ddq * g1),
            c * (p * s * g0 + (p * d + s * dq) * g1 + dq * d * g2),
            c * (s * s * g0 + 2.0 * s * d * g1 + d * d * g2),
        ]
    # (the sum of the squares s2 only takes away from s^2, term by term)
    fine = most < 1.0
    margin = np.asarray((16.0 * n + 80.0) * _U)
    F, *others = (
        _between(t, t + np.where(fine, 1.02 * r, np.inf), margin)
        for t, r in zip([total, *sums], rests)
    )
    squares = _beta_squares(a, b, x, n, F, margin, fine)
    P, S, PP, DP, PS, SS = (t / F for t in others)
    sign = np.where(b <= 1.0, 1.0, -1.0)
    # log F's derivatives: of log c_n in a, sign p; in b, s; second, in a,
    # p^2 - sign dp; in a and b, sign p s - s2; in b, s^2 - s2
    A, B = Iv(a), Iv(b)
    lx, lxc = iv_log(Iv(x)), iv_log(Iv(xc))
    over = A.inverse()
    fa = Iv(sign) * P
    faa = PP - Iv(sign) * DP
    fab = Iv(sign) * PS - squares
    fbb = SS - squares
    # The part below x is x^a (1 - x)^b F / a, and its derivatives over
    # itself are the means
    ga, gb = lx - over, lxc
    log_part = A * lx + B * lxc + iv_log(F) - iv_log(A)
    one, other = ga + fa, gb + S
    first2 = ga.square() + 2.0 * ga * fa + faa + over.square()
    product = ga * gb + ga * S + gb * fa + fab
    second2 = gb.square() + 2.0 * gb * S + fbb
    return log_part, A / F, (one, other, first2, second2, product)


def _beta_squares(
    a: Array, b: Array, x: Array, terms: int, F: Iv, margin: Array, fine: Array
) -> Iv:
    """The mean of the sum of ``1 / (a + b + k)^2`` below ``n``."""
    c, s2 = np.ones_like(a), np.zeros_like(a)
    total = np.zeros_like(a)
    ratio, d = x, a
    for n in range(terms):
        d = 1.0 / (a + b + n)
        ratio = x * (a + b + n) / (a + 1.0 + n)
        c = c * ratio
        s2 = s2 + d * d
        total += c * s2
    most = np.maximum(ratio, x) * (1.0 + 1e-12)
    with np.errstate(all="ignore"):
        g0 = most / (1.0 - most)
        rest = c * (s2 * g0 + d * d * g0 / (1.0 - most))
    whole = _between(
        total, total + np.where(fine, 1.02 * rest, np.inf), margin
    )
    return whole / F


def _beta_lower(
    a: Array, b: Array, x: Array, xc: Array, near: "Array | None" = None
) -> _Cut:
    """``xc`` is ``1 - x``, and so is ``near``, where given: the one that the
    series at ``x`` takes, if it is to be off to the other side."""
    a, b, x, xc, near = np.broadcast_arrays(
        a, b, x, xc, xc if near is None else near
    )
    direct = x * (a + b + 2.0) <= a + 1.0
    direct = direct | (x <= 0.5) & (x * (a + b) <= a)
    parts: list[_Cut] = []
    if np.any(direct):
        p, q = np.where(direct, a, 1.0), np.where(direct, b, 1.0)
        y, yc = np.where(direct, x, 0.5), np.where(direct, near, 0.5)
        part, rate, means = _beta_series(p, q, y, yc)
        parts.append(_Cut(part - _log_beta(Iv(p), Iv(q)), rate, means))
    if not np.all(direct):
        # The part above x, from the series for (b, a) at 1 - x
        p, q = np.where(direct, 1.0, a), np.where(direct, 1.0, b)
        y, yc = np.where(direct, 0.5, x), np.where(direct, 0.5, xc)
        part, rate, means = _beta_series(q, p, yc, y)
        A, B = Iv(p), Iv(q)
        Q = iv_exp(part - _log_beta(A, B)).clip(0.0, 1.0)
        P = (1.0 - Q).clip(low=0.0)
        over = P.inverse()
        both = A + B
        d, t = _digamma_at(both), _trigamma_at(both)
        m, k = _digamma_at(A) - d, _digamma_at(B) - d
        whole = (
            m,
            k,
            m.square() + _trigamma_at(A) - t,
            k.square() + _trigamma_at(B) - t,
            m * k - t,
        )
        above = (means[1], means[0], means[3], means[2], means[4])
        left = [(w - Q * u) * over for w, u in zip(whole, above)]
        parts.append(
            _Cut(
                iv_log1p(-Q),
                rate * Q * over,
                (left[0], left[1], left[2], left[3], left[4]),
            )
        )
    if len(parts) == 1:
        found = parts[0]
    else:
        u, v = parts
        means = tuple(  # type: ignore[assignment]
            _choose(direct, f, g) for f, g in zip(u.means, v.means)
        )
        found = _Cut(
            _choose(direct, u.log_p, v.log_p),
            _choose(direct, u.rate, v.rate),
            means,
        )
    return found._replace(log_p=_less_than(found.log_p, 0.0))


def log_betainc(a: Any, b: Any, x: Any, xc: Any = None) -> Any:
    """The log of the regularised incomplete beta function ``I_x(a, b)``, the
    probability below ``x`` under a beta law (``a, b > 0`` and ``0 < x < 1``;
    no bound is given for a range that reaches an end). ``xc`` is ``1 - x``,
    where it is known to more digits. The other tail is ``log_betainc(b, a,
    xc, x)``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.utils.enclosures import Iv
    >>> from surpyval.utils.enclosures_special import log_betainc
    >>> out = log_betainc(Iv(2.0), Iv(1.0), Iv(0.25))
    >>> bool(out.lo <= np.log(0.0625) <= out.hi)
    True
    """
    values = [k.v if isinstance(k, Jet) else _iv(k) for k in (a, b, x)]
    cv = 1.0 - values[2]
    if xc is not None:
        given = xc.v if isinstance(xc, Jet) else _iv(xc)
        cv = Iv(np.maximum(cv.lo, given.lo), np.minimum(cv.hi, given.hi))
    shape = np.broadcast_shapes(*(v.shape for v in values))
    a0, a1, b0, b1, x0, x1, c0, c1 = (
        np.broadcast_to(e, shape) for v in (*values, cv) for e in (v.lo, v.hi)
    )
    ok = (a0 > 0) & (b0 > 0) & (x0 > 0) & (c0 > 0)
    ok = ok & np.isfinite(a1) & np.isfinite(b1)
    a0, a1, b0, b1 = (np.where(ok, e, 1.0) for e in (a0, a1, b0, b1))
    x0, x1, c0, c1 = (np.where(ok, e, 0.5) for e in (x0, x1, c0, c1))
    order = min((k.order for k in (a, b, x) if isinstance(k, Jet)), default=0)
    # 1 - x at either end of x, rounded down and up. The probability is x^a
    # (1 - x)^b F(x) / a, which rises with a 1 - x that is too large, or 1
    # less the other tail, which then falls: so each corner takes the one or
    # the other, by the series that it is worked out with.
    under = np.maximum(c0, (1.0 - Iv(x0)).lo)
    above = np.minimum(c1, (1.0 - Iv(x1)).hi)
    log_p = _corner(
        _beta_lower(a1, b0, x0, c1, under).log_p,
        _beta_lower(a0, b1, x1, c0, above).log_p,
    )
    if not order:
        return chain_of([a, b, x], _in_domain(ok, [log_p])[0], [], {})
    # The law is lowest at (a0, b1, x0), and highest at (a1, b0, x1)
    low = _beta_lower(a0, b1, x0, c1)
    high = _beta_lower(a1, b0, x1, c0)
    # Means of two functions that fall with t and are above 0
    LX, LC = iv_log(Iv(x1)), iv_log(Iv(c0))

    def about(cut: _Cut) -> list[Iv]:
        m, k, mm, kk, mk = cut.means
        return [
            (LX - m).clip(low=0.0),
            (k - LC).clip(low=0.0),
            (mm - 2.0 * LX * m + LX.square()).clip(low=0.0),
            (kk - 2.0 * LC * k + LC.square()).clip(low=0.0),
            (LX * k - mk - LX * LC + m * LC).clip(low=0.0),
        ]

    f, g, ff, gg, fg = (_corner(u, v) for u, v in zip(about(high), about(low)))
    A, B, X, C = Iv(a0, a1), Iv(b0, b1), Iv(x0, x1), Iv(c0, c1)
    both = A + B
    # The rate rises with a, and falls with b and with x
    rate = _corner(
        _beta_lower(a0, b1, x1, c0).rate, _beta_lower(a1, b0, x0, c1).rate
    )
    density = rate / (X * C)
    d = _digamma_range(both)
    slopes = [
        LX - f - (_digamma_range(A) - d),
        LC + g - (_digamma_range(B) - d),
        density,
    ]
    bends = {}
    if order == 2:
        t = _trigamma_range(both)
        spread_f = (ff - f.square()).clip(low=0.0)
        spread_g = (gg - g.square()).clip(low=0.0)
        bends[(0, 0)] = spread_f - (_trigamma_range(A) - t)
        bends[(1, 1)] = spread_g - (_trigamma_range(B) - t)
        # The covariance of log t and log(1 - t), the one rising and the
        # other falling, is not above 0
        bends[(0, 1)] = (f * g - fg).clip(high=0.0) + t
        bends[(0, 2)] = density * (iv_log(X) - LX + f).clip(low=0.0)
        bends[(1, 2)] = -(density * (LC - iv_log(C) + g).clip(low=0.0))
        bends[(2, 2)] = density * ((A - 1.0) / X - (B - 1.0) / C - density)
    names = list(bends)
    found = _in_domain(ok, [log_p, *slopes, *bends.values()])
    return chain_of(
        [a, b, x], found[0], found[1:4], dict(zip(names, found[4:]))
    )
