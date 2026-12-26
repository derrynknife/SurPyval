r"""Whether a GeneralizedGamma fit is the maximum, and whether there is one,
on rows of every kind: failures at known ages, units still running, units
found failed and intervals, with any counts or weights (no truncation).

**One known function, and a concave one.** Take ``Q > 0`` (``Q < 0`` is the
same for the reversed log ages ``-y``), ``k = 1 / Q^2``, and write a member as
``u = rho y - a``, ``u = k log(G / k)`` with ``G`` a Gamma(``k``) variable. The
log density of ``u`` is

.. math::
    c(k) + B(k, u), \quad c(k) = k\log k - k - \log\Gamma(k + 1), \quad
    B(k, u) = u - k (e^{u/k} - 1).

``B`` is jointly concave in ``(k, u)``: ``k (e^{u/k} - 1)`` is the perspective
of a convex function. A failure adds ``log rho + B(k, rho y - a) + c(k)``. Any
other row adds ``c(k)`` and the log of the integral of ``e^B`` over the ``u``
between ``rho s - a`` and ``rho e - a``, a convex set in ``(rho, a, u)``, and
such an integral of a log-concave function is log-concave in what is left
[Prekopa1973]_. So with ``N`` the units,

    the log-likelihood is ``N c(k)`` plus a jointly concave function of
    ``(k, rho, a)``,

and its best value ``Lam(k)`` over ``rho`` and ``a`` is ``N c(k)`` plus a
concave function ``Phi(k)`` of one number, whatever the data. Between two shapes
``Phi`` is below the line through the two shapes before them, and the line
through the two after them; ``c`` is convex, so ``N c`` plus the lower of two
lines is highest at an end or where the lines cross. No derivative in the shape
is needed. Below the least shape ``k_1`` tried, ``Phi`` is below the line through
it and the next one, down to ``k = 0``: where that is under the fit, the fit is
above the limit laws (the power law cut off above, and for ``-y`` the Pareto
law), which are ``Lam(0+)``.

**One shape.** ``F(rho, a)`` is concave. In the coordinates in which its second
derivative at the best point found is about ``-1``, take three points at a
distance ``r`` from it, 120 degrees apart. If the slope at each is ``-r v``
to a share ``eta <= 1/2`` of ``r`` (``v`` its direction), every other point
lies at 60 degrees or less from one of the three, below whose tangent plane
it is, and so ``F`` is nowhere above the highest of the three values plus
``r^2 (1 + eta)`` (:func:`_highest_at`).

**Next to the Normal** (``|Q| <= Q0``) ``N c(k)`` curves without end in ``Q``,
and the shapes are bounded in ``Q`` itself, with ``w = (log x - mu) / sigma =
rho y - a`` and the density of :func:`_log_g`. At the three points above, at a
cell's middle, let ``m`` be each row's slope in ``w`` (two for an interval).
A row's term, concave in ``w``, is at every ``Q`` at most ``m w`` plus the
highest value ``s(m, Q)`` of the term less ``m w``. The sum of those with ``m``
held bounds ``Lam`` over the cell, and its second derivative in ``Q`` is at most
the sum over the rows of the mean of

.. math::
    c'' + \lambda^4 g''(\lambda Q), \quad
    \lambda = -(e^{Q w} - 1) / Q, \quad
    g''(x) \le \tfrac16 \max(1, (1 - x)^{-2})

given the row's range (that is the second derivative of ``s`` for a failure,
at the held slope ``lambda``; for the other rows it is the inequality of
Brascamp and Lieb, for the integral over the range and the ends together). That
mean is bounded in closed form by the row's own ``m`` (:func:`_fourths`, with
the proof).

**Rounding.** The tails (:func:`_log_tails`) are right to 1.2e-13 of their
logs (against 40 digits, ``|Q|`` from 0.02 to 30); :func:`_terms` allows for
:data:`_TAIL` of each, and for the rounding of ``w`` through each row's slope.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammainc, gammaincc

from ._generalized_gamma_maximum import _h

#: Relative error allowed in the log of a tail, about three times the worst
#: found
_TAIL = 4e-13
_EPS = float(np.finfo(float).eps)
_EULER = 0.5772156649015329
#: The shapes with ``|Q|`` up to this are bounded in ``Q``
#: (the bounds of :func:`_fourths` are for ``Q <= 1/4``)
Q0 = 0.25
#: How far the three points of :func:`_highest_at` are from the best one, in
#: standard errors, where the tolerance does not ask for less
_RADIUS = 3e-4
#: The most shapes looked at, and rounds of cutting cells, before
#: the answer is "not shown": counts, so that the same data get the same
#: answer on every machine
_MOST = 1500
_ROUNDS = 40
#: Three directions, 120 degrees apart
_CORNERS = np.array([[1.0, 0.0], [-0.5, 0.75**0.5], [-0.5, -(0.75**0.5)]])


class Rows(NamedTuple):
    """The rows on the log ages, centred, and measured in ``scale``."""

    #: Failures at known ages, and their weights
    x: npt.NDArray
    n_x: npt.NDArray
    #: Units still running
    r: npt.NDArray
    n_r: npt.NDArray
    #: Units found failed
    l: npt.NDArray  # noqa: E741
    n_l: npt.NDArray
    #: Intervals
    s: npt.NDArray
    e: npt.NDArray
    n_i: npt.NDArray

    def mirrored(self) -> Rows:
        """The rows for ``-y``."""
        return Rows(
            -self.x,
            self.n_x,
            -self.l,
            self.n_l,
            -self.r,
            self.n_r,
            -self.e,
            -self.s,
            self.n_i,
        )

    @property
    def units(self) -> float:
        return float(
            self.n_x.sum() + self.n_r.sum() + self.n_l.sum() + self.n_i.sum()
        )


class _Terms(NamedTuple):
    """The log-likelihood at many ``(Q, rho, a)``, its slope and second
    derivative in ``(rho, a)``, a bound on the rounding of each, and each
    row's slope in ``w``."""

    value: npt.NDArray
    slope: npt.NDArray
    curve: npt.NDArray
    error: npt.NDArray
    slope_error: npt.NDArray
    held: tuple


def _log_g(w: npt.NDArray, Q: npt.NDArray) -> npt.NDArray:
    """The log density of the standardised log time (as the family's own
    ``_log_g``, which carries derivatives)."""
    s = Q * w
    small = np.abs(s) < 0.5
    near = np.where(small, s, 0.0)
    fall = 1.0 / 355687428096000.0
    for j in range(16, 1, -1):
        fall = 1.0 / _FACTORIAL[j] + near * fall
    if small.all():
        out = -w * w * fall
    else:
        big = np.where(small, 1.0, Q)
        out = -np.where(small, w * w * fall, (np.expm1(s) - s) / big / big)
    # (one number for each shape)
    size = np.abs(Q[..., :1]) if Q.ndim > 1 else np.abs(Q)
    return out + _log_top(size)


_FACTORIAL = [float(math.factorial(j)) for j in range(18)]


def _log_top(size: npt.NDArray) -> npt.NDArray:
    """``log|Q| + h(1/Q^2)``, the log density's highest value."""
    q2 = size * size
    # (Stirling's series, below 1e-17 of 1 past its terms)
    series = q2 * (
        -1 / 12 + q2**2 * (1 / 360 + q2**2 * (-1 / 1260 + q2**2 / 1680))
    )
    near = size < 0.1
    safe = np.where(near, 1.0, size)
    return np.where(
        near,
        -0.5 * np.log(2 * np.pi) + series,
        np.log(safe) + _h(1 / (safe * safe)),
    )


def _tails(w: npt.NDArray, Q: npt.NDArray) -> tuple:
    """The logs of the chances past ``w`` and up to it: from the incomplete
    gamma functions, and by the family's own ``_log_tails`` where the shape
    is large, or a tail or the gamma variable is next to 0."""
    size = np.abs(Q)
    with np.errstate(all="ignore"):
        k = 1 / (size * size)
        g = k * np.exp(np.where(size > 0, Q * w, 0.0))
        lower, upper = gammainc(k, g), gammaincc(k, g)
        by = upper < lower
        log_u = np.where(by, np.log(upper), np.log1p(-lower))
        log_l = np.where(by, np.log1p(-upper), np.log(lower))
    out_s = np.where(Q > 0, log_u, log_l)
    out_f = np.where(Q > 0, log_l, log_u)
    own = (size < 0.1) | ~(np.minimum(lower, upper) > 1e-280)
    # (a gamma variable next to the least number held has lost its digits)
    own |= ~(g > 1e-290)
    if np.any(own):
        from .distributions.generalized_gamma import _log_tails

        log_s, log_f = _log_tails(w[own], Q[own])
        out_s[own] = np.asarray(log_s, dtype=float)
        out_f[own] = np.asarray(log_f, dtype=float)
    return out_s, out_f


def _lam(w: npt.NDArray, Q: npt.NDArray) -> npt.NDArray:
    """The slope of the log density in ``w``: ``-(e^{Qw} - 1) / Q``."""
    s = Q * w
    small = np.abs(s) < 1e-8
    safe = np.where(small, 1.0, Q)
    return np.where(small, -w * (1 + 0.5 * s), -np.expm1(s) / safe)


def _times(h: npt.NDArray, v: npt.NDArray) -> npt.NDArray:
    """``h v``, and 0 where ``h`` is: a chance's slope falls as ``e^{-G}``
    does, far faster than the density's own slope ``v`` grows."""
    return np.where(h == 0, 0.0, h * np.where(h == 0, 0.0, v))


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


def _log_between(
    w1: npt.NDArray, w2: npt.NDArray, Q: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """The log of the chance between ``w1`` and ``w2``, and its rounding.
    A narrow range by an integral (24 nodes: exact to rounding where the
    log density changes by no more than about 2), the others as the
    difference of the smaller two tails."""
    log_s1, log_f1 = _tails(w1, Q)
    log_s2, log_f2 = _tails(w2, Q)
    by_s = log_s1 < log_f2
    big = np.where(by_s, log_s1, log_f2)
    gone = np.where(by_s, log_s2, log_f1) - big
    share = -np.expm1(np.minimum(gone, 0.0))
    far = big + np.log(share)
    error = (
        _TAIL * (np.abs(big) + 1)
        + _TAIL * (np.abs(big + gone) + 1) * np.exp(gone)
    ) / share
    half = 0.5 * (w2 - w1)
    steep = np.maximum(np.abs(_lam(w1, Q)), np.abs(_lam(w2, Q)))
    narrow = half * (1 + steep) <= 1
    if np.any(narrow):
        a, h, q = w1[narrow], half[narrow], Q[narrow]
        mid = a + h
        at = mid[:, None] + h[:, None] * _NODES
        peak = _log_g(mid, q)
        inside = np.exp(_log_g(at, q[:, None] + 0 * at) - peak[:, None])
        near = peak + np.log(h * (inside @ _WEIGHTS))
        far[narrow] = near
        # (the range's width loses the digits of its ends)
        error[narrow] = 32 * _EPS * (1 + np.abs(peak)) + 4 * _EPS * (
            np.abs(w1[narrow]) + np.abs(w2[narrow])
        ) / (2 * h)
    return far, error


def _terms(
    rows: Rows, Q: npt.NDArray, rho: npt.NDArray, a: npt.NDArray
) -> _Terms:
    """The log-likelihood (of densities on the scaled log age) at each
    ``(Q, rho, a)``."""
    m = len(Q)
    value, error = np.zeros(m), np.zeros(m)
    slope, curve = np.zeros((m, 2)), np.zeros((m, 2, 2))
    slope_error = np.zeros((m, 2))

    def at(y: npt.NDArray) -> tuple:
        w = rho[:, None] * y - a[:, None]
        off = 2 * _EPS * (np.abs(rho[:, None] * y) + np.abs(a[:, None]))
        return w, off, np.broadcast_to(Q[:, None], w.shape)

    def add(
        y: npt.NDArray,
        n: npt.NDArray,
        d1: npt.NDArray,
        d2: npt.NDArray,
        off: npt.NDArray,
    ) -> None:
        # w = rho y - a
        slope[:, 0] += (n * d1 * y).sum(1)
        slope[:, 1] -= (n * d1).sum(1)
        curve[:, 0, 0] += (n * d2 * y * y).sum(1)
        curve[:, 0, 1] -= (n * d2 * y).sum(1)
        curve[:, 1, 1] += (n * d2).sum(1)
        own = 4 * _TAIL * np.abs(d1) + np.abs(d2) * off
        slope_error[:, 0] += (n * own * np.abs(y)).sum(1)
        slope_error[:, 1] += (n * own).sum(1)
        error[:] += (n * np.abs(d1) * off).sum(1)

    lam_x = m_r = m_l = m_1 = m_2 = np.zeros((m, 0))
    if len(rows.x):
        w, off, q = at(rows.x)
        lg = _log_g(w, q)
        lam_x = _lam(w, q)
        value += (rows.n_x * lg).sum(1) + rows.n_x.sum() * np.log(rho)
        error += 8 * _EPS * (rows.n_x * (1 + np.abs(lg))).sum(1)
        add(rows.x, rows.n_x, lam_x, -np.exp(q * w), off)
        slope[:, 0] += rows.n_x.sum() / rho
        curve[:, 0, 0] -= rows.n_x.sum() / rho**2
    if len(rows.r):
        w, off, q = at(rows.r)
        log_s = _tails(w, q)[0]
        h = np.exp(_log_g(w, q) - log_s)
        m_r = -h
        value += (rows.n_r * log_s).sum(1)
        error += _TAIL * (rows.n_r * np.abs(log_s)).sum(1)
        add(rows.r, rows.n_r, m_r, -_times(h, _lam(w, q) + h), off)
    if len(rows.l):
        w, off, q = at(rows.l)
        log_f = _tails(w, q)[1]
        m_l = np.exp(_log_g(w, q) - log_f)
        value += (rows.n_l * log_f).sum(1)
        error += _TAIL * (rows.n_l * np.abs(log_f)).sum(1)
        add(rows.l, rows.n_l, m_l, _times(m_l, _lam(w, q) - m_l), off)
    if len(rows.s):
        w1, off1, q = at(rows.s)
        w2, off2, _ = at(rows.e)
        log_p, own = _log_between(w1.ravel(), w2.ravel(), q.ravel())
        log_p, own = log_p.reshape(w1.shape), own.reshape(w1.shape)
        h1 = np.exp(_log_g(w1, q) - log_p)
        h2 = np.exp(_log_g(w2, q) - log_p)
        m_1, m_2 = -h1, h2
        n = rows.n_i
        value += (n * log_p).sum(1)
        error += (n * own).sum(1)
        add(rows.e, n, h2, _times(h2, _lam(w2, q) - h2), off2)
        add(rows.s, n, -h1, -_times(h1, _lam(w1, q) + h1), off1)
        both = n * h1 * h2
        curve[:, 0, 0] += (2 * both * rows.s * rows.e).sum(1)
        curve[:, 0, 1] -= (both * (rows.s + rows.e)).sum(1)
        curve[:, 1, 1] += (2 * both).sum(1)
        wide = np.maximum(np.abs(rows.s), np.abs(rows.e))
        slope_error[:, 0] += (n * (h1 + h2) * own * wide).sum(1)
        slope_error[:, 1] += (n * (h1 + h2) * own).sum(1)
    curve[:, 1, 0] = curve[:, 0, 1]
    # (the sums, by pairs: a few eps of their sizes)
    error += 8 * _EPS * np.abs(value)
    return _Terms(
        value, slope, curve, error, slope_error, (lam_x, m_r, m_l, m_1, m_2)
    )


def _root(curve: npt.NDArray) -> npt.NDArray:
    """``S`` with ``S S'`` the inverse of minus ``curve`` (2 by 2, one for
    each shape), lower triangular; ``nan`` where that is not positive
    definite."""
    a, b, d = -curve[:, 0, 0], -curve[:, 0, 1], -curve[:, 1, 1]
    # Cholesky's factor of the inverse from that of the matrix reversed
    with np.errstate(all="ignore"):
        root_d = np.sqrt(d)
        left = np.sqrt(a - b * b / d)
        S = np.zeros_like(curve)
        S[:, 0, 0] = 1 / left
        S[:, 1, 0] = -b / d / left
        S[:, 1, 1] = 1 / root_d
    S[~np.isfinite(S).all((1, 2))] = np.nan
    return S


class _Peak(NamedTuple):
    """The best ``(rho, a)`` found at each shape, its value and rounding, and
    the second derivative there."""

    rho: npt.NDArray
    a: npt.NDArray
    value: npt.NDArray
    error: npt.NDArray
    curve: npt.NDArray


def _climb(
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
    steps: int = 60,
) -> _Peak:
    """The best ``(rho, a)`` at each shape from the ones given, by Newton's
    method with its step cut while the value falls."""
    at = _terms(rows, Q, rho, a)
    rho, a, slope = rho.copy(), a.copy(), at.slope
    value, error, curve = at.value, at.error, at.curve
    value = np.where(np.isfinite(value), value, -np.inf)
    going = np.ones(len(Q), dtype=bool)
    # The age that e^{Qw} is largest at, of those whose term falls with it
    last = np.max(np.concatenate([rows.x, rows.r, rows.s]), initial=-np.inf)
    first = np.min(np.concatenate([rows.x, rows.l, rows.e]), initial=np.inf)
    edge = np.where(Q > 0, last, first)
    edge = np.where(np.isfinite(edge), edge, 0.0)
    for _ in range(steps):
        i = np.flatnonzero(going)
        if not len(i):
            break
        S = _root(curve[i])
        g = np.einsum("nji,nj->ni", S, slope[i])
        size = np.sqrt((g * g).sum(1))
        d = np.einsum("nij,nj->ni", S, g)
        bad = ~np.isfinite(d).all(1)
        if bad.any():
            # (no Newton step: along the slope, by the parameters' sizes)
            plain = slope[i] * np.c_[rho[i] ** 2, (1 + np.abs(a[i])) ** 2]
            plain /= np.abs(plain).max(1)[:, None]
            d = np.where(bad[:, None], plain, d)
            size = np.where(bad, 1.0, size)
        # (rho stays above 0)
        t = np.minimum(1.0, 0.9 * rho[i] / np.maximum(-d[:, 0], 1e-300))
        # (nor does the exponent at the last age grow by more than 1 once it
        # is above 0: Newton's step from below overshoots an exponential)
        now = Q[i] * (rho[i] * edge[i] - a[i])
        more = Q[i] * (d[:, 0] * edge[i] - d[:, 1])
        room = np.maximum(1 - now, 1.0)
        t = np.where(more * t > room, room / np.where(more > 0, more, 1), t)
        left = np.arange(len(i))
        before = value[i]
        for _ in range(25):
            if not len(left):
                break
            k = i[left]
            r2 = rho[k] + t[left] * d[left, 0]
            a2 = a[k] + t[left] * d[left, 1]
            new = _terms(rows, Q[k], r2, a2)
            up = new.value >= value[k] - 1e-13 * np.abs(value[k])
            took = k[up]
            rho[took], a[took] = r2[up], a2[up]
            value[took], error[took] = new.value[up], new.error[up]
            slope[took], curve[took] = new.slope[up], new.curve[up]
            left = left[~up]
            t[left] *= 0.3
        going[i[left]] = False
        # (a step this short is Newton's last: what is left is its square)
        going[i[(size < 1e-4) & ~bad]] = False
        # (nor is anything left where the step gained only rounding)
        going[i[value[i] - before <= 1e-13 * np.abs(before)]] = False
    return _Peak(rho, a, value, error, curve)


def _around(
    rows: Rows,
    Q: npt.NDArray,
    best: _Peak,
    r: float,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, _Terms]:
    """The three points about each of ``best``, their terms, and what the
    highest value over all ``(rho, a)`` can be above the highest of the
    three (the proof is in the module's docstring): ``inf`` where the
    slopes do not agree with a peak beside them."""
    rho, a = best.rho, best.a
    S = _root(best.curve)
    d = r * np.einsum("nij,cj->nci", S, _CORNERS)
    r3 = (rho[:, None] + d[:, :, 0]).ravel()
    a3 = (a[:, None] + d[:, :, 1]).ravel()
    sound = np.isfinite(r3) & np.isfinite(a3) & (r3 > 0)
    r3, a3 = np.where(sound, r3, 1.0), np.where(sound, a3, 0.0)
    t = _terms(rows, np.repeat(Q, 3), r3, a3)
    S3 = np.repeat(S, 3, axis=0)
    v = np.tile(_CORNERS, (len(Q), 1))
    # The slopes in standard errors, and their rounding
    g = np.einsum("nji,nj->ni", S3, t.slope)
    off = np.einsum("nji,nj->ni", np.abs(S3), t.slope_error)
    eta = (np.sqrt(((g + r * v) ** 2).sum(1)) + np.sqrt((off**2).sum(1))) / r
    eta = np.where(sound & np.isfinite(eta), eta, np.inf).reshape(-1, 3)
    worst = eta.max(1)
    above = np.where(worst <= 0.5, r * r * (1 + worst), np.inf)
    return r3, a3, above, t


def _c(k: npt.NDArray) -> npt.NDArray:
    """``k log k - k - log Gamma(k + 1)``, which falls from 0 and is
    convex (its second derivative is ``1/k - psi'(k + 1) > 0``)."""
    return _h(np.asarray(k, dtype=float)) - np.log(k)


def _near_the_cut(
    rows: Rows, Q: npt.NDArray, rho: npt.NDArray, a: npt.NDArray, cuts: tuple
) -> tuple[npt.NDArray, npt.NDArray]:
    """``(rho, a)``, or where it is higher the member next to the law cut
    off at one end: with ``u = w / Q`` its ``rate (y - cut)``, moved so that
    a failure at the cut has the slope it has in the law."""
    for sign, law in zip((1.0, -1.0), cuts):
        far = Q * sign > 1.5
        if law is None or not far.any():
            continue
        q = np.abs(Q[far])
        k = 1 / q**2
        shift = k * np.log(law.share if law.share > 0 else k)
        # (-shift past the cut where nothing is at it)
        r1 = law.rate * q
        a1 = sign * (law.rate * law.cut - shift) * q
        here = _terms(rows, Q[far], rho[far], a[far]).value
        there = _terms(rows, Q[far], r1, a1).value
        better = _or_less(there) > _or_less(here)
        rho, a = rho.copy(), a.copy()
        rho[far] = np.where(better, r1, rho[far])
        a[far] = np.where(better, a1, a[far])
    return rho, a


def _or_less(v: npt.NDArray) -> npt.NDArray:
    """``v``, and ``-inf`` where it is not a number."""
    return np.where(np.isfinite(v), v, -np.inf)


class _Shapes(NamedTuple):
    """The best values found at some shapes: actual members' (``low``, less
    rounding), and what none is above (``high``)."""

    Q: npt.NDArray
    rho: npt.NDArray
    a: npt.NDArray
    low: npt.NDArray
    high: npt.NDArray

    def join(self, other: _Shapes) -> _Shapes:
        """Both, by the size of ``Q``, falling (so the shape rises)."""
        both = [np.r_[u, v] for u, v in zip(self, other)]
        order = np.argsort(-np.abs(both[0]), kind="stable")
        return _Shapes(*(v[order] for v in both))


def _shapes(
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
    r: float,
    cuts: tuple = (None, None),
) -> _Shapes:
    """The best at the shapes ``Q``, from ``(rho, a)`` or from next to the
    laws ``cuts`` (:func:`_cut_off`, for ``Q > 0`` and ``Q < 0``)."""
    rho, a = _near_the_cut(rows, Q, rho, a, cuts)
    best = _climb(rows, Q, rho, a)
    rho, a = best.rho, best.a
    _, _, above, t = _around(rows, Q, best, r)
    three = (t.value + t.error).reshape(-1, 3).max(1)
    high = np.where(np.isfinite(three), three + above, np.inf)
    low = _or_less(best.value - best.error)
    return _Shapes(Q, rho, a, low, high)


def _cells(units: float, s: _Shapes) -> npt.NDArray:
    """What no member is above, for the shapes from ``k = 0`` to the first
    of ``s``, and from each to the next but for the last (after which there
    is no pair)."""
    k = 1 / s.Q**2
    up = s.high - units * _c(k)
    down = s.low - units * _c(k)
    step = np.diff(k)
    # Phi is concave: past a pair of shapes it is below the line through
    # them, highest where the nearer is high and the farther low
    ahead = (up[1:] - down[:-1]) / step  # slope through (j, j + 1), used past
    behind = (down[1:] - up[:-1]) / step  # the same, used before j
    out = np.full(len(k), np.inf)
    # (down to k = 0, where c is 0; c is convex, so the highest is at an end)
    out[0] = max(up[0] - behind[0] * k[0], up[0] + units * _c(k[:1])[0])

    c = units * _c(k)
    j = np.arange(len(k) - 1)
    # Line A, from the pair before (or through this end alone: none)
    slope_a = np.r_[np.inf, ahead[:-1]]
    # Line B, from the pair after
    slope_b = np.r_[behind[1:], -np.inf]
    with np.errstate(all="ignore"):
        # A(k) = up[j] + slope_a (k - k_j), B(k) = up[j+1] - slope_b (k_{j+1}
        # - k); each also bounds the end it starts from
        a_end = np.where(np.isfinite(slope_a), up[j] + slope_a * step, np.inf)
        b_start = np.where(
            np.isfinite(slope_b), up[j + 1] - slope_b * step, np.inf
        )
        first = np.minimum(up[j], b_start) + c[j]
        last = np.minimum(up[j + 1], a_end) + c[j + 1]
        # where they cross, inside the cell
        both = np.isfinite(slope_a) & np.isfinite(slope_b)
        t = (b_start - up[j]) / (slope_a - slope_b)
        cross = both & (t > 0) & (t < step)
        t = np.where(cross, t, 0.0)
        height = up[j] + slope_a * t + units * _c(k[j] + t)
        height = np.where(cross, height, -np.inf)
        # with one line only it is highest at an end too
        one = np.maximum(
            np.where(np.isfinite(slope_a), a_end + c[j + 1], np.inf),
            up[j] + c[j],
        )
        other = np.maximum(
            np.where(np.isfinite(slope_b), b_start + c[j], np.inf),
            up[j + 1] + c[j + 1],
        )
        top = np.where(
            both, np.maximum(np.maximum(first, last), height), np.inf
        )
        top = np.minimum(top, np.minimum(one, other))
    out[1:] = np.where(np.isnan(top), np.inf, top)
    return out


# -- next to the Normal --------------------------------------------------------

#: The largest hazard at 0 of the standardised log time, for ``0 <= Q <=
#: 1/4``: ``g(w) / g(0)`` falls with ``Q`` at each ``w > 0``, so it rises with
#: ``Q``, to 0.8501 at 1/4
_HAZARD_0 = 0.851
#: Its density at 0 is at most the Normal's
_DENSITY_0 = 0.39895


def _centre(Q: npt.NDArray) -> npt.NDArray:
    """What the mean of ``lambda^4 max(1, (k/G)^2)`` is at most, given ``w
    > 0`` or given ``w < 0`` (:func:`_fourths`), for ``0 <= Q <= 1/4``."""
    a, b = _HAZARD_0, _DENSITY_0
    right = 3 + 9 * a * Q + 6 * Q**2 + 6 * a * Q**3
    left = ((3 + 2 * Q**2) * (1 + 4 * b * Q) + 2 * b * Q) / (
        (1 - Q**2) * (1 - 2 * Q**2)
    )
    return np.maximum(right, left)


def _right(h: npt.NDArray, Q: npt.NDArray) -> npt.NDArray:
    """The same given ``w > w_0 >= 0``, with ``h`` at least the hazard at
    ``w_0``."""
    e2 = 1 + h * Q + h**2
    e3 = 2 * Q * e2 + 2 * h + h**3
    return 3 * Q * e3 + 3 * e2 + h**4


def _left(h: npt.NDArray, Q: npt.NDArray) -> npt.NDArray:
    """The same given ``w < w_0 <= 0``, with ``h`` at least the reversed
    hazard at ``w_0``."""
    share = 1 - h * Q
    with np.errstate(all="ignore"):
        g2 = 1 / share**2
        out = (3 + 2 * Q**2) / ((1 - Q**2) * (1 - 2 * Q**2)) * (
            1 + h * Q / share + h * Q * g2
        ) + g2 * (h * Q + 3 * h**2 + h**4)
    return np.where(share > 0, out, np.inf)


def _fourths(held: tuple, Q: npt.NDArray) -> tuple:
    r"""For each row, what the mean of ``lambda^4 max(1, (k/G)^2)`` over its
    range is at most, at every shape from 0 to ``Q <= 1/4``, with the row's
    slopes ``m`` in ``w`` held (``held``, of :func:`_terms`). ``lambda = (k -
    G) / sqrt(k)`` is the slope of the log density, ``G = k e^{Qw}`` a
    Gamma(``k``) variable, ``k = 1 / Q^2``.

    *A failure*: ``lambda = m`` itself, and ``k / G = 1 / (1 - m Q)``.

    *The other rows.* ``f`` is the function, which grows both ways from ``w
    = 0``. Integrals by parts give the moments of ``G - k`` over ``G > g``:
    with ``H`` the hazard of ``log G`` at ``g``, ``E_1 = H``, ``E_2 = k + E_1
    + H (g - k)``, ``E_3 = 2 E_2 + 2 k E_1 + H (g - k)^2`` and ``E_4 = 3 E_3 +
    3 k E_2 + H (g - k)^3``; and those over ``G < g``, with the weight
    ``1/G^2`` taken into the shape ``k - 2``, in the same way.

    - A range that begins at ``w_0 >= 0`` and has no end. The density's log is
      concave, so ``g - k <= H``, and ``H = |m| sqrt(k)``: that is
      :func:`_right`, which rises with ``Q`` and ``|m|``.
    - One that ends at ``w_0 <= 0`` and has no start: ``k - g <= H``, so ``g
      >= k (1 - m Q)``: :func:`_left`.
    - One that ``w = 0`` is in: the mean of ``f`` is at most the larger of
      those over its two parts, and each rises as its part grows (``f`` grows
      away from 0). So it is at most the larger of those over all ``w > 0``
      and all ``w < 0``: :func:`_centre`, from the same moments at ``g = k``.
    - An interval with ``0 <= w_1 < w_2`` and slopes ``m_1 < 0 < m_2``. The
      mean rises with ``w_2``, so :func:`_right` holds, with the hazard at
      ``w_1`` at most ``|m_1|``. And ``f`` is at most its value at ``w_2``:
      the density falls, so the width is at most ``1/m_2``; ``|lambda|`` at
      ``w_1`` is at most its mean ``|m_1 + m_2|``; and over the width it
      grows by at most ``(1 + Q |lambda(w_2)|) / m_2``.
    - One with ``w_1 < w_2 <= 0``, in the same way: ``lambda(w_1) <= m_1 + m_2
      + 1 / |m_1|``.

    Which of them a row is in at another shape is not known, so the largest
    that its slopes allow is taken (the sign of ``m_1 + m_2``, the mean of
    ``lambda``, tells the last two apart).
    """
    safe = 1 + 1e-9  # (the slopes' own rounding is below 1e-11 of them)
    lam, m_r, m_l, m_1, m_2 = (np.abs(m) * safe for m in held)
    Q = Q[:, None]
    middle = _centre(Q)
    with np.errstate(all="ignore"):
        left = 1 - np.maximum(held[0], 0) * safe * Q
        exact = np.where(left > 0, lam**4 / np.minimum(left, 1) ** 2, np.inf)
        running = np.maximum(middle, _right(m_r, Q))
        found = np.maximum(middle, _left(m_l, Q))
        # Intervals
        mean = held[3] + held[4]
        near = np.abs(mean) + 1e-9 * (m_1 + m_2)
        w = 1 / m_2 * safe**2
        most = np.where(Q * w < 1, (near + w) / (1 - Q * w), np.inf)
        after = np.minimum(_right(m_1, Q), most**4)
        most = near + 1 / m_1 * safe**2
        room = 1 - Q * most
        within = np.where(room > 0, most**4 / room**2, np.inf)
        before = np.minimum(_left(m_2, Q), within)
        slack = 1e-9 * (m_1 + m_2)
        between = np.maximum(
            middle,
            np.maximum(
                np.where(mean <= slack, after, 0.0),
                np.where(mean >= -slack, before, 0.0),
            ),
        )
    return exact, running, found, between


def _near_normal(
    rows: Rows,
    ends: tuple[npt.NDArray, npt.NDArray],
    rho: npt.NDArray,
    a: npt.NDArray,
    r: float,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
    """For the cells ``[Qa, Qb]`` of ``ends`` (none across 0): what no member
    is above, with the best member's value (less rounding), ``rho`` and ``a``
    at each cell's middle."""
    Qa, Qb = ends
    Qm = 0.5 * (Qa + Qb)
    half = 0.5 * (Qb - Qa)
    best = _climb(rows, Qm, rho, a)
    r3, a3, above, t = _around(rows, Qm, best, r)
    # The curvature in Q, a point
    size = np.maximum(np.abs(Qa), np.abs(Qb))
    Q3 = np.repeat(size, 3)
    held = t.held
    if True:
        # (for Q < 0 the reversed ages: slopes change sign, and a unit
        # still running is one found failed)
        x, m_r, m_l, m_1, m_2 = held
        neg = np.repeat(Qm < 0, 3)
        by = _fourths(held, Q3)
        if neg.any():
            back = _fourths((-x, -m_l, -m_r, -m_2, -m_1), Q3)
            back = (back[0], back[2], back[1], back[3])
            by = tuple(np.where(neg[:, None], b, f) for b, f in zip(back, by))
    fourth = sum(
        (n * v).sum(1)
        for n, v in zip((rows.n_x, rows.n_r, rows.n_l, rows.n_i), by)
        if len(n)
    )
    curve = rows.units * (-1 / 6 + Q3**4 / 12) + fourth / 6
    curve = np.maximum(curve, 0.0)
    # The slope in Q at the held slopes, by a small step the other way:
    # there the bound is no lower than the member at the same point is
    half3 = np.repeat(half, 3)
    step = np.minimum(1e-2 * half3, 1e-4)
    value = t.value + t.error
    out = np.full(len(value), -np.inf)
    for side in (1.0, -1.0):
        back = _terms(rows, np.repeat(Qm, 3) - side * step, r3, a3)
        fall = np.maximum(value - (back.value - back.error), 0.0) / step
        out = np.maximum(
            out, value + fall * half3 + 0.5 * curve * half3 * (half3 + step)
        )
    ceiling = out.reshape(-1, 3).max(1) + above
    ceiling = np.where(np.isnan(ceiling), np.inf, ceiling)
    low = _or_less(best.value - best.error)
    return ceiling, low, best.rho, best.a


# -- the whole of it -----------------------------------------------------------


class Ceiling(NamedTuple):
    """What :func:`ceiling` found."""

    #: Nothing is above this; ``None`` where that wasn't shown within the
    #: work allowed
    highest: float | None
    #: The best member met, less rounding, and its ``(Q, rho, a)``
    best: float
    member: tuple[float, float, float]
    #: The shapes looked at
    shapes: int


def _moved(
    Q: npt.NDArray, rho: npt.NDArray, a: npt.NDArray, to: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """Where to start at the shapes ``to`` from the best points at ``Q``: the
    same ``u = w / Q`` where the shapes are small, the same ``w`` near the
    Normal."""
    size = np.maximum(np.abs(to), 0.7) / np.maximum(np.abs(Q), 0.7)
    return rho * size, a * size


def ceiling(
    rows: Rows,
    start: tuple[float, float, float],
    target: float,
    within: float,
    most: int = _MOST,
    settled: tuple[float, float] = (0.0, 0.0),
) -> Ceiling:
    """A number that no member's log-likelihood is above, below ``target``;
    ``start`` is a member ``(Q, rho, a)`` near the best, from which the
    others are found, and ``within`` how far ``target`` is above it.
    ``settled`` are the shapes ``k``, for ``Q > 0`` and for ``Q < 0``, below
    which every member is known to be below ``target`` or a law that no
    member reaches (:func:`_small_shapes`): they are left out."""
    units = rows.units
    cuts = (_cut_off(rows), _cut_off(rows.mirrored()))
    r = float(np.clip(0.3 * np.sqrt(max(within, 0.0)), 1e-5, _RADIUS))
    Q_fit = float(start[0])
    best = [-np.inf, (np.nan, np.nan, np.nan)]
    used = 0

    def note(low: npt.NDArray, Q: Any, rho: Any, a: Any) -> None:
        nonlocal used
        used += len(low)
        i = int(np.argmax(low))
        if low[i] > best[0]:
            best[0] = float(low[i])
            best[1] = (float(Q[i]), float(rho[i]), float(a[i]))

    def result(highest: float | None) -> Ceiling:
        return Ceiling(highest, best[0], best[1], used)

    # Steps away from the fit: a cell next to it is about as wide as rounding
    # and the tolerance allow, the others about as wide as they are far
    first = np.sqrt(max(within, 1e-12) / units)
    away = first * 2.0 ** np.arange(60)
    highest = -np.inf

    # 1. Next to the Normal
    edges = np.r_[np.linspace(-Q0, Q0, 7), 0.0]
    if abs(Q_fit) < Q0:
        near = np.r_[Q_fit - 0.5 * first, Q_fit + 0.5 * first]
        near = np.r_[near, Q_fit - away, Q_fit + away]
        edges = np.r_[edges, near[np.abs(near) < Q0]]
    edges = np.unique(edges)
    Qa, Qb = edges[:-1], edges[1:]
    rho0, a0 = _moved(
        np.full(len(Qa), Q_fit),
        np.full(len(Qa), start[1]),
        np.full(len(Qa), start[2]),
        0.5 * (Qa + Qb),
    )
    for _ in range(_ROUNDS):
        up, low, rho, a = _near_normal(rows, (Qa, Qb), rho0, a0, r)
        note(low, 0.5 * (Qa + Qb), rho, a)
        if best[0] > target or used > most:
            return result(None)
        keep = ~(up < target)
        highest = max(highest, float(np.max(up[~keep], initial=-np.inf)))
        Qm = 0.5 * (Qa + Qb)[keep]
        if np.any((Qb - Qa)[keep] < 1e-3 * first):
            return result(None)
        Qa, Qb = np.r_[Qa[keep], Qm], np.r_[Qm, Qb[keep]]
        if not len(Qa):
            break
        rho0, a0 = np.tile(rho[keep], 2), np.tile(a[keep], 2)
    else:
        return result(None)

    # 2. The other shapes, on either side
    for sign in (1.0, -1.0):
        grid = Q0 * np.r_[0.9, 0.95, 1.0, 1.35 ** np.arange(1, 11)]
        if sign * Q_fit > 0.8 * Q0:
            # (in the log of Q)
            at = abs(Q_fit)
            grid = np.r_[grid, at * np.exp(away), at * np.exp(-away)]
            grid = np.r_[grid, at]
        grid = grid[(grid >= 0.9 * Q0) & (grid <= Q0 * 1.35**10)]
        known = settled[0 if sign > 0 else 1]
        if known > 0:
            # (from the largest shape that is settled on)
            top = max(known**-0.5 * (1 + 1e-9), Q0)
            more = np.geomspace(Q0, top, 2 + int(4 * np.log(top / Q0)))
            grid = np.r_[grid[grid < top], more, top * 1.2]
        grid = np.unique(grid)[::-1]
        s = _path(rows, sign * grid, start, r, cuts)
        note(s.low, s.Q, s.rho, s.a)
        for _ in range(_ROUNDS):
            if best[0] > target or used > most:
                return result(None)
            up = _cells(units, s)
            # (the last cells, past Q0, are those of 1.)
            inside = np.r_[True, np.abs(s.Q[:-1]) > Q0]
            inside &= ~(1 / s.Q**2 <= known)
            high = np.flatnonzero(inside & ~(up < target))
            if not len(high):
                highest = max(highest, float(np.max(up[inside])))
                break
            new = np.empty(len(high))
            low_end = high == 0
            new[low_end] = s.Q[0] * 1.5
            i = high[~low_end]
            new[~low_end] = sign * np.sqrt(s.Q[i - 1] * s.Q[i])
            if np.any(np.abs(new) > 1e3) or np.any(
                np.abs(new[~low_end] / s.Q[i] - 1) < 1e-3 * first
            ):
                return result(None)
            near = np.maximum(high - 1, 0)
            rho0, a0 = _moved(s.Q[near], s.rho[near], s.a[near], new)
            more = _shapes(rows, new, rho0, a0, r, cuts)
            note(more.low, more.Q, more.rho, more.a)
            s = s.join(more)
        else:
            return result(None)
    return result(highest)


def _path(
    rows: Rows,
    Q: npt.NDArray,
    start: tuple[float, float, float],
    r: float,
    cuts: tuple = (None, None),
) -> _Shapes:
    """The best points at the shapes ``Q`` (of one sign, their sizes
    falling): at a few of them each from the one before it on the way from
    ``start``, at the rest from the nearest of those."""
    size = np.log(np.abs(Q))
    at = float(np.clip(np.log(max(abs(start[0]), Q0)), size[-1], size[0]))
    stops = np.unique(np.r_[np.arange(at, size[0], 0.5), size[0]])
    known = [(float(start[0]), float(start[1]), float(start[2]))]
    for way in (
        stops,
        np.unique(np.r_[np.arange(at, size[-1], -0.5), size[-1]])[::-1],
    ):
        last = np.array(known[0])
        for stop in way:
            to = np.array([np.sign(Q[0]) * np.exp(stop)])
            rho, a = _moved(last[:1], last[1:2], last[2:], to)
            rho, a = _near_the_cut(rows, to, rho, a, cuts)
            best = _climb(rows, to, rho, a)
            last = np.array([to[0], best.rho[0], best.a[0]])
            known.append((last[0], last[1], last[2]))
    near = np.array(known[1:])
    i = np.argmin(np.abs(np.log(np.abs(near[:, :1])) - size), axis=0)
    rho, a = _moved(near[i, 0], near[i, 1], near[i, 2], Q)
    return _shapes(rows, Q, rho, a, r, cuts)


# -- the data ------------------------------------------------------------------


class Scaled(NamedTuple):
    """The rows on the log ages less ``centre``, divided by ``spread``."""

    rows: Rows
    #: The log of the least age, the mean of the logs less that, and the
    #: spread
    least: float
    centre: float
    spread: float

    def member(self, params: Any) -> tuple[float, float, float]:
        """``(Q, rho, a)`` of ``(mu, sigma, Q)``."""
        mu, sigma, Q = (float(v) for v in params)
        a = (mu - self.least - self.centre) / sigma
        return Q, self.spread / sigma, a

    def params(self, member: tuple) -> tuple[float, float, float]:
        """``(mu, sigma, Q)`` of ``(Q, rho, a)``."""
        Q, rho, a = member
        sigma = self.spread / rho
        return self.least + self.centre + a * sigma, sigma, Q


def scaled(start: Any, end: Any, weight: Any) -> Scaled | None:
    """The rows whose ranges of ages are ``start`` to ``end`` (equal for a
    failure; ``-inf`` and ``inf`` for an open side), each range once;
    ``None`` where they have fewer than two different ages."""
    each = np.array([start, end], dtype=float).T
    weight = np.asarray(weight, dtype=float)
    keep = weight > 0
    each, i = np.unique(each[keep], axis=0, return_inverse=True)
    n = np.bincount(np.ravel(i), weights=weight[keep])
    first, last = each.T
    ages = each[np.isfinite(each)]
    if len(ages) < 2 or not ages.min() > 0 or np.ptp(ages) == 0:
        return None
    least = float(ages.min())

    def logs(v: npt.NDArray) -> npt.NDArray:
        # (from the least age, so that ages close together for their size
        # keep their digits)
        return np.where(np.isfinite(v), np.log1p((v - least) / least), v)

    first, last = logs(first), logs(last)
    y = np.concatenate([first, last])
    y = y[np.isfinite(y)]
    centre, spread = float(np.mean(y)), float(np.std(y))

    def place(v: npt.NDArray) -> npt.NDArray:
        return (v - centre) / spread

    x = first == last
    r = np.isposinf(last) & ~x
    f = np.isneginf(first) & ~x
    i = ~(x | r | f)
    rows = Rows(
        place(first[x]),
        n[x],
        place(first[r]),
        n[r],
        place(last[f]),
        n[f],
        place(first[i]),
        place(last[i]),
        n[i],
    )
    return Scaled(rows, float(np.log(least)), centre, spread)


# -- whether there is a maximum -----------------------------------------------


class _Cut(NamedTuple):
    """The best power law cut off above: ``F(y) = e^{rate (y - cut)}``."""

    #: Its log-likelihood on the scaled log ages, and what none of these
    #: laws is above (:func:`_most_of_cuts`)
    value: float
    high: float
    #: The shape below which every member with ``Q > 0`` is below it; 0 where
    #: that isn't proven
    settled: float
    #: Where it is, and ``A / n_T`` (:func:`_small_shapes`); 0 where no
    #: failure is at the cut
    cut: float
    rate: float
    share: float


def _cut_off(rows: Rows) -> _Cut | None:
    """The law of :class:`_Cut` on ``rows``; ``None`` where there is no best
    one."""
    from .distributions._cut_off_laws import _from_a_cut
    from .distributions._cut_off_laws import _Rows as CutRows

    none = np.full(len(rows.r), np.inf)
    start = np.r_[rows.r, np.full(len(rows.l), -np.inf), rows.s]
    end = np.r_[none, rows.l, rows.e]
    n = np.r_[rows.n_r, rows.n_l, rows.n_i]
    found = _from_a_cut(CutRows(-rows.x, rows.n_x, -end, -start, n))
    if found is None:
        return None
    value, cut, rate = found
    cut = -cut
    ages = np.r_[rows.x, end[np.isfinite(end)]]
    nearest = float(ages[np.argmin(np.abs(ages - cut))])
    high = min(
        _most_of_cuts(rows, start, end, n, c, rate * (1 + more))
        for c in {cut, nearest}
        for more in (1e-9, 1e-7, 1e-6, 1e-5)
    )
    # (where to start from at a small shape: :func:`_near_the_cut`)
    failures = float(np.sum(rows.n_x[rows.x == cut]))
    share = 0.0
    if failures:
        inside = (end >= cut) & (start < cut)
        e = np.exp(rate * (start[inside] - cut))
        share = float(np.sum(rows.n_x) + np.sum(n[end < cut]))
        share = (share - float(np.sum(n[inside] * e / (1 - e)))) / failures
    return _Cut(
        value,
        high,
        _small_shapes(rows, start, end, n, cut, rate),
        cut,
        rate,
        max(share, 0.0),
    )


def _most_of_cuts(
    rows: Rows,
    start: npt.NDArray,
    end: npt.NDArray,
    n: npt.NDArray,
    cut: float,
    rate: float,
) -> float:
    """What no law cut off above is above, from the slopes of the one with
    ``cut`` and ``rate`` (weak duality: :func:`_small_shapes`, at ``k = 0``).
    They may be any that add up to 0 with a sum of slopes times ages of at
    most 0. What is missing from a sum of 0 goes to the rows with an end at
    the cut: a failure there may have any slope up to 1, and the end of a
    range any from 0 to the slope that it has just past the cut, ``1 + t``.
    Where there are none, the ``t`` are taken in the same ratio."""
    if not np.all(start < cut):
        return np.inf
    at = rows.x >= cut
    holds = (end >= cut) & np.isfinite(start)
    before = end < cut
    between = before & np.isfinite(start)
    e = np.exp(rate * np.where(holds, start - cut, 0.0))
    t = np.where(holds, e / np.where(holds, 1 - e, 1.0), 0.0)
    missing = float(np.sum(n * t))
    missing -= float(rows.n_x[~at].sum() + n[before].sum())
    failures_at = float(rows.n_x[at].sum())
    ends_at = float(np.sum((n * (1 + t))[end == cut]))
    if missing > ends_at + failures_at or (missing < 0 and not failures_at):
        if not missing > 0 or failures_at or ends_at:
            if not np.sum(n * t) > 0:
                return np.inf
        t = t * (1 - missing / float(np.sum(n * t)))
    span = np.where(between, end, 0.0) - np.where(between, start, 0.0)
    e = np.exp(-rate * span)
    t = np.where(between, e / np.where(between, 1 - e, 1.0), t)
    # The slopes times the ages past the cut (0 for what is at it)
    total = float(np.sum((rows.n_x * (rows.x - cut))[~at]))
    total += float(np.sum((n * (end - cut))[before]))
    total += float(np.sum(n * t * span))
    total -= float(np.sum((n * t * (start - cut))[holds]))
    safe = np.where(t > 0, t, 1.0)
    own = np.where(t > 0, t * np.log(safe / (1 + safe)) - np.log1p(t), 0.0)
    high = float(np.sum(n * own))
    failures = float(rows.n_x.sum())
    if not total < 0:
        return np.inf
    if failures:
        high += failures * (float(np.log(failures / -total)) - 1)
    return high + 1e-12 * (rows.units + abs(high))


def _small_shapes(
    rows: Rows,
    start: npt.NDArray,
    end: npt.NDArray,
    n: npt.NDArray,
    cut: float,
    rate: float,
) -> float:
    r"""A shape ``k_0`` such that every member with ``0 < k < k_0`` is below
    the best power law cut off above, or 0 where none is proven.

    It is for the law that is cut at the last failure ``y_T``, with every
    other range beginning before it. Write ``v = rate (y - y_T)``, ``A = n_T
    (1 - \lambda_T)`` below, and take the multipliers of the law's own best
    rate: a slope for each end of each row, ``n`` of them adding up to 0:

    - 1 for a failure before ``y_T`` and for one found failed before it;
    - ``-t``, ``t = e^v / (1 - e^v)``, at the start of a range that ``y_T`` is
      in, ``v`` that of the start;
    - for an interval before ``y_T``, ``-t`` and ``1 + t``, with ``v`` the
      difference of its ends';
    - ``\lambda_T`` for each of the ``n_T`` failures at ``y_T``, whatever
      makes the sum 0. That ``\lambda_T <= 1`` is what makes the cut the
      best one.

    As the slopes add up to 0, a member ``u = rho y - a`` of shape ``k`` has a
    log-likelihood of at most the sum over the rows of the highest value of
    the row's term less its slopes times ``u``, and a term that depends on
    ``rho`` and the slopes only: weak duality, with equality at ``k = 0`` for
    the law. Against its value there a row's term is higher by at most:

    - ``-log Gamma(1 + k) <= gamma k`` for a failure before ``y_T``;
    - that and ``k (1 - \lambda_T)(log(k (1 - \lambda_T)) - 1)`` for one at
      it;
    - that and ``(1 + t) k / e`` for any other row, where ``k t <= 1`` and
      ``k / e <= e^{s}``, ``s = t log t - (1 + t) log(1 + t)`` its value at 0:
      the density ``e^{u - e^{u/k}} / Gamma(1 + k)`` is below ``e^u / Gamma(1
      + k)``, and has a mass past 0 of at most ``k / e`` over ``Gamma(1 + k)``.
      So the row's chance, times ``Gamma(1 + k)``, is at most ``1 + k / e -
      e^v`` where ``y_T`` is in the range and its start ``v < 0``, whose
      highest log less ``-t v`` is ``s + (1 + t) log(1 + k / e)``; past 0 it
      is at most ``k / e`` and falls faster than ``e^{-tv}``.

    So with ``C`` the sum of the ``gamma`` and the ``(1 + t) / e``, a member is
    above the law by at most ``k (A log(k A / n_T) - A + C)``, below 0 for ``k
    < (n_T / A) e^{1 - C / A}``.

    The slopes used are those of the exact best rate. It lies within one part
    in ``10^7`` of the one found (its slope changes sign there: checked), and
    the answer is taken at both ends, less one part in a hundred."""
    if not len(rows.x) or not cut <= rows.x.max():
        return 0.0
    y_t = float(rows.x.max())
    if not np.all(start < y_t):
        return 0.0
    at = rows.x == y_t
    n_t = float(rows.n_x[at].sum())
    holds = np.where(end >= y_t, np.isfinite(start), False)
    certain = (end >= y_t) & np.isneginf(start)
    between = (end < y_t) & np.isfinite(start)
    gap = np.zeros(len(start))
    gap[holds] = start[holds] - y_t
    gap[between] = start[between] - end[between]
    has_t = holds | between
    before = end < y_t
    units = float(rows.n_x.sum() + n[~certain].sum())
    spare = float(np.sum(rows.n_x * (rows.x - y_t)))
    spare += float(np.sum(n[before] * (end[before] - y_t)))
    out = np.inf
    signs = []
    for r in (rate * (1 - 1e-7), rate * (1 + 1e-7)):
        e = np.exp(r * gap[has_t])
        t = np.zeros(len(start))
        t[has_t] = e / (1 - e)
        signs.append(
            float(rows.n_x.sum()) / r + spare - float(np.sum(n * t * gap))
        )
        A = n_t + float(rows.n_x[~at].sum() + n[before].sum())
        A -= float(np.sum((n * t)[holds]))
        if not A > 1e-3 * units:
            return 0.0
        C = _EULER * units + float(np.sum((n * (1 + t))[~certain])) / np.e
        s = t[has_t] * np.log(t[has_t] / (1 + t[has_t])) - np.log1p(t[has_t])
        out = min(
            out,
            n_t / A * float(np.exp(1 - C / A)),
            1.0,
            float(np.min(1 / t[has_t], initial=1.0)),
            float(np.min(np.e * np.exp(s), initial=1.0)),
        )
    if not (np.isfinite(out) and signs[0] > 0 > signs[1]):
        return 0.0
    return 0.99 * out


class Verdict(NamedTuple):
    """Whether there is a maximum."""

    #: ``True`` and ``False`` are proven
    exists: bool | None
    reason: str
    #: The best member found, as ``(mu, sigma, Q)``
    member: tuple[float, float, float] | None = None


def _first_look(rows: Rows, cuts: tuple) -> _Shapes:
    """The best members at a few shapes on either side of the Normal."""
    y = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])
    Q = np.array([0.0])
    start = _climb(rows, Q, np.array([1.0]), np.array([float(np.mean(y))]))
    out = None
    first = 0.0, float(start.rho[0]), float(start.a[0])
    for sign in (1.0, -1.0):
        size = np.array([4.0, 2.8, 2.0, 1.4, 1.0, 0.6, 0.3])
        s = _path(rows, sign * size, first, _RADIUS, cuts)
        out = (
            s
            if out is None
            else _Shapes(*(np.r_[u, v] for u, v in zip(out, s)))
        )
    assert out is not None
    return out


def _second_look(rows: Rows, s: _Shapes, sign: float, cuts: tuple) -> _Shapes:
    """``s`` with shapes further out on the side of ``sign``, and three
    rounds of the shapes halfway to the neighbours of the best."""
    on = s.Q * sign > 0
    side = _Shapes(*(v[on] for v in s))
    for _ in range(8):
        rho, a = _moved(side.Q[:1], side.rho[:1], side.a[:1], side.Q[:1] * 1.5)
        more = _shapes(rows, side.Q[:1] * 1.5, rho, a, _RADIUS, cuts)
        side = side.join(more)
    for _ in range(3):
        i = int(np.argmax(side.low))
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(side.Q)]
        new = sign * np.sqrt(side.Q[near] * side.Q[i])
        at = np.full(len(near), i)
        rho, a = _moved(side.Q[at], side.rho[at], side.a[at], new)
        side = side.join(_shapes(rows, new, rho, a, _RADIUS, cuts))
    return _Shapes(*(np.r_[v[~on], u] for v, u in zip(s, side)))


def exists(data: Scaled, params: Any = None, full: bool = True) -> Verdict:
    """Whether a GeneralizedGamma has a maximum likelihood on ``data``, whose
    rows no one age explains, and which are not all left or right censored
    without a rise in the chance of failure with age (either has none:
    ``_maximum_exists``).

    What the family tends to is a power law cut off above, a Pareto law (its
    mirror image) and, where every row is left or right censored, the same
    chance of failure at every age. The best of those is reached, so there is
    a maximum exactly when some member is as high (``research``: every
    sequence of members whose likelihood stays up has a limit, as their
    densities on the log age are log-concave).

    - *There is one*, where a member (``params`` or the best at some shapes)
      is above them all (:func:`_most_of_cuts`).
    - *There is none*, where every member is below the best limit: the
      small shapes by :func:`_small_shapes`, the rest by :func:`ceiling`. Not
      tried without ``full``.
    """
    rows = data.rows
    units = rows.units
    with np.errstate(all="ignore"):
        limits = (_cut_off(rows), _cut_off(rows.mirrored()))
        s = _first_look(rows, limits)
        i = int(np.argmax(s.low))
        best, member = float(s.low[i]), (s.Q[i], s.rho[i], s.a[i])
        if params is not None:
            given = data.member(params)
            t = _terms(rows, *(np.array([v]) for v in given))
            if t.value[0] - t.error[0] > best:
                best, member = float(t.value[0] - t.error[0]), given
        flat = -np.inf
        if not len(rows.x) and not len(rows.s):
            up, down = float(rows.n_l.sum()), float(rows.n_r.sum())
            flat = up * np.log(up / units) + down * np.log(down / units)
        margin = 1e-9 * max(1.0, units)
        values = [-np.inf if v is None else v.value for v in limits]
        top = max(*values, flat)
        if not best > top + margin:
            # Further out, towards the higher limit, and beside the best
            sign = 1.0 if values[0] >= values[1] else -1.0
            s = _second_look(rows, s, sign, limits)
            i = int(np.argmax(s.low))
            if s.low[i] > best:
                best, member = float(s.low[i]), (s.Q[i], s.rho[i], s.a[i])
        found = data.params(member)
        above = max(*(-np.inf if v is None else v.high for v in limits), flat)
        if best > above + margin:
            return Verdict(
                True, "a member is above every law the family tends to", found
            )
        if best > top + margin:
            return Verdict(
                None,
                "a member is above both limit laws, but not by enough to "
                "prove it",
                found,
            )
        if not full:
            return Verdict(None, "not looked into", found)
        settled = []
        for v in limits:
            if v is None or v.value < top - margin:
                # (its small shapes are below the higher limit by the cells)
                settled.append(0.0)
            elif not v.settled > 0:
                return Verdict(
                    None,
                    "no member found is above the best limit law, which is "
                    "cut off between two ages, or where units still running "
                    "outweigh the failures: whether members next to it are "
                    "above it is not known",
                    found,
                )
            else:
                settled.append(v.settled)
        if flat >= top - margin:
            return Verdict(
                None,
                "no member found is above the same chance of failure at "
                "every age",
                found,
            )
        shown = ceiling(
            rows,
            (float(member[0]), float(member[1]), float(member[2])),
            top - margin,
            max(top - best, 1e-6),
            settled=(settled[0], settled[1]),
        )
    if shown.highest is None:
        return Verdict(
            None,
            "the best member and the best limit law are too close to tell "
            "apart",
            found,
        )
    return Verdict(
        False, "every member is below a law that none of them reaches", found
    )


def gap(
    data: Scaled, params: Any, within: float, most: int = _MOST
) -> float | None:
    """How far below the highest likelihood over every parameter value the
    GeneralizedGamma ``params``, ``(mu, sigma, Q)``, is at most: a number up
    to ``within``, and then there is a maximum, as the fit is above the limit
    laws; ``None`` where that isn't shown. The log-likelihood counts the
    weights as they are in ``data``."""
    with np.errstate(all="ignore"):
        start = data.member(params)
        t = _terms(data.rows, *(np.array([v]) for v in start))
        fit = float(t.value[0] - t.error[0])
        if not np.isfinite(fit) or not 2 * t.error[0] < 0.5 * within:
            return None
        found = ceiling(data.rows, start, fit + within, within, most)
    if found.highest is None:
        return None
    return max(0.0, found.highest - fit)
