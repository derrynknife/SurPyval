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

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._generalized_gamma_maximum import _h

#: Relative error allowed in the log of a tail, about three times the worst
#: found
_TAIL = 4e-13
_EPS = float(np.finfo(float).eps)
#: The shapes with ``|Q|`` up to this are bounded in ``Q``
#: (the bounds of :func:`_fourths` are for ``Q <= 1/4``)
Q0 = 0.25
#: How far the three points of :func:`_highest_at` are from the best one, in
#: standard errors, where the tolerance does not ask for less
_RADIUS = 3e-4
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
    from .distributions.generalized_gamma import _log_g as log_g

    return np.asarray(log_g(w, Q), dtype=float)


def _tails(w: npt.NDArray, Q: npt.NDArray) -> tuple:
    from .distributions.generalized_gamma import _log_tails

    log_s, log_f = _log_tails(w, Q)
    return np.asarray(log_s, dtype=float), np.asarray(log_f, dtype=float)


def _lam(w: npt.NDArray, Q: npt.NDArray) -> npt.NDArray:
    """The slope of the log density in ``w``: ``-(e^{Qw} - 1) / Q``."""
    s = Q * w
    small = np.abs(s) < 1e-8
    safe = np.where(small, 1.0, Q)
    return np.where(small, -w * (1 + 0.5 * s), -np.expm1(s) / safe)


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
        add(rows.r, rows.n_r, m_r, -h * (_lam(w, q) + h), off)
    if len(rows.l):
        w, off, q = at(rows.l)
        log_f = _tails(w, q)[1]
        m_l = np.exp(_log_g(w, q) - log_f)
        value += (rows.n_l * log_f).sum(1)
        error += _TAIL * (rows.n_l * np.abs(log_f)).sum(1)
        add(rows.l, rows.n_l, m_l, m_l * (_lam(w, q) - m_l), off)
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
        add(rows.e, n, h2, h2 * (_lam(w2, q) - h2), off2)
        add(rows.s, n, -h1, -h1 * (_lam(w1, q) + h1), off1)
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


def _climb(
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
    steps: int = 60,
) -> tuple[npt.NDArray, npt.NDArray, _Terms]:
    """The best ``(rho, a)`` at each shape from the ones given, by Newton's
    method with its step halved while the value falls."""
    rho, a = rho.copy(), a.copy()
    at = _terms(rows, Q, rho, a)
    going = np.ones(len(Q), dtype=bool)
    value = np.where(np.isfinite(at.value), at.value, -np.inf)
    slope, curve = at.slope.copy(), at.curve.copy()
    for _ in range(steps):
        i = np.flatnonzero(going)
        if not len(i):
            break
        S = _root(curve[i])
        g = np.einsum("nji,nj->ni", S, slope[i])
        size = np.sqrt((g * g).sum(1))
        d = np.einsum("nij,nj->ni", S, g)
        bad = ~np.isfinite(d).all(1)
        # (no Newton step: along the slope, by the parameters' sizes)
        plain = slope[i] * np.c_[rho[i] ** 2, (1 + np.abs(a[i])) ** 2]
        with np.errstate(all="ignore"):
            plain /= np.abs(plain).max(1)[:, None]
        d = np.where(bad[:, None], plain, d)
        size = np.where(bad, 1.0, size)
        # (rho stays above 0)
        t = np.minimum(1.0, 0.9 * rho[i] / np.maximum(-d[:, 0], 1e-300))
        # (a step inside the region where a parabola is a good guide)
        left = np.ones(len(i), dtype=bool)
        for _ in range(40):
            j = np.flatnonzero(left)
            if not len(j):
                break
            k = i[j]
            r2 = rho[k] + t[j] * d[j, 0]
            a2 = a[k] + t[j] * d[j, 1]
            new = _terms(rows, Q[k], r2, a2)
            up = new.value >= value[k] - 1e-13 * np.abs(value[k])
            took = k[up]
            rho[took], a[took] = r2[up], a2[up]
            value[took] = new.value[up]
            slope[took], curve[took] = new.slope[up], new.curve[up]
            left[j[up]] = False
            t[j[~up]] *= 0.3
        going[i[left]] = False
        going[i[(size < 1e-7) & ~bad]] = False
    return rho, a, _terms(rows, Q, rho, a)


def _around(
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
    curve: npt.NDArray,
    r: float,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, _Terms]:
    """The three points about each ``(rho, a)``, their terms, and what the
    highest value over all ``(rho, a)`` can be above the highest of the
    three (the proof is in the module's docstring): ``inf`` where the
    slopes do not agree with a peak beside them."""
    S = _root(curve)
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
) -> _Shapes:
    rho, a, best = _climb(rows, Q, rho, a)
    _, _, above, t = _around(rows, Q, rho, a, best.curve, r)
    three = (t.value + t.error).reshape(-1, 3).max(1)
    high = np.where(np.isfinite(three), three + above, np.inf)
    low = np.where(np.isfinite(best.value), best.value - best.error, -np.inf)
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
    rho, a, best = _climb(rows, Qm, rho, a)
    r3, a3, above, t = _around(rows, Qm, rho, a, best.curve, r)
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
    low = np.where(np.isfinite(best.value), best.value - best.error, -np.inf)
    return ceiling, low, rho, a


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
    most: int = 3000,
) -> Ceiling:
    """A number that no member's log-likelihood is above, below ``target``;
    ``start`` is a member ``(Q, rho, a)`` near the best, from which the
    others are found, and ``within`` how far ``target`` is above it."""
    units = rows.units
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
    edges = np.r_[np.linspace(-Q0, Q0, 9)]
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
    while len(Qa):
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
        rho0, a0 = np.tile(rho[keep], 2), np.tile(a[keep], 2)

    # 2. The other shapes, on either side
    for sign in (1.0, -1.0):
        grid = Q0 * np.r_[0.9, 0.95, 1.0, 1.15 ** np.arange(1, 22)]
        if sign * Q_fit > 0.8 * Q0:
            # (in the log of Q)
            at = abs(Q_fit)
            grid = np.r_[grid, at * np.exp(away), at * np.exp(-away)]
            grid = np.r_[grid, at]
        grid = grid[(grid >= 0.9 * Q0) & (grid <= Q0 * 1.15**21)]
        grid = np.unique(grid)[::-1]
        s = _path(rows, sign * grid, start, r)
        note(s.low, s.Q, s.rho, s.a)
        while True:
            if best[0] > target or used > most:
                return result(None)
            up = _cells(units, s)
            # (the last cells, past Q0, are those of 1.)
            inside = np.r_[True, np.abs(s.Q[:-1]) > Q0]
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
            more = _shapes(rows, new, rho0, a0, r)
            note(more.low, more.Q, more.rho, more.a)
            s = s.join(more)
    return result(highest)


def _path(
    rows: Rows, Q: npt.NDArray, start: tuple[float, float, float], r: float
) -> _Shapes:
    """The best points at the shapes ``Q``, each from the one next to it on
    the way from ``start``."""
    order = np.argsort(np.abs(np.log(np.abs(Q) / max(abs(start[0]), Q0))))
    rho, a = np.empty(len(Q)), np.empty(len(Q))
    known: list[int] = []
    for i in order:
        if known:
            j = min(known, key=lambda j: abs(np.log(Q[j] / Q[i])))
            at = Q[j], rho[j], a[j]
        else:
            at = start
        r0, a0 = _moved(
            np.array([at[0]]),
            np.array([at[1]]),
            np.array([at[2]]),
            Q[i : i + 1],
        )
        r1, a1, _ = _climb(rows, Q[i : i + 1], r0, a0)
        rho[i], a[i] = r1[0], a1[0]
        known.append(i)
    return _shapes(rows, Q, rho, a, r)
