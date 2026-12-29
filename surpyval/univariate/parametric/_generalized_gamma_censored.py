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

``B`` is jointly concave in ``(k, u)``, and so, for ``N`` units and rows of any
kind (``_gamma_shape_lemma``),

    the log-likelihood is ``N c(k)`` plus a jointly concave function of
    ``(k, rho, a)``,

and its best value ``Lam(k)`` over ``rho`` and ``a`` is ``N c(k)`` plus a
concave function ``Phi(k)`` of one number, whatever the data. Between two
shapes ``Phi`` is below the line through the two shapes before them, and the
line through the two after them. Below the least shape ``k_1`` tried, ``Phi``
is below the line through it and the next one, down to ``k = 0``: where that
is under the fit, the fit is above the limit laws (the power law cut off
above, and for ``-y`` the Pareto law), which are ``Lam(0+)``.

``_shape_profile`` has the bound at one shape and the one between shapes.

**Next to the Normal** (``|Q| <= Q0``) ``N c(k)`` curves without end in ``Q``,
and the shapes are bounded in ``Q`` itself, with ``w = (log x - mu) / sigma =
rho y - a`` and the density of :func:`_log_g`. At the three points above, at a
cell's middle, let ``m`` be each row's slope in ``w`` (two for an interval).
A row's term, concave in ``w``, is at every ``Q`` at most ``m w`` plus the
highest value ``s(m, Q)`` of the term less ``m w``. The sum of those with ``m``
held bounds ``Lam`` over the cell, and its second derivative in ``Q`` is at
most the sum over the rows of the mean of

.. math::
    c'' + \lambda^4 g''(\lambda Q), \quad
    \lambda = -(e^{Q w} - 1) / Q, \quad
    g''(x) \le \tfrac16 \max(1, (1 - x)^{-2})

given the row's range (that is the second derivative of ``s`` for a failure,
at the held slope ``lambda``; for the other rows it is Lemma 4 of
``docs/proofs/larger_families.rst``, for the integral over the range and the
ends together). That mean is bounded in closed form by the row's own ``m``
(:func:`_fourths`, with the proof).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammainc, gammaincc

from ._gamma_shape_lemma import known
from ._generalized_gamma_maximum import _h
from ._power_law_limit import GENERALIZED_GAMMA, cut_off
from ._shape_profile import (
    EPS,
    RADIUS,
    Law,
    Rows,
    Scaled,
    Shapes,
    around,
    cells,
    climb,
    flat_law,
    or_less,
    scaled,
    shapes,
    terms,
)

#: The shapes with ``|Q|`` up to this are bounded in ``Q``
#: (the bounds of :func:`_fourths` are for ``Q <= 1/4``)
Q0 = 0.25
#: The most shapes looked at, and rounds of cutting cells, before
#: the answer is "not shown": counts, so that the same data get the same
#: answer on every machine
_MOST = 1500
_ROUNDS = 40


class _GeneralizedGamma(Law):
    """The law of ``w = (log x - mu) / sigma``; the shape is ``Q``."""

    #: About three times the worst found (:func:`_tails`): 1.2e-13 of the log
    #: of a chance, against 40 digits, for ``|Q|`` from 0.02 to 100. It is
    #: measured and not proven: what is said to be proven rests on it
    tail = 4e-13

    def share(self, shape: npt.NDArray) -> npt.NDArray:
        # (against 120 digits, 7e-11 for |Q| from 3e3 to 1e5)
        return np.where(np.abs(shape) > 1e3, 3e-10, self.tail)

    def log_g(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        return _log_g(w, shape)

    def tails(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        return _tails(w, shape)

    def slope(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        return _slope(w, shape)

    def curve(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        return -np.exp(shape * w)

    def pace(self, shape: npt.NDArray) -> npt.NDArray:
        return np.abs(shape)

    def exponents(self, shape: npt.NDArray) -> list[tuple]:
        return [(shape, np.zeros(len(shape)))]


_LAW = _GeneralizedGamma()


def _log_g(w: npt.NDArray, Q: npt.NDArray) -> npt.NDArray:
    """The log density of the standardised log time (as the family's own
    ``_log_g``, which carries derivatives)."""
    s = Q * w
    small = np.abs(s) < 0.5
    near = np.where(small, s, 0.0)
    fall: Any = 1.0 / 355687428096000.0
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
        from .distributions.generalized_gamma import log_tails

        log_s, log_f = log_tails(w[own], Q[own])
        out_s[own] = np.asarray(log_s, dtype=float)
        out_f[own] = np.asarray(log_f, dtype=float)
    return out_s, out_f


def _slope(w: npt.NDArray, Q: npt.NDArray) -> npt.NDArray:
    """The slope of the log density in ``w``: ``-(e^{Qw} - 1) / Q``."""
    s = Q * w
    small = np.abs(s) < 1e-8
    safe = np.where(small, 1.0, Q)
    return np.where(small, -w * (1 + 0.5 * s), -np.expm1(s) / safe)


def member(data: Scaled, params: Any) -> tuple[float, float, float]:
    """``(Q, rho, a)`` of ``(mu, sigma, Q)``."""
    mu, sigma, Q = (float(v) for v in params)
    return Q, data.spread / sigma, (mu - data.least - data.centre) / sigma


def parameters(data: Scaled, at: tuple) -> tuple[float, float, float]:
    """``(mu, sigma, Q)`` of ``(Q, rho, a)``."""
    Q, rho, a = (float(v) for v in at)
    sigma = data.spread / rho
    return data.least + data.centre + a * sigma, sigma, Q


def _shapes(
    rows: Rows,
    Q: npt.NDArray,
    rho: npt.NDArray,
    a: npt.NDArray,
    r: float,
    cuts: tuple = (None, None),
) -> Shapes:
    """The best at the shapes ``Q``, from ``(rho, a)`` or from next to the
    laws ``cuts`` (``cut_off``, for ``Q > 0`` and ``Q < 0``)."""
    rho, a = _near_the_cut(rows, Q, rho, a, cuts)
    return shapes(_LAW, rows, Q, rho, a, r)


def _cells(units: float, s: Shapes) -> npt.NDArray:
    """``cells`` of ``s``, whose ``|Q|`` fall, in ``k = 1 / Q^2``."""
    k = 1 / s.shape**2
    off = 16 * EPS * units * (1 + np.abs(known(k)) + np.abs(np.log(k)))
    return cells(s, k, lambda k: units * known(k), off)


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
        here = terms(_LAW, rows, Q[far], rho[far], a[far]).value
        there = terms(_LAW, rows, Q[far], r1, a1).value
        better = or_less(there) > or_less(here)
        rho, a = rho.copy(), a.copy()
        rho[far] = np.where(better, r1, rho[far])
        a[far] = np.where(better, a1, a[far])
    return rho, a


# -- next to the Normal -------------------------------------------------------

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
    slopes ``m`` in ``w`` held (``held``, of :func:`terms`). ``lambda = (k -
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
    best = climb(_LAW, rows, Qm, rho, a)
    r3, a3, above, t = around(_LAW, rows, Qm, best, r)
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
        back = terms(_LAW, rows, np.repeat(Qm, 3) - side * step, r3, a3)
        fall = np.maximum(value - (back.value - back.error), 0.0) / step
        out = np.maximum(
            out, value + fall * half3 + 0.5 * curve * half3 * (half3 + step)
        )
    ceiling = out.reshape(-1, 3).max(1) + above
    ceiling = np.where(np.isnan(ceiling), np.inf, ceiling)
    low = or_less(best.value - best.error)
    return ceiling, low, best.rho, best.a


# -- the whole of it ----------------------------------------------------------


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
    between: tuple[float, float] = (-np.inf, np.inf),
    furthest: float = 1e3,
) -> Ceiling:
    """A number that no member's log-likelihood is above, below ``target``;
    ``start`` is a member ``(Q, rho, a)`` near the best, from which the
    others are found, and ``within`` how far ``target`` is above it.
    ``settled`` are the shapes ``k``, for ``Q > 0`` and for ``Q < 0``, below
    which every member is known to be below ``target`` or a law that no
    member reaches (``_power_law_limit``): they are left out. Only the
    members with ``Q`` in ``between`` are asked about; ``furthest`` is the
    largest ``|Q|`` tried."""
    units = rows.units
    cuts = (
        cut_off(rows, GENERALIZED_GAMMA),
        cut_off(rows.mirrored(), GENERALIZED_GAMMA),
    )
    r = float(np.clip(0.3 * np.sqrt(max(within, 0.0)), 1e-5, RADIUS))
    Q_fit = float(start[0])
    best: list[Any] = [-np.inf, (np.nan, np.nan, np.nan)]
    used = 0

    def note(low: npt.NDArray, Q: Any, rho: Any, a: Any) -> None:
        nonlocal used
        used += len(low)
        low = np.where((Q >= between[0]) & (Q <= between[1]), low, -np.inf)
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
    edges = np.unique(np.clip(edges, *between))
    edges = edges[np.abs(edges) <= Q0]
    Qa, Qb = edges[:-1], edges[1:]
    rho0, a0 = _moved(
        np.full(len(Qa), Q_fit),
        np.full(len(Qa), start[1]),
        np.full(len(Qa), start[2]),
        0.5 * (Qa + Qb),
    )
    for _ in range(_ROUNDS):
        if not len(Qa):
            break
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
        below = settled[0 if sign > 0 else 1]
        if below > 0:
            # (from the largest shape that is settled on)
            top = max(below**-0.5 * (1 + 1e-9), Q0)
            extra = np.geomspace(Q0, top, 2 + int(4 * np.log(top / Q0)))
            grid = np.r_[grid[grid < top], extra, top * 1.2]
        # (the sizes of Q asked about on this side)
        least, last = np.sort(sign * np.array(between))
        if last <= Q0:
            continue
        if least > Q0:
            grid = np.r_[grid[grid > least], least, least / 1.05, least / 1.1]
        if last < np.inf:
            grid = np.r_[grid[grid < last], last, last * 1.05, last * 1.1]
        grid = np.unique(grid)[::-1]
        s = _path(rows, sign * grid, start, r, cuts)
        note(s.low, s.shape, s.rho, s.a)
        for _ in range(_ROUNDS):
            if best[0] > target or used > most:
                return result(None)
            up = _cells(units, s)
            # (the last cells, past Q0, are those of 1.)
            inside = np.r_[True, np.abs(s.shape[:-1]) > Q0]
            inside &= ~(1 / s.shape**2 <= below)
            inside &= np.abs(s.shape) < last
            inside &= np.r_[np.inf, np.abs(s.shape[:-1])] > least
            high = np.flatnonzero(inside & ~(up < target))
            if not len(high):
                highest = max(
                    highest, float(np.max(up[inside], initial=-np.inf))
                )
                break
            new = np.empty(len(high))
            low_end = high == 0
            new[low_end] = s.shape[0] * 1.5
            i = high[~low_end]
            new[~low_end] = sign * np.sqrt(s.shape[i - 1] * s.shape[i])
            if np.any(np.abs(new) > furthest) or np.any(
                np.abs(new[~low_end] / s.shape[i] - 1) < 1e-3 * first
            ):
                return result(None)
            near = np.maximum(high - 1, 0)
            rho0, a0 = _moved(s.shape[near], s.rho[near], s.a[near], new)
            more = _shapes(rows, new, rho0, a0, r, cuts)
            note(more.low, more.shape, more.rho, more.a)
            s = s.join(more, -sign)
        else:
            return result(None)
    return result(highest)


def _path(
    rows: Rows,
    Q: npt.NDArray,
    start: tuple[float, float, float],
    r: float,
    cuts: tuple = (None, None),
) -> Shapes:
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
            best = climb(_LAW, rows, to, rho, a)
            last = np.array([to[0], best.rho[0], best.a[0]])
            known.append((last[0], last[1], last[2]))
    near = np.array(known[1:])
    i = np.argmin(np.abs(np.log(np.abs(near[:, :1])) - size), axis=0)
    rho, a = _moved(near[i, 0], near[i, 1], near[i, 2], Q)
    return _shapes(rows, Q, rho, a, r, cuts)


# -- the data -----------------------------------------------------------------


# -- whether there is a maximum -----------------------------------------------


class Verdict(NamedTuple):
    """Whether there is a maximum."""

    #: ``True`` and ``False`` are proven
    exists: bool | None
    reason: str
    #: The best member found, as ``(mu, sigma, Q)``
    member: tuple[float, float, float] | None = None


def _quick_look(rows: Rows) -> tuple[float, tuple[float, float, float]]:
    """The best of the Normal and four members near it."""
    y = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])
    Q = np.array([0.0])
    start = climb(
        _LAW, rows, Q, np.array([1.0]), np.array([float(np.mean(y))])
    )
    Q = np.array([0.0, 0.5, 1.0, -0.5, -1.0])
    rho, a = _moved(np.zeros(5), start.rho[[0] * 5], start.a[[0] * 5], Q)
    some = climb(_LAW, rows, Q, rho, a)
    low = or_less(some.value - some.error)
    i = int(np.argmax(low))
    return float(low[i]), (float(Q[i]), float(some.rho[i]), float(some.a[i]))


def _first_look(rows: Rows, cuts: tuple, first: tuple) -> Shapes:
    """The best members at a few shapes on either side of the Normal, from
    ``first``."""
    out = None
    for sign in (1.0, -1.0):
        size = np.array([4.0, 2.8, 2.0, 1.4, 1.0, 0.6, 0.3])
        s = _path(rows, sign * size, first, RADIUS, cuts)
        out = (
            s
            if out is None
            else Shapes(*(np.r_[u, v] for u, v in zip(out, s)))
        )
    assert out is not None
    return out


def best_seen(data: Scaled) -> tuple[float, tuple[float, float, float]]:
    """The best member at 13 shapes, a start for a search: its log-likelihood
    on the ages, less rounding, and its ``(mu, sigma, Q)``. (Shapes whose own
    search takes long are left where they are.)"""
    rows = data.rows
    size = np.array([1.7, 2.6, 3.8, 5.5])
    Q = np.r_[-size, size]
    with np.errstate(all="ignore"):
        best, at = _quick_look(rows)
        n = len(Q)
        rho, a = _moved(
            np.full(n, at[0]), np.full(n, at[1]), np.full(n, at[2]), Q
        )
        top = climb(_LAW, rows, Q, rho, a, 20)
        low = or_less(top.value - top.error)
    i = int(np.argmax(low))
    if low[i] > best:
        best, at = float(low[i]), (Q[i], float(top.rho[i]), float(top.a[i]))
    return data.on_the_ages(best), parameters(data, at)


def _second_look(rows: Rows, s: Shapes, sign: float, cuts: tuple) -> Shapes:
    """``s`` with shapes further out on the side of ``sign``, and three
    rounds of the shapes halfway to the neighbours of the best."""
    on = s.shape * sign > 0
    side = Shapes(*(v[on] for v in s))
    for _ in range(8):
        rho, a = _moved(
            side.shape[:1], side.rho[:1], side.a[:1], side.shape[:1] * 1.5
        )
        more = _shapes(rows, side.shape[:1] * 1.5, rho, a, RADIUS, cuts)
        side = side.join(more, -sign)
    for _ in range(3):
        i = int(np.argmax(side.low))
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(side.shape)]
        new = sign * np.sqrt(side.shape[near] * side.shape[i])
        at = np.full(len(near), i)
        rho, a = _moved(side.shape[at], side.rho[at], side.a[at], new)
        more = _shapes(rows, new, rho, a, RADIUS, cuts)
        side = side.join(more, -sign)
    return Shapes(*(np.r_[v[~on], u] for v, u in zip(s, side)))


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
      is above them all (``_power_law_limit``).
    - *There is none*, where every member is below the best limit: the
      small shapes by ``_power_law_limit``, the rest by :func:`ceiling`. Not
      tried without ``full``.
    """
    rows = data.rows
    units = rows.units
    with np.errstate(all="ignore"):
        limits = (
            cut_off(rows, GENERALIZED_GAMMA),
            cut_off(rows.mirrored(), GENERALIZED_GAMMA),
        )
        best, at = _quick_look(rows)
        if params is not None:
            given = member(data, params)
            t = terms(_LAW, rows, *(np.array([v]) for v in given))
            if t.value[0] - t.error[0] > best:
                best, at = float(t.value[0] - t.error[0]), given
        flat = flat_law(rows)
        margin = 1e-9 * max(1.0, units)
        above = max(*(-np.inf if v is None else v.high for v in limits), flat)
        if best > above + margin:
            # (most samples of an ordinary size end here)
            return Verdict(
                True,
                "a member is above every law the family tends to",
                parameters(data, at),
            )
        s = _first_look(rows, limits, at)
        i = int(np.argmax(s.low))
        if s.low[i] > best:
            best, at = float(s.low[i]), (s.shape[i], s.rho[i], s.a[i])
        values = [-np.inf if v is None else v.value for v in limits]
        top = max(*values, flat)
        if not best > top + margin:
            # Further out, towards the higher limit, and beside the best
            sign = 1.0 if values[0] >= values[1] else -1.0
            s = _second_look(rows, s, sign, limits)
            i = int(np.argmax(s.low))
            if s.low[i] > best:
                best, at = float(s.low[i]), (s.shape[i], s.rho[i], s.a[i])
        found = parameters(data, at)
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
            (float(at[0]), float(at[1]), float(at[2])),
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


def best_limit(data: Scaled) -> float:
    """What no law that the family tends to has a log-likelihood above, on
    the ages."""
    rows = data.rows
    with np.errstate(all="ignore"):
        cuts = (
            cut_off(side, GENERALIZED_GAMMA)
            for side in (rows, rows.mirrored())
        )
        high = [-np.inf if v is None else v.high for v in cuts]
    return data.on_the_ages(max(*high, flat_law(rows)))


@lru_cache(maxsize=64)
def _exists(start: bytes, end: bytes, weight: bytes) -> bool | None:
    data = scaled(*(np.frombuffer(v) for v in (start, end, weight)))
    return None if data is None else exists(data).exists


def exists_on(start: Any, end: Any, weight: Any) -> bool | None:
    """:func:`exists` on ranges of ages, kept for the last few data sets: a
    fit asks before its search and after it."""
    rows = (np.ascontiguousarray(v, float) for v in (start, end, weight))
    return _exists(*(v.tobytes() for v in rows))


def of_data(dist: Any, surv_data: Any) -> Scaled | None:
    """The rows of ``surv_data`` for a GeneralizedGamma ``dist``, their
    weights scaled to a mean of 1 as the fit has them; ``None`` for rows seen
    through a window, and where the rows are of one age."""
    from ._maximum_exists import failure_ranges

    if np.any(np.asarray(surv_data.tl) > 0) or np.any(
        np.asarray(surv_data.tr) < np.inf
    ):
        return None
    return scaled(*failure_ranges(dist, surv_data)[:3])


def gap(
    data: Scaled, params: Any, within: float, most: int = _MOST
) -> float | None:
    """How far below the highest likelihood over every parameter value the
    GeneralizedGamma ``params``, ``(mu, sigma, Q)``, is at most: a number up
    to ``within``, where there is a maximum too (:func:`exists`); ``None``
    where that isn't shown. The log-likelihood counts the
    weights as they are in ``data``."""
    with np.errstate(all="ignore"):
        start = member(data, params)
        t = terms(_LAW, data.rows, *(np.array([v]) for v in start))
        fit = float(t.value[0] - t.error[0])
        if not np.isfinite(fit) or not 2 * t.error[0] < 0.5 * within:
            return None
        found = ceiling(data.rows, start, fit + within, within, most)
    # (nothing far above the fit is not yet a maximum: a limit law could be
    # between the two)
    if found.highest is None or not exists(data, params).exists:
        return None
    return max(0.0, found.highest - fit)
