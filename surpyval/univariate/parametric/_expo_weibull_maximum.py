r"""Whether an ExpoWeibull has a maximum likelihood, and whether a fit is it,
on rows of every kind (no truncation), with any counts or weights.

``F = (1 - e^{-v})^mu``, ``v = (x / alpha)^beta = e^z``. On the log age the
law is ``z`` placed and spread, with the log density

.. math::
    f(z) = \log\mu + (\mu - 1) l(z) + z - v, \quad l = \log(1 - e^{-v}).

Write ``r = l' = v / (e^v - 1)`` and ``c = v - 1 + r``, which are above 0; then
``l'' = -r c``, so ``f' = (mu - 1) r + 1 - v`` and ``-f'' = (mu - 1) r c + v``.
As ``r c <= v / 2`` (it is ``2 v <= e^v - e^{-v}``), ``-f''`` is at least
``(1 + min(mu, 1)) v / 2``: the density is log-concave, and
``_shape_profile`` has the rest at a fixed ``mu``.

**A known function and a concave one.** Put ``z = u / mu + log mu``. Then

    ``(mu - 1) l(z) + z - v - (mu log mu - mu)`` is jointly concave in
    ``(mu, u)``,

so with ``u = rho y - a`` the log-likelihood of ``N`` units is ``N (mu log mu
- mu)`` plus a jointly concave function of ``(mu, rho, a)``, for every kind of
row (as for the GeneralizedGamma, ``_generalized_gamma_censored``).

*Proof.* The second derivative along any direction is at most the highest over
the change in ``u``. With ``dz/dmu = (du/dmu - z + log mu + 1) / mu`` that is
``(f' + c^2 / V) / mu^2``, ``V = -f''`` (the terms in ``u`` cancel), and it has
to be at most ``1/mu``: ``c^2 <= V (mu - f')``. With ``m = mu - 1 > -1`` and
``s = 1 - r = v - c``, the right side is ``(m r c + v)(m s + v)``. At
``m = -1`` it is ``(v - r c) c``, at least ``c^2`` as ``r c <= s``: that is
``(v/2 / sinh(v/2))^2 <= 1``. It rises with ``m``: its slope is at least that
at ``m = -1``,
``r c (v - s) + s (v - r c) >= 0``. ∎

For a large ``mu`` that costs ``N mu`` in the square of ``log mu``, and
another bound is used:

    for ``mu >= 1`` the best value ``Lam(mu)`` over ``rho`` and ``a`` has a
    second derivative of at most ``N (1.5 + 0.25 log mu) / mu^2``.

*Proof* (written out as Theorem 9 of ``docs/proofs/larger_families.rst``). At
the best ``(rho, a)`` the slopes in them are 0, so any second derivative along
a curve through it is the same whatever the curve's own curvature. Take the
curve on which ``z`` changes as above, with ``p (z - z_0)`` more in its second
derivative, ``z_0`` the peak of ``f`` and ``p`` above 0. Each unit, a range
too, adds at most the mean over its range of ``(c^2 / V + f' + p (z - z_0) f'
+ p) / mu^2`` (the ``p`` at the end is the change of the density's spread),
and the means of ``f'`` add up to 0. Below ``z_0``, ``f' >= 0`` and ``V >= c
v``, so the first two terms add up to at most ``c / v < 1``. Above it, with
``g = -f'`` and ``D = z - z_0``, they are ``c^2 / V - p D g``, at most 1 for
``p = 0.5 + 0.25 log mu``: that is ``v - c r + g (p D V - c) >= 0``, true
where ``p D >= 1`` as ``V >= v >= c`` and ``r c <= s``, and on the rest, a
bounded set of two numbers, ``v_0 = e^{z_0}`` and ``D``, checked in cells for
``log mu <= 160`` (``test_the_second_bound_holds_in_every_cell``). ∎

**Beyond a large mu** (Theorem 10 there). Let ``lam = log mu``, ``w = lam (z -
log lam)`` and ``s = v - lam = lam (e^{w / lam} - 1)``. At every ``lam >= L``,
``s`` is between ``w`` and ``s_1(w)``, its value at ``L``. The density of ``w``
is ``(1 - e^{-s} / mu)^{mu - 1} e^{-s + w / lam}``. Without the last term it is
highest at ``s = 0``, rises before it and falls after it, so it is at most its
value at ``s_1(w)`` for ``w < 0`` and at ``w`` for ``w >= 0``. There ``(1 -
x)^{mu - 1} <= e^{-(mu - 1) x}``, and the density is at most

.. math::
    \exp(-(1 - e^{-L}) e^{-s} - s) (1 + e^w)^{1/L}, \quad
    s = w \; (w \ge 0), \; s_1(w) \; (w < 0),

the chance up to ``w`` at most ``exp(-e^{-s_1(w)})``, and the chance past it at
most ``1 - (1 - e^{-w - L})^{e^L}``. The last is log-concave everywhere, the
others for ``w >= -L log L``. So the highest log-likelihood with them in place
of the law's own, one concave function of ``(rho, a)`` (:class:`_Beyond`), is
above every member with ``mu >= e^L`` that has no costly row: a failure or a
unit found failed further down than that, or an interval with less than
``e^{-K}`` of the bounding density from there on, ``K = e^{L-1} / 2``. (An
interval that begins further down can have ``e^{-2K}`` more than that density
gives, which adds ``e^{-K}`` a unit at most.) The members with a costly row are
bounded by themselves (:func:`_costly`): one costs ``K - 1`` times its weight,
and the two rows that are furthest apart, ``d``, cost ``14/15 rho d - 4`` times
theirs, against a gain of ``log rho`` a failure. The bound tends to the Frechet
law's value as ``L`` grows.

**Whether there is a maximum.** The laws that the family tends to are a power
law cut off above (``mu`` to 0 with ``beta mu`` held; ``_power_law_limit``),
the Frechet law (``mu`` without bound) and, on left and right censored rows
only, the same chance of failure at every age. The best of them is reached, so
there is a maximum exactly when a member is as high (:func:`exists`). Where
the Frechet law is the best, no finite number of members shows that none is
above it, and "no" is never said.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._power_law_limit import EXPO_WEIBULL, cut_off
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

#: Where the second bound takes over from the first, in ``log mu``
_TURN = 0.5
#: The bound on the second derivative past it, ``_A0 + _A1 log mu``
_A0, _A1 = 1.5, 0.25
#: The ``L`` tried for the members beyond ``e^L``
_FAR = (15.0, 20.0, 30.0, 45.0, 70.0, 100.0, 120.0, 150.0)
_MOST = 1500
#: The most for a proof on request: up to the first number, and fewer where
#: there are many rows, the second over their number. (A best ``mu`` of a few
#: hundred can take 8,000.)
_ON_REQUEST = 15_000, 2_000_000
_ROUNDS = 40


def _place(shape: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """``(h, z_m)`` of ``w = h (z - z_m)``: any will do, and with these ``w``
    is of the size of 1 where the law is."""
    up = np.maximum(shape, 0.0)
    h = np.where(shape > 0, 1 + up, np.exp(np.minimum(shape, 0.0)))
    return h, np.where(shape > 0, np.log1p(up), shape)


class _ExpoWeibull(Law):
    """The law of ``w = h (z - z_m)`` (:func:`_place`); the shape is ``log
    mu``."""

    #: Measured against more digits, and not proven: what is said to be proven
    #: rests on it
    tail = 1e-13

    def _parts(self, w: npt.NDArray, lam: npt.NDArray) -> tuple:
        """``z``, ``v``, ``z - l``, ``log(-l)``, ``r`` and ``mu r``."""
        h, z_m = _place(lam)
        z = w / h + z_m
        v = np.exp(np.minimum(z, 709.0))
        tiny = z < -600
        safe = np.where(tiny, 1.0, v)
        e = np.exp(-safe)
        near = safe < 0.7
        with np.errstate(all="ignore"):
            log_1 = np.where(near, np.log(-np.expm1(-safe)), np.log1p(-e))
            far = safe > 30
            log_l = np.where(far, -safe + 0.5 * e, np.log(-log_1))
            log_r = np.where(
                near,
                np.log(safe / np.expm1(np.minimum(safe, 1.0))),
                z - safe - log_1,
            )
        # (z - l keeps its digits: it is v / 2 where v is small)
        with np.errstate(all="ignore"):
            off = np.where(near, -np.log(-np.expm1(-safe) / safe), z - log_1)
        off = np.where(tiny, 0.0, off)
        log_l = np.where(tiny, np.log(np.maximum(-z, 1.0)), log_l)
        log_r = np.where(tiny, 0.0, log_r)
        return z, v, off, log_l, np.exp(log_r), np.exp(lam + log_r)

    def log_g(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        _, v, off, log_l, _, _ = self._parts(w, shape)
        # (log h is the shape where that is below 0: they cancel)
        top = np.where(shape > 0, shape - np.log1p(np.maximum(shape, 0)), 0.0)
        return top - np.exp(shape + log_l) + off - v

    def tails(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        log_l = self._parts(w, shape)[3] + shape
        x = np.exp(np.minimum(log_l, 709.0))
        with np.errstate(all="ignore"):
            log_s = np.where(
                x > 0.7, np.log1p(-np.exp(-x)), np.log(-np.expm1(-x))
            )
        return np.where(log_l < -600, log_l, log_s), -x

    def slope(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        _, v, _, _, r, mu_r = self._parts(w, shape)
        return (mu_r - r + 1 - v) / _place(shape)[0]

    def curve(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        _, v, _, _, r, mu_r = self._parts(w, shape)
        c = np.where(v < 1e-3, v / 2 + v * v / 12, v - 1 + r)
        return -((mu_r - r) * c + v) / _place(shape)[0] ** 2

    def pace(self, shape: npt.NDArray) -> npt.NDArray:
        return 1 / _place(shape)[0]

    def size(self, shape: npt.NDArray) -> npt.NDArray:
        return 4 * np.abs(shape)

    def exponents(self, shape: npt.NDArray) -> list[tuple]:
        h, z_m = _place(shape)
        # (the left tail is one where mu is large)
        falls = np.where(shape > 1, -1.0, -1e9)
        return [(1 / h, z_m), (np.full(len(shape), -1.0), falls)]


_GL, _GW = np.polynomial.legendre.leggauss(16)


class _Beyond(Law):
    """What bounds the law of ``w = lam (z - log lam)`` for every ``lam`` from
    ``L`` on (the shape is ``L``; the module's docstring)."""

    tail = 1e-12

    @staticmethod
    def _s1(w: npt.NDArray, L: npt.NDArray) -> npt.NDArray:
        return L * np.expm1(w / L)

    def log_g(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        s = np.where(w < 0, self._s1(w, shape), w)
        less = 1 - np.exp(-shape)
        return -less * np.exp(-s) - s + np.logaddexp(0, w) / shape

    def slope(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        s = np.where(w < 0, self._s1(w, shape), w)
        ds = np.where(w < 0, np.exp(w / shape), 1.0)
        less = 1 - np.exp(-shape)
        up = 1 / (1 + np.exp(-w))
        return (less * np.exp(-s) - 1) * ds + up / shape

    def curve(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        below = w < 0
        s = np.where(below, self._s1(w, shape), w)
        ds = np.where(below, np.exp(w / shape), 1.0)
        d2 = np.where(below, ds / shape, 0.0)
        less = 1 - np.exp(-shape)
        up = 1 / (1 + np.exp(-w))
        e = less * np.exp(-s)
        return -e * ds**2 + (e - 1) * d2 + up * (1 - up) / shape

    def past(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        x = np.exp(-w - shape)  # (of M = e^L: e^{-w} / M)
        inside = x < 1
        x = np.where(inside, x, 0.5)
        big = -np.exp(shape) * np.log1p(-x)  # -log F
        log_s = np.log(-np.expm1(-big))
        rate = np.exp(-w) / (1 - x)
        h = np.exp(-big - log_s) * rate
        slope = (1 - np.exp(-shape)) * rate - 1
        d1 = np.where(inside, -h, 0.0)
        return (
            np.where(inside, log_s, 0.0),
            d1,
            np.where(inside, -h * (slope + h), 0.0),
        )

    def up_to(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        e = np.exp(-self._s1(w, shape))
        ds = np.exp(w / shape)
        return -e, e * ds, e * ds * (1 / shape - ds)

    def between(
        self, w1: npt.NDArray, w2: npt.NDArray, shape: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        # The integral of e^{log_g}, over the part that is not below e^-40 of
        # it, in 12 pieces on either side of 0 (where its third derivative
        # jumps)
        top = np.minimum(w2, 0.0)
        low = np.maximum(w1, top - np.minimum(6.0, 45 * np.exp(top)))
        high = np.minimum(w2, np.maximum(w1, 0.0) + 50.0)
        total = np.zeros(len(w1))
        peak = self.log_g(np.clip(0.0, low, high), shape)
        for a, b in (
            (np.minimum(low, 0), np.minimum(high, 0)),
            (np.maximum(low, 0), np.maximum(high, 0)),
        ):
            # (pieces that widen away from 0)
            at = np.linspace(0, 1, 13) ** 2
            if a is not low and np.all(a >= 0):
                edges = a[:, None] + (b - a)[:, None] * at
            else:
                edges = b[:, None] - (b - a)[:, None] * at[::-1]
            half = 0.5 * np.diff(edges, axis=1)
            mid = edges[:, :-1] + half
            w = mid[:, :, None] + half[:, :, None] * _GL
            v = np.exp(
                self.log_g(w, shape[:, None, None]) - peak[:, None, None]
            )
            total += np.sum((v @ _GW) * half, axis=1)
        width = np.maximum(high - low, 1e-300)
        error = 1e-12 + 4 * EPS * (np.abs(w1) + np.abs(w2)) / width
        return peak + np.log(total), error

    def exponents(self, shape: npt.NDArray) -> list[tuple]:
        n = len(shape)
        return [(np.full(n, -1.0), np.zeros(n))]


LAW, _BEYOND = _ExpoWeibull(), _Beyond()


# -- the ceiling --------------------------------------------------------------


def member(data: Scaled, params: Any) -> tuple[float, float, float]:
    """``(log mu, rho, a)`` of ``(alpha, beta, mu)``."""
    alpha, beta, mu = (float(v) for v in params)
    lam = float(np.log(mu))
    h, z_m = (float(v) for v in _place(np.array(lam)))
    off = float(np.log(alpha)) - data.least - data.centre
    return lam, beta * h * data.spread, h * (beta * off + z_m)


def params(data: Scaled, at: tuple) -> tuple[float, float, float]:
    """``(alpha, beta, mu)`` of ``(log mu, rho, a)``."""
    lam, rho, a = at
    h, z_m = (float(v) for v in _place(np.array(lam)))
    beta = rho / (h * data.spread)
    off = (a / h - z_m) / beta
    with np.errstate(over="ignore"):
        return (
            float(np.exp(data.least + data.centre + off)),
            float(beta),
            float(np.exp(lam)),
        )


class Ceiling(NamedTuple):
    """What :func:`ceiling` found."""

    #: Nothing is above this; ``None`` where that wasn't shown
    highest: float | None
    #: The best member met, less rounding, and its ``(log mu, rho, a)``
    best: float
    member: tuple[float, float, float]
    #: The shapes looked at
    shapes: int


def _costly(rows: Rows, L: float) -> float:
    """What no member with ``mu >= e^L`` is above that has a row whose log
    chance, or log density of ``w``, is below ``1 - K``, ``K = e^{L-1} / 2``
    (the module's docstring)."""
    ends = [rows.x, rows.l, rows.e]
    starts = [rows.x, rows.r, rows.s]
    first = min(np.min(v, initial=np.inf) for v in ends)
    last = max(np.max(v, initial=-np.inf) for v in starts)
    weights = np.concatenate([rows.n_x, rows.n_r, rows.n_l, rows.n_i])
    least, failed = float(np.min(weights)), float(rows.n_x.sum())
    K = 0.5 * float(np.exp(L - 1))
    if not last > first or not failed <= least * (K + 3):
        return np.inf
    rho = 15 * (K + 3) / (14 * (last - first))
    return failed * float(np.log(rho)) - 0.99 * least * (K - 1)


def _beyond(rows: Rows, L: float, rho: float, a: float) -> float:
    """What no member with ``mu >= e^L`` is above, from near ``(rho, a)`` of
    the member at ``e^L``."""
    costly = _costly(rows, L)
    if not np.isfinite(costly):
        return np.inf
    # w here is L (z - log L), there h (z - z_m)
    h, z_m = (float(v) for v in _place(np.array(L)))
    q = np.array([L])
    rho2 = np.array([rho * L / h])
    a2 = np.array([a * L / h + L * (np.log(L) - z_m)])
    top = climb(_BEYOND, rows, q, rho2, a2)
    _, _, above, t = around(_BEYOND, rows, q, top, RADIUS)
    # (an interval's chance below -L log L: e^{-K} for a unit, at most)
    apart = rows.units * float(np.exp(-0.5 * np.exp(L - 1)))
    out = float((t.value + t.error).max() + above[0]) + apart
    # (the best point, and so the three close to it, is where every bound is
    # log-concave)
    ends = np.concatenate([rows.x, rows.l, rows.s, rows.e])
    lowest = float(np.min(top.rho[0] * ends - top.a[0], initial=0.0))
    if not lowest > -L * np.log(L) + 1:
        return np.inf
    return max(out, costly) if np.isfinite(out) else np.inf


def _known_low(mu: npt.NDArray) -> npt.NDArray:
    """That of one unit, for the first bound."""
    with np.errstate(all="ignore"):
        return np.where(mu > 0, mu * np.log(np.maximum(mu, 1e-300)) - mu, 0.0)


def _known_high(mu: npt.NDArray) -> npt.NDArray:
    """That of one unit, for the second bound: its second derivative is ``(_A0
    + _A1 log mu) / mu^2``."""
    lam = np.log(mu)
    return -(_A0 + _A1) * lam - 0.5 * _A1 * lam**2


def _cells(
    units: float, s: Shapes, known: Callable[[npt.NDArray], npt.NDArray]
) -> npt.NDArray:
    """``cells`` of ``s`` in ``mu``, with ``known`` for each of the
    ``units``."""
    mu, lam = np.exp(s.shape), 1 + np.abs(s.shape)
    # (the rounding of known, and of mu itself, whose log is the shape)
    size = mu * lam**2 if known is _known_low else lam**2
    off = 16 * EPS * units * size
    return cells(s, mu, lambda k: units * known(k), off)


def _path(
    rows: Rows, lam: npt.NDArray, start: tuple[float, float, float], r: float
) -> Shapes:
    """The best points at ``lam`` (rising): at a few of them each from the
    one before it on the way from ``start``, at the rest from the nearest."""
    at = float(np.clip(start[0], lam[0], lam[-1]))
    known = []
    for end, step in ((lam[-1], 1.0), (lam[0], -1.0)):
        rho, a = np.array([start[1]]), np.array([start[2]])
        stops = np.r_[np.arange(at, end, step), end]
        for i, stop in enumerate(stops):
            # (steps in log lam where it is large)
            if 0 < i < len(stops) - 1 and stop > 8 and i % int(stop / 4):
                continue
            best = climb(LAW, rows, np.array([stop]), rho, a)
            rho, a = best.rho, best.a
            known.append((stop, rho[0], a[0]))
    near = np.array(known)
    j = np.argmin(np.abs(near[:, :1] - lam), axis=0)
    return shapes(LAW, rows, lam, near[j, 1], near[j, 2], r)


def _asked(grid: npt.NDArray, between: tuple[float, float]) -> npt.NDArray:
    """The shapes of ``grid`` for the members with ``log mu`` in ``between``:
    its ends, those between them, and two past each end, for the lines
    through pairs."""
    low, high = between
    out = grid[(grid > low) & (grid < high)]
    if np.isfinite(low):
        out = np.r_[low - 0.6, low - 0.3, low, out]
    if np.isfinite(high):
        out = np.r_[out, high, high + 0.3, high + 0.6]
    return np.unique(out)


def ceiling(
    rows: Rows,
    start: tuple[float, float, float],
    target: float,
    within: float,
    most: int = _MOST,
    settled: float = 0.0,
    between: tuple[float, float] = (-np.inf, np.inf),
) -> Ceiling:
    """A number below ``target`` that no member's log-likelihood is above;
    ``start`` is a member ``(log mu, rho, a)`` near the best and ``within``
    how far ``target`` is above it. The members with ``mu`` below ``settled``
    are left out, as known to be below ``target`` or a law that no member
    reaches. Only the members with ``log mu`` in ``between`` are asked about.
    """
    n = rows.units
    r = float(np.clip(0.3 * np.sqrt(max(within, 0.0)), 1e-5, RADIUS))
    lam0 = float(start[0])
    first = np.sqrt(max(within, 1e-12) / n)
    away = first * 2.0 ** np.arange(60)
    best, at, used = -np.inf, start, 0
    highest = -np.inf

    # The grid: evenly in log mu, and about the fit
    grid = np.r_[np.arange(-3.0, _TURN, 0.35), _TURN + 0.15 * np.arange(-3, 3)]
    grid = np.r_[grid, np.arange(_TURN, max(lam0, 3.0) + 1.0, 0.5)]
    near = np.r_[lam0, lam0 - away, lam0 + away]
    near = near[(near > -8) & (near < max(lam0, 3.0) + 3)]
    grid = np.unique(np.r_[grid, near])
    if between != (-np.inf, np.inf):
        grid = _asked(grid, between)
    s = _path(rows, grid, start, r)

    def note(some: Shapes) -> None:
        nonlocal best, at, used
        used += len(some.shape)
        asked = (some.shape >= between[0]) & (some.shape <= between[1])
        i = int(np.argmax(np.where(asked, some.low, -np.inf)))
        if asked[i] and some.low[i] > best:
            best = float(some.low[i])
            at = (
                float(some.shape[i]),
                float(some.rho[i]),
                float(some.a[i]),
            )

    note(s)
    # Beyond the largest mu that has to be looked at
    end = between[1] if between[1] < s.shape[-1] else None
    for L in _FAR:
        if best > target:
            return Ceiling(None, best, at, used)
        if end is not None:
            break
        if L < lam0 + 1:
            continue
        way = np.arange(s.shape[-1], L, max(0.5, L / 30))[1:]
        more = _path(
            rows,
            np.unique(np.r_[way, L, L * 1.02, L * 1.04]),
            (float(s.shape[-1]), float(s.rho[-1]), float(s.a[-1])),
            r,
        )
        note(more)
        s = s.join(more)
        i = int(np.searchsorted(s.shape, L))
        if between[1] <= L:
            end = between[1]
            break
        beyond = _beyond(rows, L, float(s.rho[i]), float(s.a[i]))
        if beyond < target:
            end, highest = L, beyond
            break
    if end is None:
        return Ceiling(None, best, at, used)

    for _ in range(_ROUNDS):
        if best > target or used > most:
            return Ceiling(None, best, at, used)
        mu = np.exp(s.shape)
        up = np.full(len(mu), np.inf)
        low = s.shape <= _TURN + 0.31
        if low.sum() > 1:
            up[low] = _cells(n, Shapes(*(v[low] for v in s)), _known_low)
        # (the last of these has no pair past it)
        high = s.shape >= 0
        if high.sum() > 1:
            with np.errstate(all="ignore"):
                second = _cells(n, Shapes(*(v[high] for v in s)), _known_high)
            second[0] = np.inf
            up[high] = np.minimum(up[high], second)
        # (each is of the stretch that ends at its shape)
        count = (np.r_[-np.inf, s.shape[:-1]] < end) & ~(mu <= settled)
        count &= s.shape > between[0]
        over = np.flatnonzero(count & ~(up < target))
        if not len(over):
            highest = max(highest, float(np.max(up[count], initial=-np.inf)))
            return Ceiling(highest, best, at, used)
        new = np.where(
            over == 0,
            s.shape[0] - 0.8,
            0.5 * (s.shape[over - 1] + s.shape[over]),
        )
        if np.any(new < -60) or np.any(
            (over > 0) & (s.shape[over] - new < 1e-3 * first)
        ):
            break
        j = np.maximum(over - 1, 0)
        # (from the better of the two neighbours' points)
        more = shapes(
            LAW,
            rows,
            new,
            0.5 * (s.rho[j] + s.rho[over]),
            0.5 * (s.a[j] + s.a[over]),
            r,
        )
        note(more)
        s = s.join(more)
    return Ceiling(None, best, at, used)


def gap(
    data: Scaled, fit: Any, within: float, most: int | None = None
) -> float | None:
    """How far below the highest likelihood over every parameter value the
    ExpoWeibull ``fit``, ``(alpha, beta, mu)``, is at most: a number up to
    ``within``, where there is a maximum too (:func:`exists`); ``None``
    where that isn't shown. The log-likelihood counts the
    weights as they are in ``data``."""
    if most is None:
        each = sum(len(v) for v in data.rows) // 2 + 1
        most = max(_MOST, min(_ON_REQUEST[0], _ON_REQUEST[1] // each))
    with np.errstate(all="ignore"):
        start = member(data, fit)
        if not np.all(np.isfinite(start)):
            return None
        t = terms(LAW, data.rows, *(np.array([v]) for v in start))
        value = float(or_less(t.value - t.error)[0])
        if not np.isfinite(value) or not 2 * t.error[0] < 0.5 * within:
            return None
        found = ceiling(data.rows, start, value + within, within, most)
    # (nothing far above the fit is not yet a maximum: a limit law could be
    # between the two)
    if found.highest is None or not exists(data, fit).exists:
        return None
    return max(0.0, found.highest - value)


# -- whether there is a maximum -----------------------------------------------


class _Frechet(Law):
    """The Frechet law on the log age: ``F = exp(-e^{-w})``, one shape."""

    def log_g(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        return -np.exp(-w) - w

    def tails(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        log_f = -np.exp(-w)
        small = np.log1p(-np.exp(log_f))
        return np.where(w < 0, small, np.log(-np.expm1(log_f))), log_f

    def slope(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        return np.exp(-w) - 1

    def curve(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        return -np.exp(-w)

    def pace(self, shape: npt.NDArray) -> npt.NDArray:
        return np.ones(np.shape(shape))

    def exponents(self, shape: npt.NDArray) -> list[tuple]:
        return [(np.full(len(shape), -1.0), np.zeros(len(shape)))]


_FRECHET = _Frechet()


class Verdict(NamedTuple):
    """Whether there is a maximum."""

    #: ``True`` and ``False`` are proven
    exists: bool | None
    reason: str
    #: The best member found, as ``(alpha, beta, mu)``
    member: tuple[float, float, float] | None = None


def _looked(rows: Rows, start: tuple, wide: bool, down: bool) -> Shapes:
    """The best members at some shapes: a few about a Weibull (``mu = 1``),
    or many on the way to the power law (``down``) or the Frechet law."""
    lam = np.array([-1.5, -0.5, 0.0, 1.0, 2.0, 3.0])
    if wide and down:
        lam = np.arange(-12.0, 1.0, 0.5)
    elif wide:
        lam = np.arange(0.0, 6.0, 0.5)
        far = [6, 8, 10, 13, 17, 22, 30, 40, 55, 75, 100, 150, 220, 330]
        lam = np.r_[lam, far]
    return _path(rows, lam, start, RADIUS)


def best_seen(data: Scaled) -> tuple[float, tuple[float, float, float]]:
    """The best member at 9 shapes, a start for a search: its log-likelihood
    on the ages, less rounding, and its ``(alpha, beta, mu)``. (Shapes whose
    own search takes long are left where they are.)"""
    rows = data.rows
    y = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])
    lam = np.array([0.0, -3.0, -1.5, 1.5, 3.0, 5.0, 9.0, 16.0, 40.0])
    with np.errstate(all="ignore"):
        middle = np.array([float(np.mean(y))])
        first = climb(LAW, rows, lam[:1], np.ones(1), middle)
        rho, a = np.repeat(first.rho, 9), np.repeat(first.a, 9)
        top = climb(LAW, rows, lam, rho, a, 20)
        low = or_less(top.value - top.error)
    i = int(np.argmax(low))
    at = float(lam[i]), float(top.rho[i]), float(top.a[i])
    return data.on_the_ages(float(low[i])), params(data, at)


def exists(data: Scaled, fit: Any = None) -> Verdict:
    """Whether an ExpoWeibull has a maximum likelihood on ``data``, whose
    rows no one age explains, and which are not all left or right censored
    without a rise in the chance of failure with age (either has none:
    ``_maximum_exists``).

    - *There is one*, where a member (``fit`` or one of some shapes) is above
      each law of the module's docstring.
    - *There is none*, where the power law is the best of the laws, and every
      member is below it: the small shapes by ``_power_law_limit``, the rest
      by :func:`ceiling`.
    """
    rows = data.rows
    n = rows.units
    with np.errstate(all="ignore"):
        y = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])
        zero, one = np.array([0.0]), np.array([1.0])
        middle = np.array([float(np.mean(y))])
        weibull = climb(LAW, rows, zero, one, middle)
        at = (0.0, float(weibull.rho[0]), float(weibull.a[0]))
        best = float(or_less(weibull.value - weibull.error)[0])
        if fit is not None:
            given = member(data, fit)
            t = terms(LAW, rows, *(np.array([v]) for v in given))
            value = float(or_less(t.value - t.error)[0])
            if value > best:
                best, at = value, given
        frechet = shapes(_FRECHET, rows, zero, weibull.rho, weibull.a, RADIUS)
        power = cut_off(rows, EXPO_WEIBULL)
        flat = flat_law(rows)
        margin = 1e-9 * max(1.0, n)
        cut = -np.inf if power is None else power.value
        above = max(
            float(frechet.high[0]),
            -np.inf if power is None else power.high,
            flat,
        )
        start = at
        for wide in (False, True):
            if best > above + margin:
                break
            s = _looked(rows, start, wide, cut > float(frechet.high[0]))
            i = int(np.argmax(s.low))
            if s.low[i] > best:
                best = float(s.low[i])
                at = float(s.shape[i]), float(s.rho[i]), float(s.a[i])
        found = params(data, at)
        if best > above + margin:
            return Verdict(
                True, "a member is above every law the family tends to", found
            )
        law = float(frechet.low[0])
        if best > max(law, cut, flat) + margin:
            return Verdict(
                None,
                "a member is above every limit law, but not by enough to "
                "prove it",
                found,
            )
        if not cut > max(float(frechet.high[0]), flat) + margin:
            return Verdict(
                None,
                "no member found is above the Frechet law, which the family "
                "tends to as mu grows",
                found,
            )
        assert power is not None
        if not power.settled > 0:
            return Verdict(
                None,
                "no member found is above the best power law, which is cut "
                "off between two ages, or where units still running outweigh "
                "the failures: whether members next to it are above it is "
                "not known",
                found,
            )
        shown = ceiling(
            rows,
            at,
            cut - margin,
            max(cut - best, 1e-6),
            settled=power.settled,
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
    zero, one = np.zeros(1), np.ones(1)
    y = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])
    with np.errstate(all="ignore"):
        middle = np.array([float(np.mean(y))])
        frechet = shapes(_FRECHET, rows, zero, one, middle, RADIUS)
        power = cut_off(rows, EXPO_WEIBULL)
    high = -np.inf if power is None else power.high
    return data.on_the_ages(max(float(frechet.high[0]), high, flat_law(rows)))


@lru_cache(maxsize=64)
def _exists(start: bytes, end: bytes, weight: bytes) -> bool | None:
    data = scaled(*(np.frombuffer(v) for v in (start, end, weight)))
    return None if data is None else exists(data).exists


def exists_on(start: Any, end: Any, weight: Any) -> bool | None:
    """:func:`exists` on ranges of ages, kept for the last few data sets: a
    fit asks before its search and after it."""
    rows = (np.ascontiguousarray(v, float) for v in (start, end, weight))
    return _exists(*(v.tobytes() for v in rows))
