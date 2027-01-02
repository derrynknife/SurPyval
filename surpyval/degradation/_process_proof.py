r"""Whether a process model's likelihood has a highest point, and the proof
that a fit is it.

The increments ``dy`` of a process are independent, each over a step of the
process's clock, ``dtau = dt exp(g' s)`` at the stress ``s`` (``dtau = dt``
without one). Below, ``s`` is as the fit scales it, ``n`` the number of
increments, and all sums are over them.

Gamma process
-------------
``dy ~ Gamma(k, beta)`` with ``k = alpha dtau``. Write ``K`` for the sum of
the ``k``, ``Y`` for that of the ``dy``, ``p = k / K`` and ``q = dy / Y``. The
best ``beta`` is ``K / Y``, and with it the negative log-likelihood is, but
for the constant ``sum log dy``,

.. math::
    N = K D(g) + \sum \rho(\log k), \quad
    D = \sum p \log(p / q), \quad
    \rho(\log k) = \log\Gamma(k) - k \log k + k .

``D`` is a relative entropy: not below 0, and 0 only where every ``p`` is its
``q``, that is where every increment is proportional to its clock step. And
``rho`` is a convex function of ``log k`` whose slope rises from -1 to
-1/2: that is ``-k (log k - psi(k))``, and by Binet ``log k - psi(k)`` is
the integral of ``exp(-k t) u(t)`` over ``t > 0``, with ``u(t) = 1 / (1 -
exp(-t)) - 1 / t`` rising from 1/2 to 1; by parts, ``k`` times it is ``1/2 +
E[u(T) - u(0)]``, ``T`` exponential with rate ``k``.

*Without stress* ``D`` is a number.

1. ``D = 0``: ``N`` falls without end as ``K`` grows. No maximum.
2. ``D > 0``: ``N`` is strictly convex in ``log K``, and rises at both ends.
   One maximum, and the only stationary point. ``N`` lies above the tangent
   of its second part, whose least value with ``K D`` is in closed form:
   with ``-b`` the slope of the second part at the fit, no parameters have a
   log-likelihood more than ``b (x - 1 - log x)`` above the fit's, ``x = K D
   / b``.

*With stress* ``p`` depends on ``g``, and ``N`` need not be convex.

1. ``D(g) = 0`` at some ``g`` (the readings are noise-free on that stress
   clock): no maximum, as above.
2. Otherwise there is one. ``D`` is above 0 everywhere and does not come
   near 0 far away, where some ``p`` goes to 0 and no ``q`` is 0. So ``N``
   above a level is ``K`` too large; or else every ``k`` is bounded, and far
   away, or at small ``K``, some ``k`` goes to 0, where ``rho`` goes to
   infinity.

*Increments recorded as 0* add ``-log P(Gamma(k, beta) <= delta)``, which is
above 0 and rises with ``k``. There is no maximum exactly where

1. the other increments are noise-free on some clock on which every zero
   one is expected to be ``delta`` at most (its probability then tends to 1,
   or to 1/2 where it is just that); or
2. some direction of ``(log alpha, g)`` leaves every other increment's ``k``
   as it is, raises no zero one's and lowers one: a stress at which nothing
   was seen to move, say, whose clock stops.

Without 2, the other increments keep ``log beta`` and their own ``log k``
bounded (unless they are noise-free: then ``K`` may grow, and a zero one
expected above ``delta`` costs ``K`` times a number), the zero ones theirs
from above, and no direction is left in which the rest could run off.

Wiener process
--------------
``dy ~ Normal(mu dtau, sigma^2 dtau)``. With the best ``mu`` and ``sigma``,
twice the negative log-likelihood is, but for a constant,

.. math::
    Q(g) = n \log S(g) + g' \sum s, \quad
    S = A - Y^2 / D, \quad
    A = \sum dy^2 e^{-g's} / dt, \quad D = \sum dt\, e^{g's} .

1. ``S(g) = 0`` at some ``g``, noise-free readings: no maximum.
2. A direction ``d`` for which the mean of ``d's`` is below its least value
   among the increments that are not 0: ``S`` is at most ``A``, which falls
   faster along ``d`` than the other term rises. No maximum.
3. Where the mean is above that least value in every direction, and ``S`` is
   never 0, there is one. By Cauchy and Schwarz ``A D`` is at least ``Y^2``,
   and it can come near that far away only as 2 says; so ``S`` is at least
   some share of ``A`` everywhere, and ``n log A + g' sum s`` is convex and
   rises in every direction.

Not known (``None``): the mean just equal to it.

The proof with stress
---------------------
Both likelihoods can have two peaks in ``g``, so all of ``g`` is covered by
cells (intervals, triangles, ...). On each a function that is linear in
``g`` lies below, and its least value is at a corner.

- *Wiener.* ``h = log(A D / Y^2)`` is convex (logs of sums of
  exponentials), so it lies above its tangent at the cell's centre, and ``n
  log A + g' sum s`` above its own. ``Q`` is the second plus ``n phi(h)``,
  with ``phi(h) = log(1 - exp(-h))``, which rises and is concave: of a
  linear function it is at least the line through the corners.
- *Gamma.* ``sum rho`` is convex in ``(log K, g)`` together, as ``rho`` is
  convex and falls and each ``log k`` is concave in them; it lies above a
  tangent ``a - b log K + r'g``. With ``D`` above a linear function ``l(g)``
  the least of ``K D - b log K`` over all ``K`` is ``b (1 - log b + log
  l)``, concave in ``g``: at least the line through the corners. For ``l``,
  the second derivative of ``D`` along a unit direction is ``V + C``, with
  ``V`` the variance of ``s`` under ``p`` and ``C`` the covariance of its
  squared distance from its mean with ``f = log(p / q)``, at least ``-V``
  times the range of ``f``. So ``D`` is above its tangent less half of
  ``r^2`` times ``V (range - 1)``, where that is above 0.
- *Far away.* The cells fill a simplex around the fit. A convex function
  that is no lower on all of its boundary than at the fit is no lower
  outside than where the way there crosses it. For the Wiener process that
  settles ``n log A + g' sum s`` and ``h``. For the gamma process, the ``g``
  with ``p >= c`` in every group of equal stress are a convex set
  (``log p`` is concave), so if no point of the boundary is in it none
  outside is, and there ``D`` is at least the least relative entropy, ``e``,
  of any one group's ``c`` against its ``q``. With ``e`` for ``D``, the least
  value of ``N`` over ``K`` is convex in ``g``.

Increments of 0 have a proof of their own without stress
(:mod:`._zero_proof`), and none with one; nor has a gamma process read off a
gauge, whose likelihood is that of a path through bins, on a grid of cells:
whether it has a highest point is not known either (with a coarse gauge the
best path can be a straight line, which no gamma process is).

Both likelihoods do have two peaks on some small samples
(``tests/degradation/test_process_maximum.py``).

Rounding is allowed for: each value has a bound on its own (``_ULP`` times
the size of what is summed), and is lowered, or raised, by it.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln, polygamma, psi

from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum_proof import (
    Model,
    exactly,
    raising_direction,
    rows_of,
    tightens,
)

#: The rounding allowed for in a sum, as a share of its terms' size.
_ULP = 64.0 * float(np.finfo(float).eps)
#: How far a cell's floor may be below the fit's value for the cell to be
#: done, as a share of ``PROVEN_WITHIN`` (the rest is for rounding).
_DONE = 0.5
#: The most cells looked at before the proof is given up.
_CELLS = 4_000
#: Readings whose log rates lie this close to a line in the stress are
#: noise-free to rounding: a gamma process fitted to them has a shape of
#: 1e20, whose likelihood doubles do not tell from one without a maximum.
_NO_NOISE = 1e-10

Array = npt.NDArray


class Proof(NamedTuple):
    """What :func:`prove_gamma` and :func:`prove_wiener` found."""

    #: The most that the log-likelihood can be above its value at the
    #: point, anywhere; ``None`` where that is not proven.
    short_by: "float | None"
    #: A point (of ``g``) with a higher log-likelihood, where one turned up.
    better: "Array | None" = None


# -- rho ----------------------------------------------------------------------


def _rho(k: Array) -> Array:
    """``log Gamma(k) - k log k + k``."""
    k = np.asarray(k, dtype=float)
    far = np.maximum(k, 20.0)
    # Stirling's series; the first term left out is below 1e-14 from 20 on
    r = 1.0 / far
    r2 = r * r
    series = r * (1 / 12 - r2 * (1 / 360 - r2 * (1 / 1260 - r2 / 1680)))
    far_value = 0.5 * np.log(2 * np.pi / far) + series
    near = np.clip(k, np.finfo(float).tiny, 20.0)
    near_value = gammaln(near) - near * np.log(near) + near
    return np.where(k >= 20.0, far_value, near_value)


def _rho_slope(k: Array) -> Array:
    """The slope of :func:`_rho` in ``log k``, ``k (psi(k) - log k)``."""
    k = np.asarray(k, dtype=float)
    r = 1.0 / np.maximum(k, 20.0)
    r2 = r * r
    out = -0.5 - r * (1 / 12 - r2 * (1 / 120 - r2 * (1 / 252 - r2 / 240)))
    few = k < 20.0
    near = np.maximum(k[few], np.finfo(float).tiny)
    out[few] = near * (psi(near) - np.log(near))
    return out


def _rho_bend(k: Array) -> Array:
    """The second derivative of :func:`_rho` in ``log k``."""
    k = np.asarray(k, dtype=float)
    r = 1.0 / np.maximum(k, 20.0)
    r2 = r * r
    out = r * (1 / 12 - r2 * (1 / 40 - r2 * (5 / 252 - r2 * 7 / 240)))
    few = k < 20.0
    near = np.maximum(k[few], np.finfo(float).tiny)
    first = near * (psi(near) - np.log(near))
    out[few] = first + near * (near * polygamma(1, near) - 1.0)
    return out


def _eta(f: Array) -> Array:
    """``x log x - x + 1`` at ``x = exp(f)``, which is not below 0."""
    small = np.abs(f) < 1e-3
    g = np.where(small, f, 0.0)
    series = g**2 * (0.5 + g * (1 / 3 + g * (1 / 8 + g / 30)))
    return np.where(small, series, np.exp(f) * f - np.expm1(f))


# -- the two likelihoods ------------------------------------------------------


class _Groups(NamedTuple):
    """The increments by their stress."""

    s: Array  # the distinct stresses, about their mean
    of: Array  # which of them each increment has


def _grouped(s: "Array | None", n: int) -> _Groups:
    if s is None or s.shape[1] == 0:
        return _Groups(np.zeros((1, 0)), np.zeros(n, dtype=int))
    rows, of = np.unique(s, axis=0, return_inverse=True)
    return _Groups(rows - s.mean(axis=0), of.reshape(-1))


def _across(s: Array) -> float:
    """How far apart two of the stresses ``s`` are, at most: exactly with one
    covariate or few stresses, else no more than twice as far as they are (a
    table of each against each would not fit in memory)."""
    if s.shape[1] < 2:
        return float(np.ptp(s)) if s.size else 0.0
    if len(s) <= 300:
        gaps = s[:, None, :] - s[None, :, :]
        return float(np.sqrt(np.max(np.sum(gaps**2, axis=2))))
    middle = 0.5 * (s.max(axis=0) + s.min(axis=0))
    return 2.0 * float(np.max(np.linalg.norm(s - middle, axis=1)))


class Gamma:
    """The gamma process's negative log-likelihood of increments above 0
    (without its constant ``sum log dy``), with the best ``alpha`` and
    ``beta`` at each ``g``."""

    #: What the values here are multiples of the log-likelihood by.
    scale = 1.0

    def __init__(self, dt: Array, dy: Array, s: "Array | None") -> None:
        groups = _grouped(s, dy.size)
        self.n = float(dy.size)
        self.s, of = groups
        size = len(self.s)
        self.q = self.s.shape[1]
        T = np.bincount(of, dt, size)
        Y = np.bincount(of, dy, size)
        self.log_T = np.log(T)
        self.log_Q = np.log(Y) - np.log(float(dy.sum()))
        # the relative entropy inside each group, which g does not change
        f = np.log(dt / T[of]) - np.log(dy / Y[of])
        share = dy / Y[of]
        self.w = np.bincount(of, share * _eta(f), size)
        reach = 1.0 + np.abs(np.log(dt / T[of])) + np.abs(np.log(share))
        self.w_err = (
            _ULP
            * np.bincount(of, (share + dt / T[of]) * np.abs(f) * reach, size)
            + (_ULP * np.bincount(of, share * reach, size)) ** 2
        )
        # increments of the same step at the same stress have the same k
        atoms, count = np.unique(
            np.column_stack([of, dt]), axis=0, return_counts=True
        )
        self.at = atoms[:, 0].astype(int)
        self.log_t = np.log(atoms[:, 1])
        self.count = count.astype(float)
        self.across = _across(self.s)

    def _entropy(self, g: Array) -> tuple:
        """At each row of ``g``: ``log p`` of the groups, ``f``, ``D``, its
        slope, bounds on the rounding of ``D`` and of its slope, and the log
        of the sum that makes the ``p`` add up to 1."""
        e = self.log_T + g @ self.s.T
        top = e.max(axis=1, keepdims=True)
        M = top + np.log(np.sum(np.exp(e - top), axis=1, keepdims=True))
        log_P = e - M
        P = np.exp(log_P)
        f = log_P - self.log_Q
        Q = np.exp(self.log_Q)
        D = np.sum(Q * _eta(f) + P * self.w, axis=1)
        reach = 1.0 + np.abs(e) + np.abs(M) + np.abs(self.log_Q)
        err = _ULP * np.sum((P + Q) * np.abs(f) * reach, axis=1)
        err += (_ULP * np.max(reach, axis=1)) ** 2
        err += _ULP * D + np.sum(P * self.w_err, axis=1)
        full = f + self.w
        mean = P @ self.s
        slope = (P * full) @ self.s - mean * np.sum(
            P * full, axis=1, keepdims=True
        )
        # (that of the slope is less than this for each unit of g)
        slip = _ULP * np.max(reach + np.abs(full), axis=1) * self.across
        return log_P, full, D, slope, err, slip, M

    def _log_k(self, g: Array, M: Array) -> Array:
        """``log p`` of the atoms."""
        return self.log_t + (g @ self.s.T)[:, self.at] - M

    def _best_K(self, log_p: Array, D: Array, to: float = 1e-5) -> Array:
        """``log K`` where ``K D = -sum rho'``, about ``to`` that. (``-sum
        rho'`` is between ``n / 2`` and ``n``, and hardly changes with
        ``K``. Any ``K`` gives a floor, this one the highest.)"""
        kappa = np.log(0.6 * self.n / D)
        for _ in range(60):
            slope = _rho_slope(np.exp(kappa[:, None] + log_p))
            last, kappa = kappa, np.log(-(slope @ self.count) / D)
            if not np.max(np.abs(kappa - last)) > to:
                break
        return kappa

    def value(self, g: Array) -> "tuple[float, float, float]":
        """``(N, log K, rounding)`` at the point ``g``."""
        g = np.atleast_2d(g)
        _, _, D, _, err, _, M = self._entropy(g)
        if not D[0] > 0:
            return -np.inf, np.inf, 0.0
        log_p = self._log_k(g, M)
        kappa = self._best_K(log_p, D, 1e-13)
        rho = _rho(np.exp(kappa[:, None] + log_p))
        K = np.exp(kappa)
        size = K * D + np.abs(rho) @ self.count + self.n * (1 + abs(kappa))
        value = K * D + rho @ self.count
        return (
            float(value[0]),
            float(kappa[0]),
            float((K * err + _ULP * size)[0]),
        )

    def values(self, g: Array) -> Array:
        """``N`` at each row of ``g``, near enough to compare."""
        _, _, D, _, _, _, M = self._entropy(g)
        log_p = self._log_k(g, M)
        kappa = self._best_K(log_p, D)
        rho = _rho(np.exp(kappa[:, None] + log_p))
        return np.exp(kappa) * D + rho @ self.count

    def slope(self, g: Array) -> Array:
        """The slope of ``N`` in ``g``."""
        g = np.atleast_2d(g)
        _, _, D, slope, _, _, M = self._entropy(g)
        log_p = self._log_k(g, M)
        kappa = self._best_K(log_p, D, 1e-13)
        _, r, _ = self._tangent(g, kappa, M)
        return np.exp(kappa[0]) * slope[0] + r[0]

    def information(self, g: Array) -> "tuple[Array, Array, float]":
        """The second derivative of ``N`` in ``(log K, g)`` at the best ``K``
        for ``g``, the mean stress of the clock there (about that of the
        increments) and ``K``."""
        point = np.atleast_2d(g)
        log_P, f, D, slope, _, _, M = self._entropy(point)
        log_p = self._log_k(point, M)
        kappa = self._best_K(log_p, D, 1e-13)
        K, k = np.exp(kappa[0]), np.exp(kappa[:, None] + log_p)[0]
        P, f = np.exp(log_P[0]), f[0]
        mean = P @ self.s
        a = self.s - mean
        spread = (a.T * P) @ a
        bend = _rho_bend(k) * self.count
        first = _rho_slope(k) * self.count
        b = self.s[self.at] - mean
        H = np.empty((self.q + 1, self.q + 1))
        H[0, 0] = K * D[0] + bend.sum()
        H[0, 1:] = H[1:, 0] = K * slope[0] + bend @ b
        H[1:, 1:] = (
            K * ((a.T * (P * (f - P @ f))) @ a + spread)
            + (b.T * bend) @ b
            - first.sum() * spread
        )
        return H, mean, float(K)

    def curvature(self, g: Array) -> Array:
        """The second derivative in ``g`` of ``N`` at the best ``K``."""
        H, _, _ = self.information(g)
        return H[1:, 1:] - np.outer(H[1:, 0], H[0, 1:]) / H[0, 0]

    def _tangent(self, g: Array, kappa: Array, M: Array) -> tuple:
        """``sum rho`` at each ``(kappa, g)``, its slope in ``g``, and minus
        that in ``kappa``."""
        k = np.exp(kappa[:, None] + self._log_k(g, M))
        each = _rho_slope(k) * self.count
        P = np.exp(self.log_T + g @ self.s.T - M)
        b = -np.sum(each, axis=1)
        r = each @ self.s[self.at] + b[:, None] * (P @ self.s)
        return _rho(k) @ self.count, r, b

    def _floor(
        self, parts: tuple, corners: Array, D: Array, tilt: Array
    ) -> Array:
        """The least that ``N`` can be on each cell: the value at its lowest
        corner of what lies below it, where the relative entropy is above
        ``D`` at the centre plus ``tilt`` times the way from there."""
        at, reach, slip, M = parts
        out = corners - at[:, None]
        level = D[:, None] + np.einsum("mij,mj->mi", out, tilt)
        level -= (slip * reach)[:, None]
        kappa = self._best_K(self._log_k(at, M), np.maximum(D, 1e-300))
        R, r, b = self._tangent(at, kappa, M)
        size = np.abs(R) + b * (1 + np.abs(kappa)) + self.n
        size += reach * self.n * self.across
        flat = R + b * (kappa + 1 - np.log(b)) - _ULP * size
        ok = level > 0
        logs = np.log(np.where(ok, level, 1.0))
        value = flat[:, None] + np.einsum("mij,mj->mi", out, r)
        value += b[:, None] * logs - _ULP * b[:, None] * np.abs(logs)
        return np.min(np.where(ok, value, -np.inf), axis=1)

    def _shares(self, log_P: Array, out: Array) -> Array:
        """``log p`` of each group is concave in ``g``: the most that it can
        be on each cell, by its tangent at the centre."""
        P = np.exp(log_P)
        tilt = self.s[None] - (P @ self.s)[:, None]
        up = np.max(np.einsum("mij,mgj->mig", out, tilt), axis=1)
        return log_P + up + 1e-9

    def floor(self, at: Array, corners: Array, level: float) -> Array:
        """The least that ``N`` can be on each cell, whose centre is ``at``
        and which has the ``corners``; those above ``level`` are not looked
        at twice."""
        log_P, f, D, slope, err, slip, M = self._entropy(at)
        out = corners - at[:, None]
        reach = np.max(np.linalg.norm(out, axis=2), axis=1)
        span = f.max(axis=1) - f.min(axis=1) + reach * self.across
        bend = 0.25 * self.across**2 * np.maximum(span - 1.0, 0.0)
        low = D - err - 0.5 * bend * reach**2
        floors = self._floor((at, reach, slip, M), corners, low, slope)
        left = np.flatnonzero(~(floors >= level))
        if left.size:
            # a group with a share below its q all over the cell keeps D
            # above that group's part of it
            up = np.minimum(self._shares(log_P[left], out[left]), self.log_Q)
            e = np.max(self._apart(up), axis=1)
            left, e = left[e > 0], e[e > 0]
        if left.size:
            parts = (at[left], reach[left], slip[left], M[left])
            none = np.zeros((left.size, self.q))
            again = self._floor(parts, corners[left], e, none)
            floors[left] = np.maximum(floors[left], again)
        return floors

    def _apart(self, log_c: Array) -> Array:
        """The relative entropy of shares ``c`` and ``1 - c`` against a
        group's ``q`` and the rest's (rounded down), for ``c`` up to ``q``."""
        c = np.exp(log_c)
        Q = np.minimum(np.exp(self.log_Q), 1.0 - 1e-16)
        ways = c * (log_c - self.log_Q) + (1 - c) * (
            np.log1p(-np.minimum(c, Q)) - np.log1p(-Q)
        )
        return ways * (1 - 1e-6) - 1e-12

    def far(self, at: Array) -> "Callable | None":
        """Whether nothing beyond the parts of a boundary given to it, with
        the point ``at`` inside, is below a level."""
        point = np.atleast_2d(at)
        log_P, _, _, _, _, _, M = self._entropy(point)
        least = np.minimum(0.1, 0.5 * np.exp(np.min(log_P[0] - self.log_Q)))
        if not least > 0:
            return None
        log_c = self.log_Q + np.log(least)
        e = float(np.min(self._apart(log_c)))
        if not e > 0:
            return None
        # an upper bound on the convex function at the point: its value at
        # any K
        log_p = self._log_k(point, M)
        kappa = self._best_K(log_p, np.array([e]))
        inside = float(
            np.exp(kappa[0]) * e
            + (_rho(np.exp(kappa[:, None] + log_p)) @ self.count)[0]
        )

        def clear(centre: Array, corners: Array, level: float) -> Array:
            log_P, _, _, _, _, slip, M = self._entropy(centre)
            out = corners - centre[:, None]
            reach = np.max(np.linalg.norm(out, axis=2), axis=1)
            outside = np.any(self._shares(log_P, out) < log_c, axis=1)
            floor = self._floor(
                (centre, reach, 0.0 * slip, M),
                corners,
                np.full(len(centre), e),
                np.zeros_like(centre),
            )
            return outside & (floor >= max(level, inside + 1e-6))

        return clear


class Wiener:
    """Twice the Wiener process's negative log-likelihood (without its
    constant), with the best ``mu`` and ``sigma`` at each ``g``."""

    scale = 2.0

    def __init__(self, dt: Array, dy: Array, s: Array) -> None:
        groups = _grouped(s, dy.size)
        self.n = float(dy.size)
        self.s, of = groups
        size = len(self.s)
        self.q = self.s.shape[1]
        self.T = np.bincount(of, dt, size)
        Y = np.bincount(of, dy, size)
        self.rate = Y / self.T
        self.Y = float(dy.sum())
        self.W = np.bincount(of, (dy - self.rate[of] * dt) ** 2 / dt, size)
        a = np.bincount(of, dy**2 / dt, size)
        self.moves = a > 0
        with np.errstate(divide="ignore"):
            self.log_a = np.log(a)
        self.log_T = np.log(self.T)
        # g' (the sum of s about its mean): what rounding leaves of 0
        self.total = np.bincount(of, minlength=size) @ self.s
        self.reach = float(np.max(np.linalg.norm(self.s, axis=1)))
        self.logs = 1.0 + float(
            max(np.abs(self.log_T).max(), np.abs(self.log_a[self.moves]).max())
        )

    def _parts(self, g: Array) -> tuple:
        """At each row of ``g``: ``u = n log A + g' sum s`` and its slope,
        ``h`` and its slope, and bounds on the rounding of both."""
        z = g @ self.s.T
        up = self.log_T + z
        down = (self.log_a - z)[:, self.moves]
        top, high = up.max(axis=1), down.max(axis=1)
        in_D = np.exp(up - top[:, None])
        in_A = np.exp(down - high[:, None])
        sum_D, sum_A = in_D.sum(axis=1), in_A.sum(axis=1)
        log_D, log_A = top + np.log(sum_D), high + np.log(sum_A)
        # S in terms that are not below 0
        speed = np.exp(z)
        mu = self.Y * np.exp(-log_D)
        off = self.rate / speed - mu[:, None]
        S = np.sum(self.W / speed + off**2 * self.T * speed, axis=1)
        reach = 1.0 + np.abs(z).max(axis=1) + np.abs(log_D) + np.abs(log_A)
        far = np.abs(self.rate / speed) + np.abs(mu[:, None])
        slip = _ULP * reach[:, None] * far
        err_S = _ULP * reach * S + np.sum(
            (2 * np.abs(off) * slip + slip**2) * self.T * speed, axis=1
        )
        ratio = np.exp(log_D - 2.0 * np.log(abs(self.Y)))
        h = np.log1p(S * ratio)
        err_h = err_S * ratio + _ULP * reach * h
        # as it is defined, where that keeps more digits (far out, where the
        # terms of S are too large)
        plain = log_A + log_D - 2.0 * np.log(abs(self.Y))
        err_plain = _ULP * (reach + 2.0 * abs(np.log(abs(self.Y))))
        better = ~(err_h <= err_plain)
        h = np.where(better, plain, h)
        err_h = np.where(better, err_plain, err_h)
        mean_A = (in_A @ self.s[self.moves]) / sum_A[:, None]
        mean_D = (in_D @ self.s) / sum_D[:, None]
        u = self.n * log_A + g @ self.total
        u_slope = -self.n * mean_A + self.total
        err_u = _ULP * self.n * reach
        return u, u_slope, h, mean_D - mean_A, err_u, err_h

    def value(self, g: Array) -> "tuple[float, float, float]":
        """``(Q, 0, rounding)`` at the point ``g``."""
        u, _, h, _, err_u, err_h = self._parts(np.atleast_2d(g))
        if not h[0] > 0:
            return -np.inf, 0.0, 0.0
        phi = np.log(-np.expm1(-h[0]))
        err = err_u[0] + self.n * err_h[0] / h[0] + _ULP * self.n * abs(phi)
        return float(u[0] + self.n * phi), 0.0, float(err)

    def values(self, g: Array) -> Array:
        """``Q`` at each row of ``g``."""
        u, _, h, _, _, _ = self._parts(g)
        return u + self.n * np.log(-np.expm1(-h))

    def slope(self, g: Array) -> Array:
        """The slope of ``Q`` in ``g``."""
        _, u_slope, h, h_slope, _, _ = self._parts(np.atleast_2d(g))
        return u_slope[0] + self.n * h_slope[0] / np.expm1(h[0])

    def curvature(self, g: Array) -> Array:
        """The second derivative of ``Q`` in ``g``."""
        z = (self.s @ np.asarray(g, dtype=float)).ravel()
        _, _, h, h_slope, _, _ = self._parts(np.atleast_2d(g))

        def spread(log_w: Array, s: Array) -> Array:
            w = np.exp(log_w - log_w.max())
            w = w / w.sum()
            a = s - w @ s
            return (a.T * w) @ a

        of_A = spread((self.log_a - z)[self.moves], self.s[self.moves])
        bend = of_A + spread(self.log_T + z, self.s)
        down = np.expm1(h[0])
        turn = np.outer(h_slope[0], h_slope[0]) * (1 + down) / down**2
        return self.n * (of_A + bend / down - turn)

    def _below(self, at: Array, corners: Array) -> tuple:
        """What lies below ``u`` and ``h`` at each corner of each cell."""
        u, u_slope, h, h_slope, err_u, err_h = self._parts(at)
        out = corners - at[:, None]
        reach = np.max(np.linalg.norm(out, axis=2), axis=1)
        # (the slopes are means under weights with logs of this size)
        size = self.logs + np.abs(at @ self.s.T).max(axis=1)
        slip = _ULP * self.reach * reach * size
        lines = np.einsum("mij,mj->mi", out, u_slope)
        low_u = (u - err_u - self.n * slip)[:, None] + lines
        lines = np.einsum("mij,mj->mi", out, h_slope)
        low_h = (h - err_h - 4 * slip)[:, None] + lines
        return low_u, low_h

    def _floor(self, low_u: Array, low_h: Array) -> Array:
        ok = low_h > 0
        phi = np.log(-np.expm1(-np.where(ok, low_h, 1.0)))
        value = low_u + self.n * phi - _ULP * self.n * np.abs(phi)
        return np.min(np.where(ok, value, -np.inf), axis=1)

    def floor(self, at: Array, corners: Array, level: float) -> Array:
        """The least that ``Q`` can be on each cell."""
        return self._floor(*self._below(at, corners))

    def far(self, at: Array) -> "Callable | None":
        """As :meth:`Gamma.far`."""
        u, _, h, _, err_u, err_h = self._parts(np.atleast_2d(at))
        in_u, in_h = u[0] + err_u[0], h[0] + err_h[0]

        def clear(centre: Array, corners: Array, level: float) -> Array:
            low_u, low_h = self._below(centre, corners)
            rises = np.min(low_u, axis=1) >= in_u
            rises &= np.min(low_h, axis=1) >= in_h
            return rises & (self._floor(low_u, low_h) >= level)

        return clear


# -- the cells ----------------------------------------------------------------


def _simplex(q: int) -> Array:
    """The corners of a simplex about 0 with every face 1 away or more."""
    basis = np.linalg.qr(np.c_[np.ones(q + 1), np.eye(q + 1)[:, 1:]])[0]
    corners = basis[:, 1:]
    return corners / np.linalg.norm(corners[0]) * q


def _halved(cells: Array) -> Array:
    """Each cell cut in two at the middle of its longest edge."""
    size = cells.shape[1]
    first, second = np.triu_indices(size, 1)
    edges = np.linalg.norm(cells[:, first] - cells[:, second], axis=2)
    longest = np.argmax(edges, axis=1)
    rows = np.arange(len(cells))
    i, j = first[longest], second[longest]
    middle = 0.5 * (cells[rows, i] + cells[rows, j])
    one, other = cells.copy(), cells.copy()
    one[rows, i], other[rows, j] = middle, middle
    return np.concatenate([one, other])


def _enclosed(likelihood: Any, at: Array, level: float) -> "Array | None":
    """A simplex about ``at`` outside which nothing is below ``level``."""
    clear = likelihood.far(at)
    if clear is None:
        return None
    unit = _simplex(likelihood.q)
    size = 1.0
    while size < 1e3:
        corners = at + size * unit
        faces = np.array(
            [np.delete(corners, i, axis=0) for i in range(len(corners))]
        )
        looked = 0
        while len(faces) and looked < 40 * len(corners):
            looked += len(faces)
            done = clear(faces.mean(axis=1), faces, level)
            faces = faces[~done]
            if faces.shape[1] == 1:
                break
            faces = _halved(faces) if len(faces) else faces
        if not len(faces):
            return corners
        size *= 2.0
    return None


def _first_cells(likelihood: Any, at: Array, corners: Array) -> Array:
    """The cells that the simplex ``corners`` about ``at`` is first cut into:
    for one stress, intervals that grow with their distance from ``at``, as
    those that can be done do; else the simplex."""
    if at.size != 1:
        return corners[None]
    size = float(np.max(np.abs(corners - at)))
    step = 1e-4 * size
    bend = (likelihood.slope(at + step) - likelihood.slope(at - step))[0]
    least = 1e-6 * size
    if bend > 0:
        # an interval's floor is below by about its square times the bend
        width = 1.2 * np.sqrt(likelihood.scale * PROVEN_WITHIN / bend * step)
        least = float(np.clip(width, 1e-9 * size, 0.5 * size))
    count = int(np.ceil(np.log(size / least) / np.log(1.5))) + 1
    ways = np.geomspace(least, size, count)
    ways = np.r_[
        corners.min(), at - ways[-2::-1], at + ways[:-1], corners.max()
    ]
    return np.stack([ways[:-1], ways[1:]], axis=1)[:, :, None]


def cover(likelihood: Any, at: Array, most: int = _CELLS) -> Proof:
    """Whether ``likelihood`` (:class:`Gamma` or :class:`Wiener`) is nowhere
    lower than at ``at`` by more than ``PROVEN_WITHIN``, in units of the
    log-likelihood: every other point is in a cell with a floor."""
    at = np.asarray(at, dtype=float)
    scale = likelihood.scale
    with np.errstate(all="ignore"):
        value, _, err = likelihood.value(at)
        allowed = scale * PROVEN_WITHIN
        if not (np.isfinite(value) and err < 0.25 * allowed):
            return Proof(None)
        level = value - _DONE * allowed
        # (at the value itself, so that the gap is of what lies beyond too)
        corners = _enclosed(likelihood, at, value)
        if corners is None:
            return Proof(None)
        cells, looked, lowest = _first_cells(likelihood, at, corners), 0, value
        while len(cells):
            looked += len(cells)
            if looked > most:
                return Proof(None)
            centres = cells.mean(axis=1)
            # (so many at a time that each table stays below 40 MB)
            some = max(1, 5_000_000 // max(len(likelihood.s), 1))
            floors = np.concatenate(
                [
                    likelihood.floor(
                        centres[k : k + some], cells[k : k + some], level
                    )
                    for k in range(0, len(cells), some)
                ]
            )
            done = floors >= level
            if np.any(done):
                lowest = min(lowest, float(np.min(floors[done])))
            left = np.flatnonzero(~done)
            if left.size:
                # a lower point than the fit's is looked for on the way
                lead = centres[left[np.argmin(floors[left])]]
                there = likelihood.value(lead)[0]
                if there < value - allowed:
                    return Proof(None, lead)
            cells = _halved(cells[left]) if left.size else cells[:0]
        return Proof((value - lowest + err) / scale)


def lower_start(likelihood: Any, at: Array) -> "Array | None":
    """With one stress, a point of a coarse grid with a log-likelihood
    higher than at ``at``: the likelihood can have two peaks, and a search
    ends at the one next to its start. ``None`` for none (or with more
    stresses, where a grid costs too much)."""
    if np.size(at) != 1:
        return None
    grid = np.linspace(-12.0, 12.0, 97)[:, None]
    with np.errstate(all="ignore"):
        values = likelihood.values(grid)
        here = likelihood.value(at)[0]
    values = np.where(np.isfinite(values), values, np.inf)
    best = int(np.argmin(values))
    if not values[best] < here - likelihood.scale * PROVEN_WITHIN:
        return None
    return grid[best]


def descend(likelihood: Any, at: Array) -> Array:
    """The lowest point that a search from ``at`` finds."""
    from scipy.optimize import minimize

    with np.errstate(all="ignore"):
        found = minimize(
            lambda g: likelihood.value(g)[0],
            at,
            jac=likelihood.slope,
            method="BFGS",
            options={"gtol": 1e-9 * likelihood.n},
        )
        best = np.asarray(found.x, dtype=float)
        ok = likelihood.value(best)[0] <= likelihood.value(at)[0]
    return best if ok else np.asarray(at, dtype=float)


def settle(likelihood: Any, at: Array) -> "Array | None":
    """The peak next to ``at``, by Newton's method: a point whose next step
    is below a ten-thousandth of a standard error, where the log-likelihood
    curves down every way. ``None`` where there is none so near. (By exact
    derivatives, which precise readings need: differences of the
    log-likelihood see nothing of a peak 1e-7 wide.)"""
    at = np.asarray(at, dtype=float)
    with np.errstate(all="ignore"):
        for _ in range(30):
            slope, H = likelihood.slope(at), likelihood.curvature(at)
            try:
                root = np.linalg.cholesky(H / likelihood.scale)
            except np.linalg.LinAlgError:
                return None
            step = np.linalg.solve(H, slope)
            size = float(np.linalg.norm(root.T @ step))
            if not np.isfinite(size) or size > 1.0:
                return None
            at = at - step
            if size < 1e-4:
                return at
    return None


def prove(
    likelihood: Any, at: Array, most: int = _CELLS
) -> "tuple[Array, float | None]":
    """The maximum over ``g``, proven: ``at``, or the higher point that the
    proof led to, and the most that the log-likelihood can be above it
    anywhere (``None`` where that is not proven)."""
    at = np.asarray(at, dtype=float)
    for _ in range(5):
        found = cover(likelihood, at, most)
        if found.better is None:
            return at, found.short_by
        at = descend(likelihood, found.better)
    return at, None


# -- without stress -----------------------------------------------------------


def gamma_rate(dt: Array, dy: Array) -> "tuple[float, float | None]":
    """The gamma process's best ``alpha`` without stress, for increments
    above 0, and the most that the log-likelihood can be above it anywhere;
    ``(inf, None)`` where the increments are proportional to their steps to
    the last digit.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.degradation._process_proof import gamma_rate
    >>> alpha, gap = gamma_rate(np.array([1.0, 1.0]), np.array([1.0, 3.0]))
    >>> round(alpha, 4), gap < 1e-12
    (3.6343, True)
    """
    likelihood = Gamma(dt, dy, None)
    none = np.zeros((1, 0))
    with np.errstate(all="ignore"):
        _, _, D, _, err, _, M = likelihood._entropy(none)
        if not D[0] > 0:
            return np.inf, None
        kappa = likelihood._best_K(likelihood._log_k(none, M), D, 1e-13)
        _, _, b = likelihood._tangent(none, kappa, M)
        K = np.exp(kappa[0])
        x = K * D[0] / b[0]
        gap = b[0] * (x - 1 - np.log(x)) + 2 * b[0] * err[0] / D[0]
        gap += _ULP * likelihood.n
    alpha = float(K / dt.sum())
    if not (np.isfinite(gap) and 0 < alpha < np.inf):
        return alpha, None
    return alpha, float(gap)


# -- whether there is a maximum -----------------------------------------------


class Exact(NamedTuple):
    """The increments as the readings were written, in fractions."""

    dt: list
    dy: list


def exact_increments(x: Any, y: Any, i: Any) -> Exact:
    """The increments of the readings, each reading the decimal that it was
    written as, in the order of ``process_models._increments``."""
    x, y, i = (np.asarray(v).reshape(-1) for v in (x, y, i))
    dt: list = []
    dy: list = []
    for unit in np.unique(i):
        rows = np.flatnonzero(i == unit)
        rows = rows[np.argsort(x[rows].astype(float))]
        times = [exactly(v) for v in x[rows].astype(float).tolist()]
        levels = [exactly(v) for v in y[rows].astype(float).tolist()]
        dt += [b - a for a, b in zip(times[:-1], times[1:])]
        dy += [b - a for a, b in zip(levels[:-1], levels[1:])]
    return Exact(dt, dy)


#: Why nothing is said of increments whose rates a double cannot hold.
_TOO_LARGE = "rates too large or small to work with"


def _rates_are_finite(dt: Array, dy: Array) -> bool:
    """Whether every rate ``dy / dt`` is a finite number, and 0 only where
    ``dy`` is."""
    with np.errstate(all="ignore"):
        rate = dy / dt
    return bool(np.all(np.isfinite(rate) & ((rate != 0) | (dy == 0))))


def nearly_noise_free(dt: Array, dy: Array, Z: "Array | None") -> bool:
    """Whether the increments above 0 are proportional to their steps, on
    some stress clock, to :data:`_NO_NOISE`: a look, not a proof, before the
    exact arithmetic."""
    rate = np.log(dy / dt)
    rate = rate - rate.mean()
    if Z is not None:
        design = Z - Z.mean(axis=0)
        scale = np.max(np.abs(design), axis=0)
        design = design / np.where(scale > 0, scale, 1.0)
        try:
            rate = rate - design @ finite_lstsq(design, rate, rcond=None)[0]
        except np.linalg.LinAlgError:
            return False
    return bool(np.max(np.abs(rate)) <= _NO_NOISE)


def _noise_free(
    exact: Exact, Z: "Array | None", zero: Array, resolution: Any
) -> bool:
    """Whether some clock has every increment that is not ``zero``
    proportional to its step, and every ``zero`` one expected to be at most
    the ``resolution``, proven in exact arithmetic."""
    if resolution is None:
        least = min(dy for dy, z in zip(exact.dy, zero) if not z)
    else:
        least = exactly(resolution if resolution < np.inf else 1.0)
    above = [
        dy / dt if not z else least / dt
        for dt, dy, z in zip(exact.dt, exact.dy, zero)
    ]
    if Z is None:
        rates = {r for r, z in zip(above, zero) if not z}
        if len(rates) != 1:
            return False
        (rate,) = rates
        if resolution == np.inf:
            return True
        return all(rate <= r for r, z in zip(above, zero) if z)
    ones = np.ones(len(above))
    rows = rows_of(
        np.where(zero, 0.0, 1.0),
        ones,
        Z,
        times=np.array(above, dtype=object),
    )
    try:
        return tightens(rows, Model())
    except np.linalg.LinAlgError:
        # (rates that a double cannot hold: nothing is proven)
        return False


def gamma_exists(
    dt: Array,
    dy: Array,
    zero: Array,
    resolution: "float | None",
    Z: "Array | None",
    exact: Callable[[], Exact],
) -> "tuple[bool | None, str]":
    """Whether the gamma process has a maximum on these increments, the
    ``zero`` ones below the ``resolution`` (``None`` for the least of the
    others): ``(True, "")``, or ``(True, "zero")`` where only a zero
    increment, longer than the clock of the others allows, holds it;
    ``(False, why)``,
    proven in exact arithmetic (``"noise-free"``, or ``"noise-free above 0"``
    beside increments of 0, or ``"still"``: the clock stops at the stresses
    of some zero increments); or ``(None, why)``."""
    pos = ~zero
    if not _rates_are_finite(dt[pos], dy[pos]):
        return None, _TOO_LARGE
    if Z is not None and zero.any():
        # a direction in which only zero increments' clocks slow down
        rows = rows_of(np.ones(len(dt)), np.where(zero, np.inf, 1.0), Z)
        if raising_direction(Model(), rows, spread=False) is not None:
            return False, "still"
        design = np.column_stack([np.ones(pos.sum()), Z[pos]])
        if np.linalg.matrix_rank(design) < design.shape[1]:
            # the zero ones hold it, as far as the search for a direction
            # can tell: that is no proof
            settled: "bool | None" = None
        else:
            settled = True
    else:
        settled = True
    near = nearly_noise_free(dt[pos], dy[pos], None if Z is None else Z[pos])
    if near:
        if _noise_free(exact(), Z, zero, resolution):
            return False, "noise-free above 0" if zero.any() else "noise-free"
        if Z is None and _noise_free(exact(), None, zero, np.inf):
            # a zero increment is expected above the resolution
            return True, "zero"
        return None, "noise-free to rounding"
    return settled, "" if settled else "the stresses of zero increments"


def noise_free_exists(
    dt: Array, dy: Array, exact: Callable[[], Exact]
) -> "tuple[bool | None, str]":
    """Whether the Wiener process without stress has a maximum, on
    increments whose sum is above 0: as :func:`gamma_exists`."""
    if not _rates_are_finite(dt, dy):
        return None, _TOO_LARGE
    if not (np.all(dy > 0) and nearly_noise_free(dt, dy, None)):
        return True, ""
    if _noise_free(exact(), None, np.zeros(len(dy), dtype=bool), 1.0):
        return False, "noise-free"
    return None, "noise-free to rounding"


def wiener_exists(
    dt: Array,
    dy: Array,
    Z: Array,
    exact: Callable[[], Exact],
) -> "tuple[bool | None, str]":
    """Whether the Wiener process with stress has a maximum on these
    increments, whose sum is above 0 (else the fit refuses them for that):
    as :func:`gamma_exists`."""
    still = dy == 0
    if not _rates_are_finite(dt, dy):
        return None, _TOO_LARGE
    settled: "bool | None" = True
    if still.any():
        settled = _stops(Z, still)
        if settled is False:
            return False, "still"
        if settled is None and Z.shape[1] == 1:
            settled = _tied(dt, dy, Z[:, 0])
    if np.all(dy > 0) and nearly_noise_free(dt, dy, Z):
        none = np.zeros(len(dy), dtype=bool)
        if _noise_free(exact(), Z, none, 1.0):
            return False, "noise-free"
        return None, "noise-free to rounding"
    return settled, "" if settled else "the stresses of zero increments"


def _tied(dt: Array, dy: Array, z: Array) -> "bool | None":
    """``True`` where one covariate ``z`` leaves a best answer though the mean
    of it over all increments is the least, or the greatest, of those that are
    not 0 (docs/proofs/degradation_joint.rst, Theorem 8); else ``None``.

    As the other clocks run off, ``S`` comes down to ``a``, the sum of ``dy**2
    / dt`` over the increments at that mean. Where nothing else moved ``S`` is
    below ``a`` at every ``g``. Else one ``g`` with ``S`` below it is enough;
    that none has is not looked into."""
    exact = [exactly(v) for v in z.tolist()]
    mean = sum(exact, Fraction(0)) / len(exact)
    at_mean = np.array([v == mean for v in exact])
    if np.all(at_mean[dy != 0]):
        return True
    s = np.array([float(v - mean) for v in exact])
    g = np.linspace(-60.0, 60.0, 2401)[:, None] / np.max(np.abs(s))
    total = np.exp(-g * s) @ (dy**2 / dt)
    best = total - np.sum(dy) ** 2 / (np.exp(g * s) @ dt)
    a = np.sum((dy**2 / dt)[at_mean])
    below = best + 1e-12 * total < a * (1.0 - 1e-9)
    return True if np.any(below) else None


def _stops(Z: Array, still: Array) -> "bool | None":
    """``False`` where some direction ``d`` has a mean of ``d'Z`` below its
    least value among the increments that are not ``still``, checked in
    fractions; ``True`` where none has, nor one equal to it; else ``None``."""
    from scipy.optimize import linprog

    q = Z.shape[1]
    if q == 1:
        ways = [np.array([1.0]), np.array([-1.0])]
    else:
        centre = Z.mean(axis=0)
        scale = Z.std(axis=0)
        s = (Z - centre) / np.where(scale > 0, scale, 1.0)
        # c - d's <= 0 of the increments that move, c as large as it can be
        moving = np.unique(s[~still], axis=0)
        found = linprog(
            np.r_[np.zeros(q), -1.0],
            A_ub=np.column_stack([-moving, np.ones(len(moving))]),
            b_ub=np.zeros(len(moving)),
            bounds=[(-1.0, 1.0)] * q + [(None, None)],
            method="highs",
        )
        if found.status != 0:
            return None
        # (0 is always there; the mean of s is 0)
        ways = [found.x[:q] / np.where(scale > 0, scale, 1.0)]
        if not np.any(ways[0]) or -found.fun < 1e-8:
            return None
    distinct, of = np.unique(Z, axis=0, return_inverse=True)
    counts = np.bincount(of.reshape(-1), minlength=len(distinct))
    moves = np.bincount(of.reshape(-1), ~still, len(distinct)) > 0
    table = [[exactly(v) for v in row] for row in distinct.tolist()]
    equal = False
    for way in ways:
        d = [Fraction(float(v)) for v in way]
        level = [sum(a * b for a, b in zip(d, row)) for row in table]
        least = min(v for v, m in zip(level, moves) if m)
        mean = sum(
            (v * int(c) for v, c in zip(level, counts)), Fraction(0)
        ) / int(counts.sum())
        if mean < least:
            return False
        equal = equal or mean == least
    return None if equal or q > 1 else True


def gamma_covariance(
    likelihood: Gamma, g: Array, middle: Array, scale: Array
) -> "Array | None":
    """The covariance of a gamma fit's ``(alpha, beta, gamma)`` divided by
    ``(alpha, beta, 1)``, from exact second derivatives: ``g`` are the
    coefficients of the stresses as the fit scales them, ``middle`` the mean
    of those over the increments and ``scale`` what ``gamma`` is ``g`` over.
    """
    with np.errstate(all="ignore"):
        H, mean, K = likelihood.information(g)
        try:
            inner = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
    q = likelihood.q
    # log alpha is log K less the log of the clock's sum, and log beta is log
    # K, both but for a constant, and a part of its own with variance 1 / K
    J = np.zeros((2 + q, 1 + q))
    J[0, 0] = J[1, 0] = 1.0
    J[0, 1:] = -(mean + middle)
    J[2:, 1:] = np.diag(1.0 / np.asarray(scale, dtype=float))
    out = J @ inner @ J.T
    out[1, 1] += 1.0 / K
    if not (np.all(np.isfinite(out)) and np.all(np.diag(out) > 0)):
        return None
    return out
