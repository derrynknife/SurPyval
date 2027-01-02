"""The four laws of ``z`` behind the families of a place and a spread, and the
log-likelihood of units seen through windows with its slopes, to known digits:
what :mod:`~surpyval.univariate.parametric.fitters.windowed_proof` puts
together.

A unit's share is the probability of its range over that of its window (its
density over it, for a failure at a known age). Both can be as small as
``e^-1e8`` far out, and their difference next to nothing. So a share is told
from the end of the window nearer to the mode, by the cumulative hazard from
there, and a window that holds the mode by its probability. Each comes with a
bound on its rounding, in units of the last digit (:class:`Shares`).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, expit, log_expit, log_ndtr

Array = npt.NDArray

_ROOT2 = float(np.sqrt(2.0))
_LOG_ROOT_2PI = 0.5 * float(np.log(2.0 * np.pi))
_LOG_ROOT_HALF_PI = 0.5 * float(np.log(np.pi / 2.0))
#: Gauss-Legendre points and weights on (0, 1). For the densities here, on a
#: stretch of ``z`` no longer than 1 that holds the mode, they are exact to
#: the last digits.
_AT, _WEIGHT = np.polynomial.legendre.leggauss(12)
_AT, _WEIGHT = (_AT + 1.0) / 2.0, _WEIGHT / 2.0
#: The largest exponent that is worked with: ``e^-700`` is 0 beside 1.
_FAR = 700.0


def log1mexp(d: Array) -> Array:
    """``log(1 - exp(-d))`` for ``d`` at or above 0."""
    return np.where(d < 0.7, np.log(-np.expm1(-d)), np.log1p(-np.exp(-d)))


class Law:
    """A law of ``z`` with its mode at 0 and a log density that is concave:
    ``g`` its density, ``G`` its distribution function, ``S = 1 - G``.

    ``hazard`` and ``drop`` are only asked at ``z`` at or above 0, and
    ``drop(z, d)`` is ``log S(z) - log S(z + d)``."""

    name = ""
    #: ``g(0) / S(0)``, no higher; the least of the hazard above the mode
    least_hazard = 0.0
    #: ``g(0) / min(g(-1), g(1))``, no lower
    within_one = 0.0
    #: whether the hazard is at most 1 above the mode
    bounded_hazard = False
    #: where the size of the slope of ``g`` falls outwards from
    outwards = 1.32

    def log_density(self, z: Array) -> Array:
        raise NotImplementedError

    def log_above(self, z: Array) -> Array:
        raise NotImplementedError

    def slope(self, z: Array) -> Array:
        """The slope of the log density."""
        raise NotImplementedError

    def hazard(self, z: Array) -> Array:
        raise NotImplementedError

    def drop(self, z: Array, d: Array) -> Array:
        raise NotImplementedError

    def rise(self, z: Array, d: Array) -> Array:
        """How much the log density is higher at ``z - d``, at or above 0,
        than at ``z``."""
        return self.log_density(z - d) - self.log_density(z)

    # Bounds over ``low <= z <= high``, for the ceilings
    def curvature(self, low: Array, high: Array) -> Array:
        """The most that minus the second derivative of the log density is."""
        raise NotImplementedError

    def curvature_change(self, low: Array, high: Array) -> Array:
        """The most that the slope of that is, in size."""
        raise NotImplementedError

    def slope_size(self, low: Array, high: Array) -> Array:
        """The most that the slope of the log density is, in size."""
        raise NotImplementedError

    def mean_curvature(self, low: Array) -> Array:
        """The most that the mean of the curvature is, under the law cut to
        a window that starts at ``low`` or before."""
        raise NotImplementedError

    def bend_above(self, z: Array) -> Array:
        """The most of ``-(log S)''`` up to ``z``."""
        raise NotImplementedError

    def bend_below(self, z: Array) -> Array:
        """The most of ``-(log G)''`` from ``z`` on."""
        raise NotImplementedError


class Normal(Law):
    name = "normal"
    least_hazard = 0.797884
    within_one = 1.648722
    outwards = 1.0

    def log_density(self, z: Array) -> Array:
        return -0.5 * z * z - _LOG_ROOT_2PI

    def log_above(self, z: Array) -> Array:
        return log_ndtr(-z)

    def slope(self, z: Array) -> Array:
        return -z

    def hazard(self, z: Array) -> Array:
        return np.exp(-_LOG_ROOT_HALF_PI) / erfcx(z / _ROOT2)

    def drop(self, z: Array, d: Array) -> Array:
        end = np.where(np.isinf(d), 0.0, d)
        out = end * (z + end / 2.0)
        out = out - np.log(erfcx((z + end) / _ROOT2) / erfcx(z / _ROOT2))
        return np.where(np.isinf(d), np.inf, np.maximum(out, 0.0))

    def rise(self, z: Array, d: Array) -> Array:
        return d * (z - d / 2.0)

    def curvature(self, low: Array, high: Array) -> Array:
        return np.ones_like(low)

    def curvature_change(self, low: Array, high: Array) -> Array:
        return np.zeros_like(low)

    def slope_size(self, low: Array, high: Array) -> Array:
        return np.maximum(np.abs(low), np.abs(high))

    def mean_curvature(self, low: Array) -> Array:
        return np.ones_like(low)

    def bend_above(self, z: Array) -> Array:
        return np.ones_like(z)

    bend_below = bend_above


class Logistic(Law):
    name = "logistic"
    least_hazard = 0.5
    within_one = 1.271541
    bounded_hazard = True

    def log_density(self, z: Array) -> Array:
        return log_expit(z) + log_expit(-z)

    def log_above(self, z: Array) -> Array:
        return log_expit(-z)

    def slope(self, z: Array) -> Array:
        return -np.tanh(z / 2.0)

    def hazard(self, z: Array) -> Array:
        return expit(z)

    def drop(self, z: Array, d: Array) -> Array:
        # (the share of the failures there are left, times those of d)
        return np.where(
            d < 1.0,
            np.log1p(expit(z) * np.expm1(np.minimum(d, 1.0))),
            d + np.log1p(np.exp(-z - d)) - np.log1p(np.exp(-z)),
        )

    def curvature(self, low: Array, high: Array) -> Array:
        return np.full_like(low, 0.5)

    def curvature_change(self, low: Array, high: Array) -> Array:
        # (2 G S (1 - 2 G) is at most 1 / (3 sqrt(3)))
        return np.full_like(low, 0.19246)

    def slope_size(self, low: Array, high: Array) -> Array:
        return np.ones_like(low)

    def mean_curvature(self, low: Array) -> Array:
        return np.full_like(low, 0.5)

    def bend_above(self, z: Array) -> Array:
        return np.full_like(z, 0.25)

    bend_below = bend_above


class Smallest(Law):
    """The law of the smallest value (Gumbel): with ``w = e^z``, ``S = e^-w``
    and ``g = w e^-w``."""

    name = "smallest"
    least_hazard = 1.0
    within_one = 2.051098

    def _w(self, z: Array) -> Array:
        return np.exp(np.minimum(z, _FAR))

    def log_density(self, z: Array) -> Array:
        return z - self._w(z)

    def log_above(self, z: Array) -> Array:
        return -self._w(z)

    def slope(self, z: Array) -> Array:
        return -np.expm1(np.minimum(z, _FAR))

    def hazard(self, z: Array) -> Array:
        return self._w(z)

    def drop(self, z: Array, d: Array) -> Array:
        return np.where(
            d == 0, 0.0, self._w(z) * np.expm1(np.minimum(d, _FAR))
        )

    def rise(self, z: Array, d: Array) -> Array:
        return self._w(z) * -np.expm1(-d) - d

    def curvature(self, low: Array, high: Array) -> Array:
        return np.exp(high)

    curvature_change = curvature

    def slope_size(self, low: Array, high: Array) -> Array:
        return np.maximum(1.0, np.exp(high) - 1.0)

    def mean_curvature(self, low: Array) -> Array:
        return np.exp(low) + 1.0

    def bend_above(self, z: Array) -> Array:
        return np.exp(z)

    def bend_below(self, z: Array) -> Array:
        return np.full_like(z, 0.5)


def _short_of_one(u: Array) -> Array:
    """``log((1 - e^-u) / u)``, 0 at 0."""
    small = u < 1e-2
    v = np.where(small, 1.0, u)
    # (the next term of the series is below 1e-17)
    series = u * (-0.5 + u / 24.0 - u**3 / 2880.0)
    return np.where(small, series, np.log(-np.expm1(-v) / v))


class Largest(Law):
    """The mirror image of :class:`Smallest`: with ``u = e^-z``, ``G = e^-u``
    and ``g = u e^-u``."""

    name = "largest"
    least_hazard = 0.581976
    within_one = 2.051098
    bounded_hazard = True

    def _u(self, z: Array) -> Array:
        return np.exp(np.minimum(-z, _FAR))

    def log_density(self, z: Array) -> Array:
        return -z - self._u(z)

    def log_above(self, z: Array) -> Array:
        return -np.maximum(z, -_FAR) + _short_of_one(self._u(z))

    def slope(self, z: Array) -> Array:
        return np.expm1(np.minimum(-z, _FAR))

    def hazard(self, z: Array) -> Array:
        u = self._u(z)
        return np.where(u < 1e-300, 1.0, u / np.expm1(np.maximum(u, 1e-300)))

    def drop(self, z: Array, d: Array) -> Array:
        end = np.where(np.isinf(d), 0.0, d)
        out = end + _short_of_one(self._u(z))
        out = out - _short_of_one(self._u(z + end))
        return np.where(np.isinf(d), np.inf, np.maximum(out, 0.0))


NORMAL, LOGISTIC, SMALLEST, LARGEST = (
    Normal(),
    Logistic(),
    Smallest(),
    Largest(),
)
LAWS = {law.name: law for law in (NORMAL, LOGISTIC, SMALLEST, LARGEST)}
#: The law of ``-z`` for each
MIRROR = {
    "normal": NORMAL,
    "logistic": LOGISTIC,
    "smallest": LARGEST,
    "largest": SMALLEST,
}


class Units(NamedTuple):
    """Rows of units on a scale on which every finite age is from 0 to 1, the
    first and the last among them.

    Each of the ``n`` units of a row failed from ``p`` to ``q``, inside its
    window from ``l`` to ``r``, or at ``p`` where it is ``exact``. ``late``,
    ``across``, ``early`` and ``window`` are the lengths from ``l`` to ``p``,
    ``p`` to ``q``, ``q`` to ``r`` and ``l`` to ``r``, from the ages
    themselves: two that are close keep few digits of their difference on
    this scale."""

    p: Array
    q: Array
    l: Array  # noqa: E741
    r: Array
    n: Array
    exact: Array
    late: Array
    across: Array
    early: Array
    window: Array

    def mirrored(self) -> "Units":
        """The same with every age ``y`` at ``1 - y``."""
        return Units(
            1.0 - self.q,
            1.0 - self.p,
            1.0 - self.r,
            1.0 - self.l,
            self.n,
            self.exact,
            self.early,
            self.across,
            self.late,
            self.window,
        )


class Shares(NamedTuple):
    """The log of each unit's share at each member, a line a member, with its
    slopes in ``a`` and ``b``, and what the three can be off by, in units of
    the last digit."""

    value: Array
    in_a: Array
    in_b: Array
    off: Array
    slope_off: Array


def _from_near_end(
    law: Law,
    log_a: Array,
    z: "tuple[Array, Array, Array, Array]",
    t: "tuple[Array, Array, Array]",
    exact: Array,
) -> "tuple[Array, tuple[Array, ...], Array]":
    """The logs of the shares where the window is above the mode, how they
    change with ``z`` at ``p, q, l, r``, and how many times over the last
    digits count. ``t`` holds ``late``, ``across`` and ``window`` in ``z``."""
    zp, zq, zl, zr = z
    late, across, window = t
    ended = np.isfinite(window)
    whole = law.drop(zl, window)
    more = np.where(ended, 1.0 / np.expm1(np.minimum(whole, _FAR)), 0.0)
    lost = law.drop(zl, late)
    at_l, at_p = law.hazard(zl), law.hazard(zp)
    value = -lost - np.where(ended, log1mexp(whole), 0.0)
    in_l = at_l * (1.0 + more)
    in_r = np.where(ended, -law.hazard(np.where(ended, zr, 0.0)) * more, 0.0)
    # (the range, and the rest of the window beyond it)
    running = np.isinf(across)
    inside = law.drop(zp, across)
    part = np.where(running, 0.0, 1.0 / np.expm1(np.minimum(inside, _FAR)))
    value = value + np.where(
        exact, log_a + np.log(at_p), np.where(running, 0.0, log1mexp(inside))
    )
    in_p = np.where(exact, law.slope(zp), -at_p * (1.0 + part))
    in_q = np.where(
        exact | running, 0.0, law.hazard(np.where(running, 0.0, zq)) * part
    )
    digits = 1.0 + 1.0 / np.minimum(np.where(ended, whole, 1.0), 1.0)
    digits += 1.0 / np.minimum(np.where(exact | running, 1.0, inside), 1.0)
    return value, (in_p, in_q, in_l, in_r), digits


def _log_mass(
    law: Law, mirror: Law, u: Array, v: Array, t: Array
) -> "tuple[Array, Array, Array, Array]":
    """The log of the probability from ``u`` to ``v``, ``t`` further on, how
    it changes with ``u`` and with ``v``, and its digits."""
    out, in_u, in_v = np.zeros_like(u), np.zeros_like(u), np.zeros_like(u)
    digits = np.ones_like(u)
    above, below = u >= 0, v <= 0
    for side, own, near, far, first, second, sign in (
        (above, law, u, v, in_u, in_v, 1.0),
        (below & ~above, mirror, -v, -u, in_v, in_u, -1.0),
    ):
        if not side.any():
            continue
        z, d = near[side], t[side]
        ended = np.isfinite(d)
        drop = own.drop(z, d)
        part = np.where(ended, 1.0 / np.expm1(np.minimum(drop, _FAR)), 0.0)
        out[side] = own.log_above(z) + np.where(ended, log1mexp(drop), 0.0)
        first[side] = -sign * own.hazard(z) * (1.0 + part)
        end = np.where(ended, far[side], 0.0)
        second[side] = sign * np.where(ended, own.hazard(end) * part, 0.0)
        digits[side] += 1.0 / np.minimum(np.where(ended, drop, 1.0), 1.0)
    about = ~(above | below)
    if about.any():
        zu, zv, d = u[about], v[about], t[about]
        mass = 1.0 - np.exp(mirror.log_above(-zu)) - np.exp(law.log_above(zv))
        short = d < 1.0
        if short.any():
            at = zu[short, None] + d[short, None] * _AT
            mass[short] = d[short] * (np.exp(law.log_density(at)) @ _WEIGHT)
        out[about] = np.log(mass)
        for z, into, sign in ((zu, in_u, -1.0), (zv, in_v, 1.0)):
            ends = np.isfinite(z)
            density = np.exp(law.log_density(np.where(ends, z, 0.0)))
            into[about] = sign * np.where(ends, density, 0.0) / mass
        digits[about] += 1.0 / np.minimum(mass, 1.0)
    return out, in_u, in_v, digits


def shares(law: Law, units: Units, a: Array, b: Array) -> Shares:
    """The shares of ``units`` at each of the members ``z = a y + b``, ``y``
    the scaled age."""
    mirror = MIRROR[law.name]
    a, b = a[:, None], b[:, None]
    size = (a.shape[0], units.p.size)

    def spread(v: Array) -> Array:
        return np.broadcast_to(v, size).ravel()

    A, exact = spread(a), spread(units.exact)
    zp, zq, zl, zr = (spread(a * v + b) for v in units[:4])
    late, across, early, window = (spread(a * v) for v in units[6:])
    log_a = np.log(A)
    value = np.empty(A.size)
    slopes = [np.empty(A.size) for _ in range(4)]
    digits = np.empty(A.size)
    above, below = zl >= 0, zr <= 0
    if above.any():
        value[above], c, digits[above] = _from_near_end(
            law,
            log_a[above],
            (zp[above], zq[above], zl[above], zr[above]),
            (late[above], across[above], window[above]),
            exact[above],
        )
        for into, v in zip(slopes, c):
            into[above] = v
    if below.any():
        value[below], c, digits[below] = _from_near_end(
            mirror,
            log_a[below],
            (-zq[below], -zp[below], -zr[below], -zl[below]),
            (early[below], across[below], window[below]),
            exact[below],
        )
        for into, v in zip(slopes, (c[1], c[0], c[3], c[2])):
            into[below] = -v
    about = ~(above | below)
    if about.any():
        whole, in_l, in_r, off = _log_mass(
            law, mirror, zl[about], zr[about], window[about]
        )
        e, z = exact[about], zp[about]
        part, in_p, in_q, more = _log_mass(
            law, mirror, z, zq[about], np.where(e, 1.0, across[about])
        )
        at = np.where(e, z, 0.0)
        part = np.where(e, log_a[about] + law.log_density(at), part)
        value[about] = part - whole
        slopes[0][about] = np.where(e, law.slope(at), in_p)
        slopes[1][about] = np.where(e, 0.0, in_q)
        slopes[2][about], slopes[3][about] = -in_l, -in_r
        digits[about] = off + np.where(e, 1.0, more)
    # Each end's slope, and those in a and b
    ends = [
        np.where(np.isfinite(v), np.clip(v, 0.0, 1.0), 0.0) for v in units[:4]
    ]
    in_ends = [np.reshape(v, size) for v in slopes]
    in_a = sum(v * y for v, y in zip(in_ends, ends))
    in_a = in_a + np.where(units.exact, 1.0 / a, 0.0)
    in_b = np.sum(in_ends, axis=0)
    total = sum(np.abs(v) for v in in_ends)
    digits = np.reshape(digits, size)
    value = np.reshape(value, size)
    # The ends of a row are off together, by what ``z`` is at the nearest;
    # about the mode each by its own too
    off = digits + np.abs(value) + np.abs(in_b) * (np.abs(b) + a)
    off = off + np.where(np.reshape(about, size), total * a, 0.0)
    # (a slope is the exponential of what its own digits are of, and moves
    # with ``z`` by no more than the curvature)
    size_of = np.abs(np.log(np.maximum(total, 1e-300)))
    extreme = law.name in ("smallest", "largest")
    moves = (np.abs(b) + a) * (1.0 + total if extreme else 1.0)
    moves = moves + np.where(units.exact, 1.0 / a, 0.0)
    return Shares(value, in_a, in_b, off, total * (digits + size_of) + moves)
