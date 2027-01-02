r"""Proof that a fit with a limited share (``lfp=True``) or with zeros
(``zi=True``) is the maximum, over every parameter value there is.

With a share ``p`` that can ever fail the log-likelihood is not concave in
any coordinates known, so the planes of ``utils.maximum_proof`` do not
settle it alone. Three things do.

**1. Zeros split off** (:func:`split_zeros`). Where no unit is only known to
have failed by some age, and no window from the start has an end, a zero has
the likelihood ``f0``, any other unit seen from the start ``1 - f0`` times
its own without zeros, and one that entered late its own. So the best ``f0``
is the zeros' share of the units seen from the start, and the rest is the
fit without zeros.

**2. Exponential families, exact failures and running units**
(:data:`_NATURAL_PARAMETERS`; Normal, LogNormal, Gamma, Beta,
InverseGaussian, Exponential, Rayleigh). A running unit adds
``h(log p + log F(c))`` with ``h(v) = log(1 - e^v)``, which is concave and so
lies below its tangent at the fit. That leaves, above the log-likelihood
everywhere and equal to it at the fit,

.. math:: \sum \log f(x_i) - \sum w_j \log F(c_j), \quad \sum w_j \le r

for ``r`` failures. It is concave in the family's natural parameters, so
planes settle it, and there is one peak.

**3. The families of a position and a spread, any censoring** (:func:`_cover`).
In ``z = a + b y`` the failures alone, ``C(a, b)``, are concave, and the
log-likelihood is at most ``C``: what matters is where ``C`` reaches the
fit's log-likelihood, inside a polygon. It is cut into triangles. On each,
``C`` is below its tangent plane, ``log F(c)`` above the plane through its
values at the corners, and ``h`` falls and is below its tangent: a plane is
left, whose highest corner is a ceiling for every ``a``, ``b`` and ``p``. A
triangle whose ceiling is no higher than the fit (but for 2.5e-7) is done,
and any other is halved. Next to the fit (:func:`_around`) the
log-likelihood is concave in all three, which bounds on its second
derivative show, and planes finish it.

Zeros next to units found failed by some age are the mirror image: ``1 -
f0`` stands for ``p``, and the survival function for ``F``.

A ``Discretize`` of a family is that family on interval data
(:mod:`.count_rows`), once its zeros are split off.

What is not proven: late entry with a limited share, windows that end, both
options with units found failed by an age, and other families.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy import special

import surpyval.utils.boxed_numpy as anp
from surpyval.utils.linalg import finite_pinv
from surpyval.utils.maximum_proof import PROVEN_WITHIN, ceiling, inverse_root

from .concave import _FAMILIES as _CONCAVE
from .concave import (
    _NORMAL_NATURAL,
    Coordinates,
    coordinates,
    family_of,
    flat_of,
    prove_in,
)
from .count_rows import as_ranges, continuous_law

_Array = npt.NDArray

# -- the laws ----------------------------------------------------------------


class _Law(NamedTuple):
    """A standard density ``g`` whose log is concave, and its distribution
    function ``G``."""

    log_g: Callable[[_Array], _Array]
    #: The slope of ``log g``
    rho: Callable[[_Array], _Array]
    #: The least of minus the second derivative of ``log g`` between two
    #: points, and the most
    kappa: Callable[[_Array, _Array], "tuple[_Array, _Array]"]
    log_G: Callable[[_Array], _Array]
    #: ``g / G``, which falls
    hazard: Callable[[_Array], _Array]
    #: ``g / G - rho``, which rises; times ``g / G`` it is minus the second
    #: derivative of ``log G``
    excess: Callable[[_Array], _Array]
    #: The law of ``-z``, by its name
    mirror: str


def _ones(z: _Array) -> _Array:
    return np.ones_like(z)


def _logistic_kappa(low: _Array, high: _Array) -> "tuple[_Array, _Array]":
    a = 2.0 * special.expit(low) * special.expit(-low)
    b = 2.0 * special.expit(high) * special.expit(-high)
    across = (low < 0) & (high > 0)
    return np.minimum(a, b), np.where(across, 0.5, np.maximum(a, b))


def _sev_log_cdf(z: _Array) -> _Array:
    w = np.exp(z)
    small = w < 1e-5
    # (log(1 - e^-w) = log w - w / 2 + w^2 / 24, with z for log w)
    return np.where(
        small,
        z - w / 2.0 + w * w / 24.0,
        np.log(-np.expm1(-np.where(small, 1.0, w))),
    )


def _sev_hazard(z: _Array) -> _Array:
    w = np.minimum(np.exp(z), 700.0)
    small = w < 1e-5
    ratio = w / np.expm1(np.where(small, 1.0, w))
    return np.where(small, 1.0 - w / 2.0 + w * w / 12.0, ratio)


def _sev_excess(z: _Array) -> _Array:
    w = np.exp(z)
    series = w / 2.0 + w * w / 12.0
    return np.where(w < 1e-3, series, _sev_hazard(z) - 1.0 + w)


def _normal_log_pdf(z: _Array) -> _Array:
    return -0.5 * z * z - 0.5 * np.log(2.0 * np.pi)


def _normal_hazard(z: _Array) -> _Array:
    # Far out the two logs agree in most of their digits
    far = z < _FAR_OUT
    near = np.where(far, 0.0, z)
    ratio = np.exp(_normal_log_pdf(near) - special.log_ndtr(near))
    return np.where(far, _normal_excess(np.minimum(z, _FAR_OUT)) - z, ratio)


def _normal_excess(z: _Array) -> _Array:
    far = z <= _FAR_OUT
    t = -1.0 / np.where(far, z, _FAR_OUT)
    near = np.where(far, 0.0, z)
    ratio = np.exp(_normal_log_pdf(near) - special.log_ndtr(near))
    series = t - 2.0 * t**3 + 10.0 * t**5 - 74.0 * t**7
    return np.where(far, series, ratio + near)


#: Where the normal hazard is taken from its series
_FAR_OUT = -50.0


_LAWS: "dict[str, _Law]" = {
    "normal": _Law(
        _normal_log_pdf,
        lambda z: -z,
        lambda low, high: (_ones(low), _ones(high)),
        special.log_ndtr,
        _normal_hazard,
        _normal_excess,
        "normal",
    ),
    "logistic": _Law(
        lambda z: -np.abs(z) - 2.0 * np.log1p(np.exp(-np.abs(z))),
        lambda z: -np.tanh(0.5 * z),
        _logistic_kappa,
        special.log_expit,
        lambda z: special.expit(-z),
        special.expit,
        "logistic",
    ),
    "smallest": _Law(
        lambda z: z - np.exp(z),
        lambda z: -np.expm1(z),
        lambda low, high: (np.exp(low), np.exp(high)),
        _sev_log_cdf,
        _sev_hazard,
        _sev_excess,
        "largest",
    ),
    "largest": _Law(
        lambda z: -z - np.exp(-z),
        lambda z: np.expm1(-z),
        lambda low, high: (np.exp(-high), np.exp(-low)),
        lambda z: -np.exp(-z),
        lambda z: np.exp(-z),
        _ones,
        "smallest",
    ),
}


def _shape_on_log(alpha: float, beta: float) -> "tuple[float, float]":
    return -beta * float(np.log(alpha)), beta


def _shape_back(a: float, b: float) -> "tuple[float, float]":
    return float(np.exp(-a / b)), b


def _location_scale(mu: float, sigma: float) -> "tuple[float, float]":
    return -mu / sigma, 1.0 / sigma


def _location_back(a: float, b: float) -> "tuple[float, float]":
    return -a / b, 1.0 / b


def _rate(rate: float) -> "tuple[float, float]":
    return float(np.log(rate)), 1.0


def _rate_back(a: float, b: float) -> "tuple[float]":
    return (float(np.exp(a)),)


def _rayleigh(sigma: float) -> "tuple[float, float]":
    return -float(np.log(2.0 * sigma**2)), 2.0


def _rayleigh_back(a: float, b: float) -> "tuple[float]":
    return (float(np.exp(-0.5 * a) / np.sqrt(2.0)),)


#: By the class of the family: its law, whether ``y`` is the log of the age,
#: and the way from its parameters to ``z = a + b y`` and back.
_FAMILIES: "dict[str, tuple[str, bool, Callable, Callable]]" = {
    "Weibull_": ("smallest", True, _shape_on_log, _shape_back),
    "LogLogistic_": ("logistic", True, _shape_on_log, _shape_back),
    "LogNormal_": ("normal", True, _location_scale, _location_back),
    "Normal_": ("normal", False, _location_scale, _location_back),
    "Logistic_": ("logistic", False, _location_scale, _location_back),
    "Gumbel_": ("smallest", False, _location_scale, _location_back),
    "GumbelLEV_": ("largest", False, _location_scale, _location_back),
    # Weibulls with a known shape
    "Exponential_": ("smallest", True, _rate, _rate_back),
    "Rayleigh_": ("smallest", True, _rayleigh, _rayleigh_back),
}
#: The same, for the regressions' own modules.
POSITION_AND_SPREAD = _FAMILIES


#: The two under names that other proofs import
FAMILIES, LAWS = _FAMILIES, _LAWS


# -- the log-likelihood ------------------------------------------------------


def _odds(v: Any) -> Any:
    """``e^v / (1 - e^v)``, infinite where ``v`` is 0 (``-expm1(0.0)`` is
    ``-0.0``, and odds of minus infinity would pass for small ones)."""
    return np.exp(v) / np.abs(np.expm1(v))


def _log_rest(v: Any) -> Any:
    """``log(1 - e^v)``."""
    return np.log(-np.expm1(v))


class _Rows(NamedTuple):
    """The rows on the scale of ``z = a + b y``: the units that failed,
    whose terms are concave, and those that may never fail."""

    law: _Law
    mirror: _Law
    exact: _Array
    n_exact: _Array
    #: Failed by an age, and after one (which a mirror image has)
    by: _Array
    n_by: _Array
    after: _Array
    n_after: _Array
    low: _Array
    high: _Array
    n_between: _Array
    #: The running units
    never: _Array
    n_never: _Array
    #: The weight of those certain to have failed if they could (zeros)
    sure: float
    #: The directions in which ``(a, b)`` is free, as columns at right
    #: angles of length 1: both, or one where a parameter is held
    free: _Array

    @property
    def failed(self) -> float:
        """The weight of the units that failed."""
        parts = (self.n_exact, self.n_by, self.n_after, self.n_between)
        return float(sum(np.sum(n) for n in parts))

    @property
    def farthest(self) -> float:
        """The largest size of a ``y``."""
        parts = (self.exact, self.by, self.after, self.low, self.high)
        ends = [np.max(np.abs(v)) for v in (*parts, self.never) if v.size]
        return float(max(ends, default=0.0))

    @property
    def size(self) -> int:
        """The terms of the log-likelihood."""
        parts = (self.exact, self.by, self.after, self.low, self.never)
        return sum(v.size for v in parts)

    def log_cdf(self, t: _Array) -> _Array:
        """``log G(z)`` of the running units at each ``(a, b)`` of ``t``."""
        return self.law.log_G(t[:, :1] + t[:, 1:] * self.never)

    def between(
        self, low: _Array, high: _Array
    ) -> "tuple[_Array, _Array, _Array, _Array]":
        """``log(G(high) - G(low))``, and the densities at ``low`` and at
        ``high`` over that chance; and by how much more than one term each
        of them can be rounded, where the two ends are close together.

        All from the nearer tail, with ``r`` the chance beyond the farther
        end over that beyond the nearer one: a density is a hazard, which
        keeps its digits however far out, times ``1 / (1 - r)`` or ``r / (1
        - r)``. As the exponential of a difference of logs it does not: of
        ``z - e^z + e^z`` nothing is left of ``z`` beyond 37."""
        upper = low + high > 0
        law, mirror = self.law, self.mirror
        near = np.where(upper, mirror.log_G(-low), law.log_G(high))
        far = np.where(upper, mirror.log_G(-high), law.log_G(low))
        log_r = np.minimum(far - near, -1e-300)
        rest = -np.expm1(log_r)
        r = np.exp(log_r)
        at_low = np.where(upper, mirror.hazard(-low), law.hazard(low))
        at_high = np.where(upper, mirror.hazard(-high), law.hazard(high))
        # (the farther end's, 0 where nothing is left beyond it)
        beyond = np.where(upper, at_high, at_low)
        beyond = np.where(r > 0, beyond, 0.0) * r
        at_low = np.where(upper, at_low, beyond)
        at_high = np.where(upper, beyond, at_high)
        # (1 - r has the rounding of the two logs)
        logs = np.abs(near) + np.abs(np.where(r > 0, far, 0.0))
        care = 1.0 + logs * r / rest
        return near + np.log(rest), at_low / rest, at_high / rest, care

    def bend_between(
        self, low: _Array, high: _Array
    ) -> "tuple[_Array, _Array, _Array]":
        """Minus the second derivative of ``log(G(high) - G(low))`` as
        three weights, none below 0: of the square of ``d high - d low``, of
        ``d high`` and of ``d low``. With ``E`` the mean of ``rho`` over the
        interval, they are the product of the densities at its two ends
        given the interval, and each times how far ``rho`` there is from
        ``E``."""
        _, at_low, at_high, _ = self.between(low, high)
        mean = at_high - at_low
        return (
            at_high * at_low,
            at_high * np.maximum(mean - self.law.rho(high), 0.0),
            at_low * np.maximum(self.law.rho(low) - mean, 0.0),
        )

    def failures(self, t: _Array) -> "tuple[_Array, _Array]":
        """``C``, the log-likelihood of the units that failed as if every
        unit could, and its slopes, at each ``(a, b)`` of ``t``."""
        return self.failures_and_sizes(t)[:2]

    def failures_and_sizes(
        self, t: _Array
    ) -> "tuple[_Array, _Array, _Array, _Array]":
        """:meth:`failures`, and the sums of the sizes of the terms of each,
        by which their rounding goes."""
        a, b = t[:, :1], t[:, 1:]
        value: Any = np.zeros(len(t))
        slope = np.zeros((len(t), 2))
        size, slope_size = np.zeros(len(t)), np.zeros((len(t), 2))

        def add(y: _Array, terms: _Array, care: Any = 1.0) -> None:
            slope[:, 0] += np.sum(terms, axis=1)
            slope[:, 1] += terms @ y
            terms = np.abs(terms) * care
            slope_size[:, 0] += np.sum(terms, axis=1)
            slope_size[:, 1] += terms @ np.abs(y)

        if self.exact.size:
            z = a + b * self.exact
            count = float(np.sum(self.n_exact))
            terms, own = self.law.log_g(z), np.log(b[:, 0])
            value += count * own + terms @ self.n_exact
            size += count * np.abs(own) + np.abs(terms) @ self.n_exact
            add(self.exact, self.law.rho(z) * self.n_exact)
            slope[:, 1] += count / b[:, 0]
            slope_size[:, 1] += count / b[:, 0]
        if self.by.size:
            z = a + b * self.by
            terms = self.law.log_G(z)
            value += terms @ self.n_by
            size -= terms @ self.n_by
            add(self.by, self.law.hazard(z) * self.n_by)
        if self.after.size:
            z = -(a + b * self.after)
            terms = self.mirror.log_G(z)
            value += terms @ self.n_after
            size -= terms @ self.n_after
            add(self.after, -self.mirror.hazard(z) * self.n_after)
        if self.low.size:
            mass, at_low, at_high, care = self.between(
                a + b * self.low, a + b * self.high
            )
            value += mass @ self.n_between
            size += (care - mass) @ self.n_between
            add(self.high, at_high * self.n_between, care)
            add(self.low, -at_low * self.n_between, care)
        return value, slope, size, slope_size

    def best_share(
        self, log_cdf: _Array, failed: float, capped: bool = True
    ) -> _Array:
        """The log of the best share given ``log G`` of the running units,
        one row for each: where the sum of the odds of ``p G`` is
        ``failed`` (rounded so that it is not above it), or 0 where it is
        below that at ``p = 1``, for ``capped``."""
        rows = np.arange(len(log_cdf))
        if self.sure:
            # (a zero is as a running unit with G = 1)
            most: _Array = np.zeros(len(rows))
            weight: Any = self.sure
        else:
            top = np.argmax(log_cdf, axis=1)
            most, weight = log_cdf[rows, top], self.n_never[top]
        # All in units of the largest G, which can be 1e-300. The sum of
        # the odds is convex in p, so that Newton's steps from above fall to
        # the root and stay above it.
        G = np.exp(log_cdf - most[:, None])
        cap = np.exp(most) if capped else np.inf
        s = np.minimum(failed / (weight + failed), cap)
        s = s * np.ones(len(rows))
        for _ in range(60):
            part = s[:, None] * G
            odds = part / (1.0 - part)
            total = odds @ self.n_never
            rise = (odds * (1.0 + odds)) @ self.n_never
            if self.sure:
                sure = s / (1.0 - s)
                total = total + self.sure * sure
                rise = rise + self.sure * sure * (1.0 + sure)
            above = np.where(total > failed, (total - failed) / rise, 0.0)
            if not np.any(above > 1e-13):
                break
            s = s * (1.0 - np.minimum(above, 0.9))
        phi = np.log(s) - most
        if capped:
            phi = np.where(s >= cap, 0.0, np.minimum(phi, 0.0))
        over = np.maximum(self.odds_of(phi, log_cdf) - failed, 0.0) / failed
        return np.where(over > 0, phi - 1.001 * over - 1e-15, phi)

    def odds_of(self, phi: _Array, log_cdf: _Array) -> _Array:
        """The sum of the odds of the running units."""
        total = _odds(phi[:, None] + log_cdf) @ self.n_never
        return total + self.sure * _odds(phi) if self.sure else total

    def value(self, t: _Array, phi: _Array) -> _Array:
        """The log-likelihood at each ``(a, b)`` and log share."""
        rest = _log_rest(phi[:, None] + self.log_cdf(t)) @ self.n_never
        if self.sure:
            rest = rest + self.sure * _log_rest(phi)
        return self.failures(t)[0] + self.failed * phi + rest


def _outer(y: _Array, weight: _Array) -> _Array:
    """The sum of ``weight`` times ``(1, y) (1, y)'``."""
    first, second = float(np.sum(weight)), float(weight @ y)
    return np.array([[first, second], [second, float(weight @ (y * y))]])


def _information(rows: _Rows, t: _Array, phi: float) -> _Array:
    """Minus the second derivative of the log-likelihood in ``(a, b,
    phi)``."""
    law, mirror = rows.law, rows.mirror
    a, b = t
    out = np.zeros((3, 3))
    z = a + b * rows.exact
    out[:2, :2] += _outer(rows.exact, rows.n_exact * law.kappa(z, z)[0])
    out[1, 1] += float(np.sum(rows.n_exact)) / b**2
    if rows.low.size:
        across, at_high, at_low = rows.bend_between(
            a + b * rows.low, a + b * rows.high
        )
        n = rows.n_between
        out[:2, :2] += _outer(rows.high, n * at_high)
        out[:2, :2] += _outer(rows.low, n * at_low)
        out[1, 1] += float((n * across) @ (rows.high - rows.low) ** 2)
    z = a + b * rows.by
    out[:2, :2] += _outer(
        rows.by, rows.n_by * law.hazard(z) * law.excess(z)
    ) + _outer(
        rows.after,
        rows.n_after
        * mirror.hazard(-(a + b * rows.after))
        * mirror.excess(-(a + b * rows.after)),
    )
    z = a + b * rows.never
    hazard, odds = law.hazard(z), _odds(phi + law.log_G(z))
    n = rows.n_never * odds
    out[:2, :2] -= _outer(rows.never, n * hazard * law.excess(z))
    Q = np.stack([hazard, hazard * rows.never, np.ones_like(hazard)])
    out += (Q * (n * (1.0 + odds))) @ Q.T
    if rows.sure:
        odds_sure = float(_odds(np.float64(phi)))
        out[2, 2] += rows.sure * odds_sure * (1.0 + odds_sure)
    return out


def _in_free(rows: _Rows, H: _Array) -> _Array:
    """A second derivative in ``(a, b, phi)`` in the free directions and
    ``phi``."""
    d = rows.free.shape[1]
    W = np.zeros((3, d + 1))
    W[:2, :d], W[2, d] = rows.free, 1.0
    return W.T @ H @ W


def _slope(rows: _Rows, t: _Array, phi: float) -> _Array:
    """The slope of the log-likelihood in ``(a, b, phi)``."""
    z = t[0] + t[1] * rows.never
    odds = rows.n_never * _odds(phi + rows.law.log_G(z))
    pull = odds * rows.law.hazard(z)
    in_t = rows.failures(t[None])[1][0]
    in_phi = rows.failed - float(np.sum(odds))
    if rows.sure:
        in_phi -= rows.sure * float(_odds(np.float64(phi)))
    return np.array(
        [in_t[0] - np.sum(pull), in_t[1] - pull @ rows.never, in_phi]
    )


class _Peak(NamedTuple):
    """The top that a search reached, and what is known of it."""

    t: _Array
    phi: float
    value: float
    #: The slope in ``phi`` where the share is 1
    lift: float
    #: Minus the second derivative, in the free directions of ``(a, b)``,
    #: with ``phi`` at its best
    H: _Array


def _peak_at(rows: _Rows, t: _Array) -> "_Peak | None":
    phi = rows.best_share(rows.log_cdf(t[None]), rows.failed)
    value = float(rows.value(t[None], phi)[0])
    at = float(phi[0])
    H = _in_free(rows, _information(rows, t, at))
    lift = 0.0
    if at == 0.0:
        lift = max(float(_slope(rows, t, at)[2]), 0.0)
    if lift == 0.0:
        H = H - np.outer(H[:, -1], H[:, -1]) / H[-1, -1]
    if not (np.isfinite(value) and np.all(np.isfinite(H))):
        return None
    return _Peak(t, at, value, lift, H[:-1, :-1])


#: The most Newton steps taken from a fit to its peak
_STEPS = 30


def _climbed(rows: _Rows, t: _Array) -> "_Peak | None":
    """The peak that Newton's method leads to from ``t``."""
    peak = _peak_at(rows, t)
    for _ in range(_STEPS):
        if peak is None:
            return None
        root = inverse_root(peak.H)
        if root is None:
            return None
        g = rows.free.T @ _slope(rows, peak.t, peak.phi)[:2]
        step = root.T @ g
        if float(step @ step) < 1e-14:
            return peak
        for halved in range(30):
            to = peak.t + 0.5**halved * (rows.free @ root @ step)
            found = _peak_at(rows, to) if to[1] > 0 else None
            if found is not None and found.value >= peak.value - 1e-13 * abs(
                peak.value
            ):
                break
        else:
            return peak
        peak = found
        if float(step @ step) < 1e-10:
            return peak
    return peak


# -- next to the peak --------------------------------------------------------


class _Neighbourhood(NamedTuple):
    """The ``(a, b)`` around the fit where planes have settled that nothing
    is more than ``short_by`` higher: a parallelogram, the ``t`` with
    ``units (t - at)`` at most ``radius`` in size, each; and, where ``odds``
    is a number, those at which the running units' odds of having failed sum
    to at most that."""

    at: _Array
    units: _Array
    radius: float
    odds: float
    #: How far below the highest point of it the fit can be
    short_by: float

    def holds(self, rows: _Rows, corners: _Array, log_G: _Array) -> _Array:
        """Whether each triangle is inside one of the two, by its corners
        and the running units' ``log G`` at them (both are convex)."""
        off = np.abs((corners - self.at) @ self.units.T)
        inside = np.all(off <= self.radius, axis=(1, 2))
        if self.odds > 0:
            total = _odds(log_G) @ rows.n_never
            inside |= np.all(total <= self.odds, axis=1)
        return inside


#: The smallest eigenvalue, with a diagonal of 1, that is more than
#: rounding.
_DEFINITE = 1e-6


def _mean_rho(rows: _Rows, low: _Array, high: _Array) -> _Array:
    """The mean of ``rho`` over ``(low, high]``; nan where the interval
    closes."""
    _, at_low, at_high, _ = rows.between(low, high)
    return np.where(high > low, at_high - at_low, np.nan)


def _concave_on(
    rows: _Rows, peak: _Peak, R: _Array, radius: float, room: float
) -> "tuple[float, float] | None":
    """The range of ``phi`` on which the log-likelihood, less its slope in
    ``phi`` where the share is 1, is concave together with every ``t`` in
    the parallelogram ``peak.t + R u``, ``u`` at most ``radius`` in size, and
    which holds the best ``phi`` of each with ``room`` to spare; ``None``
    where that is not shown."""
    law, mirror = rows.law, rows.mirror
    a, b = peak.t
    e = R[1]
    wide = radius * float(np.sum(np.abs(e)))
    if wide >= 0.9 * b:
        return None
    b_most = b + wide
    d = R.shape[1]
    total = np.zeros((d + 1, d + 1))

    def units(y: _Array) -> _Array:
        return R[0][:, None] + e[:, None] * y

    def reach(y: _Array) -> "tuple[_Array, _Array]":
        z, off = a + b * y, radius * np.sum(np.abs(units(y)), axis=0)
        return z - off, z + off

    def add(y: _Array, weight: _Array) -> None:
        u = units(y)
        total[:d, :d] += (u * weight) @ u.T

    if rows.exact.size:
        add(rows.exact, rows.n_exact * law.kappa(*reach(rows.exact))[0])
        count = float(np.sum(rows.n_exact))
        total[:d, :d] += count / b_most**2 * np.outer(e, e)
    if rows.by.size:
        low, high = reach(rows.by)
        add(rows.by, rows.n_by * law.hazard(high) * law.excess(low))
    if rows.after.size:
        high, low = (-v for v in reach(rows.after))
        add(
            rows.after,
            rows.n_after * mirror.hazard(high) * mirror.excess(low),
        )
    if rows.low.size:
        low, low_to = reach(rows.low)
        high, high_to = reach(rows.high)
        # The densities at the ends are lowest where the interval is
        # widest, and the mean of rho falls as either end rises
        _, at_low, at_high, _ = rows.between(low, high_to)
        first_mean = _mean_rho(rows, low, high)
        last_mean = _mean_rho(rows, low_to, high_to)
        in_high = at_high * np.maximum(last_mean - law.rho(high), 0.0)
        in_low = at_low * np.maximum(law.rho(low_to) - first_mean, 0.0)
        n = rows.n_between
        add(rows.high, n * np.nan_to_num(in_high))
        add(rows.low, n * np.nan_to_num(in_low))
        across = n * at_high * at_low * (rows.high - rows.low) ** 2
        total[:d, :d] += float(np.sum(across)) * np.outer(e, e)

    low, high = reach(rows.never)
    least_G, most_G = law.log_G(low), law.log_G(high)
    failed = rows.failed - peak.lift
    if not failed > 0:
        return None
    first = float(rows.best_share(most_G[None], failed, capped=False)[0])
    last = float(rows.best_share(least_G[None], failed, capped=False)[0])
    first, last = first - room, last + room
    if not (np.isfinite(first) and np.isfinite(last)):
        return None
    if np.any(last + most_G > -1e-12) or (rows.sure and last > -1e-12):
        return None
    odds_least, odds_most = _odds(first + least_G), _odds(last + most_G)
    hazard_least, hazard_most = law.hazard(high), law.hazard(low)
    middle = 0.5 * (hazard_least + hazard_most)
    off = 0.5 * (hazard_most - hazard_least)
    u = units(rows.never)
    eps = np.clip(off * np.sqrt(np.sum(u * u, axis=0)), 1e-12, 0.9)
    bends = rows.n_never * odds_least * (1.0 + odds_least)
    Q = np.vstack([middle * u, np.ones_like(middle)])
    total += (Q * (bends * (1.0 - eps))) @ Q.T
    add(
        rows.never,
        -bends * (1.0 / eps - 1.0) * off**2
        - rows.n_never * odds_most * hazard_most * law.excess(high),
    )
    if rows.sure:
        odds_sure = float(_odds(np.float64(first)))
        total[d, d] += rows.sure * odds_sure * (1.0 + odds_sure)
    size = np.sqrt(np.diag(total))
    if not (np.all(np.isfinite(total)) and np.all(size > 0)):
        return None
    if np.linalg.eigvalsh(total / np.outer(size, size))[0] <= _DEFINITE:
        return None
    return first, last


def _box(rows: _Rows, peak: _Peak, R: _Array) -> "tuple[float, float] | None":
    """The size of a parallelogram around the peak on which the
    log-likelihood is concave, and the most that it is above the peak
    there."""
    whole = _in_free(rows, _information(rows, peak.t, peak.phi))
    S = inverse_root(whole)
    if S is None:
        return None
    # (the planes are taken within a thousandth of a standard error)
    room = 5e-3 / float(np.sqrt(whole[-1, -1]))
    inner, outer, radius = 0.0, np.inf, 0.1
    found = None
    for _ in range(14):
        got = _concave_on(rows, peak, R, radius, room)
        if got is None:
            outer = radius
        else:
            inner, found = radius, got
        if inner > 0 and outer / inner < 1.3:
            break
        if np.isinf(outer):
            radius = inner * 3.0
        else:
            radius = 0.5 * (inner + outer) if inner > 0 else outer / 4.0
    if found is None:
        return None
    first, last = found
    units = finite_pinv(R)

    # (w: how far along the free directions from the peak, and phi)
    def inside(w: _Array) -> bool:
        off = np.abs(units @ (rows.free @ w[:-1]))
        return bool(np.all(off <= inner) and first <= w[-1] <= last)

    def slope(w: _Array) -> _Array:
        g = _slope(rows, peak.t + rows.free @ w[:-1], float(w[-1]))
        return np.append(rows.free.T @ g[:2], g[2] - peak.lift)

    d = rows.free.shape[1]
    short = ceiling(slope, np.append(np.zeros(d), peak.phi), S, inside)
    return None if short is None else (inner, short)


def _around(rows: _Rows, peak: _Peak) -> "_Neighbourhood | None":
    """A neighbourhood of the peak in which nothing is higher than a proven
    amount above it.

    Where the best share is 1, the log-likelihood is that of the fit without
    a limited share, which is concave in ``(a, b)``: planes bound it for
    every ``(a, b)`` at once. The share is 1 wherever the odds sum to no more
    than the units that failed, and they are convex in ``(a, b)``."""
    values, axes = np.linalg.eigh(peak.H)
    if not values[0] > 0:
        return None
    # One standard error along each axis
    root = axes / np.sqrt(values)
    R = rows.free @ root
    units = finite_pinv(R)
    if peak.lift > 0:
        short = ceiling(
            lambda s: rows.free.T
            @ _slope(rows, peak.t + rows.free @ s, 0.0)[:2],
            np.zeros(len(values)),
            root,
            lambda s: bool(peak.t[1] + rows.free[1] @ s > 0),
        )
        if short is None or short > PROVEN_WITHIN:
            return None
        odds = rows.failed * (1.0 - 1e-12)
        # (next to a tie the share is below 1 not far from the peak)
        box = None
        if peak.lift < 0.5 * rows.failed:
            box = _box(rows, peak, R)
        if box is None or box[1] > PROVEN_WITHIN:
            return _Neighbourhood(peak.t, units, 0.0, odds, short)
        return _Neighbourhood(peak.t, units, box[0], odds, max(short, box[1]))
    box = _box(rows, peak, R)
    if box is None or box[1] > PROVEN_WITHIN:
        return None
    return _Neighbourhood(peak.t, units, box[0], 0.0, box[1])


# -- everywhere else ---------------------------------------------------------


def _ends_around(rows: _Rows, peak: _Peak) -> "_Array | None":
    """:func:`_corners_around` on a line of ``(a, b)``: its two ends."""
    along = rows.free[:, 0]
    ends = []
    for side in (-1.0, 1.0):
        to = side * along
        most = -peak.t[1] / to[1] if to[1] < 0 else np.inf
        s = min(1.0 / float(np.sqrt(peak.H[0, 0])), 0.5 * most)
        for _ in range(60):
            height, slope = rows.failures((peak.t + s * to)[None])
            if height[0] < peak.value:
                break
            s = min(4.0 * s, 0.5 * (s + most))
        falls = float(slope[0] @ to)
        if not falls < 0:
            return None
        # Where the tangent there is as high as the peak
        s = min(s + (float(height[0]) - peak.value) / -falls, most)
        # (a little further, for rounding, but not past b = 0)
        ends.append(peak.t + min(s * (1.0 + 1e-6), most) * to)
    out = np.array(ends)
    out[:, 1] = np.maximum(out[:, 1], 0.0)
    return out if np.all(np.isfinite(out)) else None


def _corners_around(rows: _Rows, peak: _Peak) -> "_Array | None":
    """The corners of a polygon that holds every ``(a, b)`` at which the
    units that failed are as likely as all of them are at the fit, or
    ``None`` where none is found.

    Those ``(a, b)`` are a convex set, on one side of the tangent plane of
    ``C`` taken anywhere, at the height of the fit. The planes are taken at
    points on its edge, seen from the middle of those found the time
    before and in units of their spread, as it can be very long and
    narrow."""
    if rows.free.shape[1] == 1:
        return _ends_around(rows, peak)
    values, axes = np.linalg.eigh(peak.H)
    centre, X = peak.t, axes / np.sqrt(values)
    count = 8
    for turn in range(_TURNS):
        angle = 2.0 * np.pi * (np.arange(count) + 0.5 * (turn % 2)) / count
        to = np.stack([np.cos(angle), np.sin(angle)], axis=1) @ X.T
        points = centre + _edge(rows, peak.value, centre, to)[:, None] * to
        if turn >= 2:
            corners = _between_planes(rows, peak.value, points, (centre, X))
            if corners is not None:
                return corners
        centre = points.mean(axis=0)
        off = points - centre
        spread, axes = np.linalg.eigh(2.0 * off.T @ off / count)
        if not spread[0] > 0:
            return None
        X = axes * np.sqrt(spread)
    return None


#: The most looks for a polygon
_TURNS = 10


def _edge(rows: _Rows, level: float, centre: _Array, to: _Array) -> _Array:
    """About how far it is from ``centre`` in each direction of ``to`` to
    where ``C`` falls to ``level``, or to ``b = 0`` before that."""
    falls = to[:, 1] < 0
    end = np.full(len(to), np.inf)
    end[falls] = -centre[1] / to[falls, 1]
    inner, outer = np.zeros(len(to)), np.full(len(to), np.inf)
    s = np.minimum(1.0, 0.5 * end)
    for _ in range(25):
        up = rows.failures(centre + s[:, None] * to)[0] >= level
        inner, outer = np.where(up, s, inner), np.where(up, outer, s)
        if np.all(outer - inner < 0.2 * outer):
            break
        s = np.where(
            np.isinf(outer),
            np.minimum(4.0 * s, 0.5 * (s + end)),
            0.5 * (inner + outer),
        )
    return np.where(np.isinf(outer), inner, outer)


def _between_planes(
    rows: _Rows,
    level: float,
    points: _Array,
    frame: "tuple[_Array, _Array]",
) -> "_Array | None":
    """The corners, in order, of the ``(a, b)`` at which none of the tangent
    planes of ``C`` at ``points`` is below ``level``, and ``b`` is at least
    0; ``None`` where they are not bounded. ``frame`` is a place and units
    in which they are of a size near 1."""
    centre, X = frame
    height, slope = rows.failures(points)
    # A u >= B, with t = centre + X u
    A = np.vstack([slope @ X, X[1]])
    B = np.append(
        level - height + np.sum(slope * (points - centre), axis=1),
        -centre[1],
    )
    size = np.linalg.norm(A, axis=1)
    A, B = A / size[:, None], B / size
    # The planes a little lower, for the rounding of the corners; b = 0 is
    # exact
    B[:-1] -= 1e-6 * (1.0 + np.abs(B[:-1]))
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return None
    facing = np.sort(np.arctan2(A[:, 1], A[:, 0]))
    gaps = np.diff(np.append(facing, facing[0] + 2.0 * np.pi))
    if np.max(gaps) >= np.pi - 1e-3:
        return None
    i, j = np.triu_indices(len(B), 1)
    det = A[i, 0] * A[j, 1] - A[i, 1] * A[j, 0]
    cross = np.abs(det) > 1e-9
    i, j, det = i[cross], j[cross], det[cross]
    corners = np.stack(
        [
            (B[i] * A[j, 1] - B[j] * A[i, 1]) / det,
            (A[i, 0] * B[j] - A[j, 0] * B[i]) / det,
        ],
        axis=1,
    )
    slack = 1e-9 * (1.0 + np.sum(np.abs(corners), axis=1))
    over = corners @ A.T - B
    # (a corner on b = 0 is on it but for rounding; any other is above it)
    over[(i == len(B) - 1) | (j == len(B) - 1), -1] = 0.0
    slack = np.broadcast_to(slack[:, None], over.shape).copy()
    slack[:, -1] = 0.0
    corners = corners[np.all(over >= -slack, axis=1)]
    if len(corners) < 3:
        return None
    middle = corners.mean(axis=0)
    off = corners - middle
    off = off[np.argsort(np.arctan2(off[:, 1], off[:, 0]))]
    out = centre + (middle + off) @ X.T
    out[:, 1] = np.maximum(out[:, 1], 0.0)
    return out


#: The most triangles times rows worked through, and the triangles taken
#: together. (A triangle and row takes about 0.1 microseconds.)
_WORK = 1_500_000
_LEAST_TRIANGLES = 1_500
_AT_ONCE = 200_000


class _Covered(NamedTuple):
    """What :func:`_cover` found: whether nothing outside the neighbourhood
    is higher than the fit by more than ``above``, or an ``(a, b)`` that
    is."""

    done: bool
    higher: "_Array | None" = None
    #: The most that a ceiling was above the fit, at most :data:`_ALLOWED`
    above: float = 0.0


#: How far above the fit a triangle's ceiling may be. Where hardly any of the
#: units that can fail have, the share and the scale trade off along a ridge
#: that is level to 1e-9: nothing there is worth telling from the fit, and
#: no ceiling can.
_ALLOWED = 0.25 * PROVEN_WITHIN


#: The most that the rounding of a sum can be, as a share of the sum of the
#: sizes of its terms
_ROUNDING = 1e-12


class _Ceilings(NamedTuple):
    """The ceilings of triangles, and what was chosen for each."""

    highest: _Array
    #: Its middle, and the log share there
    middle: _Array
    phi: _Array


def _near_share(
    rows: _Rows, log_cdf: _Array, start: _Array
) -> "tuple[_Array, _Array, _Array]":
    """:meth:`_Rows.best_share` from a ``start`` close to it, to less
    accuracy, with the odds of the running units there and what they fall
    short of the units that failed."""
    failed, n, sure = rows.failed, rows.n_never, rows.sure
    G, phi = np.exp(log_cdf), start
    for turn in range(3):
        part = np.exp(phi)[:, None] * G
        odds = part / (1.0 - part)
        total = odds @ n
        rise = total + (odds * odds) @ n
        if sure:
            own = _odds(phi)
            total, rise = total + sure * own, rise + sure * own * (1.0 + own)
        # Newton's method; the last step is from above, and past the root
        step = (total - failed) / (rise if turn < 2 else failed)
        if turn == 2:
            step = np.where(step > 0, 1.001 * step + 1e-15, 0.0)
        phi = np.minimum(phi - step, 0.0)
    part = np.exp(phi)[:, None] * G
    odds = part / (1.0 - part)
    left = failed - odds @ n
    if sure:
        left = left - sure * _odds(phi)
    bad = ~((left >= -1e-12 * failed) & (part.max(axis=1, initial=0.0) < 1.0))
    if np.any(bad):
        phi[bad] = rows.best_share(log_cdf[bad], failed)
        odds[bad] = _odds(phi[bad][:, None] + log_cdf[bad])
        left[bad] = failed - rows.odds_of(phi[bad], log_cdf[bad])
    return phi, odds, left


#: The groups that a kind of row is put into where a value near enough will
#: do (it places the proof's steps, and is no part of the proof).
_GROUPS = 24


def _coarse(rows: _Rows) -> _Rows:
    """The rows with those next to each other put together."""

    def grouped(y: _Array, n: _Array) -> "tuple[_Array, _Array]":
        if y.size <= _GROUPS:
            return y, n
        low, high = float(y[0]), float(y[-1])
        ends = sorted((low, high))
        width = (ends[1] - ends[0]) / _GROUPS
        place = np.minimum((y - ends[0]) // width, _GROUPS - 1).astype(int)
        weight = np.bincount(place, n, minlength=_GROUPS)
        some = weight > 0
        middle = np.bincount(place, n * y, minlength=_GROUPS)
        return middle[some] / weight[some], weight[some]

    exact, n_exact = grouped(rows.exact, rows.n_exact)
    by, n_by = grouped(rows.by, rows.n_by)
    after, n_after = grouped(rows.after, rows.n_after)
    never, n_never = grouped(rows.never, rows.n_never)
    return rows._replace(
        exact=exact,
        n_exact=n_exact,
        by=by,
        n_by=n_by,
        after=after,
        n_after=n_after,
        never=never,
        n_never=n_never,
    )


def _ceilings(
    rows: _Rows,
    corners: _Array,
    log_G: _Array,
    coarse: "_Rows | None" = None,
) -> _Ceilings:
    """The most that the log-likelihood can be on each triangle, at any
    share: from its ``corners`` and the running units' ``log G`` at them.

    ``C`` is below its tangent plane at the middle, ``log G`` above the
    plane through its values at the corners, and ``log(1 - e^v)``, which
    falls with ``v``, below its tangent."""
    failed = rows.failed
    c, u = corners.mean(axis=1), log_G.mean(axis=1)
    value, slope, size, slope_size = rows.failures_and_sizes(c)
    coarse = coarse or _coarse(rows)
    start = coarse.best_share(coarse.log_cdf(c), failed)
    # (left: the slope in phi that is left, at least 0, where phi is at
    # most 0)
    phi, odds, left = _near_share(rows, u, start)
    odds = odds * rows.n_never
    v = phi[:, None] + u
    rest = _log_rest(v) @ rows.n_never
    level = value + failed * phi + rest
    size = size - failed * phi - rest
    if rows.sure:
        level = level + rows.sure * _log_rest(phi)
        size = size - rows.sure * _log_rest(phi)
    off = corners - c[:, None]
    at_middle = np.sum(u * odds, axis=1)[:, None]
    at_corners = np.einsum("kij,kj->ki", log_G, odds)
    heights = (
        (level - left * phi)[:, None]
        + np.einsum("kij,kj->ki", off, slope)
        + at_middle
        - at_corners
    )
    # What the rounding of the sums can hide goes by the size of their terms
    sizes = (
        size[:, None]
        + np.einsum("kij,kj->ki", np.abs(off), slope_size)
        - at_middle
        - at_corners
    )
    # and by that of a and b y, whose sum z can have fewer digits than they
    most = np.max(np.abs(corners), axis=1)
    wide = most[:, 0] + most[:, 1] * rows.farthest
    heights += _ROUNDING * np.maximum(1.0, 1e-3 * wide)[:, None] * sizes
    highest = np.max(heights, axis=1)
    highest = np.where(left >= -1e-12 * failed, highest, np.inf)
    return _Ceilings(highest, c, phi)


def _cover(rows: _Rows, peak: _Peak, near: _Neighbourhood) -> _Covered:
    """Whether no ``(a, b)`` outside ``near`` has a higher log-likelihood
    than the peak, at any share."""
    polygon = _corners_around(rows, peak)
    if polygon is None:
        return _Covered(False)
    failed = rows.failed
    corner_G = rows.log_cdf(polygon)
    middle = np.broadcast_to(peak.t, polygon.shape)
    middle_G = np.broadcast_to(rows.log_cdf(peak.t[None]), corner_G.shape)
    if rows.free.shape[1] == 1:
        # (on a line, segments in the place of triangles)
        triangles = np.stack([middle, polygon], axis=1)
        log_G = np.stack([middle_G, corner_G], axis=1)
    else:
        triangles = np.stack([middle, polygon, np.roll(polygon, -1, 0)], 1)
        log_G = np.stack([middle_G, corner_G, np.roll(corner_G, -1, 0)], 1)
    batch = max(16, min(400, _AT_ONCE // max(rows.size, 1)))
    limit = max(_LEAST_TRIANGLES, _WORK // max(rows.size, 1))
    limit = min(limit, 20_000)
    if limit * rows.size > 3 * _WORK:
        return _Covered(False)
    coarse = _coarse(rows)
    # (the fit's own log-likelihood is a sum too)
    slack = _ROUNDING * float(
        rows.failures_and_sizes(peak.t[None])[2][0] - failed * peak.phi
    )
    seen, above = 0, 0.0
    while len(triangles):
        if seen > limit:
            return _Covered(False)
        T, G = triangles[-batch:], log_G[-batch:]
        triangles, log_G = triangles[:-batch], log_G[:-batch]
        out = ~near.holds(rows, T, G)
        T, G = T[out], G[out]
        if not len(T):
            continue
        seen += len(T)
        top = _ceilings(rows, T, G, coarse)
        over = top.highest - (peak.value - slack)
        left = ~(over <= _ALLOWED)
        above = max(above, float(np.max(over[~left], initial=0.0)))
        T, G, c, phi = (w[left] for w in (T, G, *top[1:]))
        if not len(T):
            continue
        # A member that is higher than the peak?
        there = coarse.value(c, phi)
        there = np.where(np.isnan(there), -np.inf, there)
        best = np.argsort(-there)[:3]
        there = rows.value(c[best], phi[best])
        there = np.where(np.isnan(there), -np.inf, there)
        k = int(np.argmax(there))
        if there[k] > peak.value + max(1e-8, 1e-10 * abs(peak.value)):
            return _Covered(False, c[best[k]])
        cut = _longest(coarse, T, c, phi)
        triangles, log_G = _halved(rows, (T, G, cut), (triangles, log_G))
    return _Covered(True, above=above)


def _longest(rows: _Rows, T: _Array, c: _Array, phi: _Array) -> _Array:
    """The edge of each triangle along which its ceiling gives the most
    away: by the second derivatives, each part's own size, at its middle."""
    a, b = c[:, :1], c[:, 1:]
    edges = np.roll(T, -1, axis=1) - T
    along_a, along_b = edges[:, :, 0], edges[:, :, 1]
    gives = float(np.sum(rows.n_exact)) / b**2 * along_b**2

    def add(y: _Array, weight: _Array) -> None:
        nonlocal gives
        gives = (
            gives
            + np.sum(weight, axis=1)[:, None] * along_a**2
            + 2.0 * (weight @ y)[:, None] * along_a * along_b
            + (weight @ (y * y))[:, None] * along_b**2
        )

    law, mirror = rows.law, rows.mirror
    if rows.exact.size:
        z = a + b * rows.exact
        add(rows.exact, law.kappa(z, z)[0] * rows.n_exact)
    if rows.low.size:
        across, at_high, at_low = rows.bend_between(
            a + b * rows.low, a + b * rows.high
        )
        add(rows.high, at_high * rows.n_between)
        add(rows.low, at_low * rows.n_between)
        wide = (rows.high - rows.low) ** 2 * rows.n_between
        gives = gives + (across @ wide)[:, None] * along_b**2
    if rows.by.size:
        z = a + b * rows.by
        add(rows.by, law.hazard(z) * law.excess(z) * rows.n_by)
    if rows.after.size:
        z = -(a + b * rows.after)
        add(rows.after, mirror.hazard(z) * mirror.excess(z) * rows.n_after)
    z = a + b * rows.never
    odds = _odds(phi[:, None] + law.log_G(z)) * rows.n_never
    add(rows.never, law.hazard(z) * law.excess(z) * odds)

    gives = np.where(np.isfinite(gives), gives, 1e300)
    return np.argmax(gives, axis=1)


def _halved(
    rows: _Rows, these: tuple, others: tuple
) -> "tuple[_Array, _Array]":
    """``others``, triangles with ``log G`` at their corners, and the halves
    of ``these``, each cut at the edge given with it."""
    T, G, i = these
    k = np.arange(len(T))
    second = (i + 1) % T.shape[1]
    middle = 0.5 * (T[k, i] + T[k, second])
    middle_G = rows.log_cdf(middle)
    halves = []
    for end in (i, second):
        t, g = T.copy(), G.copy()
        t[k, end], g[k, end] = middle, middle_G
        halves.append((t, g))
    return (
        np.concatenate([others[0], halves[0][0], halves[1][0]]),
        np.concatenate([others[1], halves[0][1], halves[1][1]]),
    )


# -- a fit -------------------------------------------------------------------

#: The families whose likelihood of exact failures seen up to an age is
#: concave in natural parameters (2. above)
_NATURAL_PARAMETERS: "dict[str, Coordinates]" = {
    "Normal_": _NORMAL_NATURAL,
    "LogNormal_": _NORMAL_NATURAL,
    **{
        name: _CONCAVE[name][0]
        for name in (
            "Gamma_",
            "Beta_",
            "InverseGaussian_",
            "Exponential_",
            "Rayleigh_",
        )
    },
}

#: The families whose log survival function is linear in the coordinate of
#: ``fitters.concave``
_LINEAR_HAZARD = ("Exponential_", "Rayleigh_")


class Split(NamedTuple):
    """The zeros of a fit and its other rows (:func:`split_zeros`)."""

    #: The weight of the units that failed at 0
    zeros: float
    #: The weight of the other units that were seen from the start
    others: float
    #: The rows that are not zeros
    rest: Any


def split_zeros(data: Any) -> "Split | None":
    """The rows of ``data`` (a ``SurpyvalData``) that failed at 0, and the
    others, where the likelihood of a fit with ``zi=True`` is the product of
    the two; ``None`` where it is not: where a unit is only known to have
    failed by some age, or a window that opens at 0 has an end (either
    holds the zeros), or no unit but the zeros was seen from the start.

    A unit that entered late, at ``tl``, was not a zero, and says nothing of
    their share.

    Examples
    --------
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     split_zeros,
    ... )
    >>> split = split_zeros(SurpyvalData([0, 0, 3, 5, 8], c=[0, 0, 0, 0, 1]))
    >>> split.zeros, split.others, len(split.rest)
    (2.0, 3.0, 3)
    >>> split_zeros(SurpyvalData([0, 3, 5], c=[0, 0, -1])) is None
    True
    """
    from_start = data.tl_unique <= 0
    if (
        data.x_l.size
        or np.any(data.x_il <= 0)
        or np.any(from_start & np.isfinite(data.tr_unique))
    ):
        return None
    zero = data.x_o == 0
    zeros = float(np.sum(data.n_o[zero]))
    rows = (data.n_o[~zero], data.n_r, data.n_i)
    late = float(np.sum(data.n_t_unique[~from_start]))
    others = float(sum(np.sum(n) for n in rows)) - late
    if not others > 1e-9 * (late + zeros):
        return None
    if not zeros:
        return Split(0.0, others, data)
    first = data.x if data.x.ndim == 1 else data.x[:, 0]
    keep = ~((np.asarray(data.c) == 0) & (first == 0))
    return Split(zeros, others, data[keep])


def zero_share(split: Split, f0: float) -> "tuple[float, float]":
    """The best share of zeros, and the most by which ``f0`` is short of
    its log-likelihood.

    Examples
    --------
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     Split,
    ...     zero_share,
    ... )
    >>> best, short = zero_share(Split(2.0, 6.0, None), 0.25)
    >>> best, short
    (0.25, 0.0)
    """
    best = split.zeros / (split.zeros + split.others)
    if f0 == best:
        return best, 0.0
    if split.zeros and not 0 < f0 < 1:
        return best, np.inf
    # (concave: below its tangent at f0)
    slope = (split.zeros / f0 if split.zeros else 0.0) - split.others / (
        1.0 - f0
    )
    return best, abs(slope * (best - f0))


def zeros_alone(data: Any) -> bool:
    """Whether the zeros of ``data`` are the only units seen from the start:
    a zero-inflated likelihood then has no maximum. A unit that entered
    late, at ``tl`` above 0, is counted given that it was past 0 then, and
    says nothing of the share ``f0`` that failed at 0: the zeros push it to
    1.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import SurpyvalData
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     zeros_alone,
    ... )
    >>> late = [-np.inf, -np.inf, 1, 1]
    >>> zeros_alone(SurpyvalData([0, 0, 3, 5], tl=late))
    True
    >>> zeros_alone(SurpyvalData([0, 0, 3, 5]))
    False
    """
    from_start = np.asarray(data.tl, dtype=float) <= 0
    first = data.x if data.x.ndim == 1 else data.x[:, 0]
    zero = (np.asarray(data.c) == 0) & (np.asarray(first) == 0)
    if not np.any(zero) or np.any(np.isfinite(np.asarray(data.tr)[zero])):
        return False
    return bool(np.any(~zero) and not np.any(from_start & ~zero))


class ShareProof(NamedTuple):
    """What :func:`prove_shares` found."""

    #: The family's parameters, the share that can fail and that of zeros
    params: _Array
    p: float
    f0: float
    #: The most that the log-likelihood there can be below the highest;
    #: ``None`` where that is not proven
    short_by: "float | None"
    #: Whether they are not those given
    moved: bool = False
    #: Whether they are none of these, but parameters that fit better than
    #: the ones given: a start for another search
    higher: bool = False


def _grouped(y: _Array, n: _Array) -> "tuple[_Array, _Array]":
    """Each value once, with its weight."""
    values, place = np.unique(y, return_inverse=True)
    return values, np.bincount(place, n, minlength=len(values)).astype(float)


def _place(family: str, data: Any) -> "tuple[float, float] | None":
    """The middle and the spread of the ages (or of their logs)."""
    ages = np.concatenate(
        [data.x_o, data.x_r, data.x_l, data.x_il, data.x_ir]
    ).astype(float)
    if _FAMILIES[family][1]:
        ages = np.log(ages[ages > 0])
    ages = ages[np.isfinite(ages)]
    if not ages.size:
        return None
    middle, spread = float(np.mean(ages)), float(np.std(ages))
    return (middle, spread) if spread > 0 else None


def _free_directions(
    family: str, place: "tuple[float, float]", held: "dict[int, float]"
) -> _Array:
    """The directions of ``(a, b)`` that are left with the parameters
    ``held`` (one of them, by its position) at their values."""
    if family in _LINEAR_HAZARD:
        return np.array([[1.0], [0.0]])
    if not held:
        return np.eye(2)
    # The position is the first of each family, the spread the second
    if 1 in held:
        return np.array([[1.0], [0.0]])
    at = held[0]
    if family in ("Weibull_", "LogLogistic_"):
        at = float(np.log(at))
    line = np.array([[-(at - place[0]) / place[1]], [1.0]])
    return line / np.linalg.norm(line)


def _rows_of(
    family: str,
    data: Any,
    place: "tuple[float, float]",
    zeros: bool,
    held: "dict[int, float] | None" = None,
) -> _Rows:
    """The rows of ``data``, without windows, on ``y`` in units of ``place``.
    With ``zeros`` they are the mirror image: those that may be zeros take
    the place of the running units."""
    law, logs = _FAMILIES[family][:2]
    middle, spread = place

    def on_y(x: _Array) -> _Array:
        with np.errstate(divide="ignore"):
            y = np.log(x) if logs else np.asarray(x, dtype=float)
        return (y - middle) / spread

    n = [np.asarray(v, float) for v in (data.n_o, data.n_r, data.n_l)]
    # (on the log of the ages an interval from 0 is a unit found failed)
    from_zero = data.x_il <= 0
    if not (zeros or logs):
        from_zero = np.zeros(data.x_il.size, bool)
    sure, exact, running = 0.0, data.x_o, data.x_r
    if zeros:
        zero = exact == 0
        sure = float(np.sum(n[0][zero]))
        exact, n[0] = exact[~zero], n[0][~zero]
        # (a unit running at 0 is one that is not a zero, and no more)
    by = np.concatenate([data.x_l, data.x_ir[from_zero]])
    n_by = np.concatenate([n[2], data.n_i[from_zero]])
    low, high = on_y(data.x_il[~from_zero]), on_y(data.x_ir[~from_zero])
    between = np.asarray(data.n_i[~from_zero], dtype=float)
    none = np.zeros(0)
    x, n_x = _grouped(on_y(exact), n[0])
    left, n_left = _grouped(on_y(by), n_by)
    right, n_right = _grouped(on_y(running), n[1])
    one, other = _LAWS[law], _LAWS[_LAWS[law].mirror]
    free = _free_directions(family, place, held or {})
    if not zeros:
        return _Rows(
            *(one, other, x, n_x, left, n_left, none, none),
            *(low, high, between, right, n_right, 0.0, free),
        )
    return _Rows(
        *(other, one, -x, n_x, -right, n_right, none, none),
        *(-high, -low, between, -left, n_left, sure),
        free * np.array([[-1.0], [1.0]]),
    )


def _by_triangles(
    family: str,
    data: Any,
    params: _Array,
    share: float,
    zeros: bool,
    held: "dict[int, float]",
) -> "tuple[_Array, float, float | None, bool, bool] | None":
    """The proof for a position and a spread: ``(parameters, share, short
    by, moved, higher)``, or ``None``."""
    place = _place(family, data)
    if place is None:
        return None
    rows = _rows_of(family, data, place, zeros, held)
    if not rows.failed > 0 or not (rows.never.size or rows.sure):
        return None
    if not np.all(np.isfinite(np.concatenate(rows[2:-2]))):
        return None
    middle, spread = place
    to, back = _FAMILIES[family][2:]
    a, b = to(*params)
    sign = -1.0 if zeros else 1.0
    t = np.array([sign * (a + b * middle), b * spread])

    def natural(t: _Array) -> _Array:
        b = t[1] / spread
        out = np.array(back(sign * t[0] - b * middle, b), dtype=float)
        for i, value in held.items():
            out[i] = value
        return out

    if not (np.all(np.isfinite(t)) and t[1] > 0 and share > 0):
        return None
    given = float(rows.value(t[None], np.array([np.log(share)]))[0])
    peak = _climbed(rows, t)
    if peak is None or not peak.value >= given - 1e-9 * abs(given):
        return None
    near = _around(rows, peak)
    if near is None:
        return None
    covered = _cover(rows, peak, near)
    if covered.higher is not None:
        phi = rows.best_share(rows.log_cdf(covered.higher[None]), rows.failed)
        found = natural(covered.higher)
        return found, float(np.exp(phi[0])), None, True, True
    if not covered.done:
        return None
    # (above the peak: within the neighbourhood, or outside it)
    top = max(near.short_by, covered.above)
    short = top + max(peak.value - given, 0.0)
    if short <= PROVEN_WITHIN:
        return params, share, short, False, False
    return natural(peak.t), float(np.exp(peak.phi)), top, True, False


#: More than the relative error of a sum of positive weights, of up to some
#: thousands of them
_ROOM_IN_THE_SUM = 1e-12


def _by_tangent(
    dist: Any,
    data: Any,
    params: _Array,
    share: float,
    held: "dict[int, float]",
    cov: Any,
) -> "float | None":
    """The most that a fit with a limited share of an exponential family, to
    exact failures and running units, can be short; ``None`` where it is
    not proven."""
    known = _NATURAL_PARAMETERS[family_of(dist)]
    if not set(held) <= set(known.held):
        return None
    flat = flat_of(len(params), [known.held[i](v) for i, v in held.items()])
    failed, running = float(np.sum(data.n_o)), np.asarray(data.n_r, float)
    log_cdf = np.asarray(dist.log_ff(data.x_r, *params), dtype=float)
    rows = _ONLY_RUNNING._replace(never=data.x_r, n_never=running)
    # A little below the best share, so that the exact sum of the weights as
    # computed is not above the failures' where the rounded one is not
    # ("Proofs: A Limited Share That Can Fail", after Theorem 6)
    aim = failed * (1.0 - _ROOM_IN_THE_SUM)
    phi = float(rows.best_share(log_cdf[None], aim)[0])
    odds = _odds(phi + log_cdf)
    weight = running * odds

    def negative(p: Any) -> Any:
        return anp.sum(weight * dist.log_ff(data.x_r, *p)) - anp.sum(
            data.n_o * dist.log_df(data.x_o, *p)
        )

    where = (known.to, known.back, known.positive)
    proven = prove_in(negative, where, flat, params, cov)
    if proven is None or not proven[0].holds or proven[0].moved:
        return None
    short = proven[0].short_by
    assert short is not None
    # The slope in the log of the share at its best, and at the fit's
    short += abs(failed - float(np.sum(weight))) * abs(phi)
    at = float(np.log(share))
    if at != phi:
        slope = failed - float(running @ _odds(at + log_cdf))
        short += abs(slope * (phi - at))
    return short if np.isfinite(short) else None


_NONE = np.zeros(0)
_ONLY_RUNNING = _Rows(
    *(_LAWS["normal"], _LAWS["normal"], *(9 * (_NONE,)), _NONE, _NONE, 0.0),
    np.eye(2),
)


def _zeros_with_linear_hazard(
    dist: Any, data: Any, params: _Array, f0: float
) -> "float | None":
    """The most that a zero-inflated Exponential or Rayleigh can be short:
    its log-likelihood is concave in the rate and ``log(1 - f0)``."""
    known = _CONCAVE[family_of(dist)][0]
    zero = data.x_o == 0
    from_zero = data.x_il <= 0
    x, n = data.x_o[~zero], data.n_o[~zero]
    by = np.concatenate([data.x_l, data.x_ir[from_zero]])
    n_by = np.concatenate([data.n_l, data.n_i[from_zero]])
    low, high = data.x_il[~from_zero], data.x_ir[~from_zero]
    between = data.n_i[~from_zero]
    zeros = float(np.sum(data.n_o[zero]))
    others = float(np.sum(n) + np.sum(data.n_r) + np.sum(between))

    def log_likelihood(p: Any, psi: Any) -> Any:
        total = others * psi + anp.sum(n * dist.log_df(x, p))
        total = total + anp.sum(data.n_r * dist.log_sf(data.x_r, p))
        if zeros:
            total = total + zeros * anp.log(-anp.expm1(psi))
        rest = dist.log_sf(by, p) + psi
        total = total + anp.sum(n_by * anp.log(-anp.expm1(rest)))
        early, late = dist.log_sf(low, p), dist.log_sf(high, p)
        inside = early + anp.log(-anp.expm1(late - early))
        return total + anp.sum(between * inside)

    psi = float(np.log1p(-f0))
    at = np.append(params, psi)
    lift = 0.0
    if f0 == 0:
        # The share cannot be below 0, where the likelihood may still rise
        if zeros:
            return None
        rest = np.asarray(dist.log_sf(by, *params), dtype=float)
        lift = max(others - float(n_by @ _odds(rest)), 0.0)

    def negative(v: Any) -> Any:
        return lift * v[1] - log_likelihood(v[0], v[1])

    where = (
        lambda v: anp.concatenate([known.to(v[:1]), v[1:]]),
        lambda t: anp.concatenate([known.back(t[:1]), t[1:]]),
        (0,),
    )
    proven = prove_in(negative, where, flat_of(2, []), at)
    if proven is None or not proven[0].holds or proven[0].moved:
        return None
    return proven[0].short_by


def _plain(
    dist: Any, data: Any, params: _Array, held: "dict[int, float]", cov: Any
) -> "tuple[_Array, float, bool] | None":
    """The proof of the fit without either option."""
    known = coordinates(dist, data, held)
    if known is None:
        # (or by the family's own ceiling)
        gap = None if held else dist._ceiling_above_fit(data, params, None)
        if gap is None or gap > PROVEN_WITHIN:
            return None
        return params, gap, False
    proven = prove_in(
        lambda p: dist._neg_ll_func(data, *p, 0.0, 0.0, 1.0),
        (known.to, known.back, known.positive),
        flat_of(len(params), [known.held[i](v) for i, v in held.items()]),
        params,
        cov,
    )
    if proven is None or not proven[0].holds:
        return None
    proof, values = proven
    assert proof.short_by is not None
    return np.asarray(values, dtype=float), proof.short_by, proof.moved


def _prove_limited(
    dist: Any,
    data: Any,
    params: _Array,
    share: float,
    held: "dict[int, float]",
    cov: Any,
) -> "tuple[_Array, float, float | None, bool, bool] | None":
    """The proof of a fit with a limited ``share``, without zeros."""
    behind = continuous_law(dist)
    if behind is not None:
        dist, data = behind, as_ranges(data)
    family = family_of(dist)
    if not data.x_r.size and not np.any(np.isfinite(data.tr_unique)):
        # Every unit failed: each term rises with the share
        plain = _plain(dist, data, params, held, cov) if share == 1 else None
        return None if plain is None else (plain[0], 1.0, *plain[1:], False)
    if data.n_t_unique.size and np.any(
        (data.tl_unique > dist.support[0]) | np.isfinite(data.tr_unique)
    ):
        return None
    if (
        family in _NATURAL_PARAMETERS
        and data.x_o.size
        and not (data.x_l.size or data.x_il.size)
    ):
        short = _by_tangent(dist, data, params, share, held, cov)
        if short is not None and short <= PROVEN_WITHIN:
            return params, share, short, False, False
    if family in _FAMILIES:
        return _by_triangles(family, data, params, share, False, held)
    return None


def prove_shares(
    dist: Any,
    data: Any,
    at: "tuple[npt.ArrayLike, float, float]",
    options: "tuple[bool, bool]",
    covariance: "npt.ArrayLike | None" = None,
    held: "dict[int, float] | None" = None,
    f0_held: bool = False,
) -> ShareProof:
    """The proof that a fit of ``dist`` to ``data`` with a limited share,
    zeros or both is the maximum, at any value of the parameters.

    Parameters
    ----------
    dist : ParametricFitter
        The distribution.
    data : SurpyvalData
        What it was fitted to.
    at : tuple
        The fit: the distribution's parameters, the share ``p`` that ever
        fails and the share ``f0`` that fails at 0.
    options : tuple
        Whether ``p`` and whether ``f0`` was estimated (``lfp``, ``zi``).
    covariance : array like, optional
        That of the distribution's parameters, near enough, where it is
        known: it places the points of a proof by planes.
    held : dict, optional
        The distribution's parameters that were not estimated, by position,
        with their values.
    f0_held : bool, optional
        Whether the share of zeros was not estimated but given.

    Returns
    -------
    ShareProof

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     prove_shares,
    ... )
    >>> data = surv.SurpyvalData([3, 5, 8, 9, 20], c=[0, 0, 0, 0, 1],
    ...                          n=[1, 2, 2, 1, 10])
    >>> proof = prove_shares(
    ...     surv.Weibull, data, ([7.3, 3.3], 0.38, 0.0), (True, False)
    ... )
    >>> proof.moved, proof.short_by < 1e-6
    (True, True)
    >>> [round(float(v), 3) for v in proof.params], round(proof.p, 4)
    ([7.077, 3.451], 0.375)
    """
    params = np.asarray(at[0], dtype=float)
    p, f0 = float(at[1]), float(at[2])
    lfp, zi = options
    held = held or {}
    nothing = ShareProof(params, p, f0, None)
    if len(held) >= len(params):
        return nothing
    with np.errstate(all="ignore"):
        split = split_zeros(data) if zi else Split(0.0, 0.0, data)
        if split is None:
            if lfp or f0_held or f0 >= 1 or _windowed(dist, data):
                return nothing
            return _prove_mirrored(dist, data, params, f0, held)
        best, short_f0 = f0, 0.0
        if zi and not f0_held:
            best, short_f0 = zero_share(split, f0)
        if short_f0 > 0.5 * PROVEN_WITHIN:
            short_f0, f0_to = 0.0, best
        else:
            f0_to = f0
        if lfp:
            share = min((p - f0) / (1.0 - f0), 1.0)
            if not 0 < share:
                return nothing
            found = _prove_limited(
                dist, split.rest, params, share, held, covariance
            )
        else:
            plain = _plain(dist, split.rest, params, held, covariance)
            found = (
                None if plain is None else (plain[0], 1.0, *plain[1:], False)
            )
            share = 1.0
        if found is None:
            return nothing
        params_to, share_to, short, moved, higher = found
        if not higher and (short is None or short + short_f0 > PROVEN_WITHIN):
            return nothing
        if moved or f0_to != f0:
            whole = 1.0 if share_to == 1 else f0_to + (1.0 - f0_to) * share_to
            moved = True
        else:
            whole = p
        return ShareProof(
            np.asarray(params_to, dtype=float),
            whole if lfp else 1.0,
            f0_to,
            None if short is None or higher else short + short_f0,
            moved,
            higher,
        )


def by_tangents(
    dist: Any, data: Any, params: npt.ArrayLike, share: float
) -> bool:
    """Whether a fit with a limited ``share``, and no other option, is shown
    to be the maximum by the tangents of an exponential family (Theorem 6 of
    "Proofs: A Limited Share That Can Fail"), and not by triangles.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric.fitters.share_proof import (
    ...     by_tangents,
    ... )
    >>> data = {"x": [3, 5, 8, 9, 20], "c": [0, 0, 0, 0, 1]}
    >>> model = surv.LogNormal.fit(**data, lfp=True)
    >>> by_tangents(model.dist, model.surv_data, model.params, model.lfp_p)
    True
    """
    exact_and_running = data.x_o.size and data.x_r.size
    if (
        family_of(dist) not in _NATURAL_PARAMETERS
        or not exact_and_running
        or data.x_l.size
        or data.x_il.size
        or _windowed(dist, data)
    ):
        return False
    with np.errstate(all="ignore"):
        at = np.asarray(params, dtype=float)
        short = _by_tangent(dist, data, at, float(share), {}, None)
    return short is not None and short <= PROVEN_WITHIN


def _windowed(dist: Any, data: Any) -> bool:
    """Whether a window opens after the start, or has an end."""
    low = dist.support[0]
    return bool(
        np.any(data.tl_unique > low) or np.any(np.isfinite(data.tr_unique))
    )


def _prove_mirrored(
    dist: Any,
    data: Any,
    params: _Array,
    f0: float,
    held: "dict[int, float]",
) -> ShareProof:
    """The proof of a fit with zeros and units found failed by some age,
    without windows."""
    nothing = ShareProof(params, 1.0, f0, None)
    behind = continuous_law(dist)
    if behind is not None:
        if np.any(data.x_o == 1):
            # (a count of 1 is not a zero; its range would be read as one)
            return nothing
        x = np.asarray(data.x, dtype=float)
        zero = (x if x.ndim == 1 else x[:, 0]) == 0
        dist, data = behind, as_ranges(data, zero & (np.asarray(data.c) == 0))
    family = family_of(dist)
    if family in _LINEAR_HAZARD:
        short = _zeros_with_linear_hazard(dist, data, params, f0)
        if short is None or short > PROVEN_WITHIN:
            return nothing
        return nothing._replace(short_by=short)
    if family not in _FAMILIES:
        return nothing
    found = _by_triangles(family, data, params, 1.0 - f0, True, held)
    if found is None:
        return nothing
    params_to, share, short, moved, higher = found
    if not moved:
        return nothing._replace(short_by=short)
    return ShareProof(params_to, 1.0, 1.0 - share, short, moved, higher)
