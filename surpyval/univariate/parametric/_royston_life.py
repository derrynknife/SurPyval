r"""The mean residual life of a Royston-Parmar spline by rules whose places
are the same for every member of the family.

.. math::
    \mathrm{MRL}(a) = \int_a^\infty \frac{S(t)}{S(a)}\, dt, \qquad
    S(t) = G\big(\eta(\log t)\big),

with :math:`\eta` a cubic between two knots and a straight line outside of
them. The range is cut at the knots, so that the integrand is analytic in
each piece:

- between two knots, a Gauss-Legendre rule in :math:`\log t`. Its places
  hang on the knots and the age alone, so the spline's basis there is worked
  out once, and :math:`\eta` at all of them is one matrix times the
  coefficients;
- before the first knot, where :math:`S` starts as a power of :math:`t` from
  0, the double exponential rule in :math:`t` (Takahasi & Mori 1974), which
  no power at an end disturbs;
- past the last knot, where the time at which the survival has fallen by
  :math:`e^{-w}` more has a closed form :math:`t(w)`, the double exponential
  rule for :math:`\int_0^\infty e^{-w}\, t'(w)\, dw`, or its closed form
  where the slope there is small.

Each piece is taken twice, by rules of other sizes, and the answer is given
only where the two sums agree (:data:`_NEAR`); elsewhere the caller's
adaptive integral decides. The mean is infinite, and said so at once, where
the spline does not rise past the last knot, as the survival then does not
fall to 0, and on the odds scale, where the survival falls as ``t**-s``, for
a slope ``s`` there of 1 or less.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import gammaincc, gammaln, log_ndtr, ndtri_exp

Array = npt.NDArray

#: Below this slope the end of the range is taken in closed form.
_LEVEL = 0.25
#: The share of a gamma law past a point below which its closed form is lost.
_LOST = 1e-200
_HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)
#: How near the sums of the two rules must be, over the whole.
_NEAR = 1e-12
#: The sizes of the two Gauss-Legendre rules, and the steps of the two
#: double exponential ones, which have no common measure.
_SIZES, _STEPS = (64, 47), (1 / 16, 0.0699)


def _on_an_interval(step: float) -> tuple[Array, Array]:
    """The double exponential rule on (0, 1)."""
    t = step * np.arange(-int(3.4 / step), int(3.4 / step) + 1.0)
    way = np.pi * np.sinh(t)
    at = 1.0 / (1.0 + np.exp(-way))
    return at, step * np.pi * np.cosh(t) * at / (1.0 + np.exp(way))


def _on_a_half_line(step: float) -> tuple[Array, Array]:
    """The double exponential rule on (0, inf) for what falls as
    ``exp(-w)``."""
    t = step * np.arange(-int(4.0 / step), int(4.4 / step) + 1.0)
    at = np.exp(t - np.exp(-t))
    return at, step * (1.0 + np.exp(-t)) * at


_INTERVAL = [_on_an_interval(step) for step in _STEPS]
_HALF_LINE = [_on_a_half_line(step) for step in _STEPS]


class _Places:
    """Where the spline with ``knots`` is looked at for the life left at
    ``age`` between its knots, for each of the two rules."""

    def __init__(self, knots: Array, age: float) -> None:
        from .royston_parmar import rcs_basis, rcs_deriv

        ends = knots[[0, -1]]
        self.ends = ends
        self.at_ends = rcs_basis(ends, knots)
        self.slopes = rcs_deriv(ends, knots)
        start = np.log(age) if age > 0 else -np.inf
        self.start = start
        self.own = rcs_basis(np.array([start]), knots) if age > 0 else None
        cuts = np.r_[max(start, ends[0]), knots[knots > start]]
        cuts = np.unique(cuts)
        self.basis, self.weights, self.x = [], [], []
        for size in _SIZES:
            u, w = np.polynomial.legendre.leggauss(size)
            half = 0.5 * np.diff(cuts)[:, None]
            x = (0.5 * (cuts[1:] + cuts[:-1])[:, None] + half * u).ravel()
            self.x.append(x)
            self.weights.append((half * w).ravel())
            self.basis.append(
                rcs_basis(x, knots) if x.size else np.zeros((0, knots.size))
            )


@functools.lru_cache(maxsize=256)
def _places(knots: bytes, age: float) -> _Places:
    return _Places(np.frombuffer(knots), age)


def _log_sf(eta: Any, scale: str) -> Any:
    if scale == "hazard":
        return -np.exp(eta)
    if scale == "odds":
        return -np.logaddexp(0.0, eta)
    return log_ndtr(-eta)


def _past(
    at: float,
    slope: float,
    scale: str,
    rule: tuple[Array, Array],
    lead: float,
) -> float:
    """The integral of the survival from a time on, for ``eta`` a straight
    line in ``log t`` with ``slope``, ``at`` where it starts; ``lead`` is the
    log of the survival there times that time. (The two are added as logs
    where what follows can be past the largest double, and the survival below
    the least one.)"""
    w, weights = rule
    unit = np.exp(lead)
    if scale == "hazard":
        # H(t) = h + w
        h = np.exp(at)
        if slope < _LEVEL:
            # Gamma(a, h) exp(h) h**-a a, a = 1 / slope: what is left comes
            # from far out, where the rule's places are few
            a = 1.0 / slope
            beyond = gammaincc(a, h)
            if beyond > _LOST:
                whole = np.log(a) + gammaln(a) + np.log(beyond)
                return float(np.exp(whole + (h + lead) - a * at))
            # (where it is lost ``h`` is far past ``a``, and all that is left
            # is near the start)
        grown = (1.0 + w / h) ** (1.0 / slope - 1.0)
        return float(unit * (weights @ (np.exp(-w) * grown)) / slope / h)
    if scale == "odds":
        # (the integrand falls as exp(-w (1 - 1 / slope)))
        fall = 1.0 - 1.0 / slope
        w, weights = w / fall, weights / fall
        # 1 + O(t) = (1 + o) exp(w): O(t) / o, and what it grows by
        more = np.expm1(w) * (1.0 + np.exp(-at)) + 1.0
        rate = np.exp(w) * (1.0 + np.exp(-at)) / (slope * more)
        grown = more ** (1.0 / slope)
        return float(unit * (weights @ (np.exp(-w) * grown * rate)))
    if slope < _LEVEL:
        # (the same: a life whose log is normal, past a time)
        sd = 1.0 / slope
        ratio = log_ndtr(sd - at) - log_ndtr(-at)
        whole = sd * (0.5 * sd - at) + ratio
        if whole < 1:
            return float(unit * np.expm1(whole))
        return float(np.exp(whole + lead) - unit)
    eta = -ndtri_exp(log_ndtr(-at) - w)
    # (the slope of log S in eta)
    hazard = np.exp(-0.5 * eta**2 - _HALF_LOG_2PI - log_ndtr(-eta))
    grown = np.exp((eta - at) / slope - w)
    return float(unit * (weights @ (grown / hazard)) / slope)


def life_left(
    params: Array, knots: Array, scale: str, age: float
) -> float | None:
    """The mean residual life at ``age`` (0 or more, finite) of the spline
    with the coefficients ``params``, or ``None`` where the two rules do not
    settle it.

    Examples
    --------
    With two knots the hazard scale is a Weibull, here of scale 10 and shape
    2, whose mean is ``10 * gamma(1.5)``:

    >>> import numpy as np
    >>> from surpyval.univariate.parametric._royston_life import life_left
    >>> knots = np.log([3.0, 20.0])
    >>> life_left(np.array([-2 * np.log(10), 2.0]), knots, "hazard", 0.0)
    ... # doctest: +ELLIPSIS
    8.86226925452...
    """
    places = _places(np.asarray(knots, dtype=float).tobytes(), float(age))
    (low, high), start = places.ends, places.start
    with np.errstate(all="ignore"):
        at_low, at_high = places.at_ends @ params
        before, past = places.slopes @ params
        if not np.isfinite([at_low, at_high, before, past]).all():
            return None
        # The survival does not fall to 0, or on the odds scale falls as a
        # power of the time that is too low, 1 at the most
        if past <= (1.0 if scale == "odds" else 0.0):
            return float(np.inf)
        if age <= 0 and not before > 0:
            # (a survival that rises from 0, no member of the family)
            return None
        tail = max(start, high)
        at_tail = at_high + past * (tail - high)
        here = 0.0
        if start >= high:
            # (from the line itself: far out the cubics are the small
            # difference of large numbers)
            here = float(_log_sf(at_tail, scale))
        elif places.own is not None:
            here = float(_log_sf((places.own @ params)[0], scale))
        if not np.isfinite(here):
            return None
        first = float(np.exp(low))
        lead = float(_log_sf(at_tail, scale)) - here + tail
        sums = []
        for k in range(2):
            x = places.x[k]
            eta = places.basis[k] @ params
            total = places.weights[k] @ np.exp(_log_sf(eta, scale) - here + x)
            if age < first:
                u, w = _INTERVAL[k]
                t = age + (first - age) * u
                eta = at_low + before * (np.log(t) - low)
                total += (first - age) * (
                    w @ np.exp(_log_sf(eta, scale) - here)
                )
            if lead > -np.inf:
                total += _past(at_tail, past, scale, _HALF_LINE[k], lead)
            sums.append(float(total))
    if sums[0] == sums[1] == np.inf:
        # (longer than the largest double)
        return float(np.inf)
    if not abs(sums[0] - sums[1]) <= _NEAR * abs(sums[0]):
        return None
    return sums[0]
