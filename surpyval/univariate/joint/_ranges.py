r"""Readings known as a range (:mod:`surpyval.utils.reading`) in the joint
likelihood.

A reading of a marker is its path's value ``m`` plus a normal noise of standard
deviation ``sigma``. One seen as a number ``y`` has the density of ``y``; one
known only to lie in ``(low, high)`` has the chance of that,

    P = Phi((high - m) / sigma) - Phi((low - m) / sigma),

whatever is known by the range: a limit of detection, the end of a scale, a
number that was rounded.

The log of ``P`` is concave in ``m``, and the mode search takes its exact
curvature (:func:`mode_terms`), between 0, for a range that says nothing, and
``1 / sigma^2``, a number's. As a function of an item's varying parameters the
integrand is then no normal's, not even without the lifetime: it is cut off on
one side, over a distance that is small where the noise is small beside what
is not known of the item. Where an item without a range takes 7 points a
parameter, one with takes :data:`POINTS`, or as many as are enough evenly
apart (:mod:`._even`).
"""

from __future__ import annotations

from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd.extend import defjvp, defvjp, primitive
from scipy.special import log_ndtr

#: The Gauss-Hermite points a varying parameter for an item with a reading
#: known as a range, and the points evenly apart (:mod:`._even`), by the
#: number of varying parameters, where those are not enough: where fewer give
#: another log-likelihood of the item by more than :data:`APART`.
POINTS = 15
EVEN = {1: (33, 65, 129), 2: (33, 65), 3: (25,)}
APART = 1e-5
#: ... in a prediction, whose integral may be of a small chance of failure.
APART_AHEAD = 1e-9
#: The most varying parameters there is a grid of so many points for.
MOST_VARYING = max(EVEN)

#: An end that is open, in standard deviations: the chance beyond it is 0.
_OPEN = 1e6
#: The width of a range, in standard deviations and times the density's rise
#: over one, below which its chance is the density's at its middle times it.
_NARROW = 1e-3
_LOG_ROOT_2PI = 0.5 * np.log(2 * np.pi)


@primitive
def log_between(a: Any, b: Any) -> Any:
    """``log(Phi(b) - Phi(a))``, ``a < b``, element by element: as close in
    either tail, and for a narrow range, as in the middle."""
    # (in the lower tail, where the normal's distribution is told closely)
    upper = a + b > 0
    a, b = np.where(upper, -b, a), np.where(upper, -a, b)
    width, middle = b - a, (a + b) / 2
    top = log_ndtr(b)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        wide = top + np.log1p(-np.exp(log_ndtr(a) - top))
        narrow = (
            np.log(width)
            - _LOG_ROOT_2PI
            - middle**2 / 2
            + np.log1p(width**2 * (middle**2 - 1) / 24)
        )
    return np.where(width * np.maximum(1.0, -middle) < _NARROW, narrow, wide)


def _density(x: Any) -> Any:
    return -(x**2) / 2 - _LOG_ROOT_2PI


defvjp(
    log_between,
    lambda ans, a, b: lambda g: -g * anp.exp(_density(a) - ans),
    lambda ans, a, b: lambda g: g * anp.exp(_density(b) - ans),
)
defjvp(
    log_between,
    lambda g, ans, a, b: -g * anp.exp(_density(a) - ans),
    lambda g, ans, a, b: g * anp.exp(_density(b) - ans),
)


@primitive
def _by_item(each: Any, items: npt.NDArray, count: int) -> Any:
    """The sums of the rows ``each`` that are of one item, of ``count``."""
    out = np.zeros((count, *each.shape[1:]))
    np.add.at(out, items, each)
    return out


defvjp(
    _by_item,
    lambda ans, each, items, count: lambda g: g[items],
    None,
    None,
)
defjvp(_by_item, lambda g, ans, each, items, count: _by_item(g, items, count))


def _ends(m: Any, sigma: Any, arrays: Any, at: tuple) -> tuple:
    """``((low - m) / sigma, (high - m) / sigma)`` of the ranges ``at``
    ``(items, readings)``, the marker's values ``m`` a row for each; an open
    end is :data:`_OPEN` off."""
    out = []
    for end, open_ in ((arrays.low[at], -_OPEN), (arrays.high[at], _OPEN)):
        there = np.isfinite(end)
        end = np.where(there, end, 0.0)
        if m.ndim == 2:
            there, end = there[:, None], end[:, None]
        out.append(anp.where(there, (end - m) / sigma, open_))
    return tuple(out)


def log_chance(m: Any, sigma: Any, arrays: Any) -> Any:
    """The log of the chance of each item's ranges at the marker's values
    ``m`` ``(N, K, R)`` at its readings' ages, ``(N, K)``; ``sigma``: the
    noise, one or each reading's ``(..., R)``."""
    items, readings = at = np.nonzero(arrays.within)
    if anp.ndim(sigma):
        sigma = anp.ravel(sigma)[readings][:, None]
    a, b = _ends(m[items, :, readings], sigma, arrays, at)
    return _by_item(log_between(a, b), items, len(arrays.within))


def mode_terms(m: npt.NDArray, sigma: Any, arrays: Any) -> tuple:
    """``(f, slope, curve)`` of minus the log of the chance of the ranges:
    each item's ``(N,)``, and its first and second derivatives in ``m`` ``(N,
    R)``, 0 where a reading is no range; ``sigma`` as :func:`log_chance`'s."""
    items, readings = at = np.nonzero(arrays.within)
    if np.ndim(sigma):
        sigma = np.ravel(sigma)[readings]
    a, b = _ends(m[at], sigma, arrays, at)
    log_p = log_between(a, b)
    at_a, at_b = (np.exp(_density(v) - log_p) for v in (a, b))
    # d log P / dm = u / sigma, and minus the second is between 0 and 1 of
    # 1 / sigma^2
    u = at_a - at_b
    share = np.clip(u**2 - (a * at_a - b * at_b), 0.0, 1.0)
    slope, curve = np.zeros(m.shape), np.zeros(m.shape)
    slope[at], curve[at] = -u / sigma, share / sigma**2
    return -_by_item(log_p, items, len(m)), slope, curve
