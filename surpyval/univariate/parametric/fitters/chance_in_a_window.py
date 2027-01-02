r"""The chance of failure given a window, for a law of a place and a spread, to
the last digits wherever the law lies.

:func:`~surpyval.univariate.parametric.fitters.squares_in_a_window.chance`
takes the chance from differences of the cumulative hazard,

.. math::

    F_w(x) =
    \frac{1 - e^{-(H(x) - H(a))}}{1 - e^{-(H(b) - H(a))}} .

Far before a law :math:`H` rounds to 0, and under one spread far wider than
the window the three are the same number, so that nothing is left of the
differences. A search that goes there, as one does for data that have no best
answer, then sees squares that are noise, and can take the lowest of them for
an answer. Here the differences are of the ages themselves.

With :math:`u`, :math:`v` and :math:`w` the places of the age, the start and
the end on the scale of the standard law, and the window's middle at 0 or after
it (a window before it is turned round):

*Logistic and LogLogistic*

.. math::

    F_w = \frac{1 - e^{-(u - v)}}{1 - e^{-(w - v)}} \, (1 + e^{-w}) \, F(u) .

*Normal and LogNormal.* With :math:`Q(x) = e^{x^2 / 2} \{1 - \Phi(x)\}`, which
neither overflows nor rounds to 0 for an :math:`x \ge 0`, the chance between
:math:`v` and :math:`u` is :math:`e^{-v^2 / 2}` times

.. math::

    Q(v) - e^{-(u - v)(u + v) / 2} Q(u) .

Over a window in which the density changes by a factor of :math:`e` at most
this is the integral of a smooth function, and twelve points of Gauss and
Legendre give it to the last digit.

*Weibull, Exponential, Rayleigh and Gumbel,* with :math:`H = e^u`. Here the
differences are :math:`H(x) - H(a) = e^u \{1 - e^{-(u - v)}\}` and the same
with :math:`w` for :math:`u`, and where the second is next to 0 :math:`F_w` is
their ratio. A GumbelLEV is a Gumbel turned round.
"""

from __future__ import annotations

from typing import Any

import autograd.numpy as anp
import numpy as onp
import numpy.typing as npt
from autograd.extend import defvjp, primitive
from autograd.tracer import getval
from scipy.special import erfcx as _scipy_erfcx

import surpyval.utils.boxed_numpy as np

from .concave import family_of

_Array = npt.NDArray[onp.float64]

_NORMAL = ("Normal_", "LogNormal_")
#: The laws with one peak of their density in the middle, and whether they are
#: laws of the log of the age
TOLD = {
    "Normal_": False,
    "Logistic_": False,
    "LogNormal_": True,
    "LogLogistic_": True,
}
#: The same of those with the hazard ``exp(u)``
_SMALLEST = {
    "Weibull_": True,
    "Exponential_": True,
    "Rayleigh_": True,
    "Gumbel_": False,
    "GumbelLEV_": False,
}
#: Places further from the middle than this are taken to be here
_FAR = 1e150

_at, _by = onp.polynomial.legendre.leggauss(12)
_AT, _BY = 0.5 * (_at + 1.0), 0.5 * _by


@primitive
def _erfcx(x: Any) -> Any:
    return _scipy_erfcx(x)


defvjp(
    _erfcx,
    lambda ans, x: lambda g: g
    * (2.0 * x * _erfcx(x) - 2.0 / anp.sqrt(anp.pi)),
)


def _tail(x: Any) -> Any:
    """``Q``, for an ``x`` that is not below 0."""
    return 0.5 * _erfcx(x / onp.sqrt(2.0))


def _plain(at: Any) -> _Array:
    return onp.asarray(getval(getval(at)), dtype=float)


def _expit(x: Any) -> Any:
    # (each from the side on which it does not overflow)
    up = _plain(x) > 0
    small = np.exp(-np.where(up, x, -x))
    return np.where(up, 1.0, small) / (1.0 + small)


def _logistic(u: Any, v: Any, w: Any, ended: npt.NDArray, d: Any) -> Any:
    """``F_w`` for a window with a start and its middle at 0 or after it.
    ``d`` has ``u - v`` and ``w - v``."""
    share = -np.expm1(-d[0])
    whole = np.where(ended, -np.expm1(-d[1]), 1.0)
    after = np.where(ended, np.exp(-np.where(ended, w, 0.0)), 0.0)
    return share / whole * (1.0 + after) * _expit(u)


def _normal(u: Any, v: Any, w: Any, ended: npt.NDArray, d: Any) -> Any:
    from autograd.scipy.stats import norm

    start, end = _plain(v), _plain(w)
    late = start >= 0
    wide = _plain(d[1])
    with onp.errstate(all="ignore"):
        bends = wide * onp.maximum(onp.abs(start), end)
        narrow = ended & (bends <= 1.0)
    ends = ended & ~narrow

    # A narrow window: the density over that at its start
    v0 = np.where(narrow, v, 0.0)
    d0, d1 = (np.where(narrow, each, 1.0) for each in d)

    def area(size: Any) -> Any:
        t = size[..., None] * _AT
        return size * np.sum(
            _BY * np.exp(-t * (v0[..., None] + 0.5 * t)), axis=-1
        )

    thin = area(d0) / area(d1)

    # One after the middle
    far = late & ~narrow
    u1, v1 = np.where(far, u, 1.0), np.where(far, v, 0.0)
    w1 = np.where(far & ends, w, 1.0)
    e0 = np.where(far, d[0], 1.0)
    e1 = np.where(far & ends, d[1], 1.0)
    tail = _tail(v1)
    after = np.exp(-e0 * (u1 + v1) / 2.0) * _tail(u1)
    beyond = np.where(ends, np.exp(-e1 * (w1 + v1) / 2.0) * _tail(w1), 0.0)
    beyond = np.where(far, beyond, 0.0)
    above = (tail - after) / (tail - beyond)

    # One around it, that is wide
    both = ~far & ~narrow
    u2, v2 = np.where(both, u, 0.0), np.where(both, v, -1.0)
    low = norm.cdf(v2)
    top = np.where(both & ends, norm.cdf(np.where(both & ends, w, 1.0)), 1.0)
    around = (norm.cdf(u2) - low) / (top - low)
    return np.where(narrow, thin, np.where(far, above, around))


def _smallest(
    u: Any, begun: npt.NDArray, ended: npt.NDArray, since: Any, until: Any
) -> Any:
    """``F_w`` for the cumulative hazard ``exp(u)``, with the distances from
    the age to the start and to the end of its window."""
    part = np.where(begun, -np.expm1(-since), 1.0)
    top = np.exp(np.minimum(u, 700.0)) * part
    alone = -np.expm1(-top)
    size = np.where(begun, since + until, 1.0)
    share = np.where(ended, np.exp(-until), 1.0) * part
    share = share / np.where(begun, -np.expm1(-size), 1.0)
    whole = np.exp(np.minimum(np.where(ended, u + until, 0.0), 700.0))
    whole = whole * np.where(begun, -np.expm1(-size), 1.0)
    small = _plain(whole) < 1e-8
    within = alone / np.where(small, 1.0, -np.expm1(-whole))
    within = np.where(small, share * (1.0 + 0.5 * (whole - top)), within)
    return np.where(ended, within, alone)


def _place_and_spread(family: str, params: Any) -> Any:
    if family == "Exponential_":
        return -np.log(params[0]), 1.0
    if family == "Rayleigh_":
        return np.log(params[0]) + 0.5 * onp.log(2.0), 0.5
    place, spread = params
    if family in ("LogLogistic_", "Weibull_"):
        place, spread = np.log(place), 1.0 / spread
    return place, spread


def chance_by_place(
    dist: Any, x: _Array, start: _Array, end: _Array, params: Any, gamma: Any
) -> Any:
    """``F_w`` of ``dist`` at ``params``, with an offset ``gamma``, by the ages
    ``x`` given the windows from ``start`` to ``end``. ``None`` for a family
    that is not a law of a place and a spread known here.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.chance_in_a_window import (
    ...     chance_by_place,
    ... )
    >>> one = (np.array([6.5]), np.array([5.0]), np.array([8.0]))

    A law 38 spreads after the window, and one that is next to even there:

    >>> chance_by_place(sp.Normal, *one, (1392.7, 36.8), 0.0).round(6)
    array([0.177235])
    >>> chance_by_place(sp.Normal, *one, (0, 1e12), 0.0).round(6)
    array([0.5])
    """
    family = family_of(dist)
    if family not in TOLD and family not in _SMALLEST:
        return None
    logs = TOLD[family] if family in TOLD else _SMALLEST[family]
    with onp.errstate(divide="ignore"):
        place, spread = _place_and_spread(family, params)
    begun, ended = onp.isfinite(start), onp.isfinite(end)
    # (from the ages themselves: two that are next to each other lose how far
    # they are apart once the offset is taken from each)
    after = onp.where(begun, x - onp.where(begun, start, x), 1.0)
    left = onp.where(ended, onp.where(ended, end, x) - x, 1.0)
    at = x - gamma
    from_, to = np.where(begun, start, x) - gamma, np.where(ended, end, x)
    to = to - gamma
    if logs:
        # (ages at and before the offset, or 0, are before every law)
        begun = begun & (_plain(from_) > 0)
        seen = _plain(at) > 0
        at = np.where(seen, at, 1.0)
        from_, to = np.where(begun, from_, at), np.where(seen, to, at)
        since = np.where(begun, np.log1p(after / from_), 1.0)
        until = np.where(ended & seen, np.log1p(left / at), 1.0)
        at, from_, to = np.log(at), np.log(from_), np.log(to)
    else:
        seen = onp.ones(onp.shape(_plain(at)), dtype=bool)
        since, until = after, left
    u, v, w = (
        np.clip((each - place) / spread, -_FAR, _FAR)
        for each in (at, from_, to)
    )
    since, until = (
        np.clip(each / spread, 0.0, _FAR) for each in (since, until)
    )
    begun, ended = (
        onp.broadcast_to(each, onp.shape(_plain(u))) for each in (begun, ended)
    )
    if family == "GumbelLEV_":
        out = 1.0 - _smallest(-u, ended, begun, until, since)
        return np.where(seen, out, 0.0)
    if family in _SMALLEST:
        return np.where(seen, _smallest(u, begun, ended, since, until), 0.0)
    # Turned round where the window lies before the middle, or has no start
    turned = (ended & ~begun) | (ended & (_plain(v) + _plain(w) < 0))
    has_start = begun | turned
    has_end = onp.where(turned, begun, ended)
    u, v, w = (
        np.where(turned, -u, u),
        np.where(turned, -w, v),
        np.where(turned, -v, w),
    )
    d = np.where(turned, until, since), since + until
    law = _normal if family in _NORMAL else _logistic
    # (the place itself where there is neither)
    if family in _NORMAL:
        from autograd.scipy.stats import norm

        alone = norm.cdf(u)
    else:
        alone = _expit(u)
    inside = law(
        u,
        np.where(has_start, v, u - 1.0),
        np.where(has_end, w, u + 1.0),
        has_end,
        d,
    )
    out = np.where(has_start, inside, alone)
    out = np.where(turned, 1.0 - out, out)
    return np.where(seen, out, 0.0)
