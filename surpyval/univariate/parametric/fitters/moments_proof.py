r"""Whether the equations of the method of moments have a solution, and only
one.

``how="MOM"`` matches as many moments as there are free parameters: the mean,
the variance and, with an offset, the skewness. Below ``m``, ``v`` and ``g``
are the sample's, ``v`` above 0.

Two parameters, without an offset
---------------------------------
*Always one solution:* the Normal, Logistic, Gumbel, GumbelLEV and Uniform,
whose mean and spread are free; the LogNormal, Gamma and InverseGaussian, and
the Beta, where :math:`v < m (1 - m)` as it is for any sample inside (0, 1),
by their formulas (the LogNormal's matches the mean and variance of the log of
the age, not of the age, as ``Parametric Estimation`` says); and

- the *Weibull*. With :math:`u = 1/\beta` the log of :math:`1 + v / m^2` is
  :math:`\log\Gamma(1 + 2u) - 2 \log\Gamma(1 + u)`. Its slope,
  :math:`2 \{\psi(1 + 2u) - \psi(1 + u)\}`, is above 0, and it goes from 0 to
  infinity.
- the *LogLogistic*, :math:`1 + v / m^2 = \tan(w) / w` with :math:`w = \pi /
  \beta` in (0, pi/2), which rises from 1 to infinity.

*The BirnbaumSaunders* has :math:`v / m^2 = (a + 5 a^2 / 4) / (1 + a / 2)^2`,
:math:`a = \alpha^2`. The slope has the sign of :math:`1 + 2a`, so that it
rises, from 0 to 5: one solution where :math:`v < 5 m^2`, none otherwise.

One parameter
-------------
The Exponential and the Rayleigh: one solution, for any mean above 0.

With an offset
--------------
The offset moves the mean alone and a scale the spread alone, so the
skewness has to give the shape. For the Weibull, LogNormal and LogLogistic
the law of one shape is a power above 1 of that of another, a convex
increasing function of it. The skewness of a law rises strictly under such a
function (van Zwet 1964), so that each skewness has one shape at most. It
goes from that of the family's limit as the offset falls without bound (a
Gumbel's, -1.1395, for the Weibull; 0 for the others) to infinity. A Gamma's
is :math:`2 / \sqrt{\alpha}`. So there is one solution where ``g`` is above
the limit's, and none otherwise. An Exponential's and a Rayleigh's offset
follow from the mean and the variance.

The fit also asks for an offset below the first failure, or that failure
would have no chance. The one solution can break that, and then there is none.

*Open*: the closest member where none has the sample's moments, a fixed
parameter, and the families with three parameters or more.

Reference: van Zwet, W. R. (1964) *Convex Transformations of Random
Variables*. Mathematisch Centrum, Amsterdam.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import gammaln, zeta

from .concave import family_of

_ALWAYS = frozenset(
    {
        "Normal_",
        "Logistic_",
        "Gumbel_",
        "GumbelLEV_",
        "Uniform_",
        "LogNormal_",
        "Gamma_",
        "InverseGaussian_",
        "Beta_",
        "Weibull_",
        "LogLogistic_",
    }
)
_ONE = frozenset({"Exponential_", "Rayleigh_"})

#: The skewness of the largest extreme value law, 12 sqrt(6) zeta(3) / pi^3
_SKEW = float(12.0 * np.sqrt(6.0) * zeta(3.0) / np.pi**3)


#: For a law raised to a small power ``u``: the log of its ``k``-th moment is
#: a series in ``k u``, with these coefficients from the second on (that of a
#: unit Exponential is ``log Gamma(1 + k u)``)
_ORDERS = np.arange(2.0, 60.0)
_OF_EXPONENTIAL = (-1.0) ** _ORDERS * zeta(_ORDERS) / _ORDERS
_OF_LOGLOGISTIC = np.where(
    _ORDERS % 2 == 0, 2.0 * zeta(_ORDERS) / _ORDERS, 0.0
)


def _rest(x: float) -> float:
    """``exp(x) - 1 - x``."""
    if abs(x) < 0.01:
        return x * x * (0.5 + x * (1 / 6 + x * (1 / 24 + x / 120)))
    return float(np.expm1(x) - x)


def _by_series(coefficients: npt.NDArray, u: float) -> "tuple[float, float]":
    """The variance over the squared mean, and the skewness."""
    terms = coefficients * u**_ORDERS
    two = float(terms @ (2.0**_ORDERS - 2.0))
    three = float(terms @ (3.0**_ORDERS - 3.0))
    # (three - 3 two, whose first terms cancel)
    apart = float(terms @ (3.0**_ORDERS - 3.0 * 2.0**_ORDERS + 3.0))
    a = float(np.expm1(two))
    return a, (apart + _rest(three) - 3.0 * _rest(two)) / a**1.5


def _weibull(u: float) -> "tuple[float, float]":
    """The variance over the squared mean, and the skewness, of ``W ** u``,
    ``W`` a unit Exponential."""
    if u < 0.1:
        return _by_series(_OF_EXPONENTIAL, u)
    one, two, three = (float(gammaln(1.0 + k * u)) for k in (1, 2, 3))
    a, b = np.expm1(two - 2.0 * one), np.expm1(three - 3.0 * one)
    return a, (b - 3.0 * a) / a**1.5


def _lognormal(sigma: float) -> "tuple[float, float]":
    a = float(np.expm1(sigma**2))
    return a, (a + 3.0) * a**0.5


def _loglogistic(u: float) -> "tuple[float, float]":
    """The same of a unit LogLogistic to the power ``u``, below 1/3."""
    if u < 0.1:
        return _by_series(_OF_LOGLOGISTIC, u)
    one, two, three = (
        float(gammaln(1.0 + k * u) + gammaln(1.0 - k * u)) for k in (1, 2, 3)
    )
    a, b = np.expm1(two - 2.0 * one), np.expm1(three - 3.0 * one)
    return a, (b - 3.0 * a) / a**1.5


#: With an offset: the shape's moments, the range of ``u`` in which a
#: solution is looked for, the limit's skewness and its name
_SHAPES: "dict[str, tuple[Callable, float, float, float, str]]" = {
    "Weibull_": (_weibull, 1e-7, 50.0, -_SKEW, "Gumbel"),
    "LogNormal_": (_lognormal, 1e-7, 15.0, 0.0, "Normal"),
    "LogLogistic_": (_loglogistic, 1e-7, 1.0 / 3.0 - 1e-12, 0.0, "Logistic"),
}


def _offset_of(family: str, m: float, v: float, g: float) -> "float | None":
    """The offset of the one member with the three moments (the first two for
    a family with one parameter); ``None`` where it is past the shapes looked
    at."""
    if family == "Exponential_":
        return m - float(np.sqrt(v))
    if family == "Rayleigh_":
        return m - float(np.sqrt(v * np.pi / (4.0 - np.pi)))
    if family == "Gamma_":
        return m - 2.0 * float(np.sqrt(v)) / g
    moments, low, high = _SHAPES[family][:3]
    if not moments(low)[1] < g < moments(high)[1]:
        return None
    u = brentq(lambda k: moments(k)[1] - g, low, high, xtol=1e-15)
    return m - float(np.sqrt(v / moments(u)[0]))


def solution_exists(
    dist: Any, x: npt.ArrayLike, offset: bool = False
) -> "tuple[bool | None, str]":
    """Whether the moment equations of ``dist``, with every parameter free,
    have a solution on the complete sample ``x``: ``(True, reason)``, and it
    is the only one; ``(False, reason)``; or ``(None, reason)``, not known.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric.fitters.moments_proof import (
    ...     solution_exists,
    ... )
    >>> solution_exists(sp.Weibull, [2.0, 3.0, 7.0])[0]
    True
    >>> exists, why = solution_exists(sp.Gamma, [1.0, 5.0, 6.0], offset=True)
    >>> exists, why
    (False, 'the sample is skewed by -0.595, and a Gamma by more than 0')
    """
    x = np.asarray(x, dtype=float)
    family = family_of(dist)
    known = {*_ONE, "Gamma_", *_SHAPES}
    known = known if offset else {*_ALWAYS, *_ONE, "BirnbaumSaunders_"}
    if family not in known:
        return None, "no rule is proven for this fit"
    # In a unit in which the oldest is about 1: the squares and the cubes of
    # very small ages are 0, and of very large ones infinite. (A power of 2,
    # so that nothing is rounded; the answer is the same in any unit.)
    unit = int(np.frexp(np.max(np.abs(x)))[1])
    x = np.asarray(np.ldexp(x, -unit), dtype=float)
    m = float(x.mean())
    away = x - m
    v = float((away**2).mean())
    only = "the moment equations have one solution"
    if family in _ONE and not offset:
        return True, only
    if np.all(x == x[0]) or not v > 0:
        return False, "the sample has no spread"
    if not offset:
        if family == "BirnbaumSaunders_" and abs(v / (m * m) - 5.0) < 1e-9:
            return (
                None,
                "the variance is 5 times the squared mean, to rounding",
            )
        if family != "BirnbaumSaunders_" or v < 5.0 * m * m:
            return True, only
        return False, (
            f"the sample's variance is {v / m**2:.3g} times its mean "
            f"squared, and a {dist.name}'s less than 5 times"
        )
    g = float((away**3).mean()) / v**1.5
    if family not in _ONE:
        least = _SHAPES[family][3] if family in _SHAPES else 0.0
        if abs(g - least) < 1e-9 * (1.0 + abs(m) / np.sqrt(v)):
            return None, "the sample's skewness is the limit's, to rounding"
        if g < least:
            return False, (
                f"the sample is skewed by {g:.3g}, and a {dist.name} by "
                f"more than {least:.4g}"
            )
    gamma = _offset_of(family, m, v, g)
    first = float(x.min())
    if gamma is None:
        return None, "the shape is past those looked at"
    if abs(gamma - first) <= 1e-9 * np.sqrt(v) + 1e-14 * abs(first):
        return None, "the one member starts at the first failure, to rounding"
    if gamma < first:
        return True, only
    starts, first = (float(np.ldexp(at, unit)) for at in (gamma, first))
    return False, (
        f"the one {dist.name} with the sample's moments starts at "
        f"{starts:.4g}, after the first failure ({first:.4g})"
    )
