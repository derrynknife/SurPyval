"""A regression's scaled age, ``x e^(beta'Z) / alpha``, where it or a product
on the way to it leaves the range of a double.

A law that spreads the units over many powers of ten gets there: a Weibull
whose shape runs to 0 takes ``log alpha`` off as one over the shape, and the
covariates' factor ``phi`` off the other way. At a scaled age of 1e-323 a
WeibullAFT's window was 15 too likely in the log, up to 63 in others, though
nothing about it is extreme: only its logarithms' sum enters the law.
"""

from __future__ import annotations

from typing import Any

import numpy as onp
import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    unboxed,
)
from surpyval.utils.aliases import canonical_name, is_own, name_of_the_family

#: What a factor of the scaled age may be, up or down, before its logs are
#: added in place of the factors: far inside the range of a double, so that
#: no product of three of them, and of a shape, leaves it.
_FAR = 1e70

#: The scale up to which, and one over it down to which, that is done.
_LARGEST = 1e300

#: The law of the log of the age, by the distribution's name: its name and
#: its location and scale from the distribution's parameters.
OF_THE_LOG: dict[str, tuple[str, Any]] = {
    "Weibull": ("Gumbel", lambda a, b: (np.log(a), 1.0 / b)),
    "Exponential": ("Gumbel", lambda rate: (-np.log(rate), 1.0)),
    "Rayleigh": ("Gumbel", lambda s: (np.log(s) + 0.5 * onp.log(2.0), 0.5)),
    "LogLogistic": ("Logistic", lambda a, b: (np.log(a), 1.0 / b)),
    "LogNormal": ("Normal", lambda mu, sigma: (mu, sigma)),
}

#: The scale the age is divided by, for the distributions that divide it (or
#: one over the rate it is multiplied by).
_SCALE: dict[str, Any] = {
    "Weibull": lambda p: p[0],
    "LogLogistic": lambda p: p[0],
    "ExpoWeibull": lambda p: p[0],
    "Rayleigh": lambda p: p[0],
    "Exponential": lambda p: 1.0 / p[0],
    "Gamma": lambda p: 1.0 / p[1],
}


def _scale_of(name: str, params: Any) -> Any:
    """The scale that the distribution called ``name`` divides the age by, as
    numpy's numbers: ``inf`` where the rate a search ran to is exactly 0,
    which one over a plain ``float`` raises on."""
    values = [onp.asarray(unboxed(p), dtype=float) for p in params]
    with onp.errstate(all="ignore"):
        return onp.asarray(_SCALE[name](values), dtype=float)


def _is_far(*factors: Any) -> bool:
    """Whether any of ``factors`` is above ``_FAR`` or below one over it."""
    for factor in factors:
        size = unboxed(factor)
        if not (onp.min(size) > 1.0 / _FAR and onp.max(size) < _FAR):
            return True
    return False


def name_of_ours(dist: Any) -> str:
    """The name of ``dist`` where it is one of SurPyval's own distributions,
    by which a formula or a theorem on a family is chosen; ``""`` for one of
    the user's own, whatever it is called.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.regression._log_age import name_of_ours
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    ...     def Hf(self, x, *p):
    ...         return super().Hf(x, *p) / 2
    >>> name_of_ours(surv.Weibull), name_of_ours(Mine("Mine"))
    ('Weibull', '')
    """
    if not is_own(dist):
        return ""
    return name_of_the_family(dist) or canonical_name(dist) or ""


def shown_name(dist: Any) -> str:
    """The name of ``dist`` for a message, told apart from SurPyval's where
    the user made it.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.regression._log_age import shown_name
    >>> class Mine(type(surv.Weibull)):
    ...     __module__ = "mine"
    ...     def Hf(self, x, *p):
    ...         return super().Hf(x, *p) / 2
    >>> shown_name(surv.Weibull), shown_name(Mine("Mine"))
    ('Weibull', 'Mine (of your own)')
    """
    name = str(getattr(dist, "name", dist))
    return name if is_own(dist) else f"{name} (of your own)"


def takes_logs(dist: Any, dist_params: Any) -> bool:
    """Whether :func:`by_the_log_age` has a law for ``dist``, at a scale that
    is well inside the range of a double.

    Past ``_LARGEST`` it is left to the distribution, whose answer there is
    that nothing is known: a bound on the scale can end past the largest
    double, and a likelihood that is known up to that would say it has no
    end at all."""
    name = name_of_ours(dist)
    if name not in OF_THE_LOG:
        return False
    if name not in _SCALE:
        return True
    scale = _scale_of(name, dist_params)
    # (a scale for each row, where the parameters are given so)
    return bool(onp.all((1.0 / _LARGEST < scale) & (scale < _LARGEST)))


def by_the_log_age(
    dist: Any, x: Any, phi: Boxable, log_phi: Any, dist_params: Any
) -> tuple[Any, Any, tuple] | None:
    """``(law, y, params)``: the law of the log of the age, ``y = log x``,
    and that law's parameters at each row, its location moved by the log of
    ``phi`` (so that what the rounding of a large one leaves is the same at
    both ends of a window); or ``None`` where every factor is of an ordinary
    size, or ``dist`` has no such law. ``log_phi`` is called for the log of
    ``phi``. Ages of 0 and ``inf``, and no ages at all, are left to the
    distribution (``None``)."""
    if not takes_logs(dist, dist_params):
        return None
    ages = unboxed(x)
    inside = ages[(ages > 0) & onp.isfinite(ages)]
    own = name_of_ours(dist)
    scale = _SCALE[own](dist_params) if own in _SCALE else 1.0
    if inside.size < ages.size or inside.size == 0:
        return None
    if not _is_far(phi, inside, scale):
        return None
    import surpyval

    name, of = OF_THE_LOG[own]
    location, spread = of(*dist_params)
    return getattr(surpyval, name), np.log(x), (location - log_phi(), spread)


def by_the_rate(
    dist: Any, x: Any, phi: Boxable, dist_params: Any
) -> tuple[Any, Any] | None:
    """``(alpha, beta phi)``: a Gamma's parameters at each row with the
    covariates' factor in its rate and not in the age, where an age times
    ``phi`` is too small for a double though the rate times it is not; its
    tails are then taken from the logs (``Gamma``). ``None`` elsewhere, and
    for any other distribution."""
    if name_of_ours(dist) != "Gamma":
        return None
    least, ages = onp.finfo(float).tiny, unboxed(x)
    with onp.errstate(all="ignore"):
        if not onp.any((unboxed(phi) * ages < least) & (ages > 0)):
            return None
        alpha, beta = dist_params
        rate = unboxed(beta) * unboxed(phi)
    if not onp.all((rate >= least) & onp.isfinite(rate)):
        return None
    return alpha, beta * phi


def in_range(name: str, age: Any, factors: Any, params: Any) -> npt.NDArray:
    """Whether the distribution called ``name`` is given the ``age`` of each
    row, reached by way of ``factors``, and divides it by its scale, with no
    number on the way outside the normal range of a double. (An age of
    exactly 0 is one.)"""
    with onp.errstate(all="ignore"):
        age = onp.asarray(age, dtype=float)
        seen = [onp.asarray(f, dtype=float) for f in factors] + [age]
        if name in _SCALE:
            scale = _scale_of(name, params)
            seen += [scale, age / scale]
            if name in ("Weibull", "LogLogistic", "ExpoWeibull"):
                seen.append(onp.asarray(params[1], dtype=float) / scale)
        out = onp.ones(onp.broadcast_shapes(*(s.shape for s in seen)), bool)
        limits = onp.finfo(float)
        for s in seen:
            size = onp.abs(s)
            out &= (size >= limits.tiny) & (size <= limits.max) | (age == 0)
    return out
