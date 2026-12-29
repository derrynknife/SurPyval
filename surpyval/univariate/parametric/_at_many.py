"""A distribution's functions at many parameter vectors together, to the bit
what they give at each alone, for the likelihood-ratio searches' slopes
(``_likelihood_ratio.ahead``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.aliases import has_functions_set, is_own
from surpyval.utils.saddle_point import LARGE_SHAPE

#: The families whose functions take, with a column of each parameter, a row
#: of times for each, and give there what they give at each parameter vector
#: alone, but where ``_alone`` says
#: (``tests/univariate/parametric/test_slopes_at_once.py``).
MANY_AT_ONCE = frozenset(
    {
        "Beta",
        "BirnbaumSaunders",
        "ExpoWeibull",
        "Exponential",
        "Galton",
        "Gamma",
        "Gauss",
        "Gompertz",
        "Gumbel",
        "GumbelLEV",
        "InverseGaussian",
        "LogLogistic",
        "LogNormal",
        "Logistic",
        "Normal",
        "Rayleigh",
        "Weibull",
    }
)

#: The sizes between which a parameter is an ordinary one. Outside them a
#: formula can take another way for every time and parameter it is given as
#: soon as one is there (``_stable._squares``), or have a derived exponent
#: that rounds to a whole number (a Weibull's ``beta - 1``).
_LEAST, _MOST = 1e-12, 1e75


def unguarded(dist: Any, name: str) -> Callable[..., Any]:
    """The distribution's function ``name`` without the wrappers of
    ``parametric_fitter`` (``_array_inputs`` and ``_support_guarded``),
    unbound: called as ``f(dist, x, *params)``. One that was set on the
    object is as it was set."""
    own = getattr(dist, "__dict__", {}).get(name)
    if callable(own) and has_functions_set(dist):
        return lambda _, x, *params: own(x, *params)
    fn = getattr(type(dist), name)
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def gives_many_at_once(dist: Any) -> bool:
    """Whether :func:`at_many` has the functions of ``dist``: one of the
    package's own (``MANY_AT_ONCE``), not one made from it."""
    return getattr(dist, "name", None) in MANY_AT_ONCE and is_own(dist)


def _alone(
    dist: Any,
    names: tuple[str, ...],
    x: npt.NDArray,
    params: tuple[npt.NDArray, ...],
) -> npt.NDArray:
    """Which rows of ``params`` are to be asked for alone."""
    alone: Any = False
    for p in params:
        size = np.abs(p)
        alone = alone | ~((size > _LEAST) & (size < _MOST))
        if p.shape[1] == 1:
            # numpy takes a power with a single exponent of 2, 1/2 or -1 as a
            # square, a root or a reciprocal, which can differ in the last
            # bit from the one it takes with an array of them
            alone = alone | (4.0 * p == np.round(4.0 * p))
    hazard = "hf" in names
    if dist.name == "Gamma":
        # a series, and the hazard's continued fraction, run until every
        # number they are given together has converged
        alone = alone | (params[0] >= LARGE_SHAPE)
        if hazard:
            from .distributions.gamma import FRACTION_FROM

            alone = alone | (params[1] * x > FRACTION_FROM)
    if dist.name == "BirnbaumSaunders" and hazard:
        # (the square of a single number is a power)
        alone = alone | True
    return np.any(alone, axis=1)


def at_many(
    dist: Any,
    names: tuple[str, ...],
    x: npt.NDArray,
    params: tuple[npt.NDArray, ...],
) -> tuple[list[npt.NDArray], npt.NDArray]:
    """The functions ``names`` of ``dist`` at the times ``x``, all inside its
    support (a row, or one for each parameter vector), with each parameter a
    column (a value for each vector) or an array (a value for each vector and
    time): an array of each function's values, a row for each vector, and
    which rows are known. The others, ``nan``, are to be asked for alone."""
    known = ~_alone(dist, names, x, params)
    if known.all():
        return [unguarded(dist, k)(dist, x, *params) for k in names], known
    shape = (known.size, x.shape[-1])
    out = [np.full(shape, np.nan) for _ in names]
    if known.any():
        at = x if x.ndim == 1 else x[known]
        kept = tuple(p[known] for p in params)
        for values, k in zip(out, names):
            values[known] = unguarded(dist, k)(dist, at, *kept)
    return out, known
