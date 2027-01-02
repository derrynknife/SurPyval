"""The slopes of a baseline's cumulative intensity and of its log intensity in
the baseline's own parameters, in arrays and with nothing traced.

A likelihood-ratio bound of a frailty model asks for some thousands of slopes
of its likelihood, and automatic differentiation of a closed form took most of
each. The likelihood's slope needs two sums of the baseline's: over the ends of
what was watched, each with a weight, and over the events."""

from __future__ import annotations

from typing import Any

import autograd.numpy as anp
import numpy as np
import numpy.typing as npt
from autograd import grad

from .parametric.cox_lewis import LARGE_EXPONENT, CoxLewis, expm1_over_slope
from .parametric.crow_amsaa import CrowAMSAA
from .parametric.duane import Duane
from .parametric.hpp import HPP


def _power_law(
    alpha: float, beta: float, x: npt.NDArray, weight: npt.NDArray
) -> npt.NDArray:
    share = weight * (x / alpha) ** beta
    return np.array(
        [-beta / alpha * share.sum(), share @ np.log(x / alpha)], dtype=float
    )


def _duane(
    alpha: float, b: float, x: npt.NDArray, weight: npt.NDArray
) -> npt.NDArray:
    share = weight * x**alpha
    return np.array([b * (share @ np.log(x)), share.sum()], dtype=float)


def _cox_lewis(
    alpha: float, beta: float, x: npt.NDArray, weight: npt.NDArray
) -> npt.NDArray:
    over = x if beta == 0 else np.expm1(beta * x) / beta
    by_beta = weight @ expm1_over_slope(beta, x)
    return np.exp(alpha) * np.array([weight @ over, by_beta], dtype=float)


def _rate(rate: float, x: npt.NDArray, weight: npt.NDArray) -> npt.NDArray:
    return np.array([weight @ x], dtype=float)


#: The slopes of ``sum(weight * cif(x))``, by the baseline's class (the names
#: are of its one instance)
_OF_CIF: dict[type, Any] = {
    type(CrowAMSAA): _power_law,
    type(Duane): _duane,
    type(CoxLewis): _cox_lewis,
    type(HPP): _rate,
}


def _of_events(kind: type, at: list, x: npt.NDArray) -> npt.NDArray:
    """The slopes of ``sum(log_iif(x))``."""
    n = float(x.size)
    if kind is type(HPP):
        return np.array([n / at[0]])
    if kind is type(CoxLewis):
        return np.array([n, x.sum()])
    logs = float(np.log(x).sum())
    if kind is type(Duane):
        return np.array([n / at[0] + logs, n / at[1]])
    return np.array([-n * at[1] / at[0], n / at[1] - n * np.log(at[0]) + logs])


#: A scale, shape or rate below this has no slope by a formula: the square
#: that its slope has under the line is past a double's range
_LEAST = 1e-150


def baseline_slopes(
    dist: Any,
    params: npt.ArrayLike,
    events: npt.NDArray,
    ends: npt.NDArray,
    weight: npt.NDArray,
) -> npt.NDArray:
    """The slope in the baseline's ``params`` of ``sum(log_iif(events)) -
    sum(weight * cif(ends))``: by its formula for a power law, a Duane, a
    Cox-Lewis and a constant rate, and by automatic differentiation of these
    two sums alone for any other (a spline, a user's own). ``nan`` where a
    parameter that is above 0 has all but run to it (1e-150): a search takes
    differences there, and finds that the likelihood is level, where the
    slopes led it to an end short of the edge."""
    at = [float(v) for v in np.asarray(params, dtype=float)]
    kind = type(dist)
    known = kind in _OF_CIF
    if known and kind is not type(CoxLewis) and min(at) < _LEAST:
        return np.full(len(at), np.nan)
    if kind is type(CoxLewis) and np.any(at[1] * ends > LARGE_EXPONENT):
        # (its terms are then infinite, and their product is not)
        known = False
    if known:
        return _of_events(kind, at, events) - _OF_CIF[kind](*at, ends, weight)

    def total(b: Any) -> Any:
        own = [b[j] for j in range(len(at))]
        return anp.sum(dist.log_iif(events, *own)) - anp.sum(
            weight * dist.cif(ends, *own)
        )

    return np.asarray(grad(total)(np.array(at)), dtype=float)
