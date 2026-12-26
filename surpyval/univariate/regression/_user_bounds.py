"""A fit that ends on a bound that the user gave to a parameter
(``phi_bounds``): the best of the values allowed, and not one with no finite
maximum."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.univariate.parametric.fitters.runaway import search_derivatives
from surpyval.utils.no_maximum import PASSED_CHECKS, maximum_warnings_quiet
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings


def on_its_bounds(
    fitter: Any,
    data: Any,
    verdict: Any,
    search: tuple,
    params: npt.NDArray,
    bounds: Any,
    fixed: dict,
    phi_param_map: dict,
) -> tuple[list[str], npt.NDArray]:
    """The parameters of a life model or a link that a fit ended on a bound of
    (``phi_bounds``), as ``["b >= 0"]``, where that is the best of the values
    allowed: the likelihood is no lower on the bounds than at ``params``,
    falls as each parameter comes off its own, and has a zero gradient and
    curves down in all the others; and ``params`` with those on their bounds.
    Empty, and ``params``, where it is not so, or for a fit that ``verdict``
    finds at a maximum inside them.

    Searched as the log of its distance from the bound, such a parameter
    runs off to minus infinity, which read as an estimate that is infinite.
    ``search`` is the objective and the scales of the check
    (``is_verified``)."""
    from ._fit_skeleton import free_coefficients, is_verified

    if verdict.maximum in PASSED_CHECKS or verdict.baseline:
        return [], params
    fun, n_obs, floor, one_sided = search
    k_dist = len(fitter.param_map)
    names = sorted(phi_param_map, key=phi_param_map.__getitem__)
    said, held, numbers = [], [], []
    at = params.copy()
    inside = []
    for position, number in free_coefficients(fitter, fixed, phi_param_map):
        i = k_dist + number
        for side, bound, way in zip((">=", "<="), bounds[i], (1.0, -1.0)):
            if bound is None or not np.isfinite(bound):
                continue
            size = max(1.0, abs(bound))
            # (a search creeps up on it; the likelihood decides, below)
            if abs(params[i] - bound) < 1e-4 * size:
                said.append(f"{names[number]} {side} {bound:g}")
                held.append(position)
                numbers.append(number)
                inside.append((i, way * 1e-3 * size))
                at[i] = bound
    if not said or not set(verdict.runaway) <= set(numbers):
        return [], params

    def neg_ll(p: npt.NDArray) -> float:
        with np.errstate(all="ignore"), ignoring_warnings():
            value = float(fitter.neg_ll(data, *p))
        return value if np.isfinite(value) else np.inf

    there = neg_ll(at)
    if not there <= neg_ll(params) + 1e-9 * max(1.0, abs(there)):
        return [], params
    for i, step in inside:
        off = at.copy()
        off[i] += step
        if neg_ll(off) <= there:
            return [], params
    x = verdict.res.x
    derivatives = verdict.derivatives or search_derivatives(fun, x)
    others = is_verified(x, derivatives, n_obs, tuple(held), floor, one_sided)
    return (said, at) if others else ([], params)


def warn_on_its_bounds(
    said: list[str], fit: str, whose: str, model: str
) -> None:
    """The warning of a ``fit`` that ended on the bounds ``said``
    (:func:`on_its_bounds`), those of ``whose`` ``phi_bounds``, by its
    ``model``."""
    if maximum_warnings_quiet():
        return
    names = " and ".join(each.split(" ")[0] for each in said)
    one = len(said) == 1
    warnings.warn(
        "{} ends on {} you gave: {} (phi_bounds of the "
        "{}). The likelihood is higher outside {}, so {} {} the "
        "best of the values allowed and no estimate of {} own. The fit has "
        "no standard errors or Wald bounds: use method='lr', which gives the "
        "range that the data and the bound{} allow. Widen {} if a value "
        "outside can make sense; if none can, these data go against what the "
        "{} assumes.".format(
            fit,
            "a bound" if one else "bounds",
            " and ".join(said),
            whose,
            "it" if one else "them",
            names,
            "is" if one else "are",
            "its" if one else "their",
            "" if one else "s",
            "it" if one else "them",
            model,
        ),
        stacklevel=caller_stacklevel(),
    )
