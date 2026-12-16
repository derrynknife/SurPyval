"""What the multi-state models share: arguments, the start of a
prediction, and the bounds."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.validation import BOUNDS, check_alpha_ci, check_option


def check_bound_args(
    alpha_ci: float, bound: str, bound_type: str, owner: Any = None
) -> str:
    """Check a bound's arguments and return ``bound_type``: ``"log-log"``
    or ``"plain"`` (the old ``"exp"`` and ``"normal"``, removed in v0.31,
    are refused naming ``owner``'s method, the caller, and the new
    name)."""
    import sys

    from surpyval.utils.removed_names import (
        SURVIVAL_SCALE_REMOVED,
        removed_value,
    )

    check_alpha_ci(alpha_ci)
    check_option("bound", bound, BOUNDS)
    method = sys._getframe(1).f_code.co_name
    where = method if owner is None else f"{type(owner).__name__}.{method}"
    bound_type = removed_value(
        where, "bound_type", bound_type, SURVIVAL_SCALE_REMOVED, "0.31"
    )
    check_option("bound_type", bound_type, ("log-log", "plain"))
    return bound_type


def probability_bounds(
    p: npt.NDArray,
    se: npt.NDArray,
    alpha_ci: float,
    bound: str,
    bound_type: str,
) -> npt.NDArray:
    r"""Pointwise bounds on probabilities ``p`` with standard errors
    ``se``: ``[lower, upper]`` rows, or one side.

    ``'log-log'`` works on the log(-log) scale, :math:`p^{\exp(\pm z\,
    \sigma / (p \log p))}`, which keeps the bounds in (0, 1); where ``p``
    is 0 or 1, or ``se`` is 0, the bounds are ``p``; where ``se`` is
    ``nan`` they are ``nan``. ``'plain'`` is :math:`p \pm z \sigma`."""
    from scipy.stats import norm

    z = norm.ppf(1.0 - alpha_ci / (2.0 if bound == "two-sided" else 1.0))
    p = np.asarray(p, dtype=float)
    se = np.asarray(se, dtype=float)
    if bound_type == "plain":
        lower, upper = p - z * se, p + z * se
    else:
        inside = (se > 0) & (p > 0) & (p < 1)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_p = np.log(np.where(inside, p, 0.5))
            s = z * se / (np.where(inside, p, 0.5) * np.abs(log_p))
            lower = np.where(inside, np.exp(log_p * np.exp(s)), p)
            upper = np.where(inside, np.exp(log_p * np.exp(-s)), p)
    # (an undefined standard error, said where it was found, is an
    # undefined bound, as in time_fraction_bounds)
    nan = np.isnan(p) | np.isnan(se)
    lower = np.where(nan, np.nan, lower)
    upper = np.where(nan, np.nan, upper)
    if bound == "lower":
        return lower
    if bound == "upper":
        return upper
    return np.column_stack([lower, upper])


def step_index(t: npt.NDArray, x: npt.NDArray) -> npt.NDArray:
    """For each query time, the index of the last event time at or
    before it (-1 before the first)."""
    return np.searchsorted(t, x, side="right") - 1


def time_fraction_bounds(
    value: npt.NDArray,
    se: npt.NDArray,
    span: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    r"""Pointwise bounds on expected times ``value`` spent in a state
    within ``span`` (so between 0 and ``span``), with standard errors
    ``se``: the Wald bound on the logit of the fraction ``value / span``,
    carried back, so the bounds stay in ``(0, span)``. Where the fraction
    is 0 or 1, or ``se`` is 0, the bounds are the value."""
    from scipy.special import expit, logit
    from scipy.stats import norm

    z = norm.ppf(1.0 - alpha_ci / (2.0 if bound == "two-sided" else 1.0))
    value = np.asarray(value, dtype=float)
    se = np.asarray(se, dtype=float)
    span = np.asarray(span, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = value / span
        inside = (se > 0) & (frac > 0) & (frac < 1)
        f = np.where(inside, frac, 0.5)
        w = z * (se / np.where(span > 0, span, 1.0)) / (f * (1.0 - f))
        centre = logit(f)
        lower = np.where(inside, span * expit(centre - w), value)
        upper = np.where(inside, span * expit(centre + w), value)
    nan = np.isnan(value) | np.isnan(se)
    lower = np.where(nan, np.nan, lower)
    upper = np.where(nan, np.nan, upper)
    if bound == "lower":
        return lower
    if bound == "upper":
        return upper
    return np.column_stack([lower, upper])
