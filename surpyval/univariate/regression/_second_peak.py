"""Whether a regression's likelihood on truncated data has a higher peak than
the one its fit stopped at (#2101).

Truncation can give a likelihood two peaks: one near a start at the baseline's
own fit, and another towards a simpler model that the family tends to. A
search ends at the peak it started below, a verified maximum either way.

``higher_peak`` starts again from three places, chosen by measurement: 8
standard errors each way along the direction in which the likelihood is
flattest at the fit, and the fit with its coefficients turned round and
trebled. It only looks where the data determine the fit poorly (a standard
error of ``_FLAT`` or more in that direction), as every second peak found was
on such a fit. It can miss one, so silence is no proof that there is none.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import autograd.numpy as np
import numpy.typing as npt
from autograd import value_and_grad
from scipy.optimize import minimize

#: The least standard error along the flattest direction for a second peak to
#: be looked for, in logs of the positive parameters and with each
#: coefficient for one standard deviation of its covariate; and how far out
#: along it the starts are: standard errors, and at most this many units.
_FLAT = 0.5
_ERRORS = 8.0
_UNITS = 10.0
#: Within how many standard errors of the fit, in every direction, a search
#: from another start is taken to be on its way back to it.
_BACK = 0.5
#: The furthest from the fit, in the search's coordinates, that a higher
#: point is followed: a likelihood that rises without end is left where the
#: model can still be fitted from.
_REACH = 20.0
#: How much higher in log-likelihood a peak must be to be told of.
_HIGHER = 0.01


class _Ended(Exception):
    """A search from another start has come back to the fit, or has gone
    further than ``_REACH``."""


def is_truncated(data: Any, support: Any) -> bool:
    """Whether an observation of ``data`` could only be seen in a window
    that cuts off a part of a distribution on ``support``."""
    t = np.asarray(data.t, dtype=float)
    low, high = np.nan_to_num(np.asarray(support, dtype=float))
    return bool(np.any(t[:, 0] > low) or np.any(t[:, 1] < high))


def higher_peak(
    fun: Callable[[npt.NDArray], Any],
    x: npt.NDArray,
    hess: npt.NDArray | None,
    coefs: dict[int, float],
    logs: tuple[int, ...],
) -> tuple[npt.NDArray, float] | None:
    """A point where the negative log-likelihood ``fun`` is lower, by more
    than ``_HIGHER``, than at its verified minimum ``x``, and by how much;
    ``None`` where none is found. ``hess`` is its Hessian there. ``coefs``
    are the positions of the coefficients in ``x``, each with its
    covariate's standard deviation, and ``logs`` those of the parameters
    that ``x`` holds as a log up to 0 and linearly beyond
    (``bounds_convert``): both are searched here on a scale that does not
    depend on the units of the data."""
    x = np.asarray(x, dtype=float)
    if hess is None or not np.all(np.isfinite(hess)):
        return None
    linear = np.array([k in logs and x[k] >= 0.0 for k in range(len(x))])
    is_log = np.array([k in logs for k in range(len(x))])
    unit = np.array([1.0 / coefs.get(k, 1.0) for k in range(len(x))])
    # y, the coordinates searched: x = back(y), and dx / dy at the fit
    y = np.where(linear, np.log1p(np.where(linear, x, 0.0)), x) / unit
    slope = np.where(linear, 1.0 + x, 1.0) * unit

    def back(y: Any) -> Any:
        at = y * unit
        up = is_log & (at >= 0.0)
        return np.where(up, np.expm1(np.where(up, at, 0.0)), at)

    curvature, directions = np.linalg.eigh(
        np.asarray(hess, dtype=float) * np.outer(slope, slope)
    )
    if not curvature[0] > 0.0:
        return None
    errors = 1.0 / np.sqrt(curvature)
    if errors[0] < _FLAT:
        return None
    # searched in units of the standard errors: y + scale z
    scale = directions * errors
    value = value_and_grad(lambda z: fun(back(y + scale @ z)))

    # (the last one kept: ``follow`` asks for it again)
    last: dict[bytes, tuple[float, npt.NDArray]] = {}

    def f(z: npt.NDArray) -> tuple[float, npt.NDArray]:
        key = np.asarray(z, dtype=float).tobytes()
        if key not in last:
            last.clear()
            last[key] = evaluate(z)
        return last[key]

    def evaluate(z: npt.NDArray) -> tuple[float, npt.NDArray]:
        with np.errstate(all="ignore"):
            v, g = value(z)
        if not (np.isfinite(v) and np.all(np.isfinite(g))):
            return 1e10, np.zeros(len(z))
        return float(v), np.asarray(g, dtype=float)

    out = min(_ERRORS, _UNITS / errors[0]) * np.eye(len(x))[0]
    turned = np.zeros(len(x))
    for k in coefs:
        turned[k] = -4.0 * y[k]
    f_x = f(np.zeros(len(x)))[0]
    reached: list[tuple[npt.NDArray, float]] = []

    def follow(z: npt.NDArray) -> None:
        value = f(z)[0]
        if np.max(np.abs(z)) < _BACK and value >= f_x:
            raise _Ended
        if np.max(np.abs(scale @ z)) > _REACH and reached:
            raise _Ended
        if value < f_x - _HIGHER:
            reached[:] = [(np.array(z), f_x - value)]

    best = None
    for start in (out, -out, directions.T @ turned / errors):
        reached.clear()
        try:
            minimize(
                f,
                start,
                jac=True,
                method="BFGS",
                callback=follow,
                options={"maxiter": 40, "gtol": 1e-2},
            )
        except (_Ended, ArithmeticError, ValueError):
            pass
        for z, gain in reached:
            if best is None or gain > best[1]:
                best = (np.asarray(back(y + scale @ z)), gain)
    return best
