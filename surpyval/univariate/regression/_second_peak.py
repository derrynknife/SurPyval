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

import numpy.typing as npt
from autograd import value_and_grad
from scipy.optimize import minimize

import surpyval.utils.boxed_numpy as np

from ._likelihood import support_start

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
HIGHER = 0.01
#: What the search reads where the likelihood, or a slope of it, is no number.
_UNKNOWN = 1e10


def in_logs(fitter: Any, data: Any, *params: Any) -> Any:
    """The negative log-likelihood of a regression ``fitter`` at ``params``
    on ``data``, as ``regression_neg_ll`` but for the probability of a
    window, or of a censoring interval, with two ends. That takes it from
    ``ff`` up to the median and from ``log_sf`` above it. Here it is
    ``log sf(low) + log(1 - sf(high) / sf(low))`` everywhere: exact at both
    ends of the distribution as ``log_sf`` is, and one formula all the way
    along a search that goes far from the data."""

    def window(low: Any, high: Any, Z: Any) -> Any:
        # (a window that opens at the start of the support, the usual 0, cuts
        # nothing off below. The slope of a power under 1 has no end there,
        # and times the log of the survival, 0, it was no number: #2391)
        has_low = np.isfinite(low) & (low > support_start(fitter))
        has_high = np.isfinite(high)
        if not (has_low.any() or has_high.any()):
            return np.zeros(len(low))
        # (an end that is missing stands in as another row's, so that
        # autograd meets no infinity in a branch that is not taken)
        some = np.concatenate([low[has_low], high[has_high]])[0]
        at_low = fitter.log_sf(np.where(has_low, low, some), Z, *params)
        at_low = np.where(has_low, at_low, 0.0)
        at_high = fitter.log_sf(np.where(has_high, high, some), Z, *params)
        # (likewise the difference, where there is no upper end)
        gap = np.where(has_high, at_low - at_high, 1.0)
        inside = np.log(-np.expm1(-gap))
        return at_low + np.where(has_high, inside, 0.0)

    ll = 0.0
    if data.x_o.size > 0:
        ll = ll + np.sum(data.n_o * fitter.log_df(data.x_o, data.Z_o, *params))
    if data.x_r.size > 0:
        ll = ll + np.sum(data.n_r * fitter.log_sf(data.x_r, data.Z_r, *params))
    if data.x_l.size > 0:
        ll = ll + np.sum(data.n_l * fitter.log_ff(data.x_l, data.Z_l, *params))
    if data.x_il.size > 0:
        ll = ll + np.sum(data.n_i * window(data.x_il, data.x_ir, data.Z_i))
    if data.x_tl.size > 0:
        ll = ll - np.sum(data.n_t * window(data.x_tl, data.x_tr, data.Z_t))
    return -ll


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
    than ``HIGHER``, than at its verified minimum ``x``, and by how much;
    ``None`` where none is found, or where ``fun`` or its slope is no number
    at ``x``. ``hess`` is its Hessian there. ``coefs``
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
            return _UNKNOWN, np.zeros(len(z))
        return float(v), np.asarray(g, dtype=float)

    out = min(_ERRORS, _UNITS / errors[0]) * np.eye(len(x))[0]
    turned = np.zeros(len(x))
    for k in coefs:
        turned[k] = -4.0 * y[k]
    f_x = f(np.zeros(len(x)))[0]
    if f_x == _UNKNOWN:
        # (nothing to compare another place with)
        return None
    reached: list[tuple[npt.NDArray, float]] = []

    def follow(z: npt.NDArray) -> None:
        value = f(z)[0]
        if np.max(np.abs(z)) < _BACK and value >= f_x:
            raise _Ended
        if np.max(np.abs(scale @ z)) > _REACH and reached:
            raise _Ended
        if value < f_x - HIGHER:
            reached[:] = [(np.array(z), f_x - value)]

    best = None
    for start in (out, -out, directions.T @ turned / errors):
        reached.clear()
        try:
            # (a trial step can be so long that the line search's own sums
            # overflow; ``evaluate`` is quiet already)
            with np.errstate(all="ignore"):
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
