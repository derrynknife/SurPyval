"""The likelihood-ratio bound on the restricted mean of an additive hazards
model with an Exponential baseline.

The hazard at a covariate row, ``h = rate + beta'Z``, is the same at every
time, so the restricted mean to ``tau`` depends on ``h`` alone,

.. math::
    \\int_0^\\tau e^{-h t} dt = \\frac{1 - e^{-h \\tau}}{h},

and falls as ``h`` rises. Its extremes over the likelihood region are
therefore its values at the two ends of the region's interval of ``h``: the
bound is read from that interval, exactly. A search on the restricted mean
itself had nothing to cross where the region reaches a hazard of 0, at which
the mean is the whole of ``tau``, and did not end (#2008).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._likelihood_ratio.check import (
    found_so_far,
    reports,
    warn_read_from,
)
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.utils.warnings import caller_stacklevel

from .._likelihood_ratio import lr_search


def restricted_mean(h: npt.NDArray, tau: npt.NDArray) -> npt.NDArray:
    """``int_0^tau exp(-h t) dt``, no more than ``tau``, which it is where
    the hazard is 0; a negative hazard is no distribution's, and counts as
    0 (a survival above 1 counts as 1, as for every other bound)."""
    with np.errstate(all="ignore"):
        u = np.maximum(h * tau, 0.0)
        return np.where(u == 0, tau, tau * (-np.expm1(-u) / u))


@reports
def constant_hazard_rmst_lr(
    model: Any,
    taus: npt.NDArray,
    rows: npt.NDArray,
    alpha_ci: float,
    bound: str,
    undefined: npt.NDArray,
) -> npt.NDArray:
    """``rmst_cb(method="lr")`` at each pair of horizon ``taus[i]`` and
    covariate row ``rows[i]`` (as given), from the likelihood-ratio
    interval of the hazard at the row: the lower bound from its upper end
    and the upper bound from its lower end. ``nan`` at the pairs
    ``undefined`` (no restricted mean at the estimate)."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    want = (bound in ("two-sided", "lower"), bound in ("two-sided", "upper"))
    lower, upper = (np.where(undefined, np.nan, taus) for _ in range(2))
    # (the mean to a horizon of 0 is 0)
    inside = np.flatnonzero(~undefined & (taus > 0))
    # One search for the hazard of each row, whatever the horizons
    each, which = np.unique(rows_c[inside], axis=0, return_inverse=True)
    which = np.ravel(which)
    if inside.size:
        low, high, failed, unsettled = search.band(
            np.ones(each.shape[0]),
            np.ascontiguousarray(each),
            "hf",
            critical_value(alpha_ci, bound),
            want[::-1],
        )
        lower[inside] = restricted_mean(high[which], taus[inside])
        upper[inside] = restricted_mean(low[which], taus[inside])
        unsure = inside[np.isin(which, unsettled)].tolist()
        if unsure:
            warn_read_from(
                f"on the restricted mean at positions {unsure}",
                "the likelihood-ratio bound on the hazard at the same "
                "covariate rows",
                found_so_far(),
                asked_alpha,
                asked,
            )
        lost = inside[np.isin(which, failed)].tolist()
        if lost:
            warnings.warn(
                "The likelihood-ratio bound on the restricted mean could not "
                f"be found at positions {lost} (the search for the bound on "
                "the hazard there found none); nan is returned there. "
                "method='wald' gives a bound in its place.",
                RuntimeWarning,
                stacklevel=caller_stacklevel(),
            )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper
