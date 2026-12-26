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
from scipy.optimize import minimize

from surpyval._likelihood_ratio.check import reports, warn_unsettled
from surpyval._likelihood_ratio.search import critical_value, signed_side
from surpyval.utils.linalg import finite_svd
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from .._likelihood_ratio import lr_search, says_on_the_boundary


def restricted_mean(h: npt.NDArray, tau: npt.NDArray) -> npt.NDArray:
    """``int_0^tau exp(-h t) dt``, no more than ``tau``, which it is where
    the hazard is 0; a negative hazard is no distribution's, and counts as
    0 (a survival above 1 counts as 1, as for every other bound)."""
    with np.errstate(all="ignore"):
        u = np.maximum(h * tau, 0.0)
        return np.where(u == 0, tau, tau * (-np.expm1(-u) / u))


@reports
def _hazard_ends(
    search: Any, rows: npt.NDArray, crit: float, side: int
) -> tuple[npt.NDArray, npt.NDArray]:
    """The lower (``side`` 0) or upper (1) end of the likelihood region's
    interval of the hazard at each centred row, and whether it is confirmed.
    What its search found is not the restricted mean's to say (``reports``
    keeps it here)."""
    out = search.band(
        np.ones(rows.shape[0]),
        np.ascontiguousarray(rows),
        "hf",
        crit,
        (side == 0, side == 1),
    )
    sure = np.isfinite(out[side])
    sure[list(out[3])] = False
    return out[side], sure


class _InRegion(Exception):
    """A search has found a point of the likelihood region."""


def _reaches_0(search: Any, row: npt.NDArray, crit: float) -> bool:
    """Whether the likelihood region at ``crit`` is found to hold a hazard
    of 0 at the centred ``row``: whether the fit with it held at 0 there
    lowers the log-likelihood by at most ``crit / 2``. The hazard is linear
    in the parameters, so that is a search over the directions that leave
    it as it is, from the point the covariance gives; the first point found
    in the region settles it."""
    params = np.asarray(search.params, dtype=float)
    free = search._free()
    slope = np.concatenate([[1.0], row])
    root = np.eye(len(free))
    if search.hess_inv is not None:
        try:
            root = np.linalg.cholesky(search.hess_inv[np.ix_(free, free)])
        except np.linalg.LinAlgError:
            pass
    along = root.T @ slope[free]
    size = float(along @ along)
    if not size > 0:
        return False
    start = params[free] - root @ along * (slope @ params) / size
    # (the directions at right angles to ``along`` keep the hazard at 0)
    others = root @ finite_svd(along.reshape(1, -1))[2][1:].T
    least = search.neg_ll(params)

    def drop(v: npt.NDArray) -> float:
        theta = params.copy()
        theta[free] = start + others @ v
        with ignoring_warnings(), np.errstate(all="ignore"):
            worse = search.neg_ll(theta) - least
        if 2.0 * worse <= crit:
            raise _InRegion
        return worse if np.isfinite(worse) else 1e15

    v0 = np.zeros(others.shape[1])
    try:
        drop(v0)
        if v0.size:
            minimize(drop, v0, method="Nelder-Mead")
    except _InRegion:
        return True
    return False


@says_on_the_boundary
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
    ``undefined`` (no restricted mean at the estimate), and at a row with
    a missing covariate.

    An end of the hazard's interval that its search did not confirm can be
    short, so that side is searched for on the restricted mean itself
    (``RegressionLikelihoodRatio.rmsts``), which has a crossing to find
    where the region stops above a hazard of 0; where it does not
    (:func:`_reaches_0`) the bound is ``tau``."""
    search = lr_search(model, reported=False)
    rows_c = np.asarray(model._centred(rows, search.center), dtype=float)
    asked, asked_alpha = bound, alpha_ci
    alpha_ci, bound = signed_side(alpha_ci, bound)
    crit = critical_value(alpha_ci, bound)
    none = undefined | np.isnan(rows_c).any(axis=1)
    lower, upper = (np.where(none, np.nan, taus) for _ in range(2))
    # (the mean to a horizon of 0 is 0)
    inside = np.flatnonzero(~none & (taus > 0))
    # One search for the hazard of each row, whatever the horizons
    each, which = np.unique(rows_c[inside], axis=0, return_inverse=True)
    which = np.ravel(which)
    failed: set[int] = set()
    unsettled: set[int] = set()
    for k, (out, name) in enumerate(((lower, "lower"), (upper, "upper"))):
        if bound not in ("two-sided", name) or not inside.size:
            continue
        ends, sure = _hazard_ends(search, each, crit, 1 - k)
        out[inside] = restricted_mean(ends[which], taus[inside])
        for j in np.flatnonzero(~sure):
            if k == 1 and (ends[j] <= 0 or _reaches_0(search, each[j], crit)):
                out[inside[which == j]] = taus[inside[which == j]]
                continue
            at = inside[which == j]
            *found, bad, unsure = search.rmsts(
                taus[at],
                np.ascontiguousarray(rows_c[at]),
                crit,
                (k == 0, k == 1),
            )
            out[at] = found[k]
            failed.update(int(at[i]) for i in bad)
            unsettled.update(int(at[i]) for i in unsure)
    if unsettled:
        warn_unsettled(
            f"on the restricted mean at positions {sorted(unsettled)}",
            asked_alpha,
            asked,
        )
    if failed:
        warnings.warn(
            "The likelihood-ratio bound on the restricted mean could not be "
            f"found at positions {sorted(failed)}; nan is returned there. "
            "method='wald' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    if bound == "two-sided":
        return np.column_stack([lower, upper])
    return lower if bound == "lower" else upper
