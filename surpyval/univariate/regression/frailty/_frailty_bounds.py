"""The cluster bootstrap of the shared-frailty and mixed-effects models
(``param_cb(method="bootstrap")`` and ``"bca"``).

The unit of a clustered sample is the cluster: the clusters are drawn
with replacement, each with every row it has, and the model is refitted
to each resample (Davison & Hinkley 1997, section 3.8; Field & Welsh
2007). A cluster drawn twice is two clusters, each with a frailty of its
own, as two clusters sampled alike would be; it is not one cluster with
its rows counted twice, whose frailty would be shared. The percentile
(``"bootstrap"``) and BCa (``"bca"``) intervals of the refits' parameters
are read through ``surpyval._bootstrap`` (Efron & Tibshirani 1993, ch.
13-14; Davison & Hinkley 1997, sections 5.2-5.3); the BCa acceleration
is the jackknife over the clusters.

Each resample is refitted as the model was fitted (its options, from the
fit's own start). One in which a parameter the fit estimates has no
estimate, its covariate constant but not 0 (taken by the baseline),
cannot be fitted, and is left out and counted. Where the column is all 0
(no unit at the level a dummy marks), that coefficient is absent from
the resample's likelihood, and the refit, the other parameters'
maximum, is kept for them, that coefficient missing in it, counted in
one warning (parent, 11 Dec 2026).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval.univariate._refit_bounds import RefitBounds, warn_absent

from ._mixed_cox import a_refit


def cluster_rows(
    inv: npt.NDArray, drawn: npt.NDArray, members: list | None = None
) -> tuple[npt.NDArray, npt.NDArray]:
    """The rows of the clusters ``drawn`` (codes into ``inv``, the
    cluster of each row), in the order drawn, and each row's new cluster:
    the position of its draw, so that a cluster drawn twice is two.
    ``members`` is each cluster's rows, where already found.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.univariate.regression.frailty._frailty_bounds import (
    ...     cluster_rows,
    ... )
    >>> inv, drawn = np.array([0, 0, 1, 2]), np.array([0, 0, 2])
    >>> rows, labels = cluster_rows(inv, drawn)
    >>> rows.tolist(), labels.tolist()
    ([0, 1, 0, 1, 3], [0, 0, 1, 1, 2])
    """
    if members is None:
        members = _members(inv)
    rows = [members[int(g)] for g in drawn]
    labels = [np.full(r.size, k) for k, r in enumerate(rows)]
    return np.concatenate(rows), np.concatenate(labels)


def _members(inv: npt.NDArray) -> list:
    """Each cluster's rows, in one pass."""
    order = np.argsort(inv, kind="stable")
    ends = np.cumsum(np.bincount(inv, minlength=int(inv.max()) + 1))
    return np.split(order, ends[:-1])


def refit_bounds(
    model: Any,
    counts: npt.NDArray,
    inv: npt.NDArray,
    refit_rows: Callable[[npt.NDArray, npt.NDArray], Any],
    zero: Callable[[npt.NDArray], npt.NDArray] | None = None,
) -> RefitBounds:
    """The cluster bootstrap of ``model`` (rows of count ``counts``, in
    the clusters ``inv``): ``refit_rows(rows, labels)`` refits it to the
    rows ``rows`` grouped as ``labels``; ``zero(rows)`` marks the
    parameters that are coefficients of a column all 0 in those rows.
    Kept on the model while its parameters are as they are."""
    point = np.nan_to_num(model._param_vector(), nan=0.0)
    held = model.__dict__.get("_refit_bounds")
    if held is not None and held.point == point.tobytes():
        return held

    members = _members(inv)
    if len(members) < 2:
        raise ValueError(
            "The bootstrap draws whole groups, and there is only one. Use "
            "method='wald' or method='lr'."
        )
    estimated = ~np.isnan(np.asarray(model._param_vector(), dtype=float))

    def resampling() -> Resampling:
        def refit(resample: Resample) -> Any:
            resample_rows = cluster_rows(inv, resample.drawn, members)
            with a_refit():
                fit = refit_rows(*resample_rows)
            own = ~np.isnan(np.asarray(fit._param_vector(), dtype=float))
            lost = estimated & ~own
            allowed = (
                np.zeros(lost.size, bool)
                if zero is None
                else zero(resample_rows[0])
            )
            if np.any(own & ~estimated) or np.any(lost & ~allowed):
                # A parameter the fit estimates has no estimate in this
                # resample, its covariate constant but not 0 (taken by the
                # baseline): the resample cannot be fitted, and is left
                # out and counted. A column all 0 (no unit at its level)
                # leaves its coefficient out of the likelihood, and the
                # refit, the others' maximum, is kept for them (parent, 11
                # Dec 2026).
                raise ValueError(
                    "the resample cannot estimate the fit's parameters"
                )
            return fit

        return Resampling(counts, refit, units=inv)

    # (the likelihood-ratio bound, not the Wald one: at a theta near 0,
    # where every refit can be above the estimate, Wald is [0, inf] or
    # [0, 0])
    out = RefitBounds(resampling, point, alternative="method='lr'")
    model.__dict__["_refit_bounds"] = out
    return out


def boot_param_cb(
    model: Any,
    rb: RefitBounds,
    name: str,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    alternative: str | None = None,
) -> npt.NDArray:
    """``param_cb(method=kind)``: the ``kind`` interval of the refits'
    parameter ``name`` (``nan`` for an aliased coefficient), with the one
    warning about the refits. ``alternative`` stands in for the bound
    that needs no refits (:func:`refit_bounds`'s, the likelihood ratio)
    on a parameter that does not take it."""
    idx = list(model.parameter_names).index(name)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='wald'"
    )
    absent = sum(
        bool(np.isnan(f._param_vector()[idx])) for f in fits.fits
    ) - len(fits.fits) * bool(np.isnan(model._param_vector()[idx]))
    warn_absent({name: absent}, len(fits.fits), alternative or rb.alternative)

    def value(m: Any) -> Any:
        return [m._param_vector()[idx]]

    cb = rb.interval(
        kind,
        value,
        value(model),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
        names=[name],
        alternative=alternative,
    )
    return np.atleast_1d(cb[0])
