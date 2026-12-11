"""The case bootstrap of a Cox model's predicted curves
(``cb(method='bootstrap')``).

The units are drawn with replacement, each with its time, censoring,
entry, covariates and stratum (a row of count ``n`` is ``n`` units, or a
cluster with every row it has where the data are clustered), the model is
refitted to each resample by the same partial likelihood (ties, strata),
and the bound at each time is the percentile interval of the refits'
curve there (Efron 1981; Efron and Tibshirani 1993, ch. 13; Davison and
Hinkley 1997, sections 3.5, 5.2.2 and 7.3). The engine is
``surpyval._bootstrap``.

A value a refit does not have is missing, and is left out of that time's
interval (``nan_skip``):

- the stratum asked for has no unit in the resample;
- a coefficient the resample cannot estimate (its column does not vary
  within the risk sets: aliased, ``nan``) where the curve uses it (a
  covariate of the query not 0); counted per coefficient in one warning;
- a time past the refit's own last observed time in the stratum: no unit
  is at risk there, so its curve is not estimated (a Breslow curve does
  not reach 0, so nothing settles it).

Past the model's own last time the curve holds its value, and so do the
bounds: the times are read at most at it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling, bootstrap_draws
from surpyval.utils.warnings import caller_stacklevel


def bootstrap_reason(model: Any) -> tuple[str, str] | None:
    """Why ``model``'s curves have no bootstrap here, with what to use,
    or ``None`` where they have one. (A weighted fit is refused before,
    with the package's weighted refusal.)"""
    if model.is_tvc:
        return (
            "a bootstrap of a fit to time-varying covariates is not built "
            "(a resample would draw each subject with its covariate path)",
            "method='wald' (the default)",
        )
    if getattr(model, "penalty", None) is not None:
        return (
            "a bootstrap of a penalised fit is not built",
            "a fit without the penalty",
        )
    if getattr(model, "firth", None) is not None:
        return (
            "a bootstrap of a Firth fit is not built",
            "method='wald' (the default)",
        )
    if not getattr(model, "_fit_data", None):
        return (
            "the bootstrap refits the data the model was fitted to, which "
            "a model restored by from_dict does not keep",
            "a refit of the model to its data",
        )
    return None


def cox_resampling(
    model: Any, units: npt.ArrayLike | None = None
) -> Resampling:
    """The case bootstrap of a Cox ``model`` fitted by ``CoxPH.fit`` (its
    ``_fit_data``): the units drawn with replacement, and the model
    refitted to each resample by ``CoxPH.fit`` with its ties and strata.
    ``units`` codes each row's cluster, drawn with every row it has."""
    from surpyval import CoxPH

    data = model._fit_data
    x = np.asarray(data["x"], dtype=float)
    c = np.asarray(data["c"])
    n = np.asarray(data["n"], dtype=float)
    Z = np.asarray(data["Z"], dtype=float)
    tl = np.asarray(data["tl"], dtype=float)
    labels = None
    if model.is_stratified:
        labels = np.empty(len(model.strata_labels), dtype=object)
        labels[:] = list(model.strata_labels)
        labels = labels[np.asarray(data["strata"])]
    tie_method = model.tie_method

    def refit(resample: Resample) -> Any:
        keep = resample.counts > 0
        return CoxPH.fit(
            x[keep],
            Z[keep],
            c=c[keep],
            n=resample.counts[keep].astype(float),
            tl=tl[keep],
            tie_method=tie_method,
            strata=None if labels is None else labels[keep],
        )

    return Resampling(n, refit, units=units)


def _last_time(fit: Any, stratum: Any) -> float:
    """``fit``'s last observed time (an event or a censoring) in
    ``stratum``: past it no unit is at risk, and its curve is not
    estimated there."""
    data = fit._fit_data
    x = np.asarray(data["x"], dtype=float)
    if fit.is_stratified:
        code = list(fit.strata_labels).index(stratum)
        x = x[np.asarray(data["strata"]) == code]
    return float(np.max(x))


def curve_draws(
    rs: Resampling,
    q: npt.NDArray,
    uses: npt.NDArray,
    on: str,
    n_boot: int,
    random_state: Any,
    curve: Callable[[Any], npt.NDArray],
    aliased: Callable[[Any], npt.NDArray],
    last: Callable[[Any], float],
    names: list | None = None,
    known: npt.NDArray | None = None,
) -> npt.NDArray:
    """The refits' ``on`` (``"sf"``, ``"ff"`` or ``"Hf"``) at the times
    ``q``, one refit a row, a value a refit does not have ``nan`` (see the
    module). ``curve(fit)`` is a refit's cumulative hazard at ``q`` (its
    covariate rows paired with them), ``nan`` where the refit has none;
    ``aliased(fit)`` which coefficients it could not estimate, ``uses``
    (one row per time) which coefficients each time's covariates use,
    and ``last(fit)`` its last observed time. ``known`` marks the
    coefficients the model itself could not estimate: its own prediction
    takes them as 0, as each refit's does, so they are not missing, and
    not counted."""
    known = (
        np.zeros(uses.shape[1], dtype=bool)
        if known is None
        else np.asarray(known, dtype=bool)
    )
    uses = uses & ~known
    counts = np.zeros(uses.shape[1], dtype=int)

    def value(fit: Any) -> npt.NDArray:
        out = on_scale(np.asarray(curve(fit), dtype=float), on)
        off = np.asarray(aliased(fit), dtype=bool) & ~known
        counts[off] += 1
        out = np.where(np.any(uses[:, off], axis=1), np.nan, out)
        return np.where(q > last(fit), np.nan, out)

    fits = bootstrap_draws(rs, value, n_boot, random_state)
    fits.warn(
        likelihood=False,
        advice="the resamples that fail are left out; if many are, use "
        "method='wald'",
    )
    warn_unestimated(counts, fits.values.shape[0], names)
    return fits.values.reshape(-1, q.size)


def on_scale(H: npt.NDArray, on: str) -> npt.NDArray:
    """The cumulative hazard ``H`` as ``on``: ``"Hf"``, ``"sf"`` or
    ``"ff"``."""
    return {"Hf": H, "sf": np.exp(-H), "ff": -np.expm1(-H)}[on]


def warn_unestimated(
    counts: npt.NDArray, kept: int, names: list | None = None
) -> None:
    """One warning, where some refits could not estimate a coefficient:
    each such coefficient, with the count of the ``kept`` refits."""
    if not np.any(counts):
        return
    names = list(names or [])
    which = [
        f"{names[j] if j < len(names) else j} ({counts[j]})"
        for j in np.flatnonzero(counts)
    ]
    warnings.warn(
        f"Of the {kept} bootstrap refits, some could not estimate a "
        "coefficient the model estimates (in the resample its covariate "
        "does not vary, or repeats others): by "
        f"coefficient, with the count of such refits, {', '.join(which)}. "
        "Those refits are kept, and are missing (left out of the bounds) "
        "only for that coefficient and the curves at covariates that use "
        "it. If many are, use method='wald'.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )
