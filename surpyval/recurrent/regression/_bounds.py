"""The likelihood-ratio and bootstrap bounds of a proportional-intensity
model (``ProportionalIntensityModel``): an intensity ``Lambda_0(t)
exp(Z'beta)`` fitted by maximum likelihood to one or more systems.

The searches and the resampling are the parametric recurrence models'
(``surpyval.recurrent.parametric._bounds``): the likelihood-ratio region
over the base rate's parameters and the coefficients (an aliased
coefficient held at 0, as the fit holds it), and the case bootstrap with
the system as the unit, each copy a system of its own with its covariates,
refitted by the model's own fitter. A fit to time-varying covariates
(``fit_tvc``) is resampled by its start-stop rows, each system with all of
its rows, and refitted by ``fit_tvc``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import (
    Resample,
    Resampling,
)
from surpyval.recurrent.parametric import _bounds as _prm


def region(model: Any) -> Any:
    """The likelihood-ratio searches over the fit's parameters, an aliased
    coefficient held at 0."""
    held = tuple(np.flatnonzero(~model._estimated()).tolist())
    return _prm.lr_region(model, model._mle_values(), held)


def systems(model: Any) -> npt.NDArray:
    """Each row's system (of the fit's data, or of its start-stop rows
    for a fit to time-varying covariates), coded 0 to K - 1."""
    if getattr(model, "is_tvc", False):
        ids = np.asarray(model._tvc_fit_rows["i"])
        _, codes = np.unique(ids, return_inverse=True)
        return codes.reshape(-1)
    return _prm._systems(model)[1]


def one_system(model: Any) -> bool:
    """Whether the fit is of one system."""
    return int(systems(model).max()) == 0


def _refit(model: Any) -> Callable[[Any], Any]:
    """The model's fitter, refitting resampled data as the model was
    fitted (the same baseline)."""
    fitter = model._fitter
    options = {"baseline": model._fitter_dist} if model.kind == "NHPP" else {}

    def refit(data: Any) -> Any:
        return fitter.fit(
            data.x,
            np.asarray(data.Z),
            data.i,
            data.c,
            data.n,
            tl=data.tl,
            tr=data.tr,
            **options,
        )

    return refit


def _tvc_resampling(model: Any) -> Resampling:
    """The case bootstrap of a fit to time-varying covariates: its
    systems drawn with replacement, each with all its start-stop rows (a
    copy a system of its own), refitted by ``fit_tvc``."""
    rows = model._tvc_fit_rows
    codes = systems(model)
    rows_of = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
    fitter = model._fitter
    options = {"baseline": model._fitter_dist} if model.kind == "NHPP" else {}

    def refit(resample: Resample) -> Any:
        pick = np.concatenate([rows_of[k] for k in resample.drawn])
        ids = np.concatenate(
            [np.full(rows_of[k].size, j) for j, k in enumerate(resample.drawn)]
        )
        n = rows.get("n")
        return fitter.fit_tvc(
            ids,
            np.asarray(rows["xl"])[pick],
            np.asarray(rows["xr"])[pick],
            np.asarray(rows["c"])[pick],
            np.asarray(rows["Z"])[pick],
            None if n is None else np.asarray(n)[pick],
            **options,
        )

    return Resampling(np.ones(codes.size, dtype=int), refit, units=codes)


def bootstrap_cb(
    model: Any,
    g: Callable[[Any], npt.NDArray],
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    bca: bool,
) -> npt.NDArray:
    """The percentile (or BCa) bootstrap bound(s) on ``g(model)``, a flat
    array, from the model refitted to resamples of its systems."""
    if not getattr(model, "is_tvc", False):
        return _prm.bootstrap_cb(
            model,
            g,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            bca,
            refit=_refit(model),
        )
    return _prm.interval(
        _tvc_resampling(model),
        g,
        model,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        bca,
    )


def cause_resampling(models: dict) -> Resampling:
    """The case bootstrap of a model of several event types, each type's
    model fitted to its own rows of the same systems: the systems drawn
    once, every type's model refitted to its rows of the same draw (the
    types' likelihoods are separate, so this refits the whole model). A
    refit is the dict of the types' refits."""
    per_type = {}
    count = None
    for cause, model in models.items():
        rs = (
            _tvc_resampling(model)
            if getattr(model, "is_tvc", False)
            else _prm.resampling(model, _refit(model))
        )
        k = int(systems(model).max()) + 1
        if count is not None and k != count:
            raise ValueError(
                "The event types' models do not share their systems, so "
                "they cannot be resampled together; use method='wald' or "
                "method='lr'."
            )
        count = k
        per_type[cause] = rs
    assert count is not None

    def refit(resample: Resample) -> dict:
        return {cause: rs.refit(resample) for cause, rs in per_type.items()}

    return Resampling(np.ones(count, dtype=int), refit, units=np.arange(count))
