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
from surpyval.recurrent.parametric._bounds import (
    bootstrap_cb as prm_bootstrap_cb,
)
from surpyval.recurrent.parametric._bounds import (
    interval,
    lr_function_cb,
    lr_region,
    resampling,
)
from surpyval.recurrent.parametric._bounds import simulation as prm_simulation
from surpyval.recurrent.parametric._bounds import system_codes
from surpyval.recurrent.parametric._no_best_fit import run_offs_kept


def region(model: Any) -> Any:
    """The likelihood-ratio searches over the fit's parameters, an aliased
    coefficient held at 0."""
    held = tuple(np.flatnonzero(~model._estimated()).tolist())
    return lr_region(model, model._mle_values(), held)


def _at_row(
    g: Callable[[npt.NDArray, npt.NDArray, npt.NDArray], npt.NDArray],
    z: npt.NDArray,
) -> Callable[[npt.NDArray, npt.NDArray], npt.NDArray]:
    """``g`` with its row of covariates given."""

    def f(t: npt.NDArray, theta: npt.NDArray) -> npt.NDArray:
        return g(t, theta, z)

    return f


def lr_paired_cb(
    model: Any,
    g: Callable[[npt.NDArray, npt.NDArray, npt.NDArray], npt.NDArray],
    x: npt.NDArray,
    Z: npt.NDArray,
    p: int,
    alpha_ci: float,
    bound: str,
    zero: Callable[[float], bool],
    region: Any,
) -> npt.NDArray:
    """The likelihood-ratio bound(s) on ``g(t, theta, z)`` at each time of
    ``x`` with its own row of ``Z`` (one row is every time's, and one time
    every row's), one search per pair, as the predictions pair them."""
    from surpyval.utils.shapes import covariate_rows

    rows = covariate_rows(np.asarray(Z, dtype=float), p)
    size = rows.shape[0] if x.size == 1 else x.size
    x = np.broadcast_to(x, (size,))
    rows = np.broadcast_to(rows, (size, p))
    return np.concatenate(
        [
            lr_function_cb(
                model,
                _at_row(g, z),
                x[j : j + 1],
                alpha_ci,
                bound,
                zero=zero,
                region=region,
            )
            for j, z in enumerate(rows)
        ]
    )


def systems(model: Any) -> npt.NDArray:
    """Each row's system (of the fit's data, or of its start-stop rows
    for a fit to time-varying covariates), coded 0 to K - 1."""
    if getattr(model, "is_tvc", False):
        ids = np.asarray(model._tvc_fit_rows["i"])
        _, codes = np.unique(ids, return_inverse=True)
        return codes.reshape(-1)
    return system_codes(model)[1]


def one_system(model: Any) -> bool:
    """Whether the fit is of one system."""
    return int(systems(model).max()) == 0


def _coefficients(model: Any) -> npt.NDArray:
    """A proportional-intensity fit's coefficients (``nan`` where
    aliased)."""
    return np.asarray(model._mle, dtype=float)[len(model.params) :]


def lost(
    model: Any,
    fit: Any,
    coefficients: Callable[[Any], npt.NDArray] = _coefficients,
) -> npt.NDArray:
    """The coefficients (their columns of ``Z``) the fit estimates and the
    refit ``fit`` does not; ``coefficients`` reads a model's, ``nan``
    where aliased."""
    full = np.asarray(coefficients(model), dtype=float)
    part = np.asarray(coefficients(fit), dtype=float)
    return np.isnan(part) & ~np.isnan(full)


def checked(
    model: Any,
    fit: Any,
    Z: Any,
    coefficients: Callable[[Any], npt.NDArray] = _coefficients,
) -> Any:
    """The refit ``fit`` to resampled rows with covariates ``Z``, where a
    coefficient the fit estimates is undetermined in it: kept where its
    column is all 0 (the coefficient is absent from the resample's
    likelihood, which is then that of the rest: the coefficient is
    missing from the refit, the others are kept); left out (a
    ``ValueError``, counted) where the column is constant but not 0, or a
    combination of the others (the other parameters then absorb its
    effect)."""
    gone = lost(model, fit, coefficients)
    if gone.any():
        rows = np.asarray(Z, dtype=float).reshape(len(Z), -1)
        if np.any(rows[:, gone] != 0):
            raise ValueError(
                "a covariate the fit estimates is constant, not 0, or "
                "aliased in the resample"
            )
    return fit


def defined(
    model: Any,
    fit: Any,
    value: Any,
    Z: Any,
    coefficients: Callable[[Any], npt.NDArray] = _coefficients,
) -> npt.NDArray:
    """``value`` (one per row of ``Z``) of the refit ``fit``, ``nan`` at a
    row with a nonzero value of a covariate whose coefficient the refit
    does not estimate (the refit does not define the value there)."""
    out = np.array(value, dtype=float).reshape(-1)
    gone = lost(model, fit, coefficients)
    if gone.any():
        rows = np.asarray(Z, dtype=float).reshape(-1, gone.size)
        rows = np.broadcast_to(rows, (out.size, gone.size))
        out[np.any(rows[:, gone] != 0, axis=1)] = np.nan
    return out


def _refit(model: Any) -> Callable[[Any], Any]:
    """The model's fitter, refitting resampled data as the model was
    fitted (the same baseline)."""
    fitter = model._fitter
    options = {"baseline": model._fitter_dist} if model.kind == "NHPP" else {}

    def refit(data: Any) -> Any:
        Z = np.asarray(data.Z)
        return checked(
            model,
            fitter.fit(
                data.x,
                Z,
                data.i,
                data.c,
                data.n,
                tl=data.tl,
                tr=data.tr,
                **options,
            ),
            Z,
        )

    return refit


def _tvc_resampling(model: Any, empty: bool = False) -> Resampling:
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
        if empty and not np.any(np.asarray(rows["c"])[pick] == 0):
            return None
        n = rows.get("n")
        Z = np.asarray(rows["Z"])[pick]
        with run_offs_kept():
            fit = fitter.fit_tvc(
                ids,
                np.asarray(rows["xl"])[pick],
                np.asarray(rows["xr"])[pick],
                np.asarray(rows["c"])[pick],
                Z,
                None if n is None else np.asarray(n)[pick],
                **options,
            )
        return checked(model, fit, Z)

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
        return prm_bootstrap_cb(
            model,
            g,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            bca,
            refit=_refit(model),
        )
    return interval(
        _tvc_resampling(model),
        g,
        model,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        bca,
    )


def _or_none(refit: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """``refit``, or ``None`` for resampled data with no event."""

    def out(data: Any) -> Any:
        if not np.any(np.asarray(data.c) == 0):
            return None
        return refit(data)

    return out


def cause_resampling(models: dict) -> Resampling:
    """The case bootstrap of a model of several event types, each type's
    model fitted to its own rows of the same systems: the systems drawn
    once, every type's model refitted to its rows of the same draw (the
    types' likelihoods are separate, so this refits the whole model). A
    refit is the dict of the types' refits: ``None`` for a type with no
    event in the resample, whose intensity's estimate is then 0 (the
    limit its likelihood is maximised at), as a model of several types
    refitted whole has none of it."""
    per_type = {}
    count = None
    for cause, model in models.items():
        rs = (
            _tvc_resampling(model, empty=True)
            if getattr(model, "is_tvc", False)
            else resampling(model, _or_none(_refit(model)))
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


def parametric_refusal(model: Any) -> Any:
    """Why ``method='parametric_bootstrap'`` is not offered on a
    proportional intensity fit, with what to use; ``None`` where it is."""
    from surpyval.recurrent import diagnostics
    from surpyval.utils.model_data import event_data

    if getattr(model, "is_tvc", False):
        return (
            "it simulates each item again from its intensity, and an item "
            "with time-varying covariates would be simulated along its own "
            "covariate history, which is not built",
            "method='wald' or method='lr'",
        )
    if getattr(model, "penalty", None) is not None:
        return (
            "it refits the model to data simulated from the fit, and a "
            "penalised fit's estimates are not maximum-likelihood ones",
            "method='wald'",
        )
    data = event_data(model)
    if data is None:
        # (the fitted-data refusal of _check_fitted says it first)
        return None
    if not hasattr(model.dist, "inv_cif"):
        return (
            "it simulates each item by the inverse of its cumulative "
            f"intensity, which {model.dist.name} does not define",
            "method='wald' or method='lr'",
        )
    if np.any(np.isfinite(np.asarray(data.tr, dtype=float))):
        return (
            "it simulates each window again as the data recorded it, and "
            "right-truncated data are a selection of the systems that the "
            "simulation would have to repeat",
            "method='wald' or method='lr'",
        )
    try:
        diagnostics.validate_diagnostic_data(data, "It")
    except ValueError as err:
        return (
            "it simulates the data again event by event, and "
            + str(err)[0].lower()
            + str(err)[1:].rstrip("."),
            "method='wald' or method='lr'",
        )
    return None


def simulation(model: Any) -> Any:
    """The parametric bootstrap of a proportional intensity fit: each
    item's windows simulated again from its own intensity,
    ``Lambda_0(t) exp(z'beta)`` (as :func:`surpyval.recurrent.parametric.
    _bounds.simulation` simulates one intensity), with its covariate row,
    and the model refitted as it was fitted."""
    from surpyval.utils.model_data import event_data

    data = event_data(model)
    item = np.asarray(data.i)
    Z = np.asarray(data.Z, dtype=float)
    rows = {k: Z[item == k][0] for k in np.unique(item)}

    def cif_of(k: Any) -> Callable:
        return lambda t, z=rows[k]: model.cif(np.atleast_1d(t), z)

    def inv_of(k: Any) -> Callable:
        return lambda u, z=rows[k]: model.inv_cif(np.atleast_1d(u), z)

    return prm_simulation(
        model, _refit(model), cif_of, inv_of, rows.__getitem__
    )


def parametric_cb(
    model: Any,
    g: Callable[[Any], npt.NDArray],
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The parametric bootstrap's percentile bound(s) on ``g(model)``, a
    flat array, from the refits to data simulated from the fit."""
    return interval(
        simulation(model),
        g,
        model,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        False,
    )


def cause_simulation(models: dict) -> Any:
    """The parametric bootstrap of a model of several event types, each
    type's proportional intensity model fitted to its own events: every
    type's events simulated again from its own intensities over the
    data's windows (the types are independent processes, so each is its
    own model's :func:`simulation`), and each type's model refitted to
    its own. A refit is the dict of the types' refits, ``None`` for a
    type with no simulated event (an intensity of 0, the limit its
    likelihood is maximised at), as :func:`cause_resampling` has it."""
    from surpyval._bootstrap import Simulation

    sims = {cause: simulation(model) for cause, model in models.items()}

    def simulate(rng: np.random.Generator) -> dict:
        return {cause: sim.draw(rng) for cause, sim in sims.items()}

    def refit(drawn: dict) -> dict:
        return {
            cause: (
                sims[cause].refit(data)
                if np.any(np.asarray(data.c) == 0)
                else None
            )
            for cause, data in drawn.items()
        }

    return Simulation(simulate, refit)
