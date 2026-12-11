"""The joint model's likelihood-ratio and bootstrap bounds.

**Likelihood ratio.** The profile-likelihood interval (Cox and Hinkley
1974, section 9.3; Meeker and Escobar 1998, section 8.3) of the joint
likelihood, through the one front door,
:func:`~surpyval._likelihood_ratio.profile.profile_bounds`. Each item's
likelihood is an integral over its varying path parameters, by adaptive
Gauss-Hermite quadrature (or Laplace's approximation). The region is that
of the likelihood with each item's nodes placed once, at the fitted
parameters, and held: the pseudo-adaptive rule of Rizopoulos (2012,
"Fast fitting of joint models for longitudinal and event time data using
a pseudo-adaptive Gaussian quadrature rule", *Computational Statistics
and Data Analysis* 56, 491-501), accurate in a neighbourhood of the
estimate of the size the region has, and the likelihood whose Hessian
the Wald covariance is. It is searched over the reported parameters
(``parameter_names``, within ``parameter_bounds``; correlations whose
matrix is not positive definite are outside it).

**Bootstrap.** The case bootstrap of the items (Efron and Tibshirani
1993, ch. 13-14; Davison and Hinkley 1997, sections 3.8 and 5.3): each
item drawn with all of its readings, its lifetime, its failure mode and
its truncation; an item drawn twice is two items, each with path
parameters of its own (an item of count ``n`` is ``n`` items). Each
resample is fitted as the model was (the same fitter, path as placed,
covariates' parts, failure modes, ``how`` and ``integration``, and the
marker reference as reported, so each refit's parameters are the same
quantities), from the fit's own start, not the estimate.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from autograd import grad

from surpyval._bootstrap import Resample, Resampling
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    from .joint_model import JointModel


def edge_why(names: list[str]) -> str:
    """Why the likelihood-ratio bound is refused where the fit holds the
    parameters ``names`` on the edge of their range."""
    return (
        f"the fit holds {', '.join(names)} on the edge of their range (a "
        "spread of 0, its correlations, or a correlation of +-1), where "
        "the likelihood-ratio interval is the chi-bar-squared one of Self "
        "and Liang (1987), which needs the likelihood off the edge, and "
        "the fit's quadrature nodes are those of the model on it"
    )


#: What to use in place of a refused likelihood-ratio bound.
LR_USE = "method='bootstrap'"

#: Why a two-stage fit has no likelihood-ratio bound.
TWO_STAGE_WHY = (
    "a two-stage fit (how='two-stage') maximises no likelihood of the "
    "whole model: its paths are fitted to the readings alone and then "
    "taken as known in the survival part, which biases it (Tsiatis and "
    "Davidian 2004; Rizopoulos 2012, Joint Models for Longitudinal and "
    "Time-to-Event Data), so there is no likelihood to profile"
)
TWO_STAGE_USE = "method='bootstrap' (it refits both stages)"


@dataclass
class FitData:
    """What a joint fit was computed from, for its likelihood-ratio and
    bootstrap bounds (kept on the model as ``_fit_data``, not saved by
    ``to_dict``): the fit's arguments, with the fitter's path as placed
    and the marker reference as reported, and the items' arrays."""

    fitter: Any
    records: list
    counts: npt.NDArray
    names: list
    reference: Any
    parts: tuple
    integration: Any
    how: str
    causes: tuple | None
    shared: tuple
    readings: list | None
    arrays: Any


def held_on_edge(model: JointModel) -> list[str]:
    """The parameters the fit holds on the edge of their range (a spread
    at 0, its correlations, a correlation at +-1): not estimated, and not
    ``nan`` (an aliased coefficient)."""
    params = np.asarray(model.params, dtype=float)
    est = model._estimated
    return [
        name
        for k, name in enumerate(model.parameter_names)
        if not est[k] and not np.isnan(params[k])
    ]


# -- likelihood ratio -----------------------------------------------------


def region(model: JointModel) -> Any:
    """The likelihood-ratio region of the fit (kept while its parameters
    are as they are): the joint likelihood over ``parameter_names`` by
    the nodes placed at the estimate, the parameters not estimated held."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    from ._likelihood import neg_ll_at, place
    from .joint_model import internal_theta

    params = np.asarray(model.params, dtype=float)
    point = np.nan_to_num(params, nan=0.0).tobytes()
    kept = model.__dict__.get("_lr_region")
    if kept is not None and kept.point == point:
        return kept
    arrays = model._fit_data.arrays
    lik = model._likelihood_model()
    layout = lik.layout
    refs = model._refs
    est = model._estimated
    u = layout.pack(
        {k: np.asarray(v, dtype=float) for k, v in model._theta().items()}
    )
    with np.errstate(all="ignore"):
        placed, _ = place(u, lik, arrays, (None, None))

    def f(theta: Any) -> Any:
        th = internal_theta(theta[est], layout, refs)
        return neg_ll_at(th, lik, arrays, placed)

    gradient = grad(f)

    def neg_ll(theta: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            try:
                value = float(f(np.asarray(theta, dtype=float)))
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                return np.inf
        return value if np.isfinite(value) else np.inf

    def neg_ll_grad(theta: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.asarray(
                gradient(np.asarray(theta, dtype=float)), dtype=float
            )

    try:
        cov = model.covariance()
    except ValueError:
        cov = None
    out = LikelihoodRegion(
        neg_ll,
        np.where(np.isnan(params), 0.0, params),
        list(model.parameter_names),
        list(model.parameter_bounds),
        {k for k in range(params.size) if not est[k]},
        cov,
        point,
        neg_ll_grad=neg_ll_grad,
    )
    model.__dict__["_lr_region"] = out
    return out


def lr_param_cb(
    model: JointModel, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``param_cb(name, method='lr')``: the parameter's profile interval,
    ``nan`` for an aliased coefficient."""
    return profile_bounds(region(model), name, alpha_ci, bound)


def lr_cb(
    model: JointModel,
    f: Any,
    j: int,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``cb(method='lr')`` at the ``j``-th age after ``given``: the
    extremes over the region of ``psi(theta)``, the log cumulative
    hazard of what ``on`` asks for (``f(params)`` is its log survival,
    or its log cumulative incidence for ``on="cif"``), mapped back."""
    est = model._estimated
    if on == "cif":

        def psi(theta: Any) -> float:
            return float(np.log(-np.log1p(-np.exp(f(theta[est])[j]))))

    else:

        def psi(theta: Any) -> float:
            return float(np.log(-f(theta[est])[j]))

    # psi rises with ff and the cif, and falls with sf
    side = bound
    if on in ("sf", "R") and bound != "two-sided":
        side = {"lower": "upper", "upper": "lower"}[bound]
    ends = profile_bounds(region(model), psi, alpha_ci, side)
    H = np.exp(ends)
    if on == "cif" or on in ("ff", "F"):
        return -np.expm1(-H)
    S = np.exp(-H)
    return S[::-1] if bound == "two-sided" else S


# -- bootstrap ------------------------------------------------------------


def _refit(data: FitData, keep: npt.NDArray, counts: npt.NDArray) -> Any:
    """The joint model fitted, as ``data``'s fit was, to the records
    ``keep`` with the counts ``counts``."""
    from .joint_ph import _fit

    fitter = copy.copy(data.fitter)
    # another link's fit of the original data is no start for a resample
    fitter._path_start = None
    causes = None
    if data.causes is not None:
        causes = (data.causes[0], np.asarray(data.causes[1])[keep])
    return _fit(
        fitter,
        [r for r, k in zip(data.records, keep) if k],
        counts,
        data.names,
        data.reference,
        data.parts,
        data.integration,
        data.how,
        causes,
        data.shared,
        (
            None
            if data.readings is None
            else [r for r, k in zip(data.readings, keep) if k]
        ),
    )


def refit_bounds(model: JointModel) -> RefitBounds:
    """The case bootstrap of the items (kept while the parameters are as
    they are). A resample in which a covariate column is all 0 (no item
    at the level it marks) has that coefficient absent from its
    likelihood: the refit is kept for the other parameters. One in which
    it is constant but not 0, or which cannot be fitted, is left out and
    counted."""
    params = np.asarray(model.params, dtype=float)
    point = np.nan_to_num(params, nan=0.0).tobytes()
    kept = model.__dict__.get("_refit_bounds")
    if kept is not None and kept.point == point:
        return kept
    data = model._fit_data
    aliased = {int(k) for k in np.asarray(model.aliased, int)}
    # the covariates as given, kept columns (the arrays' are centred)
    raw = np.asarray(data.arrays.Z, float) + np.asarray(model._zbar, float)
    columns = [int(k) for k in model._kept]

    def refit(resample: Resample) -> Any:
        keep = resample.counts > 0
        fit = _refit(data, keep, resample.counts[keep].astype(float))
        new = {int(k) for k in np.asarray(fit.aliased, int)} - aliased
        zero = {
            columns[j]
            for j in range(raw.shape[1])
            if np.all(raw[keep, j] == 0.0)
        }
        if not new <= zero:
            # constant but not 0: taken by the baseline (and alpha, at
            # covariates 0, would be another quantity)
            raise ValueError(
                "the resample cannot estimate the fit's parameters"
            )
        return fit

    def resampling() -> Resampling:
        return Resampling(np.asarray(data.counts, float), refit)

    out = RefitBounds(resampling, np.nan_to_num(params, nan=0.0))
    model.__dict__["_refit_bounds"] = out
    return out


def refit_params(fit: JointModel) -> npt.NDArray:
    """A refit's parameters, with each correlation of a varying parameter
    whose spread it holds at 0 ``nan``: undefined there, not 0."""
    out = np.array(fit.params, dtype=float)
    held = set(fit.spreads_at_zero)
    if held:
        for k, name in enumerate(fit.parameter_names):
            if name.startswith("corr_") and any(
                v in held for v in _corr_pair(name, list(fit.varying))
            ):
                out[k] = np.nan
    return out


def _corr_pair(name: str, varying: list) -> tuple:
    from .joint_model import _pair

    return _pair(name, varying)


def boot_param_cb(
    model: JointModel,
    name: str,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``param_cb(method=kind)``: the ``kind`` interval of the refits'
    parameter ``name``, each refit that does not define it left out of
    it (counted in a warning)."""
    rb = refit_bounds(model)
    idx = list(model.parameter_names).index(name)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='wald'"
    )
    if not np.isnan(refit_params(model)[idx]):
        undefined = sum(
            bool(np.isnan(refit_params(f)[idx])) for f in fits.fits
        )
        if name.startswith("corr_"):
            why = (
                "a varying parameter of the correlation has a spread of 0 "
                "in them, so the correlation is not defined there"
            )
        else:
            why = (
                "the resample had no item at the level of its covariate "
                "(the column all 0), so the coefficient is absent from "
                "their likelihood"
            )
        warn_undefined(model, repr(name), undefined, len(fits.fits), why)

    def value(m: Any) -> Any:
        return [refit_params(m)[idx]]

    cb = rb.interval(
        kind,
        value,
        value(model),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
    )
    return np.atleast_1d(cb[0])


def boot_cb(
    model: JointModel,
    value: Any,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """``cb(method=kind)``: the ``kind`` interval of ``value(refit)``,
    the refit's prediction for the item, over the refits."""
    rb = refit_bounds(model)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='wald'"
    )
    estimate = np.asarray(value(model), dtype=float)
    undefined = 0
    for f in fits.fits:
        mine = np.asarray(value(f), dtype=float)
        undefined += bool(np.any(np.isnan(mine) & ~np.isnan(estimate)))
    warn_undefined(
        model,
        "the item's prediction",
        undefined,
        len(fits.fits),
        "the resample had no item at the level of one of the item's "
        "covariates (its column all 0), so its coefficient is absent from "
        "the refit, which cannot predict for the item",
    )
    return rb.interval(
        kind,
        value,
        value(model),
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
    )


def warn_undefined(
    model: JointModel, what: str, count: int, n_refits: int, why: str
) -> None:
    """One warning that ``count`` of the ``n_refits`` kept refits do not
    define ``what`` (``why``), so its bounds are from the others,
    conditional on its being defined, naming a bound that needs no
    refits where the model offers one."""
    if not count:
        return
    lr = model.how != "two-stage" and not held_on_edge(model)
    use = "method='lr'" if lr else "method='wald'"
    warnings.warn(
        f"In {count} of the {n_refits} bootstrap refits {why}: those "
        f"refits are kept for everything else, and the bootstrap bounds "
        f"on {what} are from the other {n_refits - count}, conditional on "
        f"its being defined. Compare them with {use}, which needs no "
        "refits.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )
