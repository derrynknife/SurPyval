"""The likelihood-ratio and bootstrap bounds of the Wiener and gamma
process models (``param_cb`` and ``cb`` with ``method="lr"``,
``"bootstrap"`` and ``"bca"``), and every kind of bound on the quantiles
and the mean of the first-passage time (``quantile_cb``, ``mean_cb``).

**Likelihood ratio.** The profile-likelihood bound at level ``alpha_ci``
on a quantity ``psi`` of the parameters is ``{psi : 2[l_hat - sup{l :
psi(theta) = psi}] <= c}``, ``c`` the chi-squared critical value with one
degree of freedom (Cox & Hinkley 1974, section 9.3; Meeker & Escobar 1998,
section 8.3 and Appendix B), found by the one front door,
:func:`surpyval._likelihood_ratio.profile.profile_bounds`, over the
likelihood the fit maximised (the increments' independent Gaussian or
gamma laws, a quantised one for a gamma process fitted with ``gauge``), in
the model's parameters (``covariance_names``). A parameter is its profile
walked out from the estimate to its first crossing of ``c``; ``sf``,
``ff`` and ``Hf`` at a time are one bound on ``log Hf``, the extreme over
the region ``{deviance <= c}`` (Meeker & Escobar 1998, section 8.3.2). The
starting level ``y0`` is held fixed, as for the Wald bounds.

**Bootstrap.** The case bootstrap with the path as the unit (Efron &
Tibshirani 1993, ch. 13; Davison & Hinkley 1997, sections 3.5 and 3.8):
the units' paths drawn with replacement, each with every reading it has
(and its stress), a path drawn twice being two units, and the model
refitted to each resample as it was fitted (the same call). The
percentile (``"bootstrap"``) and BCa (``"bca"``) intervals are read
through ``surpyval._bootstrap``.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval._likelihood_ratio.check import bound_as_asked
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate._refit_bounds import RefitBounds
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    from .process_models import FirstPassageProcessModel


def _check(model: FirstPassageProcessModel, kind: str, need: str) -> Any:
    """The model's ``need`` (``"_likelihood"`` or ``"_fit_call"``), or a
    refusal saying what to do."""
    held = (
        model._fit_likelihood()
        if need == "_likelihood"
        else model.__dict__.get(need)
    )
    if held is None:
        raise ValueError(
            f"{kind} bounds need the data the model was fitted to, which a "
            "model restored from a dict, unpickled or built from its "
            "parameters does not keep: refit it, or use method='wald'."
        )
    if model.maximum == "no finite maximum":
        raise ValueError(
            f"{kind} bounds need a finite maximum of the likelihood, and "
            "this fit has none (as it warned): act on the fit's warning "
            "and refit."
        )
    return held


def region(model: FirstPassageProcessModel) -> Any:
    """The likelihood-ratio searches over the fit's likelihood in the
    model's parameters (``LikelihoodRegion``), kept while they are as they
    are."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    neg_ll_v, scale = _check(model, "Likelihood-ratio", "_likelihood")
    point_v = model._estimates()
    point = point_v.tobytes()
    held = model.__dict__.get("_lr_search")
    if held is not None and held.point == point:
        return held

    def neg_ll(theta: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            value = float(neg_ll_v(model._to_search(theta, scale)))
        return value if np.isfinite(value) else np.inf

    try:
        cov = model.covariance()
    except ValueError:
        cov = None
    search = LikelihoodRegion(
        neg_ll,
        point_v,
        list(model.covariance_names),
        model._declared_bounds(),
        set(),
        cov,
        point,
    )
    model.__dict__["_lr_search"] = search
    return search


def lr_param_cb(
    model: FirstPassageProcessModel, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """``param_cb(method="lr")``: the parameter's profile."""
    return profile_bounds(region(model), name, alpha_ci, bound)


def lr_cb(
    model: FirstPassageProcessModel,
    t: npt.NDArray,
    Z: Any,
    y0: float,
    on: str,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """``cb(method="lr")`` at the times ``t``: the bound on ``log Hf``
    at each (the extreme over the region), mapped to ``on``; ``Hf`` 0 or
    infinite (before the start, or past a sure crossing) is its own
    bound, and a missing time is ``nan``."""
    search = region(model)
    # a lower bound on sf is an upper bound on Hf
    flip = on == "sf"
    side = {"lower": "upper", "upper": "lower"}.get(bound, bound)
    side = side if flip else bound
    width = 2 if bound == "two-sided" else 1
    log_H = np.empty((t.size, width))
    for k, x in enumerate(t):

        def psi(theta: npt.NDArray, x: float = float(x)) -> float:
            other = model._with_estimates(theta)
            with np.errstate(divide="ignore"):
                return float(np.log(np.ravel(other.Hf([x], Z, y0=y0))[0]))

        at = psi(search.params) if not np.isnan(x) else np.nan
        if not np.isfinite(at):
            log_H[k] = at
            continue
        with bound_as_asked(bound):
            log_H[k] = profile_bounds(search, psi, alpha_ci, side)
    with np.errstate(over="ignore"):
        H = np.exp(log_H)
    if on == "Hf":
        return H
    out = np.exp(-H) if on == "sf" else -np.expm1(-H)
    return out[:, ::-1] if (flip and width == 2) else out


# -- bootstrap ------------------------------------------------------------


def _resampling(model: FirstPassageProcessModel) -> Resampling:
    fitter, args = _check(model, "Bootstrap", "_fit_call")
    x = np.asarray(args["x"], dtype=float)
    y = np.asarray(args["y"], dtype=float)
    labels, units = np.unique(np.asarray(args["i"]), return_inverse=True)
    Z = args.get("Z")
    Z = None if Z is None else np.asarray(Z, dtype=float)
    members = [np.flatnonzero(units == k) for k in range(labels.size)]

    def refit(resample: Resample) -> FirstPassageProcessModel:
        rows = [members[int(k)] for k in resample.drawn]
        keep = np.concatenate(rows)
        # each draw a unit of its own: a path drawn twice is two paths
        ids = np.concatenate([np.full(r.size, j) for j, r in enumerate(rows)])
        # the refits are of the model as it is: its threshold, and with
        # stress its reference stress (the parameters' meaning), not the
        # mean stress of each resample
        call = dict(args, x=x[keep], y=y[keep], i=ids)
        call["threshold"] = model.threshold
        if Z is not None:
            call["Z"] = Z[keep]
            call["stress_ref"] = model.stress_ref
        out = fitter.fit(**call)
        out.Z_cols = model.Z_cols
        return out

    return Resampling(np.ones(units.size), refit, units=units)


def refit_bounds(model: FirstPassageProcessModel) -> RefitBounds:
    """The path bootstrap of ``model``, kept while its parameters are as
    they are."""
    point = model._estimates()
    held = model.__dict__.get("_refit_bounds")
    if held is not None and held.point == point.tobytes():
        return held
    _check(model, "Bootstrap", "_fit_call")
    out = RefitBounds(
        lambda: _resampling(model), point, alternative="method='lr'"
    )
    model.__dict__["_refit_bounds"] = out
    return out


#: The fewest units the path bootstrap is not warned of.
ENOUGH_UNITS = 10


def warn_few_units(model: FirstPassageProcessModel) -> None:
    """Warn that a bootstrap of whole paths has few of them to draw."""
    _, args = _check(model, "Bootstrap", "_fit_call")
    units = np.unique(np.asarray(args["i"])).size
    if units >= ENOUGH_UNITS:
        return
    warnings.warn(
        f"The bootstrap draws whole units, and there are {units}: with so few "
        "its bounds are too narrow. In simulation a 90% interval of the B10 "
        "life held it 69% to 80% of the time with 4 units and 79% to 83% "
        "with 8, against 87% to 88% with 20. method='lr' or method='wald', "
        "which use every reading, held it 88% to 90% with 8.",
        UserWarning,
        stacklevel=caller_stacklevel(),
    )


def boot(
    model: FirstPassageProcessModel,
    kind: str,
    value: Any,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The ``kind`` interval of ``value(fit)`` over the refits, about its
    value at the model, with the one warning about the refits."""
    rb = refit_bounds(model)
    fits = rb.refits(n_boot, random_state)
    warn_few_units(model)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='lr', which needs no refits"
    )
    return rb.interval(
        kind, value, value(model), alpha_ci, bound, n_boot, random_state, fits
    )


# -- the quantiles and the mean --------------------------------------------


def life_bounds(
    model: FirstPassageProcessModel,
    value: Any,
    size: int,
    method: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    names: list,
) -> npt.NDArray:
    """The ``method`` bounds of ``size`` times of the first passage,
    ``value(model)`` at any parameters
    (:mod:`surpyval._function_bounds`). A time that some parameters make
    infinite (a drift of 0, or away from the threshold) is bounded on a
    scale where that is an end like any other."""
    from surpyval._function_bounds import (
        Source,
        function_bounds,
        over_refits,
        time_scale,
    )

    with np.errstate(all="ignore"):
        hat = np.ravel(np.asarray(value(model), dtype=float))
    known = hat[np.isfinite(hat) & (hat > 0)]
    if method in ("bootstrap", "bca"):
        warn_few_units(model)

    def at_values(theta: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
        return np.ravel(value(model._with_estimates(theta)))[at]

    return function_bounds(
        Source(
            model._estimates(),
            model.covariance,
            lambda: region(model),
            over_refits(
                lambda: refit_bounds(model), lambda fit: fit._estimates()
            ),
        ),
        at_values,
        size,
        time_scale(method, float(np.median(known)) if known.size else 1.0),
        method,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        names,
    )
