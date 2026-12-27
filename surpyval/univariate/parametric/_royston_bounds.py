"""The likelihood-ratio and bootstrap bounds of a fitted
:class:`~surpyval.univariate.parametric.RoystonParmarModel`
(``cb(method="lr")``, ``"bootstrap"`` and ``"bca"``), and every bound on its
quantiles, mean and coefficients (``quantile_cb``, ``mean_cb``,
``param_cb``), over the same likelihood and refits
(:mod:`surpyval._function_bounds`).

The model's ``sf`` at ``x`` is a decreasing function of its linear
predictor ``eta(x) = B(log x) gamma`` on every scale (Royston & Parmar
2002), so each bound is one on ``eta(x)``, mapped through the link.

**Likelihood ratio.** The profile-likelihood bound on ``eta(x)`` is
``{eta : 2[l(gamma_hat) - sup{l(gamma) : B gamma = eta}] <= c}``, ``c`` the
chi-squared critical value with one degree of freedom (Cox & Hinkley
1974, section 9.3; Meeker & Escobar 1998, section 8.3.2): the extreme of
``eta(x)`` over the region ``{deviance <= c}``, found by the one front
door, :func:`surpyval._likelihood_ratio.profile.profile_bounds`, over the
spline coefficients' likelihood.

**Bootstrap.** The case bootstrap (Efron 1981; Efron & Tibshirani 1993,
ch. 13; Davison & Hinkley 1997, section 3.5) through
``surpyval._bootstrap``: the units drawn with replacement, each with its
time or interval, censoring and truncation, and the model refitted to
each resample on the fit's knots and scale (the coefficients are those of
the spline on those knots). A resample the model cannot be fitted to (no
event, say) is left out and counted.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import Resample, Resampling
from surpyval._function_bounds import (
    LOG,
    PLAIN,
    Scale,
    Source,
    function_bounds,
    life_scale,
    over_refits,
    past_a_mean,
)
from surpyval._likelihood_ratio.profile import profile_bounds
from surpyval.univariate._refit_bounds import RefitBounds

if TYPE_CHECKING:
    from .royston_parmar import RoystonParmarModel


def _data(model: RoystonParmarModel, kind: str) -> Any:
    data = model.__dict__.get("_data")
    if data is None or model._objective is None:
        raise ValueError(
            f"{kind} bounds need the data the model was fitted to, which a "
            "model restored from a dict or built with with_params does not "
            "keep: refit it, or use the Wald bound (method='wald')."
        )
    return data


def region(model: RoystonParmarModel) -> Any:
    """The likelihood-ratio searches over the spline coefficients
    (``LikelihoodRegion``), kept while they are as they are."""
    from surpyval.univariate.regression._likelihood_ratio import (
        LikelihoodRegion,
    )

    _data(model, "Likelihood-ratio")
    params = np.asarray(model.params, dtype=float)
    point = params.tobytes()
    held = model.__dict__.get("_lr_search")
    if held is not None and held.point == point:
        return held
    objective = model._objective

    def neg_ll(g: npt.NDArray) -> float:
        with np.errstate(all="ignore"):
            value = float(objective(g))
        return value if np.isfinite(value) else np.inf

    search = LikelihoodRegion(
        neg_ll,
        params,
        list(model.parameter_names),
        [(None, None)] * params.size,
        set(),
        model._covariance,
        point,
    )
    model.__dict__["_lr_search"] = search
    return search


def lr_eta(
    model: RoystonParmarModel,
    basis: npt.NDArray,
    alpha_ci: float,
    bound: str,
) -> npt.NDArray:
    """The likelihood-ratio bound on ``eta = basis @ gamma`` at each row of
    ``basis``: ``[[lower, upper], ...]``, one column for one side."""
    search = region(model)
    rows = []
    for b in basis:

        def eta(g: npt.NDArray, b: npt.NDArray = b) -> float:
            return float(b @ g)

        rows.append(profile_bounds(search, eta, alpha_ci, bound))
    return np.array(rows, dtype=float).reshape(
        basis.shape[0], 2 if bound == "two-sided" else 1
    )


def _resampling(model: RoystonParmarModel) -> Resampling:
    from .royston_parmar import RoystonParmar

    data = _data(model, "Bootstrap")

    def refit(resample: Resample) -> RoystonParmarModel:
        keep = resample.counts > 0
        return RoystonParmar.fit(
            x=data.x[keep],
            c=data.c[keep],
            n=resample.counts[keep],
            t=data.t[keep],
            scale=model.scale,
            knots=model.knots,
        )

    return Resampling(data.n, refit)


def refit_bounds(model: RoystonParmarModel) -> RefitBounds:
    """The case bootstrap of ``model``, kept while its coefficients are as
    they are."""
    _data(model, "Bootstrap")
    point = np.asarray(model.params, dtype=float)
    rb = model.__dict__.get("_refit_bounds")
    if rb is None or rb.point != point.tobytes():
        rb = RefitBounds(
            lambda: _resampling(model), point, alternative="method='lr'"
        )
        model.__dict__["_refit_bounds"] = rb
    return rb


def boot_eta(
    model: RoystonParmarModel,
    basis: npt.NDArray,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
) -> npt.NDArray:
    """The ``kind`` interval of the refits' ``eta = basis @ gamma``, with
    the one warning about the refits."""
    rb = refit_bounds(model)
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        "method='lr', which needs no refits"
    )

    def value(m: Any) -> Any:
        return basis @ np.asarray(m.params, dtype=float)

    return rb.interval(
        kind, value, value(model), alpha_ci, bound, n_boot, random_state, fits
    )


def _bounds_of(
    model: RoystonParmarModel,
    value: Any,
    size: int,
    scale: Scale,
    how: tuple,
    names: list[str],
    past: Any = None,
) -> npt.NDArray:
    """The ``method`` bounds of ``size`` values, ``value(model, at)``, and
    ``past`` in the same form
    (:func:`~surpyval._function_bounds.function_bounds`)."""
    method, alpha_ci, bound, n_boot, random_state = how

    def read(of: Any) -> Any:
        def values(theta: npt.NDArray, at: npt.NDArray) -> npt.NDArray:
            # (not with_params, which refuses a spline that falls between
            # two events: the likelihood allows one, and so do cb's bounds)
            other = copy.copy(model)
            other.params = theta
            return np.asarray(of(other, at), dtype=float)

        return values

    return function_bounds(
        Source(
            np.asarray(model.params, dtype=float),
            model.covariance,
            lambda: region(model),
            over_refits(
                lambda: refit_bounds(model),
                lambda refit: np.asarray(refit.params, dtype=float),
            ),
        ),
        read(value),
        size,
        scale,
        method,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        names,
        None if past is None else read(past),
    )


def quantile_cb(
    model: RoystonParmarModel, p: npt.NDArray, *how: Any
) -> npt.NDArray:
    """``quantile_cb``: on the log of the time."""
    return _bounds_of(
        model,
        lambda m, at: m.qf(p[at]),
        p.size,
        LOG,
        how,
        names=[f"p = {v:g}" for v in p],
    )


def mean_cb(model: RoystonParmarModel, *how: Any) -> npt.NDArray:
    """``mean_cb``: on the log of the mean, or on a scale that an infinite
    mean (a tail as heavy as ``1 / t``) is an ordinary point of."""
    return _bounds_of(
        model,
        lambda m, at: [m.mean()],
        1,
        life_scale(how[0], 0.0, float(model.qf(0.5))),
        how,
        names=["the mean"],
        past=lambda m, at: [past_a_mean(m.Hf)],
    )


def param_cb(model: RoystonParmarModel, name: str, *how: Any) -> npt.NDArray:
    """``param_cb``: a coefficient's profile for ``"lr"``, and its bounds as
    they are (a coefficient can be of either sign) for the others."""
    method, alpha_ci, bound = how[:3]
    if method == "lr":
        return np.asarray(
            profile_bounds(region(model), name, alpha_ci, bound), dtype=float
        )
    k = model.parameter_names.index(name)
    out = _bounds_of(
        model, lambda m, at: [m.params[k]], 1, PLAIN, how, names=[name]
    )
    return np.atleast_1d(out[0])
