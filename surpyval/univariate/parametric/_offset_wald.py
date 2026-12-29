"""The Wald bound on an offset model's threshold ``gamma``
(``param_cb("gamma", method="wald")``; the maintainer's D4, 10 Dec 2026).

The threshold of a density that behaves like ``c (x - gamma)^(k - 1)``
just above ``gamma`` is a regular parameter, its maximum likelihood
estimate asymptotically normal with the inverse Fisher information as its
variance, only for ``k > 2``: for ``1 < k <= 2`` the information is
infinite and the estimate converges faster than ``n^(-1/2)`` to a
non-normal law, and for ``k <= 1`` the likelihood has no local maximum in
it (Smith 1985, "Maximum likelihood estimation in a class of nonregular
cases", Biometrika 72, Theorems 1 to 3). That is the Weibull's, the
Gamma's and the LogLogistic's shape. A LogNormal's density vanishes at
its threshold faster than any power of ``x - gamma``, and its information
is finite at every parameter (Cohen 1951, "Estimating parameters of
logarithmic-normal distributions by maximum likelihood", JASA 46; Cohen
and Whitten 1980).

Where it is regular, the bound is the plain Wald interval
``gamma_hat -+ z se`` (Cox & Hinkley 1974, section 9.3), ``se`` from the
inverse observed information over every fitted parameter (the offset's
among them), as the likelihood-ratio searches take it
(``ExtendedLikelihoodRatio.hess_inv``: the Hessian in the searches'
coordinates, carried to ``gamma`` by the delta method). It is not
clamped: an upper end at or past the offset's upper limit (the smallest
failure, left-censoring time or interval's upper end), outside the
parameter space, is reported as computed, with a warning.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import ndtri

from surpyval.utils.aliases import own_name
from surpyval.utils.warnings import caller_stacklevel

#: The families whose threshold is regular where their shape, named here,
#: is above 2 at the estimate (Smith 1985).
SHAPE_ABOVE_2 = {"Weibull": "beta", "Gamma": "alpha", "LogLogistic": "beta"}

#: The families whose threshold is regular at every parameter.
ALWAYS_REGULAR = ("LogNormal",)

INSTEAD = (
    "Use method='lr' (the profile likelihood) or method='bootstrap' / "
    "'bca' (the case bootstrap)."
)


def refusal(model: Any) -> str | None:
    """Why ``model``'s offset has no Wald bound, or ``None`` where it has
    one."""
    name = own_name(model.dist)
    if model.weighted:
        return (
            "a weighted fit's Wald bounds use the robust covariance, which "
            "is not built for the offset. Use method='bootstrap' or 'bca' "
            "(weights refuse the likelihood-ratio bound)."
        )
    if name in ALWAYS_REGULAR:
        return None
    if name in SHAPE_ABOVE_2:
        shape = SHAPE_ABOVE_2[name]
        value = float(model.params[model.dist.param_map[shape]])
        if value > 2:
            return None
        return (
            f"the threshold of a {name} is a regular parameter, with a "
            f"finite Fisher information, only where its shape {shape} is "
            f"above 2 (Smith 1985, Biometrika 72); here {shape} = "
            f"{value:.4g}, where the estimate of gamma is not "
            "asymptotically normal."
        )
    if name == "Exponential":
        return (
            "an Exponential's density is positive at its threshold (k = 1 "
            "in Smith 1985, Biometrika 72): the estimate of gamma is the "
            "smallest observation, which converges at rate n to a "
            "non-normal law, and its Fisher information is infinite."
        )
    return (
        f"the regularity of the threshold (a finite Fisher information; "
        f"Smith 1985, Biometrika 72) is established here for the "
        f"{', '.join(SHAPE_ABOVE_2)} (shape above 2) and the "
        f"{', '.join(ALWAYS_REGULAR)}, not for the {name}."
    )


def param_cb(model: Any, alpha_ci: float, bound: str) -> npt.NDArray:
    """``param_cb("gamma", method="wald")``: ``[lower, upper]``, or the
    one bound asked for."""
    from ._likelihood_ratio_extended import ExtendedLikelihoodRatio

    why = refusal(model)
    if why is not None:
        instead = "" if model.weighted else " " + INSTEAD
        raise ValueError(
            f"{model.dist.name}.param_cb('gamma') has no Wald bound: "
            f"{why}{instead}"
        )
    search = ExtendedLikelihoodRatio(model)
    j = search._gamma_idx
    var = float(search.hess_inv[j, j])
    if not (np.isfinite(var) and var > 0):
        raise ValueError(
            f"{model.dist.name}.param_cb('gamma') has no Wald bound here: "
            "the observed information over the parameters, the offset's "
            "among them, is not positive definite at the estimate. " + INSTEAD
        )
    signs = np.array([-1.0, 1.0]) if bound == "two-sided" else None
    alpha = alpha_ci / 2 if bound == "two-sided" else alpha_ci
    if signs is None:
        signs = np.array([-1.0 if bound == "lower" else 1.0])
    out = float(model.gamma) + signs * float(ndtri(1 - alpha)) * np.sqrt(var)
    from .parametric import _offset_upper

    # The offset's upper limit: the smallest value that constrains it (an
    # exact failure, a left-censoring time, an interval's upper end)
    edge = float(_offset_upper(model.data, bool(model.zi)))
    if signs[-1] > 0 and out[-1] >= edge:
        warnings.warn(
            f"The Wald upper bound on gamma, {out[-1]:.6g}, is at or above "
            f"{edge:.6g}, the smallest failure (or left-censoring time, or "
            "interval's upper end): outside the parameter space, where "
            "gamma is below it. It is reported as computed; method='lr' "
            "gives a bound inside the space.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    return out
