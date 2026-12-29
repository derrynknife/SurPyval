from typing import Any

import numpy.typing as npt

from surpyval.utils.surpyval_data import SurpyvalData

"""Closed-form maximum likelihood estimation.

A few distributions have an exact analytic MLE for particular data
shapes -- the Exponential's events-over-exposure ratio, the Normal's
mean and standard deviation. Where one applies it is not merely faster
than the optimiser ladder, it is exact, so there is no reason to seed an
initial guess and iterate.

A distribution opts in by defining ``_closed_form_mle(data)``, which
returns either the parameter vector or ``None`` to mean "not solvable in
closed form for *this* data; use the optimiser". Returning ``None``
rather than raising keeps the applicability condition next to the
computation that relies on it, so the two cannot drift apart, and leaves
exceptions to mean what they have always meant: the fit is impossible,
not merely non-analytic.

The result is completed here rather than by each distribution, so every
closed-form fit carries the same information as an optimised one --
``_neg_ll`` and a parameter covariance. Without them ``aic``, ``bic``,
``aic_c`` and ``cb`` break on the fitted model.
"""

import numpy as onp
from autograd import hessian
from numpy.linalg import LinAlgError, inv

import surpyval.utils.boxed_numpy as np
from surpyval.utils.linalg import finite_pinv


def _neg_ll_at(dist: Any, data: SurpyvalData, params: npt.NDArray) -> float:
    """The model's negative log-likelihood at ``params`` (no offset,
    zero-inflation or limited-failure component -- the closed-form gate
    excludes all three)."""
    return dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0)


def parameter_covariance(
    dist: Any, data: SurpyvalData, params: npt.NDArray
) -> npt.NDArray | None:
    """Asymptotic parameter covariance, the inverse observed information.

    Computed directly in the natural parameter space: the closed-form
    gate rules out fixed, offset, limited-failure and zero-inflation
    parameters, so there is no transform to undo and no delta step --
    unlike the optimiser path, which must work in the unbounded
    transformed space it searched.
    """
    from numdifftools import Hessian  # type: ignore

    params = onp.asarray(params, dtype=float)

    def fun(p: npt.NDArray) -> Any:
        return _neg_ll_at(dist, data, p)

    with onp.errstate(all="ignore"):
        information = onp.atleast_2d(hessian(fun)(params))
        # autograd propagates nan through infinite truncation bounds even
        # where they cannot affect the derivative (the caveat noted at the
        # top of ``mle.py``), and a corrupted primitive shows up as
        # asymmetry (#270). Either way, recompute numerically rather than
        # invert nonsense.
        asymmetric = onp.max(
            onp.abs(information - information.T)
        ) > 1e-4 * max(onp.max(onp.abs(information)), 1.0)
        if onp.isnan(information).any() or asymmetric:
            information = onp.atleast_2d(Hessian(fun)(params))
        if onp.isnan(information).any():
            return None
        try:
            cov = inv(information)
        except LinAlgError:
            cov = finite_pinv(information)
        if onp.isnan(cov).any():
            try:
                cov = finite_pinv(information)
            except LinAlgError:
                return None
    return cov


def closed_form_results(
    dist: Any,
    data: SurpyvalData,
    params: npt.NDArray,
    optimizer: str = "closed-form",
) -> Any:
    """Complete a closed-form parameter vector into a full results dict.

    Mirrors what the optimiser path returns, so a closed-form fit
    supports the same model methods.
    """
    params = onp.atleast_1d(onp.asarray(params, dtype=float))
    with onp.errstate(all="ignore"):
        neg_ll = float(_neg_ll_at(dist, data, params))

    try:
        cov = parameter_covariance(dist, data, params)
    except (LinAlgError, ValueError, FloatingPointError):
        cov = None

    # Not every MLE is regular. The Uniform's is an order statistic --
    # the estimate sits *on* the support edge rather than at an interior
    # stationary point -- so the observed information is not positive
    # definite and its inverse carries negative variances. Reporting that
    # would turn into silent nan confidence bounds downstream, so no
    # covariance is offered at all and ``cb`` refuses with its usual
    # message.
    if cov is not None:
        diagonal = onp.diag(onp.atleast_2d(cov))
        if not onp.isfinite(diagonal).all() or (diagonal <= 0).any():
            cov = None

    return {
        "params": params,
        "gamma": 0.0,
        "f0": 0.0,
        "lfp_p": 1.0,
        "_neg_ll": neg_ll,
        "log_likelihood": -neg_ll,
        "_covariance": cov,
        "hess_inv": cov,
        "res": None,
        "optimizer": optimizer,
        # A formula's answer is the maximum itself, over every parameter
        # value and not only a point where the slope is 0:
        # - Exponential: d ln(rate) - rate * exposure is strictly concave;
        # - Normal, LogNormal: for any spread the sum of squares is least
        #   at the mean, and there -N ln(sd) - SS / (2 sd^2) rises up to
        #   the formula's sd and falls after it;
        # - InverseGaussian: for any lam the exponent is highest at the
        #   mean, and there N ln(lam) / 2 - lam * S / 2 is strictly concave;
        # - Uniform: every row's density falls as either end moves away
        #   from the data, and is 0 once an end is inside them.
        "maximum_gap": 0.0 if optimizer == "closed-form" else None,
    }


def at_an_end_results(
    dist: Any, data: SurpyvalData, params: npt.NDArray
) -> Any:
    """The results of a fit whose answer ``params`` is an end of the range
    of a parameter, under which the data are certain: the highest any
    likelihood of counts can be, a log-likelihood of 0. A likelihood that
    rises to an end has no curvature there to give a variance, so that is
    ``nan``, as is every Wald bound."""
    params = onp.atleast_1d(onp.asarray(params, dtype=float))
    none = onp.full((params.size, params.size), onp.nan)
    neg_ll = float(_neg_ll_at(dist, data, params))
    return {
        "params": params,
        "gamma": 0.0,
        "f0": 0.0,
        "lfp_p": 1.0,
        "_neg_ll": neg_ll,
        "log_likelihood": -neg_ll,
        "_covariance": none,
        "hess_inv": none,
        "res": None,
        "optimizer": "closed-form",
        "maximum_gap": 0.0,
        # (no law, of the family or not, is above it)
        "_proven": True,
    }


def exact_results(
    dist: Any,
    data: SurpyvalData,
    params: npt.NDArray,
    share: float,
    proven: bool,
) -> Any:
    """The results of a fit whose ends of the support ``params`` are read off
    the data, with a limited ``share`` of units that fail
    (``Uniform_._exact_mle``). There is no covariance: at an end the
    likelihood has a slope and no curvature to give one."""
    params = onp.atleast_1d(onp.asarray(params, dtype=float))
    with onp.errstate(all="ignore"):
        neg_ll = float(dist._neg_ll_func(data, *params, 0.0, 0.0, share))
    return {
        "params": params,
        "gamma": 0.0,
        "f0": 0.0,
        "lfp_p": float(share),
        "_neg_ll": neg_ll,
        "log_likelihood": -neg_ll,
        "_covariance": None,
        "hess_inv": None,
        "res": None,
        "optimizer": "closed-form",
        "maximum_gap": 0.0 if proven else None,
        "_proven": proven,
    }


def entry_times(data: SurpyvalData) -> npt.NDArray:
    """Left-truncation times with non-finite entries replaced by 0.

    ``-inf`` marks "not truncated"; for a lifetime distribution supported
    on ``[0, inf)`` that is entry at time zero, which is what the
    exposure calculation needs (``x - tl`` would otherwise be infinite).
    """
    tl = onp.asarray(data.t[:, 0], dtype=float)
    return onp.where(onp.isfinite(tl), tl, 0.0)


def is_uncensored_and_untruncated(data: SurpyvalData) -> bool:
    """Every observation exact, with no truncation of either kind."""
    return bool(
        (onp.asarray(data.c) == 0).all()
        and onp.isneginf(onp.asarray(data.t[:, 0])).all()
        and onp.isposinf(onp.asarray(data.t[:, 1])).all()
    )


def weighted_mean_and_std(
    values: npt.NDArray, n: npt.NDArray
) -> npt.NDArray | None:
    """MLE mean and standard deviation (dividing by the total weight, not
    by ``total - 1``), or ``None`` if the spread is degenerate."""
    values = onp.asarray(values, dtype=float)
    n = onp.asarray(n, dtype=float)
    total = n.sum()
    if not total > 0:
        return None
    mu = (n * values).sum() / total
    var = (n * (values - mu) ** 2).sum() / total
    if not var > 0:
        # sigma is bounded strictly positive; a degenerate sample has no
        # interior maximum, so leave it to the optimiser to report.
        return None
    return onp.array([mu, onp.sqrt(var)])


__all__ = [
    "at_an_end_results",
    "closed_form_results",
    "entry_times",
    "exact_results",
    "is_uncensored_and_untruncated",
    "parameter_covariance",
    "weighted_mean_and_std",
    "np",
]
