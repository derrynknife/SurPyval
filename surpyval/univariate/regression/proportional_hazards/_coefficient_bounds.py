"""The confidence bounds on a Cox model's coefficients (``param_cb``) that
are not a normal interval: by the partial likelihood ratio, and by the
case bootstrap.

**The partial likelihood ratio.** The values of a coefficient that the
likelihood-ratio test does not reject: those where the partial
log-likelihood, maximised over the other coefficients, is within half the
chi-squared critical value of its maximum (Cox 1972; Andersen, Borgan,
Gill and Keiding 1993, section VII.2.2; Venzon and Moolgavkar 1988 for the
profile), by the search that every model shares
(``surpyval._likelihood_ratio``), on the exact score. The log partial
likelihood is concave, so its profile is, and the values not rejected are
one interval, with an infinite end where a coefficient runs off.

**Firth's fit** maximises the partial likelihood times the square root of
the determinant of its information, and its bound is by the ratio of that
(Heinze and Schemper 2001), as its ``summary`` gives it.

**The case bootstrap** reads each refit's coefficient, the refits those of
``cb(method='bootstrap')`` (:mod:`._cox_bootstrap`); one that runs off to
infinity in a resample is taken there.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import caller_stacklevel


def partial_likelihood_region(model: Any) -> Any:
    """The shared likelihood-ratio search over a Cox ``model``'s partial
    likelihood, kept on it while its coefficients are as they are. An
    aliased coefficient is held (at 0, as the predictions take it)."""
    from .._likelihood_ratio import LikelihoodRegion

    params = np.asarray(model.params, dtype=float)
    at = np.nan_to_num(params, nan=0.0)
    point = at.tobytes()
    kept = model.__dict__.get("_lr_search")
    if kept is not None and kept.point == point:
        return kept

    def neg_ll(beta: npt.NDArray) -> float:
        return float(model.neg_ll_of(np.asarray(beta, dtype=float)))

    def score(beta: npt.NDArray) -> npt.NDArray:
        with np.errstate(all="ignore"):
            return np.atleast_1d(model.jac(np.asarray(beta, dtype=float))[0])

    model._lr_search = LikelihoodRegion(
        neg_ll,
        at,
        list(model.parameter_names),
        model._parameter_bounds(),
        set(np.flatnonzero(np.isnan(params)).tolist()),
        model._covariance,
        point,
        neg_ll_grad=score,
    )
    return model._lr_search


def lr_bound(
    model: Any, name: str, alpha_ci: float, bound: str
) -> npt.NDArray:
    """The bound(s) on the coefficient ``name`` by the partial likelihood
    ratio, or by the penalised one after Firth's fit."""
    from .._likelihood_ratio import profile_bounds

    if model.firth is None:
        return profile_bounds(
            partial_likelihood_region(model), name, alpha_ci, bound
        )
    from surpyval._likelihood_ratio.search import critical_value, signed_side

    from .cox_firth import firth_profile_ends

    level, side = signed_side(alpha_ci, bound)
    sides = {"two-sided": (-1.0, 1.0), "lower": (-1.0,), "upper": (1.0,)}
    ends = firth_profile_ends(
        model,
        list(model.parameter_names).index(name),
        critical_value(level, side),
        sides[side],
    )
    if np.any(np.isnan(ends)):
        warnings.warn(
            "The profile penalised-likelihood search for coefficient "
            f"{name!r} did not converge; nan is returned for its bound. "
            "method='bootstrap' gives a bound in its place.",
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )
    return np.array(ends, dtype=float)


def refit_coefficients(fit: Any) -> npt.NDArray:
    """A refit's coefficients: ``nan`` for one it could not estimate, and
    one that ran off at the infinity it ran to."""
    from surpyval._bootstrap import at_limit

    params = np.asarray(fit.params, dtype=float)
    if getattr(fit, "maximum", None) != "no finite maximum":
        return params
    se = np.asarray(
        fit._se if hasattr(fit, "_se") else fit.standard_errors(), dtype=float
    )
    return at_limit(params, np.flatnonzero(np.isnan(se) & ~np.isnan(params)))


def pseudo_likelihood_bound(
    model: Any,
    name: str,
    alpha_ci: float,
    bound: str,
    method: str,
    n_boot: Any,
    random_state: Any,
    resampling: Callable[[], Any],
) -> npt.NDArray:
    """The Wald, ``"bootstrap"`` or ``"bca"`` bound(s) on the coefficient
    ``name`` of a model whose estimating equations are no likelihood's
    score (Fine and Gray's weighted risk sets, or the events of one item
    taken together), from its robust covariance or the refits of the case
    bootstrap ``resampling()``, kept on it."""
    from surpyval.univariate._refit_bounds import RefitBounds
    from surpyval.utils.linalg import wald_bound_on_support

    from .._aliasing import aliased_bound

    names = list(model.parameter_names)
    if name not in names:
        raise ValueError(
            f"Unknown parameter {name!r}; expected one of {names}"
        )
    column = names.index(name)
    params = np.asarray(model.params, dtype=float)
    point = np.nan_to_num(params)

    def refits() -> RefitBounds:
        kept = model.__dict__.get("_coefficient_refits")
        if kept is None or kept.point != point.tobytes():
            kept = model._coefficient_refits = RefitBounds(
                resampling,
                point,
                g=refit_coefficients,
                alternative="method='wald'",
            )
        return kept

    def check() -> None:
        if method == "wald":
            model.covariance()
        else:
            refits().check(n_boot, random_state)

    aliased = aliased_bound(model, name, bound, check)
    if aliased is not None:
        return aliased
    if method == "wald":
        return wald_bound_on_support(
            float(params[column]),
            float(np.asarray(model.standard_errors())[column]) ** 2,
            None,
            None,
            alpha_ci,
            bound,
            name=name,
            advice="method='bootstrap' does not need it",
        )
    return resampled_bound(
        model,
        column,
        method,
        alpha_ci,
        bound,
        n_boot,
        random_state,
        refits(),
        "method='wald'",
    )


def resampled_bound(
    model: Any,
    column: int,
    kind: str,
    alpha_ci: float,
    bound: str,
    n_boot: Any,
    random_state: Any,
    rb: Any = None,
    use: str = "method='lr'",
) -> npt.NDArray:
    """The ``kind`` (``"bootstrap"`` or ``"bca"``) bound(s) on coefficient
    ``column``, from the refits kept on the model (``rb``, a Cox model's
    :func:`case_bootstrap`); ``use`` is the bound that needs none."""
    from ._cox_bootstrap import warn_unestimated

    rb = case_bootstrap(model) if rb is None else rb
    fits = rb.refits(n_boot, random_state)
    fits.warn(
        advice="treat the bounds as rough, and compare them with "
        f"{use}, which needs no refits",
        at_limit=True,
    )
    name = model.parameter_names[column]
    counts = np.zeros(np.size(model.params), dtype=int)
    counts[column] = sum(
        bool(np.isnan(np.asarray(f.params, dtype=float)[column]))
        for f in fits.fits
    )
    warn_unestimated(counts, len(fits.fits), model.parameter_names, use)
    out = rb.interval(
        kind,
        lambda params: [params[column]],
        [float(np.asarray(model.params, dtype=float)[column])],
        alpha_ci,
        bound,
        n_boot,
        random_state,
        fits,
        names=[name],
    )
    return np.atleast_1d(out[0])


def case_bootstrap(model: Any) -> Any:
    """The case bootstrap of a Cox ``model``, its refits kept on it while
    its coefficients are as they are."""
    from surpyval.univariate._refit_bounds import RefitBounds

    from ._cox_bootstrap import cox_resampling

    point = np.nan_to_num(np.asarray(model.params, dtype=float))
    kept = model.__dict__.get("_refit_bounds")
    if kept is None or kept.point != point.tobytes():
        kept = model._refit_bounds = RefitBounds(
            lambda: cox_resampling(model),
            point,
            g=refit_coefficients,
            alternative="method='lr'",
        )
    return kept
