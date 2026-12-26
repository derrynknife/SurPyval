"""What is proven of a shared frailty fit, asked for after it: whether it is
the maximum (:func:`prove`), and whether there is one at all
(:func:`has_maximum`). For the models of ``frailty``, ``CoxFrailty`` and
``CompetingRisksFrailty``."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._variance_proof import (
    LINEAR_BASELINES,
    Cause,
    Ceiling,
    Layout,
    _endless,
    tied_at_the_end,
    without,
)

_COX = "CoxFrailtyModel"
_CAUSES = "CompetingRisksFrailty"
_MIXED = "CoxMixedEffectsModel"


def _layout_of(model: Any) -> "Layout | None":
    """The rows of a parametric fit, or ``None`` where they are of another
    kind (late entry, intervals, another baseline) or not kept."""
    if type(model).__name__ == _CAUSES:
        lik = model._lik
        if lik is None or lik.tl is not None:
            return None
        x, cause, n, Z, inv = lik.x, lik.cause, lik.n, lik.Z, lik.inv
        at = np.r_[_free_params(model)]
        causes = [
            Cause(p.dist.name, at[p.base], at[p.coef], p.kept)
            for p in lik.parts
        ]
    else:
        data = getattr(model, "_fit_data", None)
        if data is None or "rows" in data:
            return None
        x, n, Z, inv = data["x"], data["w"], data["Z"], data["inv"]
        cause = np.where(data["c"] == 0, 0, -1)
        beta = model.beta[np.isfinite(model.beta)]
        causes = [
            Cause(
                model.dist.name,
                model.dist_params,
                beta,
                np.arange(beta.size),
            )
        ]
    if any(one.name not in LINEAR_BASELINES for one in causes):
        return None
    seen = (n > 0) & ((x > 0) | (cause >= 0))
    if not np.all(x[seen] > 0):
        return None
    inv = np.unique(inv[seen], return_inverse=True)[1]
    return Layout(x[seen], cause[seen], n[seen], Z[seen], inv, causes)


def _free_params(model: Any) -> Any:
    """A competing-risks fit's parameters without the aliased ones, in the
    order of its likelihood."""
    params = np.asarray(model.params, dtype=float)
    return params[np.isfinite(params)]


def prove(model: Any) -> Ceiling:
    """The most that the log-likelihood can be above the fit's anywhere, a
    higher point where one is met, or why nothing is proven. It takes from a
    fifth of the fit's time to a few times it."""
    kind = type(model).__name__
    if kind == _MIXED:
        # (its log determinant moves with the best effects, and is neither
        # convex nor concave in the variances)
        return Ceiling(None, reason="a Laplace approximation")
    if kind == _COX:
        from ._cox_variance_proof import prove_cox

        return prove_cox(model)
    if kind == _CAUSES:
        from surpyval.univariate.competing_risks.regression.shared_frailty import (  # noqa: E501
            _prove,
        )

        if model._lik is None:
            return Ceiling(None, reason="the model has no data")
        found = {
            "maximum": model.maximum,
            "at": _free_params(model),
            "neg_ll": model._neg_ll,
        }
        return _prove(model._lik, found, in_fit=False)
    data = getattr(model, "_fit_data", None)
    if data is None:
        return Ceiling(None, reason="the model has no data")
    from .frailty_fitter import FrailtyFitter

    beta = model.beta[np.isfinite(model.beta)]
    nat = np.r_[model.dist_params, beta, model.theta]
    fitter = FrailtyFitter.create(model.dist, model.family)
    return fitter._prove(nat, data, in_fit=False)


def has_maximum(model: Any) -> "tuple[bool | None, str]":
    """Whether the data of a fit have a maximum of its likelihood, or
    ``None`` where that is not known, and why.

    - *Without a frailty* there is one or not whatever the variance: the
      parameters run off in the same directions at each of them, those that
      leave every failure's hazard as it is and lower another. So where the
      best fit without a frailty is proven, what is left is a variance
      without end.
    - *A Cox fit* always has a finite best variance (``_cox_variance_proof``,
      ``_cox_laplace``, and for the lognormal's Laplace approximation
      ``MixedCoxEngine.best_single``).
    - *An inverse Gaussian* one too (``_other_variance_proof``).
    - *Gamma, lognormal and positive stable*, with a Weibull or an
      Exponential baseline: where ``_variance_proof``'s ``P(0)`` is finite.
      It bounds the likelihood of a group with a failure, once ``theta`` runs
      to its end, but for a factor that goes to 0: ``nu``, its root, and
      ``alpha``. There is none where failures are together at the end of
      every group (:func:`tied_at_the_end`)."""
    if type(model).__name__ == _MIXED:
        return None, "only known for one random intercept: CoxFrailty"
    if type(model).__name__ == _COX:
        if model.maximum == "no finite maximum":
            return None, "a coefficient runs off"
        return True, "the best variance of a Cox fit is always finite"
    layout = _layout_of(model)
    if layout is None:
        return None, "not a proven kind of fit"
    family = getattr(model, "family", "gamma")
    atoms, phi = layout.atoms, layout.to_phi()
    if atoms.shape_at.size == len(layout.causes) and family != (
        "inverse_gaussian"
    ):
        data = getattr(model, "_fit_data", None)
        if data is None:
            lik = model._lik
            rows = lik.x, lik.cause >= 0, lik.n, lik.inv
        else:
            rows = data["x"], data["c"] == 0, data["w"], data["inv"]
        if tied_at_the_end(*rows):
            return False, "failures are together at the end of every group"
    if not np.all(np.isfinite(phi)):
        return None, "the fit has a parameter without end"
    with np.errstate(all="ignore"):
        if not np.isfinite(without(atoms, phi).top[0]):
            return None, "the fit without a frailty is not proven"
        if family == "inverse_gaussian":
            return True, "the best variance is always finite"
        if not np.isfinite(_endless(atoms, phi)):
            return None, "a variance without end"
    return True, "a variance without end has no likelihood"
