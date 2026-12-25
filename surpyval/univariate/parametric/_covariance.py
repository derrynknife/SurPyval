"""What ``Parametric.covariance`` checks and says before it gives a fit's
covariance, and the covariance with the offset's row.

The inverse of the observed information is the covariance of the
estimates where the fit is at a maximum of its likelihood. Elsewhere it
can still be finite and look like any other, so the state of the fit
(``model.maximum``) is said with it.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.validation import no_covariance_error
from surpyval.utils.warnings import caller_stacklevel

#: The states of a fit that is not at a maximum, in words.
_NOT_AT_A_MAXIMUM = {
    "no finite maximum": (
        "the likelihood has no finite maximum, and the parameters are "
        "where the search stopped"
    ),
    "unverified": (
        "the search did not reach a point shown to be a maximum of the "
        "likelihood"
    ),
}


def refuse_unusable(cov: npt.NDArray) -> None:
    """Refuse a covariance that is not finite or not positive definite,
    the rows of held parameters (all 0) aside. It is judged as a
    correlation, so that the parameters' units do not decide."""
    cov = np.asarray(cov, dtype=float)
    if not np.isfinite(cov).all():
        raise no_covariance_error(
            "the observed information at the fit has no finite inverse"
        )
    free = np.any(cov != 0, axis=0)
    cov = cov[np.ix_(free, free)]
    if cov.size == 0:
        return
    var = np.diag(cov)
    if np.all(var > 0):
        sd = np.sqrt(var)
        lowest = np.linalg.eigvalsh(cov / sd[:, None] / sd[None, :])[0]
        # (a correlation's eigenvalues are known to a few units of 1e-16)
        if lowest > -len(var) * 4 * np.finfo(float).eps:
            return
    raise no_covariance_error(
        "the inverse of the observed information is not positive definite "
        "at the fit, which is no maximum of the likelihood there"
    )


def warn_of_the_fit(model: Any) -> None:
    """Warn where ``model``'s covariance is not to be read as usual: the
    fit is not at a maximum, or the information was taken by steps."""
    why = _NOT_AT_A_MAXIMUM.get(model.maximum)
    if why is not None:
        instead = (
            "report none"
            if model.weighted
            else "use the likelihood-ratio bounds (method='lr'), which do "
            "not lean on it, or report none"
        )
        warnings.warn(
            f"This {model.dist.name} fit is not at a maximum (model.maximum "
            f"is {model.maximum!r}): {why}. The covariance is the inverse of "
            "the curvature there, which is not the spread of the estimates, "
            f"so its standard errors mean little: {instead}.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )
    if model._covariance_by_steps:
        warnings.warn(
            f"The curvature of this {model.dist.name} fit's log-likelihood "
            "could not be differentiated exactly and was taken by finite "
            "differences instead: its standard errors have fewer digits "
            "than usual, about six where the likelihood is smooth. To "
            "check them, compare the Wald bounds with method='lr'.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )


def with_offset(model: Any) -> npt.NDArray:
    """The covariance over every fitted parameter, the offset's row last:
    the inverse of the observed information the Wald bound on ``gamma``
    uses (``_offset_wald``), where the threshold is a regular
    parameter."""
    from ._likelihood_ratio_extended import ExtendedLikelihoodRatio
    from ._offset_wald import INSTEAD, refusal

    if not model.offset:
        raise ValueError(
            "covariance(offset=True) needs a model fitted with an offset "
            "(offset=True in fit); this one has none, so covariance() is "
            "over every parameter it has."
        )
    if model._covariance is None:
        raise model._no_covariance_error()
    why = refusal(model)
    if why is not None:
        instead = "" if model.weighted else " For gamma itself: " + INSTEAD
        raise ValueError(
            f"There is no covariance with the offset's row: {why}{instead} "
            "covariance() gives the other parameters', with the offset "
            "held at its estimate."
        )
    model._ensure_surv_data()
    search = ExtendedLikelihoodRatio(model)
    order = list(search._core_idx)
    order += [j for j in (search._p_idx, search._f0_idx) if j is not None]
    order.append(search._gamma_idx)
    out = np.array(search.hess_inv, dtype=float)
    held = sorted(search._held)
    out[held, :] = out[:, held] = 0.0
    if not np.isfinite(out).all():
        raise ValueError(
            "There is no covariance with the offset's row: the observed "
            "information over the parameters, the offset's among them, is "
            "not positive definite at the fit, or one of them is on its "
            "bound. covariance() gives the other parameters', with the "
            "offset held at its estimate."
        )
    return out[np.ix_(order, order)]
