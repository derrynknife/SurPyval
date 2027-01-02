"""The robust (sandwich) covariance of a parametric fit with weights ``w``.

A weighted maximum likelihood fit maximises the pseudo-likelihood
``sum_i n_i w_i l_i(theta)``, whose inverse Hessian ``H^-1`` is not the
covariance of the estimate: it treats each weight as that many units
seen. The robust covariance is ``H^-1 (sum_i n_i w_i^2 s_i s_i') H^-1``,
``s_i`` the score of one unit of row ``i`` (Huber, 1967; Binder, 1983),
as R's ``survreg(..., weights = w, robust = TRUE)`` computes it. It is
``covariance()``, and is carried to every Wald bound (``cb``,
``param_cb``, ``quantile_cb``, ...) by the delta method as the classical
covariance is. ``hess_inv`` stays what its name says, the inverse Hessian
of the weighted log-likelihood (R's ``naive.var``), which is not a
variance of the estimate.

The scores add up to 0 at the estimates, so where the units are too few for
the parameters the sandwich is singular, and the model has no covariance
(``weights.units_too_few``, #2500).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from surpyval.utils.weights import (
    as_weighted,
    effective_sample_size,
    mean_weight,
    refuse_weighted,
    row_scores,
    sandwich,
    units_too_few,
    warn_if_few_effective,
    what_rows_are,
)


def check_weighted_fit(
    surv_data: Any, how: str, has_a_variance: bool = True
) -> None:
    """Refuse a weighted fit by a method other than maximum likelihood,
    and warn where the weights leave few effective units."""
    if not surv_data.weighted:
        return
    if how != "MLE":
        raise refuse_weighted(
            f"how={how!r}",
            "probability plotting, moments, mean square error and product "
            "spacings have no robust variance for weighted data",
            "Fit with how='MLE' (the default), which takes w.",
        )
    if has_a_variance:
        # (a Uniform has none that few units could make poor)
        warn_if_few_effective(surv_data.n, surv_data.w)


def searched_neg_ll(model: Any) -> float:
    """The negative log-likelihood of a fitted ``model`` on the scale that a
    search has it on, with the weights scaled to a mean of 1
    (:func:`make_robust` states it with the weights as given). A family's
    limit, or a fit from another start, is a finished model that is compared
    with a search's own value: how large the weights are must not decide
    which is higher.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.univariate.parametric._weighted import searched_neg_ll
    >>> x = list(range(3, 23))
    >>> alike = sp.Exponential.fit(x, w=[5.0] * 20)
    >>> plain = sp.Exponential.fit(x)
    >>> round(searched_neg_ll(alike) - plain.neg_ll(), 9)
    0.0
    """
    value = float(model._neg_ll)
    if not model.weighted:
        return value
    data = model.surv_data
    return value / mean_weight(data.n, data.w)


def make_robust(model: Any) -> None:
    """Give a parametric ``model`` fitted to weighted data its robust
    covariance: ``covariance()`` becomes the sandwich, which every Wald
    bound uses. ``hess_inv`` is the inverse Hessian of the weighted
    log-likelihood with the weights as given (its value is reported with
    them, below), the distribution's block: R's ``naive.var``. The offset
    ``gamma`` is held at its estimate, as for the classical covariance."""
    data = model.surv_data
    model.weighted = True
    model.effective_n = effective_sample_size(data.n, data.w)
    # The fit searched with the weights scaled to sum to the units
    # (``likelihood_weights``); its value, and how far below the maximum it
    # can be, are reported with the weights as given.
    scale = mean_weight(data.n, data.w)
    if getattr(model, "_neg_ll", None) is not None:
        model._neg_ll = as_weighted(model._neg_ll, data.n, data.w)
    model.maximum_gap = as_weighted(model.maximum_gap, data.n, data.w)
    cov = model._covariance
    if cov is None:
        return
    dist = model.dist
    n_core = len(model.params)
    theta = [*model.params]
    if model.lfp:
        theta.append(model.lfp_p)
    if model.zi:
        theta.append(model.f0)
    lfp, zi, gamma = model.lfp, model.zi, model.gamma
    f0_hat, p_hat = model.f0, model.lfp_p

    def loglik(d: Any, th: Any) -> Any:
        rest = [th[i] for i in range(n_core, len(theta))]
        f0 = rest.pop() if zi else f0_hat
        p = rest.pop() if lfp else p_hat
        core = [th[i] for i in range(n_core)]
        return dist._log_likelihood(d, *core, gamma, f0, p, hr=model.hr)

    scores = row_scores(loglik, data, np.asarray(theta, dtype=float))
    weights = data.likelihood_weights
    bread = np.asarray(cov, dtype=float)
    robust = sandwich(bread, scores, data.n, weights)
    if model._event_counts is None:
        # (a probability's is nan on purpose where every outcome is one)
        model._too_few_units = units_too_few(
            bread, scores, data.n, weights, what_rows_are(data)
        )
    model._covariance = None if model._too_few_units else robust
    # The fit's Hessian is of the weights scaled to sum to the units; with
    # the weights as given it is ``scale`` times that.
    classical = np.asarray(cov, dtype=float)[:n_core, :n_core] / scale
    model.hess_inv = classical.copy()
