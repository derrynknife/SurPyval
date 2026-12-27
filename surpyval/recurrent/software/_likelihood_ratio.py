"""The likelihoods the software reliability models' likelihood-ratio
bounds search, as the one front door takes them
(``surpyval._likelihood_ratio.profile.profile_bounds``).

The bound at level ``alpha_ci`` on a parameter ``psi`` is the set of
values whose profile deviance, ``2[l(theta_hat) - sup{l(theta) : psi}]``,
is below the chi-squared(1) quantile (Cox and Hinkley 1974, section 9.3;
Meeker and Escobar 1998, section 8.3). Where the likelihood's supremum
along a side is the limit of the family at an edge of its space (the
Littlewood-Verrall model's ``alpha`` growing without bound; the
Jelinski-Moranda rate ``phi`` falling to 0 as ``N`` grows), that limit is
given to the searches as the family's (``_lr_limit_nlls``): where its
deviance is below the quantile, members as near it as any are in the
region, and the side is the edge.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from surpyval.univariate.regression._likelihood_ratio import (
    LikelihoodRegion,
    RegionProblem,
)


class _Limits:
    """A family's limits at the edges of its parameters' space, as the
    searches read them (``LikelihoodProblem.limit_nlls``): the negative
    log-likelihood at each, by the side ``(idx, direction)`` of a
    parameter's interval that runs to it."""

    def __init__(self, nlls: dict[tuple[int, float], float]) -> None:
        self.nlls = nlls

    def _lr_limit_nlls(
        self, neg_ll: Any, params: Any, data: Any = None
    ) -> dict:
        return dict(self.nlls)


class _PsiProblem(RegionProblem):
    """The Littlewood-Verrall likelihood over ``[alpha, beta0, beta1]``,
    defined where ``psi`` is positive at every failure: at the first and
    at the gap after the last (it is linear in ``i**power`` between)."""

    def support(self) -> Callable[[np.ndarray], np.ndarray] | None:
        return cast(_PsiRegion, self.region).support


class _PsiRegion(LikelihoodRegion):
    _problem_class = _PsiProblem
    support: Callable[[np.ndarray], np.ndarray]


def littlewood_verrall_region(model: Any) -> LikelihoodRegion:
    """The likelihood-ratio searches over ``[alpha, beta0, beta1]`` of a
    fitted Littlewood-Verrall model.

    As ``alpha`` grows with ``psi / alpha`` held, the model tends to
    exponential gaps with means ``m(i) = m0 + m1 i**power`` (no scatter in
    the rates), and ``beta0 = alpha m0``, ``beta1 = alpha m1`` run to
    infinity with the signs of ``m0`` and ``m1``: those sides, and
    ``alpha``'s upper side, run to that limit, fitted to the data
    (``_Gaps.limit_fit``). The other sides of ``beta0`` and ``beta1``
    run to it too, with ``m0`` or ``m1`` held to the other sign
    (``_Gaps.limit_fit_held``): ``psi`` must stay positive at the first
    gap and the last, so a ``beta0`` running to minus infinity takes
    ``beta1`` and ``alpha`` to infinity with it (a finite ``alpha``
    there gives the gaps after the first no density). Dev's walk read
    a ``beta0`` profile level at 0.2942, that limit's deviance, as the
    edge; without a limit there the side search read the arithmetic
    giving way at ``alpha`` near 1e36 as a crossing at -1e23."""
    data = model._data

    def neg_ll(theta: np.ndarray) -> float:
        alpha, beta0, beta1 = (float(v) for v in theta)
        first, last = data.ends(beta0, beta1)
        if not (alpha > 0 and first > 0 and last > 0):
            return np.inf
        return -data.log_likelihood(alpha, first, last)

    try:
        cov = model.covariance()
    except ValueError:
        # (no covariance: the searches go on without the Wald scale)
        cov = None
    region = _PsiRegion(
        neg_ll,
        model.params,
        list(model.parameter_names),
        model._parameter_bounds(),
        set(),
        cov,
    )
    region.support = lambda theta: np.array(
        data.ends(float(theta[1]), float(theta[2]))
    )
    # The likelihood at 50 digits, for the check of a far root
    region.mp_neg_ll = lambda theta: -data.mp_log_likelihood(*theta)
    ll, first, last = data.limit_fit()
    m0, m1 = data.betas(first, last)
    nlls = {(0, 1.0): -ll}
    for idx, m in ((1, m0), (2, m1)):
        if m != 0:
            nlls[(idx, float(np.sign(m)))] = -ll
            # Against its sign, the coefficient held there
            nlls[(idx, -float(np.sign(m)))] = -data.limit_fit_held(idx)
    region.dist = _Limits(nlls)
    return region


def scatter_region(
    model: Any, at: np.ndarray, covariance: Callable[[], np.ndarray]
) -> LikelihoodRegion:
    """The likelihood-ratio searches of a Littlewood-Verrall ``model``'s
    predictions, over ``(s, first, last)``: ``s = 1 / alpha`` and ``psi /
    alpha`` at the first gap and at the next (``model._now``), with ``at``
    the fit there. The model's limit, exponential gaps with those means, is
    at ``s = 0``, an end of the range like any other, so a prediction's
    extreme is found there too where the limit is in the region."""
    data = model._data

    def neg_ll(theta: np.ndarray) -> float:
        s, first, last = (float(v) for v in theta)
        if not (s >= 0 and first > 0 and last > 0):
            return np.inf
        if s == 0:
            return -data.limit_log_likelihood(first, last)
        mean = data.psi(first, last)
        with np.errstate(all="ignore"):
            value = (
                np.sum(
                    -np.log(mean[:-1])
                    - (1.0 / s + 1.0) * np.log1p(s * data.t / mean[:-1])
                )
                - np.log1p(s * data.since / mean[-1]) / s
            )
        return -float(value) if np.isfinite(value) else np.inf

    try:
        cov = covariance()
    except ValueError:
        # (no covariance: the searches go on without the Wald scale)
        cov = None
    return LikelihoodRegion(
        neg_ll,
        at,
        ["1 / alpha", "first", "last"],
        [(0, None), (0, None), (0, None)],
        set(),
        cov,
    )
