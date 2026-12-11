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

    def _lr_limit_nlls(self, neg_ll: Any, params: Any) -> dict:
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
    (``_Gaps.limit_fit``)."""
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
    ll, first, last = data.limit_fit()
    m0, m1 = data.betas(first, last)
    nlls = {(0, 1.0): -ll}
    for idx, m in ((1, m0), (2, m1)):
        if m != 0:
            nlls[(idx, float(np.sign(m)))] = -ll
    region.dist = _Limits(nlls)
    return region


class _ProfileRegion(LikelihoodRegion):
    """A ``LikelihoodRegion`` over one positive quantity whose deviances
    are measured from ``best``, the likelihood's maximum over the whole
    space, where that is not at a positive value of the quantity."""

    best: float | None = None

    def _lr_supremum_nll(self) -> float | None:
        found = super()._lr_supremum_nll()
        if self.best is None:
            return found
        own = -float(self.best)
        return own if found is None else min(found, own)


def profile_region(
    profile: Callable[[float], float],
    name: str,
    peak: float,
    limit: float | None = None,
    best: float | None = None,
) -> LikelihoodRegion:
    """The likelihood-ratio search over one positive quantity ``name``
    whose profile log-likelihood ``profile(value)`` (maximised over the
    rest in closed form) is greatest, over the positive values, at
    ``peak``. ``limit``, where given, is the profile log-likelihood as the
    quantity falls to 0, a limit of the family there (the
    Jelinski-Moranda model's ``phi`` as ``N`` grows without bound).
    ``best``, where given, is the greatest log-likelihood over the whole
    space, which the deviances are measured from where it is above the
    profile's at ``peak`` (the Jelinski-Moranda rate now, whose maximum
    is at 0 where the fit has found every fault)."""
    region = _ProfileRegion(
        lambda theta: -float(profile(float(theta[0]))),
        [peak],
        [name],
        [(0, None)],
        set(),
        None,
    )
    region.best = best
    if limit is not None:
        region.dist = _Limits({(0, -1.0): -float(limit)})
    return region
