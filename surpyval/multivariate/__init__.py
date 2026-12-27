"""Multivariate (jointly-modelled, correlated) survival models.

This module opens the ``multivariate`` outcome-dimension axis of
``MODEL_ATLAS.md``: several correlated event-time series modelled jointly.
v1 provides bivariate **copulas** built on top of the existing univariate
surpyval distributions, with full censoring and truncation support in the
joint likelihood.

Accessed as a package, mirroring ``surpyval.recurrent``::

    import surpyval as surv
    from surpyval.multivariate import Clayton

    model = Clayton.fit(
        [x1, x2], margins=[surv.Weibull, surv.LogNormal], c=[c1, c2]
    )
    model.kendall_tau()
    model.random(1000)
"""

from .nonparametric import (
    BivariateNonParametric,
    BivariateTurnbull,
    BivariateTurnbullModel,
    Dabrowska,
)
from .parametric import (
    AMH,
    Clayton,
    Copula,
    CopulaModel,
    CopulaRegression,
    CopulaRegressionModel,
    Frank,
    Gaussian,
    Gumbel,
    Independence,
    Joe,
    MultivariateSurpyvalData,
    StudentT,
    Vine,
)

__all__ = [
    "Copula",
    "CopulaModel",
    "CopulaRegression",
    "CopulaRegressionModel",
    "MultivariateSurpyvalData",
    "Independence",
    "Clayton",
    "Gumbel",
    "Frank",
    "Gaussian",
    "Joe",
    "AMH",
    "StudentT",
    "Vine",
    "Dabrowska",
    "BivariateNonParametric",
    "BivariateTurnbull",
    "BivariateTurnbullModel",
]
