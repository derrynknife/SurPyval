from typing import Any

from surpyval.univariate.parametric import (
    Exponential,
    Gamma,
    Gumbel,
    Logistic,
    LogNormal,
    Normal,
    Weibull,
)
from surpyval.utils.distribution_argument import require_distribution

from .aalen_additive import AalenAdditive, AalenAdditiveModel
from .additive_hazards import AdditiveHazards, AdditiveHazardsModel
from .additive_hazards_fitter import AdditiveHazardsFitter


def AH(distribution: Any) -> AdditiveHazardsFitter:
    """
    Create a parametric Additive Hazards fitter for the given distribution.

    Fits ``h(x | Z) = h_0(x) + beta'Z`` -- the covariate is a risk difference
    added to a parametric baseline hazard, rather than a multiplier as in the
    proportional hazards models.

    Parameters
    ----------
    distribution : ParametricFitter
        A surpyval parametric distribution (e.g. ``Weibull``, ``Exponential``).

    Returns
    -------
    AdditiveHazardsFitter
        A configured fitter with a ``.fit(x, Z, ...)`` method.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Weibull, AH
    >>> np.random.seed(1)
    >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
    >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
    >>> model = AH(Weibull).fit(x, Z=Z)
    >>> model.params.round(3)
    array([9.332, 1.851, 0.086])
    """
    require_distribution(distribution, "AH", "AH({})")
    return AdditiveHazardsFitter.create(distribution)


_create = AdditiveHazardsFitter.create

# Pre-built parametric additive hazards instances -- one per distribution.
ExponentialAH = _create(Exponential)
NormalAH = _create(Normal)
WeibullAH = _create(Weibull)
GumbelAH = _create(Gumbel)
LogisticAH = _create(Logistic)
LogNormalAH = _create(LogNormal)
GammaAH = _create(Gamma)

__all__ = [
    "AH",
    "AalenAdditive",
    "AalenAdditiveModel",
    "AdditiveHazards",
    "AdditiveHazardsFitter",
    "AdditiveHazardsModel",
    "ExponentialAH",
    "GammaAH",
    "GumbelAH",
    "LogisticAH",
    "LogNormalAH",
    "NormalAH",
    "WeibullAH",
]
