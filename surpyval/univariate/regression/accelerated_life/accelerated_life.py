import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import (
    OptimisedFitMixin,
)
from surpyval.utils.aliases import family_name
from surpyval.utils.distribution_argument import require_distribution

from ..kinds import ACCELERATED_LIFE
from .lifemodel import LifeModel
from .parameter_substitution import ParameterSubstitutionFitter

# Map each supported distribution to its life parameter name and any
# transforms needed to convert between the life-model output space and
# the distribution's native parameter space.
_LIFE_PARAM_MAP = {
    # The Exponential's native parameter is ``failure_rate`` (the rate,
    # lambda); the life model produces a characteristic *life* (mean time), so
    # the two transforms convert life <-> rate via ``1 / x``.
    "Exponential": ("failure_rate", lambda x: 1.0 / x, lambda x: 1.0 / x),
    "Normal": ("mu", None, None),
    "Weibull": ("alpha", None, None),
    "Gumbel": ("mu", None, None),
    "Logistic": ("mu", None, None),
    "LogNormal": ("mu", np.log, np.exp),
    # The Gamma's ``beta`` is also a rate (the survival is a function of
    # ``beta * x``), so it too is the reciprocal of the modelled life.
    "Gamma": ("beta", lambda x: 1.0 / x, lambda x: 1.0 / x),
}

# How the life parameter follows from the life model's life L(Z), as the
# fitted model prints it in place of a value (#489).
_LIFE_RELATION = {
    "Exponential": "1 / L(Z)",
    "LogNormal": "ln L(Z)",
    "Gamma": "1 / L(Z)",
}


def AcceleratedLife(
    distribution: OptimisedFitMixin, life_model: LifeModel
) -> ParameterSubstitutionFitter:
    """
    Create an Accelerated Life fitter for the given distribution and
    life model.

    Parameters
    ----------
    distribution : ParametricFitter
        A surpyval parametric distribution (e.g. ``Weibull``, ``LogNormal``).
    life_model : LifeModel
        A stress-relationship model (e.g. ``Power``, ``Eyring``).

    Returns
    -------
    ParameterSubstitutionFitter
        A configured fitter with a ``.fit(x, Z, ...)`` method.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Weibull
    >>> from surpyval import AcceleratedLife
    >>> from surpyval.life_models import Power
    >>> np.random.seed(1)
    >>> stress = np.repeat([20.0, 30.0, 40.0], 40).reshape(-1, 1)
    >>> x = Weibull.random(120, 10, 3) * (100.0 / stress[:, 0])
    >>> model = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
    >>> model.params.round(3)
    array([  1.   ,   2.831, 558.686,  -0.828])
    """
    require_distribution(
        distribution, "AcceleratedLife", "AcceleratedLife({}, life_model)"
    )
    # By its canonical name: an alias (Gauss, Galton) is its distribution
    # and one of the user's own has the parameters of the one it is built on
    family = family_name(distribution)
    if family not in _LIFE_PARAM_MAP:
        supported = list(_LIFE_PARAM_MAP.keys())
        raise ValueError(
            f"Distribution '{distribution.name}' is not supported by "
            f"AcceleratedLife. Supported distributions: {supported}"
        )

    life_param, transform, inv_transform = _LIFE_PARAM_MAP[family]
    name = f"{distribution.name}{life_model.name}AL"

    return ParameterSubstitutionFitter(
        kind=ACCELERATED_LIFE,
        name=name,
        distribution=distribution,
        life_model=life_model,
        life_parameter=life_param,
        param_transform=transform,
        inverse_param_transform=inv_transform,
        life_relation=_LIFE_RELATION.get(family, "L(Z)"),
    )
