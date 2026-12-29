from numpy import ndarray

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.regression.accelerated_life.lifemodel import (
    LifeModel,
    LinearForm,
)


class InverseExponential_(LifeModel):
    r"""
    The inverse exponential life model: the Arrhenius law written for the
    rate rather than the life,

    .. math::
        L(V) = \frac{1}{b\, e^{a / V}}.

    Parameters (as the fitted model reports them):

    - ``a``: the temperature sensitivity, with ``V`` in kelvin: the rate
      ``1 / L`` grows as :math:`e^{a / V}`, so with ``a < 0`` the rate rises
      (life falls) with temperature.
    - ``b`` (> 0): the rate as ``V`` grows without bound.

    It is :class:`Exponential` with ``b`` replaced by ``1 / b`` and ``a``
    by ``-a``: the same fits, a different parameterisation.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import life_models
    >>> life_models.InverseExponential.phi(np.array([300.0]), -3000.0, 1.0)
    array([22026.46579481])
    """

    kelvin_stress_columns = (0,)
    phi_takes_rows = True
    log_scale_parameters = ("b",)
    activation_parameter = ("a", -1.0)

    def __init__(self) -> None:
        super().__init__(
            "InverseExponential",
            {"a": 0, "b": 1},
            ((None, None), (0, None)),
        )

    def phi(self, Z: ndarray, *params: float) -> ndarray:
        # One exponent, which e^(a / Z) alone can overflow (#634)
        return self._phi_from_log_life(Z, params)

    def log_life(self, Z: ndarray, *params: float) -> ndarray:
        return -(params[1] + params[0] / Z)

    def phi_init(self, life: float, Z: ndarray) -> list[float]:
        Z = Z.flatten()
        a, b = np.polyfit(1.0 / Z, np.log(1.0 / life), 1)
        return [a, np.exp(b)]

    def _linear_form(self) -> LinearForm:
        return LinearForm("b", (("a", "inverse"),), signs=(-1, -1))


InverseExponential = InverseExponential_()


class ExponentialLifeModel_(LifeModel):
    r"""
    The exponential (Arrhenius) life model, for thermally activated
    failure (chemical reaction, diffusion, electromigration):

    .. math::
        L(V) = b\, e^{a / V},

    with ``V`` the absolute temperature, in kelvin.

    Parameters (as the fitted model reports them):

    - ``a``: the activation energy over Boltzmann's constant,
      :math:`E_a / k_B`, in kelvin; the activation energy in electronvolts
      is ``a * 8.617e-5``. The acceleration factor from temperature
      :math:`V_1` to :math:`V_2` is :math:`e^{a (1/V_1 - 1/V_2)}`.
    - ``b`` (> 0): the life as the temperature grows without bound (the
      pre-exponential factor).

    In ``surpyval.life_models`` it is ``Exponential``; at the top level
    that name is the distribution. ``life_models.Arrhenius`` is another
    name for it: a model built with it saves and loads as ``Arrhenius``
    and is otherwise identical.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import life_models
    >>> T = np.array([358.0, 398.0])  # 85 and 125 degrees C
    >>> life_models.Exponential.phi(T, 8000.0, 1e-5).round(1)
    array([50687.9,  5364.6])
    """

    kelvin_stress_columns = (0,)
    phi_takes_rows = True
    log_scale_parameters = ("b",)
    activation_parameter = ("a", 1.0)

    def __init__(self, name: str = "Exponential") -> None:
        super().__init__(
            name,
            {"a": 0, "b": 1},
            ((None, None), (0, None)),
        )

    @property
    def canonical_name(self) -> str:
        # The same for both names of the model (``Arrhenius`` is another
        # name for ``Exponential``).
        return "Exponential"

    def phi(self, Z: ndarray, *params: float) -> ndarray:
        # One exponent, which e^(a / Z) alone can overflow (#634)
        return self._phi_from_log_life(Z, params)

    def log_life(self, Z: ndarray, *params: float) -> ndarray:
        return params[1] + params[0] / Z

    def phi_init(self, life: float, Z: ndarray) -> list[float]:
        Z = Z.flatten()
        a, b = np.polyfit(1.0 / Z, np.log(life), 1)
        return [a, np.exp(b)]

    def _linear_form(self) -> LinearForm:
        return LinearForm("b", (("a", "inverse"),))


ExponentialLifeModel = ExponentialLifeModel_()
#: The exponential life model by the name it is known by for temperature:
#: the Arrhenius model. The same model under another name; a model built
#: with it carries the name (its repr, what it saves as).
ArrheniusLifeModel = ExponentialLifeModel_("Arrhenius")
