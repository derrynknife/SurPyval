from typing import Any

import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval.recurrent.parametric.counting_process import Boxable
from surpyval.utils.fitter import singleton_fitter

from .software_growth import GrowthNHPPFitter, half_time

#: ``lambda0 theta t`` below which the curve is the straight line
#: ``lambda0 t`` to every digit, and the product itself loses its own.
_NO_BEND = 1e-290


@singleton_fitter
class MusaOkumoto(GrowthNHPPFitter):
    """
    The Musa-Okumoto logarithmic Poisson execution time model, a
    non-homogeneous Poisson process with

    .. math::
        \\Lambda(t) = \\frac{\\log(1 + \\lambda_0 \\theta t)}{\\theta},
        \\qquad
        \\lambda(t) = \\frac{\\lambda_0}{1 + \\lambda_0 \\theta t}
        = \\lambda_0\\, e^{-\\theta \\Lambda(t)}.

    ``lambda0`` is the intensity at the start and ``theta`` its decay:
    each failure met (and its fault removed) lowers the intensity by the
    proportion ``theta``, so early fixes help most. The expected number
    of failures grows without limit (as the log of time), so the model
    has no total number of faults: it is an infinite-failure model, where
    ``GoelOkumoto`` and the S-shaped models are finite. ``MusaOkumoto``
    is an instance of this class; ``fit`` and ``from_params`` return a
    ``ParametricRecurrenceModel``.

    Data that show no growth have no positive ``theta``, and the fit is
    refused, saying so: no curve of the model is then more likely than a
    constant rate. Failures no earlier, on average, than a constant rate
    would have them mostly show none, but not always (one early failure of
    a system watched briefly can be enough), so every curve is compared with
    a constant rate. Where no
    system was watched from time 0 the fit is also refused if the failures
    thin out as fast as a rate of ``1 / t`` or faster, the model's other
    limit.

    References
    ----------
    Musa, J. D. and Okumoto, K. (1984), "A logarithmic Poisson execution
    time model for software reliability measurement", Proceedings of the
    7th International Conference on Software Engineering, 230-238.

    Examples
    --------
    >>> from surpyval.recurrent import MusaOkumoto
    >>> model = MusaOkumoto.from_params([2.0, 0.05])
    >>> model.cif([5, 10, 50]).round(3)
    array([ 8.109, 13.863, 35.835])
    >>> model.iif([5, 10, 50]).round(3)
    array([1.333, 1.   , 0.333])
    >>> model.inv_cif([8.109, 13.863]).round(2)
    array([ 5., 10.])
    """

    _no_estimate = "the decay theta"
    _edge = "theta falls to 0"
    _shape_parameter = "theta"
    _sooner = "lambda0 grows without bound"
    total_parameter = None
    _mean_time_decides = False
    _excess_decides = True
    _reciprocal_limit = True

    def _limits_to_beat(self, s: dict) -> list[float]:
        # (With no watch from time 0 the rate c / t is a limiting process)
        return [] if 0 in self._limits(s) else super()._limits_to_beat(s)

    def __init__(self) -> None:
        self.name = "Musa-Okumoto"
        self.parameter_names = ["lambda0", "theta"]
        self.has_scale = True
        self.bounds = ((0, None), (0, None))
        self.support = (0.0, np.inf)

    def _near_limits(
        self, params: npt.NDArray, start: float, end: float
    ) -> list[tuple[str, npt.NDArray]]:
        # (the scale is the rate at 0 of one, and of the other 1 / theta)
        rate = float(self.cif(end, *params)) / end
        if not 0 < rate * end < np.inf:
            # (at covariates of 0, far from the data's, no number is left)
            return []
        level = np.array([rate, 1e-9 / (rate * end)])
        limits = [(self._limit_name, level)]
        seen = float(self.cif(end, *params) - self.cif(start, *params))
        if start > 0 and seen > 0:
            theta = np.log(end / start) / seen
            steep = np.array([1e9 / (theta * start), theta])
            limits.append(("a rate falling as 1 / t", steep))
        return limits

    def cif(self, x: Boxable, *params: Boxable) -> Boxable:
        lambda0, theta = params
        bend = lambda0 * theta * x
        # A product that a float holds to no digits, or as 0, is no bend: a
        # constant rate (a baseline at covariates far from the data's)
        none = np.abs(bend) < _NO_BEND
        if not np.any(none):
            return np.log1p(bend) / theta
        held = np.where(none, 1.0, theta)
        return np.where(none, lambda0 * x, np.log1p(bend) / held)

    def iif(self, x: Boxable, *params: Boxable) -> Boxable:
        lambda0, theta = params
        return lambda0 / (1.0 + lambda0 * theta * x)

    def log_iif(self, x: Boxable, *params: Boxable) -> Boxable:
        lambda0, theta = params
        return np.log(lambda0) - np.log1p(lambda0 * theta * x)

    def inv_cif(self, N: Boxable, *params: Boxable) -> Boxable:
        lambda0, theta = params
        return np.expm1(theta * np.asarray(N, dtype=float)) / (lambda0 * theta)

    def _too_steep(self) -> str:
        """The refusal of failures that thin out faster than the model."""
        return (
            f"The failures thin out faster than the {self.name} model can: "
            "no system was watched from time 0, and the fitted likelihood "
            "is no higher than that of the model's limit, a rate falling "
            "as 1 / t. The likelihood then keeps rising as lambda0 grows "
            "without bound, so lambda0 and theta have no estimate. Fit "
            "GoelOkumoto or CoxLewis, whose rate can fall faster, or give "
            "each system's record from time 0 if there is one."
        )

    def _default_start(
        self, data: Any, x_unique: npt.NDArray, mcf_hat: npt.NDArray
    ) -> npt.NDArray:
        # The curve through the end of the MCF and its half-time: with k
        # = lambda0 theta, log(1 + k T) = 2 log(1 + k t_half), so k = (T -
        # 2 t_half) / t_half**2 (1 / T where the MCF is not that bent).
        total, t_half = half_time(x_unique, mcf_hat)
        span = float(x_unique[-1])
        k = max((span - 2.0 * t_half) / t_half**2, 1.0 / span)
        theta = np.log1p(k * span) / total
        return np.array([k / theta, theta])
