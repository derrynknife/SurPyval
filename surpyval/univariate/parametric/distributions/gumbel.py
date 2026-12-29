from __future__ import annotations

from typing import Any

import numpy.typing as npt
from numpy import euler_gamma

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters.mpp import starting_point
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.surpyval_data import SurpyvalData

from .._moments import gumbel_moment, power_product
from ._stable import exp_without_end, log1mexp


class Gumbel_(OptimisedFitMixin, ParametricFitter):
    r"""
    The Gumbel distribution of the smallest extreme value: the limit of
    the minimum of many values, such as the weakest link of a chain. Its
    log-time version is the Weibull. Its support is the whole real line;
    for the largest extreme value see :class:`GumbelLEV`.

    The parameters are the location ``mu`` and the scale ``sigma``
    (positive). On :math:`(-\infty, \infty)`,

    .. math::
        R(x) = e^{-e^{\left ( x - \mu \right ) / \sigma}}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import Gumbel
    >>> model = Gumbel.from_params([10, 2])
    >>> model.sf([5, 10, 12]).round(4)
    array([0.9212, 0.3679, 0.066 ])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution
        """

    # The scale of the Wald band on sf and ff (Parametric._cb_sf_bound):
    # log(-log sf), on which this family is a straight line in
    # time (#477).
    _cb_link = "loglog"

    # How the parameters move with the time (rescale_time): mu and sigma are
    # times.
    _time_roles = ("time", "time")

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=2,
            bounds=((None, None), (0, None)),
            support=(-np.inf, np.inf),
            parameter_names=["mu", "sigma"],
            param_map={"mu": 0, "sigma": 1},
            plot_x_scale="linear",
        )

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if (2 in data.c) or (-1 in data.c):
            heuristic = "Turnbull"
        else:
            heuristic = "Nelson-Aalen"
        with starting_point():
            start = self._fit_from_surpyval_data(
                data, how="MPP", heuristic=heuristic
            ).params
        return np.asarray(start, dtype=float)

    def sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Survival (or Reliability) function for the Gumbel Distribution:

        .. math::
            R(x) = e^{-e^{\left ( x - \mu \right ) / \sigma}}

        Parameters
        ----------

        x : numpy array or scalar
            The values of the random variables at which the survival function
            will be calculated
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        sf : scalar or numpy array
            The scalar value of the survival function of the distribution if a
            scalar was passed. If an array like object was passed then a numpy
            array is returned with the value of the survival function at each
            corresponding value in the input array.


        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gumbel
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Gumbel.sf(x, 3, 2)
        array([0.69220063, 0.54523921, 0.36787944, 0.19229565, 0.06598804])
        """
        return np.exp(-exp_without_end((x - mu) / sigma))

    def ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        CDF (or Failure) function for the Gumbel Distribution:

        .. math::
            F(x) = 1 - e^{-e^{\left ( x - \mu \right )/\sigma}}

        Parameters
        ----------

        x : numpy array or scalar
            The values of the random variables at which the survival function
            will be calculated
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        ff : scalar or numpy array
            The scalar value of the failure function of the distribution if a
            scalar was passed. If an array like object was passed then a numpy
            array is returned with the value of the failure function at each
            corresponding value in the input array.


        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gumbel
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Gumbel.ff(x, 3, 2)
        array([0.30779937, 0.45476079, 0.63212056, 0.80770435, 0.93401196])
        """
        return -np.expm1(-exp_without_end((x - mu) / sigma))

    def df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Density function (pdf) for the Gumbel Distribution:

        .. math::
            f(x) = \frac{1}{\sigma}e^{\left (\frac{x - \mu}{\sigma} -
            e^{\frac{x-\mu}{\sigma}} \right)}

        Parameters
        ----------

        x : numpy array or scalar
            The values of the random variables at which the survival function
            will be calculated
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        df : scalar or numpy array
            The scalar value of the density of the distribution if a scalar was
            passed. If an array like object was passed then a numpy array is
            returned with the value of the density at each corresponding value
            in the input array.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gumbel
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Gumbel.df(x, 3, 2)
        array([0.12732319, 0.16535215, 0.18393972, 0.15852096, 0.08968704])
        """
        return (1 / sigma) * np.exp(self._log_kernel((x - mu) / sigma))

    @staticmethod
    def _log_kernel(z: Boxable) -> Boxable:
        """``z - exp(z)``, the log density without its ``-log(sigma)``:
        -inf at ``z = inf``, not ``inf - inf`` (#561)."""
        top = z == np.inf
        if not np.any(top):
            return z - np.exp(z)
        z = np.where(top, 0.0, z)
        return np.where(top, -np.inf, z - np.exp(z))

    def hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Gumbel Distribution:

        .. math::
            h(x) = \frac{1}{\sigma} e^{\frac{x-\mu}{\sigma}}

        Parameters
        ----------

        x : numpy array or scalar
            The values of the random variables at which the survival function
            will be calculated
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) for the instantaneous hazard rate for the Gumbel
            distribution.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gumbel
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Gumbel.hf(x, 3, 2)
        array([0.18393972, 0.30326533, 0.5       , 0.82436064, 1.35914091])
        """
        z = (x - mu) / sigma
        return (1 / sigma) * np.exp(z)

    def Hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the Gumbel Distribution:

        .. math::
            H(x) = e^{\frac{x-\mu}{\sigma}}

        Parameters
        ----------

        x : numpy array or scalar
            The values of the random variables at which the survival function
            will be calculated
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) for the cumulative hazard rate for the Gumbel
            distribution.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gumbel
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Gumbel.Hf(x, 3, 2)
        array([0.36787944, 0.60653066, 1.        , 1.64872127, 2.71828183])
        """
        return np.exp((x - mu) / sigma)

    def qf(self, u: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Quantile function for the Gumbel Distribution:

        .. math::
            q(u) = \mu + \sigma\ln\left ( -\ln\left ( 1 - u \right ) \right )

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Gumbel distribution at each value u.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Gumbel
        >>> u = np.array([0.1, 0.3, 0.5])
        >>> Gumbel.qf(u, 3, 2)
        array([-1.50073465,  0.93813913,  2.26697416])
        """
        return mu + sigma * (np.log(-np.log1p(-u)))

    def isf(self, s: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \mu + \sigma \ln(-\ln s)

        Examples
        --------
        >>> from surpyval import Gumbel
        >>> Gumbel.isf([0.5, 1e-300], 5, 2)
        array([ 4.26697416, 18.07562984])
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return mu + sigma * np.log(-np.log(s))

    def mean(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Calculates the mean of the Gumbel distribution with given parameters.

        .. math::
            E = \mu - \sigma\gamma

        Where gamma is the Euler-Mascheroni constant. The Gumbel
        distribution here is the smallest extreme value distribution,
        so the mean sits below the location parameter.

        Parameters
        ----------

        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        mean : scalar or numpy array
            The mean(s) of the Gumbel distribution

        Examples
        --------
        >>> from surpyval import Gumbel
        >>> Gumbel.mean(3, 2)
        1.8455686701969343
        """
        return mu - sigma * euler_gamma

    def log_df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return self._log_kernel((x - mu) / sigma) - np.log(sigma)

    def log_sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return -exp_without_end((x - mu) / sigma)

    def log_ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        # log(1 - e^-H) from H = e^z and log H = z: exact where F rounds
        # to 1 (log(-expm1(-H)) is 0 there, #442) and finite where H
        # underflows (#443).
        z = (x - mu) / sigma
        with np.errstate(over="ignore"):
            H = np.exp(z)
        return log1mexp(H, z)[0]

    def moment(self, m: int, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""
        The ``m``-th raw moment :math:`E[X^{m}]` of the Gumbel (smallest
        extreme value) distribution.

        Examples
        --------
        >>> from surpyval import Gumbel
        >>> Gumbel.moment(2, 5, 2)
        np.float64(21.368134664593125)
        """
        return gumbel_moment(m, mu, -sigma)

    def _var(self, mu: Any, sigma: Any) -> Any:
        return power_product(np.pi**2 / 6.0, (sigma, 2)) + 0.0 * mu

    def entropy(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the Gumbel distribution.

        .. math::
            S = \ln \left ( \sigma \right ) + \gamma + 1

        Where gamma is the Euler-Mascheroni constant

        Parameters
        ----------

        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the Gumbel distribution

        Examples
        --------
        >>> from surpyval import Gumbel
        >>> Gumbel.entropy(3, 2)
        np.float64(2.270362845461478)
        """
        return np.log(sigma) + euler_gamma + 1

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mask = (y == 0) | (y == 1)
        out = np.zeros_like(y)
        out[~mask] = np.log(-np.log(1 - y[~mask]))
        out[mask] = np.nan
        return out

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return 1 - np.exp(-np.exp(y))

    def unpack_rr(
        self, params: npt.NDArray, rr: str
    ) -> tuple[Boxable, Boxable]:
        if rr == "y":
            sigma = 1.0 / params[0]
            mu = -sigma * params[1]
        elif rr == "x":
            sigma = params[0]
            mu = params[1]
        return mu, sigma


Gumbel: Gumbel_ = Gumbel_("Gumbel")
GumbelSEV: Gumbel_ = Gumbel_("GumbelSEV")
