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


class GumbelLEV_(OptimisedFitMixin, ParametricFitter):
    r"""
    The Gumbel distribution of the largest extreme value: the limit of the
    maximum of many values, such as the highest flood or load in a
    period. Its support is the whole real line; for the smallest extreme
    value see :class:`Gumbel`.

    The parameters are the location ``mu`` and the scale ``sigma``
    (positive). On :math:`(-\infty, \infty)`,

    .. math::
        R(x) = 1 - e^{-e^{-\left ( x - \mu \right ) / \sigma}}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import GumbelLEV
    >>> model = GumbelLEV.from_params([10, 2])
    >>> model.sf([8, 10, 14]).round(4)
    array([0.934 , 0.6321, 0.1266])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution
        """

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
        heuristic = "Fleming-Harrington"
        with starting_point():
            start = self._fit_from_surpyval_data(
                data, how="MPP", heuristic=heuristic
            ).params
        return np.asarray(start, dtype=float)

    def sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Survival (or reliability) function for the Gumbel LEV Distribution:

        .. math::
            R(x) = 1 - e^{-e^{-\left ( x - \mu \right ) / \sigma}}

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
        >>> from surpyval import GumbelLEV
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> GumbelLEV.sf(x, 3, 2)
        array([0.93401196, 0.80770435, 0.63212056, 0.45476079, 0.30779937])
        """
        # -expm1(-e^-z), not 1 - F: the difference is 0 once the
        # survival function is below 1e-16 (#442)
        r, _ = self._r(x, mu, sigma)
        return -np.expm1(-r)

    def ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        CDF (or Failure) function for the Gumbel LEV Distribution:

        .. math::
            F(x) = e^{-e^{-\left ( x - \mu \right )/\sigma}}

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
        >>> from surpyval import GumbelLEV
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> GumbelLEV.ff(x, 3, 2)
        array([0.06598804, 0.19229565, 0.36787944, 0.54523921, 0.69220063])
        """
        z = (x - mu) / sigma
        return np.exp(-exp_without_end(-z))

    def df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Density function (pdf) for the Gumbel LEV Distribution:

        .. math::
            f(x) = \frac{1}{\sigma}e^{-\left (\frac{x - \mu}{\sigma} +
            e^{-\frac{x-\mu}{\sigma}} \right)}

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
        >>> from surpyval import GumbelLEV
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> GumbelLEV.df(x, 3, 2)
        array([0.08968704, 0.15852096, 0.18393972, 0.16535215, 0.12732319])
        """
        return (1.0 / sigma) * np.exp(self._log_kernel((x - mu) / sigma))

    @staticmethod
    def _log_kernel(z: Boxable) -> Boxable:
        """``-(z + exp(-z))``, the log density without its
        ``-log(sigma)``: -inf at ``z = -inf``, not ``-(-inf + inf)``
        (#561)."""
        bottom = z == -np.inf
        if not np.any(bottom):
            return -(z + np.exp(-z))
        z = np.where(bottom, 0.0, z)
        return np.where(bottom, -np.inf, -(z + np.exp(-z)))

    def hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Gumbel LEV Distribution:

        .. math::
            h(x) = \frac{f(x)}{R(x)}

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
            The value(s) for the instantaneous hazard rate for the Gumbel LEV
            distribution.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GumbelLEV
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> GumbelLEV.hf(x, 3, 2)
        array([0.09602344, 0.19626112, 0.29098835, 0.36360248, 0.41365643])
        """
        # f / R with the e^-z of both cancelled algebraically, r = e^-z:
        # h = (1 / sigma) e^-r r / (1 - e^-r). The quotient of the two
        # functions is 0 / 0 once both underflow (#443, #444).
        r, log_r = self._r(x, mu, sigma)
        # where e^-z overflows the hazard is e^-r r / sigma = 0
        overflow = r == np.inf
        if np.any(overflow):
            r = np.where(overflow, 1.0, r)
            log_r = np.where(overflow, 0.0, log_r)
        _, ratio = log1mexp(r, log_r)
        hf = np.exp(-np.log(sigma) - r - ratio)
        return np.where(overflow, 0.0, hf)[()] if np.any(overflow) else hf

    def Hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the Gumbel LEV Distribution:

        .. math::
            H(x) = -\ln \left ( R(x) \right )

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
            The value(s) for the cumulative hazard rate for the Gumbel LEV
            distribution.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GumbelLEV
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> GumbelLEV.Hf(x, 3, 2)
        array([0.06826603, 0.21355919, 0.45867515, 0.78798374, 1.1783071 ])
        """
        # 0 - rather than a unary minus, which gives -0.0
        return 0.0 - self.log_sf(x, mu, sigma)

    def qf(self, u: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Quantile function for the Gumbel LEV Distribution:

        .. math::
            q(u) = \mu - \sigma\ln\left ( -\ln\left ( u \right ) \right )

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
            The quantiles for the GumbelLEV distribution at each value u.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import GumbelLEV
        >>> u = np.array([.1, .2, .3, .4, .5])
        >>> GumbelLEV.qf(u, 3, 2)
        array([1.33193511, 2.04823001, 2.62874648, 3.17484314, 3.73302584])
        """
        return mu - sigma * np.log(-np.log(u))

    def isf(self, s: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \mu - \sigma \ln(-\ln(1 - s))

        Examples
        --------
        >>> from surpyval import GumbelLEV
        >>> GumbelLEV.isf([0.5, 1e-300], 5, 2)
        array([   5.73302584, 1386.5510558 ])
        """
        # -log1p(-s): exact for a small s, where 1 - s rounds to 1
        with np.errstate(divide="ignore", invalid="ignore"):
            return mu - sigma * np.log(-np.log1p(-s))

    def mean(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Calculates the mean of the Gumbel LEV distribution with given
        parameters.

        .. math::
            E = \mu + \sigma\gamma

        Where gamma is the Euler-Mascheroni constant

        Parameters
        ----------

        mu : numpy array like or scalar
            The location parameter of the distribution
        sigma : numpy array like or scalar
            The scale parameter of the distribution

        Returns
        -------

        mean : scalar or numpy array
            The mean(s) of the Gumbel LEV distribution

        Examples
        --------
        >>> from surpyval import GumbelLEV
        >>> GumbelLEV.mean(3, 2)
        4.1544313298030655
        """
        return mu + sigma * euler_gamma

    @staticmethod
    def _r(x: Numeric, mu: Boxable, sigma: Boxable) -> tuple:
        """``r = e^-z``, the cumulative hazard of the CDF
        (``F = e^-r``), and its log ``-z``."""
        z = (x - mu) / sigma
        with np.errstate(over="ignore"):
            return np.exp(-z), -z

    def log_sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        # log(1 - e^-r) from r and log r: exact where the survival
        # function rounds to 1 (#442), and finite where it underflows
        # (#443).
        r, log_r = self._r(x, mu, sigma)
        return log1mexp(r, log_r)[0]

    def log_ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return -exp_without_end(-(x - mu) / sigma)

    def log_df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return -np.log(sigma) + self._log_kernel((x - mu) / sigma)

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mask = (y == 0) | (y == 1)
        out = np.zeros_like(y)
        out[~mask] = -np.log(-np.log(y[~mask]))
        out[mask] = np.nan
        return out

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        # Inverse of the LEV transform y = -log(-log(F)) is
        # F = exp(-exp(-y)); the previous form was the SEV inverse (#257).
        return np.exp(-np.exp(-y))

    def moment(self, m: int, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""
        The ``m``-th raw moment :math:`E[X^{m}]` of the Gumbel LEV
        (largest extreme value) distribution.

        Examples
        --------
        >>> from surpyval import GumbelLEV
        >>> GumbelLEV.moment(2, 5, 2)
        np.float64(44.45676126065444)
        """
        return gumbel_moment(m, mu, sigma)

    def _var(self, mu: Any, sigma: Any) -> Any:
        return power_product(np.pi**2 / 6.0, (sigma, 2)) + 0.0 * mu

    def entropy(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the Gumbel LEV distribution.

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
            The entropy(ies) of the Gumbel LEV distribution

        Examples
        --------
        >>> from surpyval import GumbelLEV
        >>> GumbelLEV.entropy(3, 2)
        np.float64(2.270362845461478)
        """
        return np.log(sigma) + euler_gamma + 1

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


GumbelLEV: GumbelLEV_ = GumbelLEV_("GumbelLEV")
