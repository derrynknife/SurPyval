from __future__ import annotations

from typing import Any

import numpy.typing as npt
from autograd.scipy.special import beta as abeta
from autograd.scipy.special import expit

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters.mpp import starting_point
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.surpyval_data import SurpyvalData

from .._moments import logistic_standard, power_product, symmetric_moment
from ._stable import softplus


class Logistic_(OptimisedFitMixin, ParametricFitter):
    r"""
    The Logistic distribution: symmetric like the Normal, with heavier
    tails and a closed-form survival function. Its support is the whole
    real line; its log-time version is the LogLogistic.

    The parameters are the location ``mu`` (the median) and the scale
    ``sigma`` (positive). On :math:`(-\infty, \infty)`,

    .. math::
        R(x) = 1 - \frac{1}{1 + e^{- \left ( x - \mu \right ) / \sigma}}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import Logistic
    >>> model = Logistic.from_params([10, 2])
    >>> model.sf([5, 10, 12]).round(4)
    array([0.9241, 0.5   , 0.2689])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution
        """

    # The scale of the Wald band on sf and ff (Parametric._cb_sf_bound):
    # the logit of ff, on which this family is a straight line in
    # time (#477).
    _cb_link = "logit"

    # How the parameters move with the time (rescale_time): mu and sigma are
    # times.
    _time_roles = ("time", "time")

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=2,
            bounds=(
                (None, None),
                (0, None),
            ),
            support=(-np.inf, np.inf),
            parameter_names=["mu", "sigma"],
            param_map={"mu": 0, "sigma": 1},
            plot_x_scale="linear",
        )

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        with starting_point():
            # (named: the start of the search, whatever the plots' default)
            start = self._fit_from_surpyval_data(
                data, how="MPP", heuristic="Nelson-Aalen"
            ).params
        return np.asarray(start, dtype=float)

    def sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Survival (or reliability) function for the Logistic Distribution:

        .. math::
            R(x) = 1 - \frac{1}{1 + e^{- \left (
                x - \mu \right )/ \sigma}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Logistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Logistic.sf(x, 3, 4)
        array([0.62245933, 0.5621765 , 0.5       , 0.4378235 , 0.37754067])
        """
        # the logistic function of -z, which neither overflows (e / (1 +
        # e) was inf / inf = NaN far below the location, #410) nor
        # cancels
        return expit(-(x - mu) / sigma)

    def ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the Logistic Distribution:

        .. math::
            F(x) = \frac{1}{1 + e^{- \left ( x - \mu \right )/ \sigma}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Logistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Logistic.ff(x, 3, 4)
        array([0.37754067, 0.4378235 , 0.5       , 0.5621765 , 0.62245933])
        """
        return expit((x - mu) / sigma)

    def df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the Logistic Distribution:

        .. math::
            f(x) = \frac{e^{-\left ( x - \mu \right ) / \sigma}}{\sigma
            \left ( 1 + e^{-\left ( x - \mu \right )/ \sigma}\right )^2}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Logistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Logistic.df(x, 3, 4)
        array([0.05875093, 0.06153352, 0.0625    , 0.06153352, 0.05875093])
        """
        # F R / sigma, which neither overflows nor underflows early (#410)
        z = (x - mu) / sigma
        return expit(z) * expit(-z) / sigma

    def hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Logistic Distribution:

        .. math::
            h(x) = \frac{f(x)}{R(x)}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Logistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Logistic.hf(x, 3, 4)
        array([0.09438517, 0.10945587, 0.125     , 0.14054413, 0.15561483])
        """
        # F / sigma: the quotient f / R is 0 / 0 once both underflow (#410)
        return expit((x - mu) / sigma) / sigma

    def Hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the Logistic distribution:

        .. math::
            H(x) = -\ln \left( R(x) \right)

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Logistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Logistic.Hf(x, 3, 4)
        array([0.47407698, 0.57593942, 0.69314718, 0.82593942, 0.97407698])
        """
        # log(1 + e^z): -log(sf) is -0.0 where sf rounds to 1 and inf
        # where it underflows (#410)
        return softplus((x - mu) / sigma)

    def qf(self, u: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Quantile function for the Logistic distribution:

        .. math::
            q(u) = \mu + \sigma \ln \left ( \frac{u}{1 - u} \right)

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Logistic distribution at each value u

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Logistic
        >>> u = np.array([0.1, 0.2, 0.3, 0.4])
        >>> Logistic.qf(u, 3, 4)
        array([-5.78889831, -2.54517744, -0.38919144,  1.37813957])
        """
        # -inf and inf at u = 0 and 1
        with np.errstate(divide="ignore"):
            return mu + sigma * (np.log(u) - np.log1p(-u))

    def isf(self, s: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \mu + \sigma \ln \frac{1 - s}{s}

        Examples
        --------
        >>> from surpyval import Logistic
        >>> Logistic.isf([0.5, 1e-300], 5, 2)
        array([   5.       , 1386.5510558])
        """
        with np.errstate(divide="ignore"):
            return mu + sigma * (np.log1p(-s) - np.log(s))

    def mean(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Mean of the Logistic distribution

        .. math::
            E = \mu

        Parameters
        ----------

        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        mu : scalar or numpy array
            The mean(s) of the Logistic distribution

        Examples
        --------
        >>> from surpyval import Logistic
        >>> Logistic.mean(3, 4)
        3
        """
        return mu

    def log_df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        # log F + log R - log sigma; softplus neither overflows for
        # z < -709 (#257) nor cancels (-(z + log(1 + e^-z)) lost the
        # digits of a log R near 0, #410)
        z = (x - mu) / sigma
        return -np.log(sigma) - softplus(z) - softplus(-z)

    def log_sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return -softplus((x - mu) / sigma)

    def log_ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return -softplus(-(x - mu) / sigma)

    # Private: the only reason this exists is `moment` below, which
    # differentiates it. It was the one public `mgf` on any distribution
    # in the package, which read as a surface other distributions were
    # missing rather than as this one's internal machinery.
    def _mgf(self, t: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return np.exp(mu * t) * abeta(1 + sigma * t, 1 - sigma * t)

    def moment(self, m: int, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        m-th (non central) moment of the Logistic distribution.

        .. math::
            E = \sum_{k\ \mathrm{even}} \binom{m}{k} \mu^{m - k} \sigma^k\,
            2\, k!\, (1 - 2^{1 - k})\, \zeta(k)

        (the term at :math:`k = 0` is :math:`\mu^m`), from the moments of
        the standard logistic, whose odd ones are 0.

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the Logistic distribution

        Examples
        --------
        >>> from surpyval import Logistic
        >>> Logistic.moment(2, 3, 4)
        np.float64(61.63789013914325)
        """
        return symmetric_moment(m, mu, sigma, logistic_standard)

    def _var(self, mu: Any, sigma: Any) -> Any:
        return power_product(np.pi**2 / 3.0, (sigma, 2)) + 0.0 * mu

    def entropy(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the Logistic distribution.

        .. math::
            S = \ln \left ( \sigma \right ) + 2

        Parameters
        ----------

        mu : numpy array or scalar
            The location parameter for the Logistic distribution
        sigma : numpy array or scalar
            The scale parameter for the Logistic distribution

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the Logistic distribution

        Examples
        --------
        >>> from surpyval import Logistic
        >>> Logistic.entropy(3, 4)
        np.float64(3.386294361119891)
        """
        return np.log(sigma) + 2

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mask = (y == 0) | (y == 1)
        out = np.zeros_like(y)
        out[~mask] = -np.log(1.0 / y[~mask] - 1)
        out[mask] = np.nan
        return out

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return 1.0 / (np.exp(-y) + 1)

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


Logistic: Logistic_ = Logistic_("Logistic")
