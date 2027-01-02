from __future__ import annotations

from typing import Any

import numpy.typing as npt
from numpy import euler_gamma
from scipy.special import gamma as gamma_func
from scipy.special import gammaln

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.nonparametric import plotting_positions
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.surpyval_data import SurpyvalData

from .._moments import power_product
from ._stable import log1mexp, log_ratio, on_support, positive_or_one

_LOG2 = float(np.log(2.0))


class Rayleigh_(OptimisedFitMixin, ParametricFitter):
    r"""
    The Rayleigh distribution: a Weibull with shape 2, whose hazard rises
    linearly with time.

    The one parameter is the scale ``sigma`` (positive). On the support
    :math:`(0, \infty)`,

    .. math::
        R(x) = e^{-\frac{x^2}{2\sigma^2}}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import Rayleigh
    >>> model = Rayleigh.from_params([10])
    >>> model.sf([5, 10, 20]).round(4)
    array([0.8825, 0.6065, 0.1353])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution
        """

    # The scale of the Wald band on sf and ff (Parametric._cb_sf_bound):
    # log(-log sf), on which this family is a straight line in
    # log time (#477).
    _cb_link = "loglog"

    # How the parameters move with the time (rescale_time): sigma is a time.
    _time_roles = ("time",)

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=1,
            bounds=((0, None),),
            support=(0, np.inf),
            parameter_names=["sigma"],
            param_map={"sigma": 0},
            plot_x_scale="linear",
            y_ticks=[
                0.0001,
                0.0002,
                0.0003,
                0.001,
                0.002,
                0.003,
                0.005,
                0.05,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                0.95,
                0.99,
                0.999,
                0.9999,
            ],
        )

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if offset:
            # sigma from the data shifted by the starting offset
            # (``_offset_seed``)
            return self._offset_seed(data)
        x = data.x
        # sqrt(E[x^2] / 2) is the closed-form uncensored MLE for sigma
        # A one-tuple, not the bare scalar this used to return. Rayleigh
        # is the only single-parameter distribution here, and the scalar
        # made `np.array(init)` in _initial_guess 0-dimensional rather
        # than length-1. The lfp and zi paths then concatenate the p and
        # f0 seeds onto it, and a 0-d array cannot be concatenated, so
        # `Rayleigh.fit(x, lfp=True)` and `zi=True` both raised
        # "zero-dimensional arrays cannot be concatenated".
        return np.array(
            [
                np.sqrt(np.mean(x**2) / 2),
            ],
            dtype=float,
        )

    def sf(self, x: Numeric, sigma: Boxable) -> Boxable:
        r"""

        Survival (or reliability) function for the Rayleigh Distribution:

        .. math::
            R(x) = e^{-\frac{x^2}{2\sigma^2}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Rayleigh
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Rayleigh.sf(x, 3)
        array([0.94595947, 0.8007374 , 0.60653066, 0.41111229, 0.24935221])
        """
        # (x / sigma)**2, not x**2 / sigma**2: x**2 underflows first
        return np.exp(-0.5 * (x / sigma) ** 2)

    def ff(self, x: Numeric, sigma: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the Rayleigh
        Distribution:

        .. math::
            F(x) = 1 - e^{-\frac{x^2}{2\sigma^2}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Rayleigh
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Rayleigh.ff(x, 3)
        array([0.05404053, 0.1992626 , 0.39346934, 0.58888771, 0.75064779])
        """
        return -np.expm1(-0.5 * (x / sigma) ** 2)

    def df(self, x: Numeric, sigma: Boxable) -> Boxable:
        r"""

        Density function for the Rayleigh Distribution:

        .. math::
            f(x) = \frac{x}{\sigma^2} e^{-\frac{x^2}{2\sigma^2}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Rayleigh
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Rayleigh.df(x, 3)
        array([0.10510661, 0.17794165, 0.20217689, 0.18271657, 0.138529  ])
        """
        sf = self.sf(x, sigma)
        # 0 where sf is, not inf * 0 far in the tail (#561)
        return np.where(sf == 0, 0.0, x / sigma / sigma) * sf

    def hf(self, x: Numeric, sigma: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Rayleigh Distribution:

        .. math::
            h(x) = \frac{x}{\sigma^2}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Rayleigh
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Rayleigh.hf(x, 3)
        array([0.11111111, 0.22222222, 0.33333333, 0.44444444, 0.55555556])
        """
        # not x / sigma**2: the square of a large sigma is infinite
        return x / sigma / sigma

    def Hf(self, x: Numeric, sigma: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the Rayleigh Distribution:

        .. math::
            H(x) = \frac{x^2}{2\sigma^2}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Rayleigh
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Rayleigh.Hf(x, 3)
        array([0.05555556, 0.22222222, 0.5       , 0.88888889, 1.38888889])
        """
        return 0.5 * (x / sigma) ** 2

    def qf(self, u: Numeric, sigma: Boxable) -> Boxable:
        r"""

        Quantile function for the Rayleigh distribution:

        .. math::
            q(u) = \sigma \sqrt{-2 \ln \left ( 1 - u \right )}

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Rayleigh distribution at each value u

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Rayleigh
        >>> u = np.array([.1, .2, .3, .4, .5])
        >>> Rayleigh.qf(u, 3)
        array([1.37713082, 2.00414169, 2.53380129, 3.03230296, 3.53223007])
        """
        # log1p(-u), not log(1 / (1 - u)): 1 - u rounds to 1, and the
        # quantile to 0, below u = 1e-16 (#447). u = 1 is inf.
        with np.errstate(divide="ignore"):
            return sigma * np.sqrt(-2.0 * np.log1p(-u))

    def isf(self, s: Numeric, sigma: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \sigma \sqrt{-2 \ln s}

        Examples
        --------
        >>> from surpyval import Rayleigh
        >>> Rayleigh.isf([0.5, 1e-300], 3)
        array([  3.53223007, 111.50766567])
        """
        with np.errstate(divide="ignore"):
            return sigma * np.sqrt(-2.0 * np.log(s))

    def mean(self, sigma: Boxable) -> Boxable:
        r"""

        Mean of the Rayleigh distribution

        .. math::
            E = \sigma \sqrt{\frac{\pi}{2}}

        Parameters
        ----------

        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        mean : scalar or numpy array
            The mean(s) of the Rayleigh distribution

        Examples
        --------
        >>> from surpyval import Rayleigh
        >>> Rayleigh.mean(3)
        np.float64(3.7599424119465006)
        """
        return sigma * np.sqrt(np.pi / 2)

    def moment(self, m: int, sigma: Boxable) -> Boxable:
        r"""

        m-th moment of the Rayleigh distribution

        .. math::
            M(m) = \sigma^m 2^{m/2} \Gamma \left ( 1 + \frac{m}{2} \right )

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        sigma : numpy array or scalar
            scale parameter for the Rayleigh distribution

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the Rayleigh distribution

        Examples
        --------
        >>> from surpyval import Rayleigh
        >>> Rayleigh.moment(2, 3)
        np.float64(18.0)
        """
        k = 1 + m / 2
        return power_product(
            2 ** (m / 2) * gamma_func(k),
            (sigma, m),
            log_factor=lambda: m / 2 * np.log(2.0) + gammaln(k),
        )

    def _var(self, sigma: Any) -> Any:
        return power_product(2.0 - np.pi / 2.0, (sigma, 2))

    def entropy(self, sigma: Boxable) -> Boxable:
        r"""
        Differential entropy of the Rayleigh distribution,
        :math:`S = 1 + \ln(\sigma/\sqrt{2}) + \gamma_{e}/2`, with
        :math:`\gamma_{e}` the Euler-Mascheroni constant.

        Examples
        --------
        >>> from surpyval import Rayleigh
        >>> Rayleigh.entropy(3)
        np.float64(2.0406465308389032)
        """
        return euler_gamma / 2 + 1 + np.log(sigma / (np.sqrt(2)))

    def log_df(self, x: Numeric, sigma: Boxable) -> Boxable:
        # -inf at x = 0, without a log(0) warning
        x_pos = positive_or_one(x)
        # and -inf at x = inf, not inf - inf (#561)
        at_inf = x_pos == np.inf
        if np.any(at_inf):
            x_pos = np.where(at_inf, 1.0, x_pos)
        inside = np.log(x_pos) - 2 * np.log(sigma) - 0.5 * (x_pos / sigma) ** 2
        if np.any(at_inf):
            inside = np.where(at_inf, -np.inf, inside)
        return on_support(x, inside, -np.inf)

    def log_sf(self, x: Numeric, sigma: Boxable) -> Boxable:
        return -0.5 * (x / sigma) ** 2

    def log_ff(self, x: Numeric, sigma: Boxable) -> Boxable:
        # log(1 - e^-t) with t = (x / sigma)^2 / 2, from t and log t:
        # exact where F rounds to 1 (the generic log(-expm1(-t)) is 0
        # there, #442) and finite where t underflows (#443).
        x_pos = positive_or_one(x)
        log_t = 2.0 * log_ratio(x_pos, sigma) - _LOG2
        log_ff, _ = log1mexp(0.5 * (x_pos / sigma) ** 2, log_t)
        return on_support(x, log_ff, -np.inf)

    def mpp(
        self,
        x: npt.NDArray,
        c: npt.NDArray | None = None,
        n: npt.NDArray | None = None,
        t: npt.NDArray | None = None,
        heuristic: str = "Fleming-Harrington",
        rr: str = "y",
        on_d_is_0: bool = False,
        offset: bool = False,
    ) -> dict[str, Any]:
        assert rr in ["x", "y"]
        # Forward the truncation windows: the custom Rayleigh path used to
        # drop them silently, making fits with and without tl/tr
        # bit-identical (#280).
        x_pp, r, d, F = plotting_positions(
            x, c=c, n=n, t=t, heuristic=heuristic
        )

        if not on_d_is_0:
            x_pp = x_pp[d > 0]
            F = F[d > 0]

        # Plotting positions of exactly 0 or 1 have no finite transform
        # (sqrt(-log 0) = inf poisoned e.g. the ECDF heuristic, #280).
        valid = (F != 0) & (F != 1)
        x_pp = x_pp[valid]
        F = F[valid]

        # Linearise
        y_pp = np.asarray(self.mpp_y_transform(F))
        x_pp = np.asarray(self.mpp_x_transform(x_pp))

        if offset:
            if rr == "y":
                params = np.polyfit(x_pp, y_pp, 1)
                sigma = np.sqrt(0.5) * (1.0 / params[0])
                gamma = -params[1] / params[0]
                params = np.array([sigma])
            elif rr == "x":
                params = np.polyfit(y_pp, x_pp, 1)
                sigma = np.sqrt(0.5) * (params[0])
                gamma = params[1]
                params = np.array([sigma])

            return {"params": params, "gamma": gamma}

        else:
            if rr == "y":
                x_pp = x_pp[:, np.newaxis]
                gradient = finite_lstsq(x_pp, y_pp, rcond=None)[0]
                sigma = np.sqrt(0.5) * (1 / gradient[0])
            elif rr == "x":
                y_pp = y_pp[:, np.newaxis]
                gradient = finite_lstsq(y_pp, x_pp, rcond=None)[0]
                sigma = np.sqrt(0.5) * (gradient[0])

            params = np.array([sigma])

            return {"params": params}

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mask = y == 0
        out = np.zeros_like(y)
        out[~mask] = np.sqrt(-np.log(1 - y[~mask]))
        out[mask] = np.nan
        return out

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return 1 - np.exp(-(y**2))


Rayleigh: Rayleigh_ = Rayleigh_("Rayleigh")
