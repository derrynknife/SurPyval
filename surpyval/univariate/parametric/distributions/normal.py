from __future__ import annotations

from typing import Any

import numpy.typing as npt
from scipy.special import ndtri

import surpyval.utils.boxed_numpy as np
from surpyval.univariate import parametric as para
from surpyval.univariate.parametric.fitters.closed_form import (
    is_uncensored_and_untruncated,
    weighted_mean_and_std,
)
from surpyval.univariate.parametric.fitters.mpp import starting_point
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils import normal as norm
from surpyval.utils.surpyval_data import SurpyvalData

from .._moments import normal_standard, power_product, symmetric_moment
from ._stable import normal_hazard


class Normal_(OptimisedFitMixin, ParametricFitter):
    r"""

    Class used to generate the Normal (Gauss) class.

    .. code:: python

        from surpyval import Normal

    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution
        """

    # The scale of the Wald band on sf and ff (Parametric._cb_sf_bound):
    # the normal quantile of ff, on which this family is a straight line in
    # time (#477).
    _cb_link = "probit"

    @property
    def canonical_name(self) -> str:
        # The same for both names of the distribution (``Gauss``
        # is another name for ``Normal``).
        return "Normal"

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
            y_ticks=[
                0.001,
                0.01,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
                0.99,
                0.999,
            ],
        )

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        x, c, n = data.x, data.c, data.n
        if 2 in c:
            raise ValueError(c)
        with starting_point():
            # (named: the start of the search, whatever the plots' default)
            start = para.Normal.fit(
                x[c != -1],
                c[c != -1],
                n[c != -1],
                how="MPP",
                heuristic="Nelson-Aalen",
            ).params
        return np.asarray(start, dtype=float)

    def _closed_form_mle(self, data: SurpyvalData) -> npt.NDArray | None:
        r"""Exact MLE on complete data: the sample mean and (MLE)
        standard deviation, dividing by the total weight rather than
        ``total - 1``.

        Any censoring makes this the Tobit model and any truncation
        introduces a :math:`\Phi` normaliser; in both cases the score
        picks up :math:`\phi/\Phi` ratios with no analytic solution, so
        those fall back to the optimiser.
        """
        if not is_uncensored_and_untruncated(data):
            return None
        x = np.asarray(data.x, dtype=float)
        if x.ndim != 1:
            return None
        return weighted_mean_and_std(x, data.n)

    def sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Survival (or Reliability) function for the Normal Distribution:

        .. math::
            R(x) = 1 - \Phi \left( \frac{x - \mu}{\sigma} \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Normal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Normal.sf(x, 3, 4)
        array([0.69146246, 0.59870633, 0.5       , 0.40129367, 0.30853754])
        """
        return norm.sf(x, mu, sigma)

    def ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        CDF (or unreliability or failure) function for the Normal Distribution:

        .. math::
            F(x) = \Phi \left( \frac{x - \mu}{\sigma} \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Normal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Normal.ff(x, 3, 4)
        array([0.30853754, 0.40129367, 0.5       , 0.59870633, 0.69146246])
        """
        return norm.cdf(x, mu, sigma)

    def df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Density function for the Normal Distribution:

        .. math::
            f(x) = \frac{1}{\sigma \sqrt{2\pi}}e^{-\frac{1}{2}\left ( \frac{x
            - \mu}{\sigma} \right )^{2}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Normal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Normal.df(x, 3, 4)
        array([0.08801633, 0.09666703, 0.09973557, 0.09666703, 0.08801633])
        """
        return norm.pdf(x, mu, sigma)

    def hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Normal Distribution:

        .. math::
            h(x) = \frac{\frac{1}{\sigma \sqrt{2\pi}}e^{-\frac{1}{2}\left (
                \frac{x - \mu}{\sigma} \right )^{2}}}{1 - \Phi \left( \frac{x
                - \mu}{\sigma} \right )}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Normal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Normal.hf(x, 3, 4)
        array([0.12729011, 0.16145984, 0.19947114, 0.24088849, 0.28526944])
        """
        # not pdf / sf, which is 0 / 0 once both underflow (#444)
        with np.errstate(over="ignore"):
            return normal_hazard((x - mu) / sigma) / sigma

    def Hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the Normal Distribution:

        .. math::
            H(x) = -\ln \left( 1 - \Phi \left( \frac{x - \mu}{\sigma} \right )
            \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Normal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Normal.Hf(x, 3, 4)
        array([0.36894642, 0.51298408, 0.69314718, 0.91306176, 1.17591176])
        """
        # -logsf, not -log(sf): sf rounds to 1 in the left tail, where
        # this was -0.0 (#442), and underflows in the right, where it was
        # inf (#443)
        return 0.0 - norm.logsf(x, mu, sigma)

    def qf(self, u: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Quantile function for the Normal Distribution:

        .. math::
            q(u) = \mu + \sigma \Phi^{-1} \left( u \right )

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Normal distribution at each value u.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Normal
        >>> u = np.array([0.1, 0.2, 0.3, 0.4])
        >>> Normal.qf(u, 3, 4)
        array([-2.12620626, -0.36648493,  0.90239795,  1.98661159])
        """
        return norm.ppf(u, mu, sigma)

    def isf(self, s: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \mu - \sigma \Phi^{-1}(s)

        Examples
        --------
        >>> from surpyval import Normal
        >>> Normal.isf([0.5, 1e-300], 5, 2)
        array([ 5.       , 79.0941926])
        """
        # ndtri of the smaller side, whose argument is exact
        s = np.asarray(s, dtype=float)
        with np.errstate(divide="ignore"):
            z = np.where(s <= 0.5, -ndtri(s), ndtri(1.0 - s))
        return mu + sigma * z

    def mean(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Mean of the Normal distribution

        .. math::
            E = \mu

        Parameters
        ----------

        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        mu : scalar or numpy array
            The mean(s) of the Normal distribution

        Examples
        --------
        >>> from surpyval import Normal
        >>> Normal.mean(3, 4)
        3
        """
        return mu

    def moment(self, m: int, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        m-th (non central) moment of the Normal distribution, computed
        with ``scipy.stats.norm.moment``.

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the Normal distribution

        Examples
        --------
        >>> from surpyval import Normal
        >>> Normal.moment(2, 3, 4)
        np.float64(25.0)
        """
        return symmetric_moment(m, mu, sigma, normal_standard)

    def _var(self, mu: Any, sigma: Any) -> Any:
        return power_product(1.0, (sigma, 2)) + 0.0 * mu

    def entropy(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the Normal distribution.

        .. math::
            S = \frac{1}{2} \ln \left ( 2\pi e \sigma^{2} \right )

        Parameters
        ----------

        mu : numpy array or scalar
            The location parameter for the Normal distribution
        sigma : numpy array or scalar
            The scale parameter for the Normal distribution

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the Normal distribution

        Examples
        --------
        >>> from surpyval import Normal
        >>> Normal.entropy(3, 4)
        np.float64(2.8052328943245635)
        """
        # (not the log of sigma^2, which can overflow or be 0)
        return 0.5 * np.log(2 * np.pi * np.e) + np.log(sigma)

    def log_df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return norm.logpdf(x, mu, sigma)

    def log_sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return norm.logsf(x, mu, sigma)

    def log_ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return norm.logcdf(x, mu, sigma)

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return self.qf(y, 0, 1)

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return self.ff(y, 0, 1)

    def unpack_rr(
        self, params: npt.NDArray, rr: str
    ) -> tuple[Boxable, Boxable]:
        if rr == "y":
            sigma, mu = params
            mu = -mu / sigma
            sigma = 1.0 / sigma
        elif rr == "x":
            sigma, mu = params
        return mu, sigma


Normal: Normal_ = Normal_("Normal")


Gauss: Normal_ = Normal_("Gauss")
