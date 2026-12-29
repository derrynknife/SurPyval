from __future__ import annotations

from typing import Any

import numpy.typing as npt
from scipy.optimize import brentq
from scipy.special import ndtri

import surpyval.utils.boxed_numpy as np
from surpyval.univariate import parametric as para
from surpyval.univariate.parametric.distributions._mp_limits import (
    mp_beyond,
    mp_log_value,
)
from surpyval.univariate.parametric.fitters.closed_form import (
    is_uncensored_and_untruncated,
    weighted_mean_and_std,
)
from surpyval.univariate.parametric.fitters.direct_shape import for_a_start
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils import normal as norm
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.surpyval_data import SurpyvalData

from ._stable import normal_hazard, on_support, positive_or_one


def _log_pos(x: Numeric) -> Boxable:
    """``log(x)`` for x > 0, and 0 (a stand-in the caller replaces) at and
    below 0."""
    return np.log(positive_or_one(x))


def _mp_log_half_erfc(w: Any) -> Any:
    """``log(erfc(w) / 2)`` at 50 digits. mpmath's ``erfc`` fails where
    ``w**2`` passes the largest double (an ``OverflowError``, a
    ``MemoryError`` further out); past a ``w`` of ``2**500`` the first term
    of its expansion, ``e^(-w^2) / (w sqrt(pi))``, is exact to 1e-300."""
    from surpyval._likelihood_ratio.precision import mpmath

    if mpmath.isfinite(w) and mpmath.mag(w) > 500:
        if w < 0:
            return mpmath.mpf(0)
        if mp_beyond(w * w):
            return mpmath.ninf
        return -w * w - mpmath.log(w) - mpmath.log(mpmath.pi) / 2 - mpmath.ln2
    return mpmath.log(mpmath.erfc(w) / 2)


class LogNormal_(OptimisedFitMixin, ParametricFitter):
    r"""
    The LogNormal distribution: the logarithm of the time to failure is
    Normal. It suits failures from the product of many small effects
    (fatigue, corrosion, repair times). ``Galton`` is the same
    distribution under another name.

    The parameters are ``mu`` and ``sigma`` (positive), the mean and the
    standard deviation of the log of the time. On the support
    :math:`(0, \infty)`, with :math:`\Phi` the standard normal CDF,

    .. math::
        R(x) = 1 - \Phi \left( \frac{\ln(x) - \mu}{\sigma} \right ).

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import LogNormal
    >>> model = LogNormal.from_params([4.0, 0.5])
    >>> model.sf([30, 55, 100]).round(4)
    array([0.8845, 0.4941, 0.1131])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution
        """

    # The scale of the Wald band on sf and ff (Parametric._cb_sf_bound):
    # the normal quantile of ff, on which this family is a straight line in
    # log time (#477).
    _cb_link = "probit"

    @property
    def canonical_name(self) -> str:
        # The same for both names of the distribution (``Galton``
        # is another name for ``LogNormal``).
        return "LogNormal"

    # How the parameters move with the time (rescale_time): mu is the log of a
    # time; sigma has no unit.
    _time_roles = ("log_time", "shape")

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=2,
            # mu is the mean of the *log* data — any real number. A (0, None)
            # bound made every fit with geometric mean < 1 fail (#257).
            bounds=((None, None), (0, None)),
            support=(0, np.inf),
            parameter_names=["mu", "sigma"],
            param_map={"mu": 0, "sigma": 1},
            plot_x_scale="log",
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

    #: The sides of the parameters' intervals that run to the limit as
    #: the offset runs to -inf (``_offset_limit_family``): ``mu`` (the log
    #: of the distance to the offset) up, ``sigma`` down (``LimitFit``).
    _offset_limit_sides = ((0, 1.0), (1, -1.0))

    #: With an estimated offset the likelihood is unbounded for all data,
    #: along a path on which the offset approaches the first failure
    #: (Hill, 1963): an offset fit there has no maximum short of it,
    #: whatever the likelihood does with ``mu`` and ``sigma`` held
    #: (``ExtendedLikelihoodRatio._refuse_unbounded_fit``).
    _offset_unbounded = "Hill 1963"

    def _offset_limit_family(self) -> Any:
        """The ``Normal``: as the offset runs to -inf with sigma -> 0,
        ``gamma + exp(mu + sigma Z)`` tends to a Normal distribution
        (#599; see ``OptimisedFitMixin._offset_limit_family``)."""
        from surpyval.univariate.parametric import Normal

        return Normal

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if offset:
            # mu and sigma from the data shifted by the starting offset
            # (``_offset_seed``), where the log transform is defined
            return self._offset_seed(data)
        x, c, n = data.x, data.c, data.n
        logs = np.log(x)
        try:
            with for_a_start():
                norm_mod = para.Normal.fit(logs, c=c, n=n, how="MLE")
        except NoFiniteMaximumError:
            # A start never refuses data that the fit it is for can be made
            # to: it has neither the windows nor the fixed parameter that
            # can still leave them a maximum. The Normal's own start on the
            # logs, or, where one failure time leaves that no spread, their
            # mean and theirs (1 where they have none)
            own = SurpyvalData(logs, c, n, group_and_sort=False)
            with np.errstate(all="ignore"):
                try:
                    start = para.Normal._parameter_initialiser(own)
                except ValueError:
                    start = np.full(2, np.nan)
            if np.all(np.isfinite(start)) and start[1] > 0:
                return start
            mu = np.average(logs, weights=n)
            sigma = np.average((logs - mu) ** 2, weights=n) ** 0.5
            return np.array([mu, sigma if sigma > 0 else 1.0], dtype=float)
        mu, sigma = norm_mod.params
        return np.array([mu, sigma], dtype=float)

    def _closed_form_mle(self, data: SurpyvalData) -> npt.NDArray | None:
        r"""Exact MLE on complete data: the Normal closed form applied to
        :math:`\log x`, since the parameters are those of the underlying
        normal. Censoring or truncation fall back to the optimiser for
        the same reason they do for the Normal.
        """
        if not is_uncensored_and_untruncated(data):
            return None
        x = np.asarray(data.x, dtype=float)
        if x.ndim != 1 or not (x > 0).all():
            return None
        return weighted_mean_and_std(np.log(x), data.n)

    def sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Survival (or Reliability) function for the LogNormal Distribution:

        .. math::
            R(x) = 1 - \Phi \left( \frac{\ln(x) - \mu}{\sigma} \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogNormal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogNormal.sf(x, 3, 4)
        array([0.77337265, 0.71793339, 0.68273014, 0.65668272, 0.63594491])
        """
        # norm.sf, not 1 - cdf: the difference is 0 past survival ~1e-16.
        # log(0) = -inf gives sf(0) = 1, which is right.
        with np.errstate(divide="ignore"):
            log_x = np.log(x)
        return norm.sf(log_x, mu, sigma)

    def ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the LogNormal Distribution:

        .. math::
            F(x) = \Phi \left( \frac{\ln(x) - \mu}{\sigma} \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogNormal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogNormal.ff(x, 3, 4)
        array([0.22662735, 0.28206661, 0.31726986, 0.34331728, 0.36405509])
        """
        return on_support(x, norm.cdf(_log_pos(x), mu, sigma), 0.0)

    def df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Density function for the LogNormal Distribution:

        .. math::
            f(x) = \frac{1}{x \sigma \sqrt{2\pi}}e^{-\frac{1}{2}\left (
                \frac{\ln x - \mu}{\sigma} \right )^{2}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogNormal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogNormal.df(x, 3, 4)
        array([0.07528436, 0.04222769, 0.02969364, 0.02298522, 0.01877747])
        """
        # 0 at x = 0, where the formula is inf * 0 = NaN (#444)
        return np.exp(self.log_df(x, mu, sigma))

    def hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the LogNormal Distribution:

        .. math::
            h(x) = \frac{f(x)}{R(x)}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogNormal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogNormal.hf(x, 3, 4)
        array([0.09734551, 0.05881839, 0.04349249, 0.03500202, 0.02952687])
        """
        # the normal hazard of log x, which stays finite where the
        # density and survival function underflow; 0 at x = 0 and inf
        finite = (x > 0) & (x < np.inf)
        x_pos = np.where(finite, x, 1.0)
        z = (np.log(x_pos) - mu) / sigma
        scale = sigma * x_pos
        if np.any(scale == 0):
            # sigma x underflows at a subnormal x with a small sigma: 0 / 0
            # where the hazard is 0, divided out one factor at a time (#561)
            scale = np.where(scale == 0, 1.0, scale)
            hz = normal_hazard(z)
            ratio = np.where(
                sigma * x_pos == 0, hz / sigma / x_pos, hz / scale
            )
            return on_support(x, np.where(finite, ratio, 0.0), 0.0)
        inside = np.where(finite, normal_hazard(z) / scale, 0.0)
        return on_support(x, inside, 0.0)

    def Hf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the LogNormal Distribution:

        .. math::
            H(x) = -\ln \left ( R(x) \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogNormal
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogNormal.Hf(x, 3, 4)
        array([0.25699427, 0.33137848, 0.3816556 , 0.4205543 , 0.45264333])
        """
        return -self.log_sf(x, mu, sigma)

    def qf(self, u: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Quantile function for the LogNormal Distribution:

        .. math::
            q(u) = e^{\mu + \sigma \Phi^{-1} \left( u \right )}

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the LogNormal distribution at each value u.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogNormal
        >>> u = np.array([0.1, 0.2, 0.3, 0.4])
        >>> LogNormal.qf(u, 3, 4)
        array([0.11928899, 0.69316658, 2.46550819, 7.29078766])
        """
        return np.exp(norm.ppf(u, mu, sigma))

    def isf(self, s: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \exp\left(\mu - \sigma \Phi^{-1}(s)\right)

        Examples
        --------
        >>> from surpyval import LogNormal
        >>> LogNormal.isf([0.5, 1e-300], 2, 0.5)
        array([7.38905610e+00, 8.18961924e+08])
        """
        s = np.asarray(s, dtype=float)
        with np.errstate(divide="ignore"):
            z = np.where(s <= 0.5, -ndtri(s), ndtri(1.0 - s))
        with np.errstate(over="ignore"):
            return np.exp(mu + sigma * z)

    def mean(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Mean of the LogNormal Distribution:

        .. math::
            E = e^{\mu + \frac{\sigma^2}{2}}

        Parameters
        ----------

        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        mean : scalar or numpy array
            The mean of the LogNormal distribution.

        Examples
        --------
        >>> from surpyval import LogNormal
        >>> LogNormal.mean(3, 4)
        np.float64(59874.14171519782)
        """
        # not sigma**2, an OverflowError for a large Python float
        return np.exp(mu + (sigma * sigma) / 2)

    def moment(self, m: int, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        m-th (non central) moment of the LogNormal distribution

        .. math::
            E\left [ X^{m} \right ] = e^{m\mu + \frac{m^{2}\sigma^{2}}{2}}

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the LogNormal distribution

        Examples
        --------
        >>> from surpyval import LogNormal
        >>> LogNormal.moment(2, 3, 4)
        np.float64(3.1855931757113756e+16)
        """
        return np.exp(m * mu + (m**2 * sigma**2) / 2)

    def _var(self, mu: Any, sigma: Any) -> Any:
        # the second moment, less its share that is the squared mean
        with np.errstate(over="ignore"):
            s2 = sigma * sigma
            return np.exp(2.0 * mu + 2.0 * s2) * -np.expm1(-s2)

    def entropy(self, mu: Boxable, sigma: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the LogNormal distribution.

        .. math::
            S = \mu + \frac{1}{2} \ln \left ( 2\pi e \sigma^{2} \right )

        Parameters
        ----------

        mu : numpy array or scalar
            The location parameter for the LogNormal distribution
        sigma : numpy array or scalar
            The scale parameter for the LogNormal distribution

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the LogNormal distribution

        Examples
        --------
        >>> from surpyval import LogNormal
        >>> LogNormal.entropy(3, 4)
        np.float64(5.805232894324563)
        """
        # (not the log of sigma^2, which can overflow or be 0)
        return mu + 0.5 * np.log(2 * np.pi * np.e) + np.log(sigma)

    def log_df(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        # -inf at x = 0, where the formula is inf - inf = NaN (#444)
        log_x = _log_pos(x)
        inside = -log_x + norm.logpdf(log_x, mu, sigma)
        return on_support(x, inside, -np.inf)

    # The functions at 50 digits for the check of a far likelihood-ratio
    # root (``_likelihood_ratio.precision``; an offset model's: its
    # profile runs out to the first failure, #1690).
    @staticmethod
    def _mp_log_df(x: Any, mu: Any, sigma: Any) -> Any:
        from surpyval._likelihood_ratio.precision import mpmath

        z = (mpmath.log(x) - mu) / sigma
        return mp_log_value(
            -mpmath.log(x)
            - mpmath.log(sigma)
            - mpmath.log(2 * mpmath.pi) / 2
            - z * z / 2
        )

    @staticmethod
    def _mp_log_ff(x: Any, mu: Any, sigma: Any) -> Any:
        from surpyval._likelihood_ratio.precision import mpmath

        z = (mpmath.log(x) - mu) / sigma
        return _mp_log_half_erfc(-z / mpmath.sqrt(2))

    @staticmethod
    def _mp_log_sf(x: Any, mu: Any, sigma: Any) -> Any:
        from surpyval._likelihood_ratio.precision import mpmath

        z = (mpmath.log(x) - mu) / sigma
        return _mp_log_half_erfc(z / mpmath.sqrt(2))

    def log_ff(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return on_support(x, norm.logcdf(_log_pos(x), mu, sigma), -np.inf)

    def log_sf(self, x: Numeric, mu: Boxable, sigma: Boxable) -> Boxable:
        return on_support(x, norm.logsf(_log_pos(x), mu, sigma), 0.0)

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return np.log(x)

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return para.Normal.qf(y, 0, 1)

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return para.Normal.ff(y, 0, 1)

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

    def _mom(self, x: npt.NDArray) -> tuple[float, float]:
        norm_mod = para.Normal.fit(np.log(x), how="MOM")
        mu, sigma = norm_mod.params
        return mu, sigma

    def _mom_offset(self, x: npt.NDArray) -> npt.NDArray | None:
        r"""The offset LogNormal matching the sample's mean, variance and
        third central moment exactly, as ``(gamma, mu, sigma)``; ``None``
        where no such model exists and the optimiser has to find the
        closest one.

        The skewness depends on sigma alone, through ``w = exp(sigma^2)``:

        .. math::
            g = (w + 2)\sqrt{w - 1},

        so with ``t = w - 1`` it is the root of ``t (t + 3)^2 = g^2``,
        which increases in ``t`` and lies in ``(0, g^2 / 9]``. The
        variance ``e^{2\mu} w (w - 1)`` then gives mu, and the mean the
        offset.

        The optimiser reached the same answer only from some starting
        points. The mismatch has a second, spurious minimum with the
        offset pressed against the first observation (0.19 on a sample
        whose moments are matched exactly at an offset 24 below it), and
        which one a search ends in depends on its route -- on how far it
        steps in mu, a log-location whose starting magnitude moves with
        the data's units. The same sample fitted by moments in five
        different units came back with the offset at the first
        observation in three of them.

        None is returned for a sample with no positive skew (a LogNormal
        is always right skewed) and where the solution puts the offset
        at or above the smallest value.
        """
        x = np.asarray(x, dtype=float)
        m1 = x.mean()
        m2 = np.mean((x - m1) ** 2)
        m3 = np.mean((x - m1) ** 3)
        if not (m2 > 0 and m3 > 0):
            return None
        g2 = m3**2 / m2**3
        t = brentq(
            lambda t: t * (t + 3) ** 2 - g2,
            0.0,
            g2 / 9.0,
            xtol=1e-300,
            rtol=4 * np.finfo(float).eps,
        )
        if not t > 0:
            return None
        sigma = np.sqrt(np.log1p(t))
        mu = 0.5 * np.log(m2 / ((1 + t) * t))
        gamma = m1 - np.sqrt(m2 / t)
        if not (np.isfinite([gamma, mu, sigma]).all() and gamma < x.min()):
            return None
        return np.array([gamma, mu, sigma])


def lognormal_start(data: SurpyvalData) -> tuple[float, float]:
    """``mu`` and ``sigma`` of the LogNormal fitted to ``data``, from which
    the families close to it start; ``nan`` where that fit has no maximum:
    a start never refuses data that its own family can be fitted to."""
    with np.errstate(all="ignore"):
        try:
            model = LogNormal._fit_from_surpyval_data(data, how="MLE")
        except NoFiniteMaximumError:
            return np.nan, np.nan
    mu, sigma = (float(v) for v in model.params)
    return mu, sigma


LogNormal: LogNormal_ = LogNormal_("LogNormal")


Galton: LogNormal_ = LogNormal_("Galton")
