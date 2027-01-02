from __future__ import annotations

from math import factorial
from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd.scipy.special import expit
from scipy.optimize import brentq
from scipy.special import hyp2f1

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.fitters._truncated_limits import (
    offset_past_logistic,
)
from surpyval.univariate.parametric.fitters.mpp import starting_point
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.surpyval_data import SurpyvalData

from .._moments import power_product
from ._stable import (
    log_ratio,
    on_support,
    positive_or_one,
    power_at_zero,
    softplus,
)


class LogLogistic_(OptimisedFitMixin, ParametricFitter):
    r"""
    The LogLogistic distribution: the logarithm of the time to failure is
    Logistic. Like the LogNormal its hazard can rise and then fall, and
    its survival function has a closed form.

    The parameters are the scale ``alpha``, the median life, and the shape
    ``beta``, both positive. On the support :math:`(0, \infty)`,

    .. math::
        R(x) = \frac{1}{1 + \left ( x / \alpha \right )^{\beta}}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import LogLogistic
    >>> model = LogLogistic.from_params([50, 3])
    >>> model.sf([25, 50, 100]).round(4)
    array([0.8889, 0.5   , 0.1111])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution
        """

    # The scale of the Wald band on sf and ff (Parametric._cb_sf_bound):
    # the logit of ff, on which this family is a straight line in
    # log time (#477).
    _cb_link = "logit"

    # How the parameters move with the time (rescale_time): alpha is a time;
    # beta has no unit.
    _time_roles = ("time", "shape")

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=2,
            bounds=((0, None), (0, None)),
            support=(0, np.inf),
            parameter_names=["alpha", "beta"],
            param_map={"alpha": 0, "beta": 1},
            plot_x_scale="log",
        )

    #: The sides of the parameters' intervals that run to the limit as
    #: the offset runs to -inf (``_offset_limit_family``): the scale
    #: ``alpha`` and the shape ``beta``, both up (``LimitFit``).
    _offset_limit_sides = ((0, 1.0), (1, 1.0))

    def _offset_limit_family(self) -> Any:
        """The ``Logistic``: as the offset runs to -inf with beta -> inf,
        ``gamma + alpha e^(L / beta)`` tends to a Logistic distribution
        (#599; see ``OptimisedFitMixin._offset_limit_family``)."""
        from surpyval.univariate.parametric import Logistic

        return Logistic

    def _limit_at_0(self, falling: list[str]) -> str:
        """As ``alpha`` falls to 0 the density over a window tends to that
        of a power law (#2043)."""
        if falling != ["alpha"]:
            return ""
        return ", a power law on the window the data are truncated to"

    def _warn_if_at_limit(
        self,
        surv_data: SurpyvalData,
        results: dict,
        zi: bool,
        lfp: bool,
    ) -> bool:
        """And when the offset of a fit to truncated data has run off to
        where the ``Logistic`` it tends to runs off as well
        (``offset_past_logistic``), and the search did not see it: on lives
        past a window's start, 2 of 150 random fits said "verified" with
        their offset at -9e4 and -1e6, on one processor, and on another
        warned (#2043)."""
        if super()._warn_if_at_limit(surv_data, results, zi, lfp):
            return True
        if (
            not results.get("offset", False)
            or zi
            or lfp
            or results.get("hr", 1.0) != 1
            or results.get("_runaway")
            or results.get("_falling_to_0")
            or not len(surv_data.n_t_unique)
            or not offset_past_logistic(
                self,
                surv_data,
                float(results["gamma"]),
                float(results["_neg_ll"]),
            )
        ):
            return False
        self._warn_runaway(
            surv_data,
            ["gamma", *self.parameter_names],
            {**results, "limit_fits": False},
            offset=True,
            by_limit=True,
        )
        return True

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if offset:
            # alpha and beta are seeded as for an unshifted fit, from the
            # probability plot of the data shifted by the starting offset
            # (``_offset_seed``). The seed was the sum of the unshifted
            # values over the number of failures and a shape of 2: for
            # data well clear of zero the scale came out several times too
            # large, and the search's first step overshot so far that it
            # underflowed.
            return self._offset_seed(data)
        with starting_point():
            # (named: the start of the search, whatever the plots' default)
            start = self._fit_from_surpyval_data(
                data, how="MPP", heuristic="Nelson-Aalen"
            ).params
        return np.asarray(start, dtype=float)

    @staticmethod
    def _mom_start(x: npt.NDArray, moments: int) -> tuple[float, float]:
        r"""A start for the method of moments at which the first
        ``moments`` moments exist, which takes a shape above that number:
        the plot's shape, the usual start, is often below 2.

        With :math:`b = \pi / \beta` the mean is :math:`\alpha b /
        \sin b` and the second moment :math:`2 \alpha^2 b / \sin 2b`, so
        the squared coefficient of variation is :math:`\tan(b) / b - 1`,
        which rises from 0 without limit as :math:`b` goes from 0 to
        :math:`\pi / 2`. The start has the sample's mean and, where its
        shape leaves the higher moments finite, its coefficient of
        variation: with two moments to match it is the answer."""
        mean = float(x.mean())
        ratio = 1.0 + float(x.var()) / mean**2
        b = brentq(
            lambda b: onp.sin(b) - ratio * b * onp.cos(b),
            min(1e-3, onp.sqrt(ratio - 1.0)),
            onp.pi / 2,
            xtol=1e-300,
            rtol=4 * onp.finfo(float).eps,
        )
        beta = max(onp.pi / b, moments + 0.5)
        b = onp.pi / beta
        return mean * float(onp.sin(b)) / b, beta

    def sf(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Survival (or reliability) function for the LogLogistic Distribution:

        .. math::
            R(x) = 1 - \frac{1}{1 + \left ( x / \alpha \right )^{-\beta}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogLogistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogLogistic.sf(x, 3, 4)
        array([0.98780488, 0.83505155, 0.5       , 0.24035608, 0.11473088])
        """
        # The logistic function of -z, z = beta ln(x / alpha): exact
        # where (x / alpha)^beta under- or overflows. x = 0 is its limit,
        # 1 (the negative power raised or was NaN there, #280).
        z, x_pos = self._z(x, alpha, beta)
        return on_support(x, expit(-z), 1.0)

    def ff(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the LogLogistic
        Distribution:

        .. math::
            F(x) = \frac{1}{1 + \left ( x /\alpha \right )^{-\beta}}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogLogistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogLogistic.ff(x, 3, 4)
        array([0.01219512, 0.16494845, 0.5       , 0.75964392, 0.88526912])
        """
        # The logistic function of z: z^beta / (1 + z^beta) was
        # inf / inf = NaN far right (#444), and the negative power of
        # 1 / (1 + z^-beta) raised or was NaN at x = 0 (#280).
        z, x_pos = self._z(x, alpha, beta)
        return on_support(x, expit(z), 0.0)

    def df(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Density function for the LogLogistic Distribution:

        .. math::
            f(x) = \frac{\left ( \beta / \alpha \right ) \left ( x / \alpha
            \right )^{\beta - 1}}{\left ( 1 + \left ( x / \alpha
            \right )^{\beta} \right )^2}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogLogistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogLogistic.df(x, 3, 4)
        array([0.0481856 , 0.27548092, 0.33333333, 0.18258504, 0.08125416])
        """
        # exp(log_df): the direct form is inf / inf = NaN far right, and
        # 0 where its denominator overflows first (#444)
        return np.exp(self.log_df(x, alpha, beta))

    def hf(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the LogLogistic Distribution:

        .. math::
            h(x) = \frac{f(x)}{R(x)}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogLogistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogLogistic.hf(x, 3, 4)
        array([0.04878049, 0.32989691, 0.66666667, 0.75964392, 0.7082153 ])
        """
        # (beta / x) F in logs: the quotient f / R is NaN far right, where
        # both are 0 or the density is NaN (#444)
        z, x_pos = self._z(x, alpha, beta)
        inside = np.exp(np.log(beta) - np.log(x_pos) - softplus(-z))
        return on_support(x, inside, lambda: self._at_zero(alpha, beta)[0])

    def Hf(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the LogLogistic Distribution:

        .. math::
            H(x) = -\ln \left ( R(x) \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogLogistic
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> LogLogistic.Hf(x, 3, 4)
        array([0.01227009, 0.18026182, 0.69314718, 1.42563378, 2.16516608])
        """
        # log(1 + (x / alpha)^beta): -log(sf) is -0.0 where sf rounds to
        # 1 (#442) and inf where it underflows (#443)
        z, x_pos = self._z(x, alpha, beta)
        return on_support(x, softplus(z), 0.0)

    def qf(self, u: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Quantile function for the LogLogistic distribution:

        .. math::
            q(u) = \alpha \left ( \frac{u}{1 - u} \right )^{\frac{1}{\beta}}

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the LogLogistic distribution at each value u

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import LogLogistic
        >>> u = np.array([.1, .2, .3, .4, .5])
        >>> LogLogistic.qf(u, 3, 4)
        array([1.73205081, 2.12132034, 2.42732013, 2.71080601, 3.        ])
        """
        return alpha * (u / (1 - u)) ** (1.0 / beta)

    def isf(self, s: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = \alpha \left( \frac{1 - s}{s} \right)^{1/\beta}

        Examples
        --------
        >>> from surpyval import LogLogistic
        >>> LogLogistic.isf([0.5, 1e-300], 10, 3)
        array([1.e+001, 1.e+101])
        """
        with np.errstate(divide="ignore", over="ignore"):
            return alpha * np.exp((np.log1p(-s) - np.log(s)) / beta)

    def mean(self, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Mean of the LogLogistic distribution

        .. math::
            E = \frac{\alpha \pi / \beta}{sin \left ( \pi / \beta \right )}

        Parameters
        ----------

        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        mean : scalar or numpy array
            The mean(s) of the LogLogistic distribution; infinite for
            ``beta <= 1``

        Examples
        --------
        >>> from surpyval import LogLogistic
        >>> LogLogistic.mean(3, 4)
        np.float64(3.332162203618775)
        """
        if beta > 1:
            return (alpha * np.pi / beta) / (np.sin(np.pi / beta))
        # The tail falls as x**-beta: a positive lifetime's mean is
        # infinite (it was nan, #825).
        return np.inf

    def _mrl_inside(self, x: Any, alpha: float, beta: float) -> Any:
        # In closed form, for the finite mean ``mrl`` asks for (beta > 1).
        # The integral of R past x is an incomplete beta function,
        # (alpha / beta) B(R(x); 1 - 1 / beta, 1 / beta); over R(x) that
        # is x / (beta - 1) 2F1(1, 1; 2 - 1 / beta; R(x)), which divides
        # by no R(x) and so holds where it underflows. Where R(x) is past
        # one half, the mean less the integral up to x, which is
        # x R(x) 2F1(1, 1; 1 + 1 / beta; F(x)).
        x = onp.asarray(x, dtype=float)
        z = beta * (onp.log(x) - onp.log(alpha))
        early = z < 0.0
        out = onp.empty(x.shape)
        xe, xl = x[early], x[~early]
        rest = (beta - 1.0) / beta
        # (the mean's sine at the smaller of two angles summing to pi: near
        # pi its argument has lost the digits)
        sine = onp.sin(onp.pi * min(rest, 1.0 / beta))
        mean = alpha * (onp.pi / beta) / sine
        out[early] = mean / expit(-z[early]) - xe * hyp2f1(
            1.0, 1.0, 1.0 + 1.0 / beta, expit(z[early])
        )
        out[~early] = (
            xl / (beta - 1.0) * hyp2f1(1.0, 1.0, 1.0 + rest, expit(-z[~early]))
        )
        return out

    @staticmethod
    def _z(x: Numeric, alpha: Boxable, beta: Boxable) -> tuple:
        """``z = beta ln(x / alpha)``, the logistic variable (``F`` is
        its logistic function), and ``x`` with the points at and below
        0 replaced by 1."""
        x_pos = positive_or_one(x)
        return beta * log_ratio(x_pos, alpha), x_pos

    @staticmethod
    def _at_zero(alpha: Boxable, beta: Boxable) -> tuple:
        """The density (and hazard) at x = 0 and its log, where it
        behaves like (beta / alpha) (x / alpha)^(beta - 1)."""
        return power_at_zero(beta - 1.0, np.log(beta) - np.log(alpha))

    def log_df(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        # ln(beta / x) + ln F + ln R. The limit at x = 0 is exact: the
        # formula was 0 * log 0 = NaN there at beta = 1 (#444).
        z, x_pos = self._z(x, alpha, beta)
        inside = np.log(beta) - np.log(x_pos) - softplus(-z) - softplus(z)
        return on_support(x, inside, lambda: self._at_zero(alpha, beta)[1])

    def log_sf(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        # -log(1 + e^z): neither overflows (log(alpha^beta + x^beta) did
        # for beta ln(x) beyond ~709, #280) nor cancels (the difference
        # of two logs of that size lost the digits of a log near 0, #442)
        z, x_pos = self._z(x, alpha, beta)
        return on_support(x, -softplus(z), 0.0)

    def log_ff(self, x: Numeric, alpha: Boxable, beta: Boxable) -> Boxable:
        z, x_pos = self._z(x, alpha, beta)
        return on_support(x, -softplus(-z), -np.inf)

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return np.log(x)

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
            beta = params[0]
            alpha = np.exp(params[1] / -beta)
        elif rr == "x":
            beta = 1.0 / params[0]
            alpha = np.exp(params[1] / (beta * params[0]))
        return alpha, beta

    def moment(self, m: int, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""
        The ``m``-th raw moment :math:`E[X^{m}]` of the LogLogistic
        distribution. It exists only for :math:`\beta > m`; otherwise
        ``nan`` is returned.

        Examples
        --------
        >>> from surpyval import LogLogistic
        >>> LogLogistic.moment(2, 10, 3)
        np.float64(241.83991523122904)
        """
        if m == 0:
            return onp.float64(1.0) + 0.0 * alpha
        # infinite from the order of the shape on, as the mean is
        exists = beta > m
        shape = np.where(exists, beta, 2.0 * m)
        angle = np.pi * m / shape
        # (its sine from the nearer end, exact where it is next to pi)
        sine = np.sin(np.minimum(angle, np.pi * (shape - m) / shape))
        out = power_product(angle / sine, (alpha, m))
        out = np.where(exists, out, np.inf)
        return out[()] if isinstance(out, onp.ndarray) else out

    def _var(self, alpha: Any, beta: Any) -> Any:
        # With b = pi / beta: b (sin b - b cos b) / (sin(b)^2 cos b) scales
        # squared; infinite, as the second moment is, for a shape up to 2
        exists = onp.asarray(beta) > 2.0
        shape = onp.where(exists, beta, 4.0)
        b = onp.pi / shape
        small = b < 0.5
        bs = onp.where(small, b, 0.0)
        series: Any = 0.0
        for n in range(8, 0, -1):
            c = (-1.0) ** (n + 1) * 2 * n / factorial(2 * n + 1)
            series = series * bs * bs + c
        rest = onp.where(small, series * bs**3, onp.sin(b) - b * onp.cos(b))
        # (cos b from the nearer end, exact where the shape is next to 2)
        cosine = onp.sin(onp.pi * (shape - 2.0) / (2.0 * shape))
        out = power_product(b * rest / onp.sin(b) ** 2 / cosine, (alpha, 2))
        return onp.where(exists, out, onp.inf)[()]

    def entropy(self, alpha: Boxable, beta: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the LogLogistic distribution.

        .. math::
            S = \ln \left ( \frac{\alpha}{\beta} \right ) + 2

        Parameters
        ----------

        alpha : numpy array or scalar
            scale parameter for the LogLogistic distribution
        beta : numpy array or scalar
            shape parameter for the LogLogistic distribution

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the LogLogistic distribution

        Examples
        --------
        >>> from surpyval import LogLogistic
        >>> LogLogistic.entropy(3, 4)
        np.float64(1.7123179275482192)
        """
        return np.log(alpha / beta) + 2


LogLogistic: LogLogistic_ = LogLogistic_("LogLogistic")
