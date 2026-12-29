from __future__ import annotations

import warnings
from typing import Any

import numpy as onp
import numpy.typing as npt
from scipy.special import gamma as gamma_func
from scipy.special import gammaln

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.nonparametric import plotting_positions
from surpyval.univariate.parametric.fitters.closed_form import (
    entry_times,
)
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.linalg import finite_lstsq
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.warnings import caller_stacklevel

from .._moments import power_product
from ._stable import log1mexp, on_support, positive_or_one


def _ends(x: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """The lower and the upper ends of the values ``x``, intervals (two
    columns) or not."""
    x = onp.asarray(x, dtype=float)
    return (x[:, 0], x[:, 1]) if x.ndim == 2 else (x, x)


class Exponential_(OptimisedFitMixin, ParametricFitter):
    r"""
    The Exponential distribution: a constant hazard, the
    ``failure_rate``, so a unit's remaining life does not depend on its
    age (random failures, no wear). Its mean life is
    ``1 / failure_rate``.

    The one parameter is the ``failure_rate`` :math:`\lambda` (positive).
    On the support :math:`(0, \infty)`,

    .. math::
        R(x) = e^{-\lambda x}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values.

    Examples
    --------
    >>> from surpyval import Exponential
    >>> model = Exponential.from_params([0.01])
    >>> model.sf([50, 100, 200]).round(4)
    array([0.6065, 0.3679, 0.1353])
    >>> round(float(model.mean()), 6)
    100.0
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution
        """

    # The scale of the Wald band on sf and ff (Parametric._cb_sf_bound):
    # log(-log sf), on which this family is a straight line in
    # log time (#477).
    _cb_link = "loglog"

    # How the parameters move with the time (rescale_time): the failure rate is
    # per unit of time.
    _time_roles = ("rate",)

    def _lr_closed_form(
        self, model: Any, kind: str, at: Any, crit: float
    ) -> tuple[npt.NDArray, npt.NDArray] | None:
        """The likelihood-ratio bounds of a fit with an offset on truncated
        lives, from its region's formula (``_exponential_region``;
        ``LikelihoodRatioMixin._lr_closed_form`` says what is asked and
        returned). They are measured
        from the greatest likelihood there is, and say so where the level
        leaves the fit itself out."""
        from . import _exponential_region as own

        if not crit > 0:
            return None
        region = own.offset_region(model)
        if region is None:
            return None
        kind = {"R": "sf", "F": "ff"}.get(kind, kind)
        if kind == "param":
            kind, at = at[0], [None]
        with np.errstate(all="ignore"):
            allowed = region.within(crit / 2.0)
            if allowed is None:
                return None
            asked = onp.ravel(onp.asarray(at, dtype=object))
            if asked.size == 0:
                return onp.zeros(0), onp.zeros(0)
            ends = [own.bounds(region, kind, v, crit / 2.0) for v in asked]
        if any(end is None for end in ends):
            return None
        own.warn_left_out(region, model, crit / 2.0)
        least, greatest = onp.array(ends, dtype=float).T
        return least, greatest

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=1,
            bounds=((0, None),),
            support=(0, np.inf),
            parameter_names=["failure_rate"],
            param_map={"failure_rate": 0},
            plot_x_scale="linear",
            y_ticks=[
                0.05,
                0.4,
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

    def _closed_form_mle(self, data: SurpyvalData) -> npt.NDArray | None:
        r"""Exact MLE: total events over total exposure.

        With only exact and right-censored observations the
        log-likelihood is
        :math:`d\log\lambda - \lambda\sum n_i (x_i - tl_i)`, whose
        score is linear in :math:`1/\lambda`, giving

        .. math::
            \hat{\lambda} = \frac{\sum_i n_i 1[c_i = 0]}
                                   {\sum_i n_i (x_i - tl_i)} .

        Left truncation is admissible because it only moves each unit's
        exposure from :math:`x` to :math:`x - tl`. Left censoring,
        interval censoring and right truncation each introduce a
        :math:`\log(1 - e^{-\lambda t})` term and make the score
        transcendental, so those fall back to the optimiser.
        """
        c = np.asarray(data.c)
        if not np.isin(c, (0, 1)).all():
            # Left (-1) or interval (2) censoring: no closed form.
            return None
        if np.isfinite(np.asarray(data.t[:, 1])).any():
            # Right truncation: no closed form.
            return None

        x = np.asarray(data.x, dtype=float)
        if x.ndim != 1:
            return None
        n = np.asarray(data.n, dtype=float)

        events = n[c == 0].sum()
        exposure = (n * (x - entry_times(data))).sum()
        if not (events > 0 and exposure > 0):
            # A boundary estimate (no events, or no exposure) sits outside
            # the open bound on the rate; let the optimiser report it.
            return None
        return np.array([events / exposure])

    def _start_that_matters(
        self, start: float, x: npt.NDArray, c: npt.NDArray, tl: npt.NDArray
    ) -> float:
        """Midway between the first failure and the last truncation or
        censoring time before it, where there are offsets from ``start``
        up to that failure that no life spans, else ``start``.

        What is left of a life past its truncation does not depend on
        where the family starts, and a unit censored before the start says
        nothing. So only a life that was under observation before the
        offset and beyond it says anything of it, and where none was the
        likelihood is the same at every offset: a search that starts in
        such a stretch, or comes to one, stays there and took it for a
        maximum. Just before the first failure that failure's own life
        spans the offset, and the likelihood rises up to it."""
        low, high = _ends(x)
        first = float(onp.min(low[c != 1], initial=onp.inf))
        if not start < first < onp.inf:
            return start
        before = onp.concatenate([tl[tl < first], high[high < first]])
        last = float(onp.max(before, initial=-onp.inf))
        # The lives in order of truncation: a stretch between the furthest
        # that those so far reach and the next one's truncation is spanned
        # by none
        some = (high > start) & (tl < first)
        order = onp.argsort(tl[some])
        entry, reach = tl[some][order], high[some][order]
        reached = onp.maximum.accumulate(reach)[:-1]
        spanned = (
            entry.size > 0
            and entry[0] < start
            and not onp.any((entry[1:] > reached) & (reached < first))
        )
        if spanned or not onp.isfinite(last):
            return start
        return last + 0.5 * (first - last)

    def _flat_offsets(
        self, gamma: float, x: npt.NDArray, c: npt.NDArray, tl: npt.NDArray
    ) -> "tuple[float, float] | None":
        """The stretch about ``gamma`` that no life spans (see
        ``_start_that_matters``)."""
        low, high = _ends(x)
        if onp.any((tl < gamma) & (gamma < high)):
            return None
        times = onp.concatenate([tl, low, high])
        below = onp.max(times[times <= gamma], initial=-onp.inf)
        above = onp.min(times[times >= gamma], initial=onp.inf)
        return float(below), float(above)

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        if offset:
            # The rate of the data shifted by the starting offset
            # (``_offset_seed``); it was the unshifted data's, a fraction
            # of the shifted one's for data well clear of 0 (#622)
            return self._offset_seed(data)
        x = data.x
        rate = 1.0 / x[np.isfinite(x)].mean()
        return np.array([rate], dtype=float)

    def sf(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        r"""

        Survival (or Reliability) function for the Exponential Distribution:

        .. math::
            R(x) = e^{-\lambda x}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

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
        >>> from surpyval import Exponential
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Exponential.sf(x, 3)
        array([4.97870684e-02, 2.47875218e-03, 1.23409804e-04, 6.14421235e-06,
               3.05902321e-07])
        """
        return np.exp(-failure_rate * x)

    def cs(self, x: Numeric, given: Numeric, failure_rate: Boxable) -> Boxable:
        r"""

        Conditional survival function for the Exponential Distribution:

        .. math::
            R(x) = e^{-\lambda x}

        The Exponential distribution is memoryless, and hence is the same as
        the regular survival distribution.

        .. versionchanged:: 0.22
           The time already survived is ``given`` (it was ``X``), the
           name the regression models' ``sf_tvc(..., given=)`` uses.

        .. versionchanged:: 0.23
           ``X`` is removed.

        Parameters
        ----------

        x : numpy array or scalar
            The value(s) at which the function will be calculated
        given : numpy array or scalar
            The value(s) at which each value(s) in x was known to have survived
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        cs : scalar or numpy array
            the conditional survival probability.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Exponential
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Exponential.cs(x, 5, 3)
        array([4.97870684e-02, 2.47875218e-03, 1.23409804e-04, 6.14421235e-06,
               3.05902321e-07])
        """
        return self.sf(x, failure_rate)

    def ff(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        r"""

        CDF (or unreliability or failure) function for the Exponential
        Distribution:

        .. math::
            F(x) = 1 - e^{-\lambda x}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the CDF for each value of x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Exponential
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Exponential.ff(x, 3)
        array([0.95021293, 0.99752125, 0.99987659, 0.99999386, 0.99999969])
        """
        return -np.expm1(-failure_rate * x)

    def df(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        r"""

        Density function for the Exponential Distribution:

        .. math::
            f(x) = \lambda e^{-\lambda x}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        df : scalar or numpy array
            The density of the Exponential distribution for each value of x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Exponential
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Exponential.df(x, 3)
        array([1.49361205e-01, 7.43625653e-03, 3.70229412e-04, 1.84326371e-05,
               9.17706962e-07])
        """
        return failure_rate * np.exp(-failure_rate * x)

    def hf(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Exponential Distribution.

        .. math::
            h(x) = \lambda

        The failure rate for the exponential distribution is constant. So this
        function only returns the input failure rate in the same shape as x.

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        hf : scalar or numpy array
            The instantaneous hazard rate of the Exponential distribution for
            each value of x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Exponential
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Exponential.hf(x, 3)
        array([3, 3, 3, 3, 3])
        """
        return np.ones_like(x) * failure_rate

    def Hf(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        r"""

        Cumulative hazard rate for the Exponential Distribution.

        .. math::
            H(x) = \lambda x

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        hf : scalar or numpy array
            The cumulative hazard rate of the Exponential distribution for each
            value of x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Exponential
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Exponential.Hf(x, 3)
        array([ 3,  6,  9, 12, 15])
        """
        x = np.array(x)
        return failure_rate * x

    def qf(self, u: Numeric, failure_rate: Boxable) -> Boxable:
        r"""

        Quantile function for the Exponential Distribution:

        .. math::
            q(u) = \frac{-\ln\left ( 1 - u \right )}{\lambda}

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Exponential distribution at each value u.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Exponential
        >>> u = np.array([.1, .2, .3, .4, .5])
        >>> Exponential.qf(u, 3)
        array([0.03512017, 0.07438118, 0.11889165, 0.17027521, 0.23104906])
        """
        return -np.log1p(-u) / failure_rate

    def isf(self, s: Numeric, failure_rate: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = -\ln(s) / \lambda

        Examples
        --------
        >>> from surpyval import Exponential
        >>> Exponential.isf([0.5, 1e-300], 0.1)
        array([   6.93147181, 6907.75527898])
        """
        with np.errstate(divide="ignore"):
            return -np.log(s) / failure_rate

    def _mrl_inside(self, x: Any, failure_rate: float) -> Any:
        # Memoryless: the mean residual life is the mean at every age.
        return np.full(np.shape(x), 1.0 / failure_rate)

    def mean(self, failure_rate: Boxable) -> Boxable:
        r"""

        Calculates the mean of the Exponential distribution with given
        parameters.

        .. math::
            E = \frac{1}{\lambda}

        Parameters
        ----------

        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        mean : scalar or numpy array
            The mean(s) of the Exponential distribution

        Examples
        --------
        >>> from surpyval import Exponential
        >>> Exponential.mean(3)
        0.3333333333333333
        """
        return 1.0 / failure_rate

    def moment(self, m: int, failure_rate: Boxable) -> Boxable:
        r"""

        Calculates the m-th moment of the Exponential distribution.

        .. math::
            E = \frac{m!}{\lambda^{m}}

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the Exponential distribution

        Examples
        --------
        >>> from surpyval import Exponential
        >>> Exponential.moment(2, 3)
        np.float64(0.2222222222222222)
        """
        return power_product(
            gamma_func(m + 1.0),
            (failure_rate, -m),
            log_factor=lambda: gammaln(m + 1.0),
        )

    def _var(self, failure_rate: Any) -> Any:
        return power_product(1.0, (failure_rate, -2))

    def entropy(self, failure_rate: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the Exponential distribution.

        .. math::
            S = 1 - \ln \left ( \lambda \right )

        Parameters
        ----------

        failure_rate : numpy array or scalar
            The scale parameter for the Exponential distribution

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the Exponential distribution

        Examples
        --------
        >>> from surpyval import Exponential
        >>> Exponential.entropy(3)
        np.float64(-0.09861228866810978)
        """
        return 1 - np.log(failure_rate)

    def log_df(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        return np.log(failure_rate) - failure_rate * x

    def log_sf(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        return -failure_rate * x

    def log_ff(self, x: Numeric, failure_rate: Boxable) -> Boxable:
        # log(1 - e^-r) with r = failure_rate * x: exact where F rounds to
        # 1 (the generic log(-expm1(-r)) is 0 there, #442) and finite
        # where r underflows.
        x_pos = positive_or_one(x)
        log_ff, _ = log1mexp(
            failure_rate * x_pos, np.log(failure_rate) + np.log(x_pos)
        )
        return on_support(x, log_ff, -np.inf)

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        mask = (y == 0) | (y == 1)
        out = np.zeros_like(y)
        out[~mask] = -np.log(1 - y[~mask])
        out[mask] = np.nan
        return out

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        # Inverse of y = -log(1 - F) is F = 1 - exp(-y) (#257).
        return 1 - np.exp(-y)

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
        # Forward the truncation windows (previously dropped, #280).
        x_pp, r, d, F = plotting_positions(
            x, c=c, n=n, t=t, heuristic=heuristic
        )

        if not on_d_is_0:
            x_pp = x_pp[d > 0]
            F = F[d > 0]

        # Linearise
        y_pp = np.asarray(self.mpp_y_transform(F))

        mask = np.isfinite(y_pp)
        if not mask.all():
            warnings.warn(
                "Some Infinite values encountered in plotting points and have \
                been ignored.",
                stacklevel=caller_stacklevel(),
            )
            y_pp = y_pp[mask]
            x_pp = x_pp[mask]

        if offset:
            if rr == "y":
                # y = lambda * (x - gamma): slope is lambda, intercept is
                # -lambda * gamma.
                params = np.polyfit(x_pp, y_pp, 1)
                failure_rate = params[0]
                gamma = -params[1] * (1.0 / failure_rate)
            else:
                # x = y / lambda + gamma: slope is 1/lambda and the
                # intercept IS gamma (the y-on-x inversion was applied to
                # the x-on-y fit, returning nonsense, #257).
                params = np.polyfit(y_pp, x_pp, 1)
                failure_rate = 1.0 / params[0]
                gamma = params[1]
            return {"params": np.array([failure_rate]), "gamma": gamma}
        else:
            if rr == "y":
                x_pp = x_pp[:, np.newaxis]
                failure_rate = finite_lstsq(x_pp, y_pp, rcond=None)[0]
            elif rr == "x":
                y_pp = y_pp[:, np.newaxis]
                mttf = finite_lstsq(y_pp, x_pp, rcond=None)[0]
                failure_rate = 1.0 / mttf
            return {"params": np.array([failure_rate[0]])}


Exponential: Exponential_ = Exponential_("Exponential")
