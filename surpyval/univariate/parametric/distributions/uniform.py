from __future__ import annotations

from typing import Any

import numpy as onp
import numpy.typing as npt
from autograd.tracer import isbox
from scipy.optimize import brentq, minimize_scalar

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
    ParametricFitter,
)
from surpyval.utils.surpyval_data import SurpyvalData

from .._moments import power_product

#: The functions that make a law.
_LAW = ("sf", "ff", "df", "hf", "Hf", "log_sf", "log_ff", "log_df")


def _hazard(x: npt.NDArray, a: float, b: float) -> npt.NDArray:
    """The hazard, ``1 / (b - x)`` on ``[a, b]``, without the rounding of
    ``sf`` next to ``b``: 0 before ``a``, infinite from ``b`` on."""
    left = np.where(x < b, b - x, np.where(np.isnan(x), np.nan, 0.0))
    with np.errstate(divide="ignore"):
        return np.where(x < a, 0.0, 1.0 / left)


def _best_reach(
    data: SurpyvalData, a: float, b: float
) -> "tuple[float, bool] | None":
    r"""The best ``K - b`` for a Uniform on ``[a, b]`` with a limited share
    (``Uniform_._exact_mle``), and whether it is proven to be; ``None`` where
    the likelihood is highest as the share falls to 0, or rises to 1 and is
    nothing there.

    Where every unit is at risk from ``a`` on, the slope of the
    log-likelihood in ``K``, times :math:`K - a`, is :math:`-N + \sum_j w_j
    [(K - a) / (K - e_j) - 1]`, for ``N`` failures and units still running
    at :math:`e_j = \min(x_j, b)` past ``a``. Each term falls to 0 as ``K``
    grows, so there is one peak: where the slope is 0, or at ``K = b``, a
    share of 1, where it is below 0 already. With late entry there can be
    more than one, and with a window that ends too: the highest found is
    taken."""
    n = onp.asarray(data._likelihood_counts(), dtype=float)
    x, failed = onp.asarray(data.x, dtype=float), onp.asarray(data.c) == 0
    start = onp.clip(onp.maximum(data.tl, a), a, b)
    end = onp.maximum(onp.minimum(x, b), start)
    late, closes = onp.any(start > a), onp.isfinite(data.tr)
    # (in units of b - a, from b back)
    wide = b - a
    close = onp.clip(data.tr, a, b)
    to_start, to_end = (b - start) / wide, (b - end) / wide
    to_close = (b - close) / wide
    # (the logs of ratios near 1 from their distance to it: a large reach
    # leaves few digits of it, and the noise times the counts made a peak)
    at_risk, open_for = (end - start) / wide, (close - start) / wide

    def height(reach: Any) -> float:
        with onp.errstate(all="ignore"):
            risk = onp.log1p(at_risk / (reach + to_end))
            by = onp.log1p(open_for / (reach + to_close))
            each = onp.where(failed, -onp.log(reach + to_start), -risk)
            each = onp.where(closes, each - onp.log(-onp.expm1(-by)), each)
            total = float(onp.sum(n * each))
        return total if total < onp.inf else -onp.inf

    if not late and not closes.any():
        running = ~failed & (end > a)

        def slope(v: float) -> float:
            reach = onp.exp(v)
            up = n[running] * (1.0 - to_end[running])
            up = up / (reach + to_end[running])
            return float(onp.sum(up) - onp.sum(n[failed]))

        if not slope(-700.0) > 0:
            return 0.0, True
        top = 1.0
        while slope(top) > 0:
            top += 5.0
            if top > 700.0:  # (failures weigh next to nothing)
                return None
        at = brentq(slope, -700.0, top, xtol=1e-14, rtol=1e-15)
        return wide * float(onp.exp(at)), True
    grid = onp.linspace(-40.0, 40.0, 801)
    heights = onp.array([height(onp.exp(v)) for v in grid])
    at = int(onp.argmax(heights))
    if at == len(grid) - 1 or heights[-1] >= heights[at] - 1e-9:
        return None
    best, reach = height(0.0), 0.0
    if at > 0:
        found = minimize_scalar(
            lambda v: -height(onp.exp(v)),
            bounds=(grid[at - 1], grid[at + 1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        # (by more than rounding: a share of 1 is 1, and not 1 - 7e-16)
        noise = 1e-13 * (float(onp.sum(n)) + abs(found.fun))
        if -found.fun > best + noise:
            best, reach = -found.fun, float(onp.exp(found.x))
    if reach < 1e-9 and onp.any(start >= b):
        # (a unit that entered after the last failure is alive there, which a
        # share of 1 rules out: the likelihood rises to it and has it not)
        return None
    return wide * reach, False


class Uniform_(OptimisedFitMixin, ParametricFitter):
    r"""
    The Uniform distribution: every time in ``[a, b]`` equally likely.

    The parameters are the ends of the support, ``a`` and ``b`` with
    ``a < b``, which the fit estimates (so ``fit_best`` tries it only when
    asked: its likelihood is highest with an end on an extreme
    observation). On ``[a, b]``,

    .. math::
        R(x) = \frac{b - x}{b - a}.

    ``fit`` estimates the parameters from data (which may be censored
    and truncated); ``from_params`` builds the model from known values. By
    maximum likelihood the ends of failures alone are the first and the last
    of them. With censored rows the best ends are solved for, a region of
    ``(a, b)`` at a time (``docs/proofs/uniform_any.rst``), with no start and
    no search: ``optimizer`` is then ``"direct"``, and such a fit has its
    estimates alone, no standard error and no bound.

    .. note::
       The ends of the support are not regular parameters, so two of the
       textbook bounds do not hold their level here. Both are properties
       of the methods, documented and not corrected.

       - ``method="lr"`` is the textbook profile interval, the deviance
         against the :math:`\chi^2_1` critical value. Wilks' theorem
         needs a regular likelihood (Casella and Berger, 2002, §10.3.1;
         Smith, 1985), and an end's deviance is exactly ``n / (n - 1)``
         times a :math:`\chi^2_2`. So a nominal 95%, 90% and 99% bound on
         ``a`` or ``b`` covers ``1 - exp(-q / 2)``, with ``q`` the
         :math:`\chi^2_1` quantile: 85%, 74% and 96% in the limit
         (simulated at n = 100: 0.851 at 95%). The :math:`\chi^2_2`
         quantile (5.99 at 95%) would cover 95% on an end, but that does
         not carry over to the bounds on functions of both ends (``sf``,
         ``hf``, ``df``, the quantiles, the mean), whose 95% bounds
         covered 0.53 (``df``) to 0.84. On complete data with neither end
         fixed these bounds are computed from the formula of the
         likelihood region, a triangle in ``(a, b)``; on truncated data,
         or with an end fixed, they are searched for.
       - ``method="bootstrap"``: the percentile bootstrap of an extreme
         order statistic is inconsistent (Bickel and Freedman, 1981, §6;
         Efron and Tibshirani, 1993, §7.4). Every refit's ends are inside
         the estimate's, so its interval on ``a`` or ``b`` never holds
         the truth (simulated coverage 0.000). Its bounds on anything
         that depends on one end miss too (``sf`` at the 10% and 90%
         quantiles and ``quantile_cb(0.1)`` 0.35 to 0.40; ``hf``, ``df``
         and ``mrl`` 0.000 to 0.007); only those at the median and the
         restricted mean held. Use ``method="lr"``, which covers about 85% at a
         nominal 95% (above).

       ``method="exact"``, on complete data, is the exact interval from the
       order statistics, which holds its level at every sample size: on
       ``param_cb``, ``cb`` (``sf``, ``ff``, ``Hf``), ``quantile_cb`` and
       ``mean_cb``. The spacings of a uniform sample are Dirichlet, so
       ``(q_p - p X(n) - (1 - p) X(1)) / R`` is a pivot with a closed-form
       distribution for every ``p``, at ``p = 0`` and 1 the ends' Beta(1,
       ``n - 1``) pivots (Lehmann and Romano 2005, §3.5; David and
       Nagaraja 2003, §6.4); the bounds on ``sf`` and ``ff`` invert the
       quantiles'. A Uniform has no Wald bound: it is not regular, and has
       no Fisher information at its ends (Cox and Hinkley 1974, §9.2).

    Examples
    --------
    >>> from surpyval import Uniform
    >>> model = Uniform.from_params([0, 10])
    >>> model.sf([2.5, 5, 7.5]).round(4)
    array([0.75, 0.5 , 0.25])
    """

    # The Parameters entries the method docstrings below repeat. Edit them
    # here and run scripts/sync_docstrings.py --write to update the copies.
    _param_docs = """
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution
        """

    # How the parameters move with the time (rescale_time): the ends a and b
    # are times.
    _time_roles = ("time", "time")

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=2,
            bounds=((None, None), (None, None)),
            # The support of a uniform is its fitted [a, b] interval, so it
            # is data-dependent (undefined until the model is set), not the
            # whole real line. Declare it NaN and let support_param_index
            # (default (0, 1) == a, b) resolve it once the params are known.
            support=(np.nan, np.nan),
            parameter_names=["a", "b"],
            param_map={"a": 0, "b": 1},
            plot_x_scale="linear",
            y_ticks=np.linspace(0, 1, 21)[1:-1],
        )

    def _check_params(self, params: Any) -> None:
        # Each parameter is unbounded on its own, so from_params used to
        # accept a > b -- a model whose sf was 0 everywhere.
        if not params[0] < params[1]:
            raise ValueError(
                f"{self.name} needs a < b; got a = {params[0]}, "
                f"b = {params[1]}"
            )

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        x = np.asarray(data.x, dtype=float)
        x = x[np.isfinite(x)]
        lo, hi = float(np.min(x)), float(np.max(x))
        # The start must lie strictly outside the data (the likelihood is
        # zero otherwise), and the margin must scale with the data. It was
        # a fixed 1.0: on data in thousandths the start was a thousand
        # times wider than the sample, and the search never recovered from
        # it. (max - min) / (n - 1) is the complete-sample MPS estimate
        # of the margin, so the start is usually close to the answer too.
        spread = hi - lo
        if spread > 0:
            pad = spread / max(x.size - 1, 1)
        else:
            pad = abs(hi) if hi != 0 else 1.0
        return np.array([lo - pad, hi + pad], dtype=float)

    def sf(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Survival (or Reliability) function for the Uniform Distribution:

        .. math::
            R(x) = \frac{b - x}{b - a}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        sf : scalar or numpy array
            The value(s) of the reliability function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Uniform
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Uniform.sf(x, 0, 6)
        array([0.83333333, 0.66666667, 0.5       , 0.33333333, 0.16666667])
        """
        return 1 - self.ff(x, a, b)

    def ff(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the Uniform Distribution:

        .. math::
            F(x) = \frac{x - a}{b - a}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        ff : scalar or numpy array
            The value(s) of the failure function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Uniform
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Uniform.ff(x, 0, 6)
        array([0.16666667, 0.33333333, 0.5       , 0.66666667, 0.83333333])
        """
        f = np.zeros_like(x)
        f = np.where(x < a, 0, f)
        f = np.where(x > b, 1, f)
        f = np.where(((x <= b) & (x >= a)), (x - a) / (b - a), f)
        return f

    def df(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Failure (CDF or unreliability) function for the Uniform Distribution:

        .. math::
            f(x) = \frac{1}{b - a}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        df : scalar or numpy array
            The value(s) of the density function at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Uniform
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Uniform.df(x, 0, 6)
        array([0.16666667, 0.16666667, 0.16666667, 0.16666667, 0.16666667])
        """
        d = np.zeros_like(x)
        d = np.where(x < a, 0, d)
        d = np.where(x > b, 0, d)
        d = np.where(((x <= b) & (x >= a)), 1.0 / (b - a), d)
        return d

    def hf(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Uniform Distribution:

        .. math::
            h(x) = \frac{1}{b - x}

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        hf : scalar or numpy array
            The value(s) of the instantaneous hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Uniform
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Uniform.hf(x, 0, 6)
        array([0.2       , 0.25      , 0.33333333, 0.5       , 1.        ])
        """
        # inf at x = b, where the survival function is 0: the true limit
        with np.errstate(divide="ignore"):
            return self.df(x, a, b) / self.sf(x, a, b)

    def log_df(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""Log density, :math:`-\ln(b - a)` on the support.

        Defined directly rather than through the generic
        :math:`\ln h(x) - H(x)` identity, which is ``nan`` at the upper
        support edge: there ``sf`` is 0, so the identity evaluates
        ``log(inf) - inf``. The MLE puts ``b`` exactly at the largest
        observation, so that edge is always hit and the whole
        log-likelihood came out ``nan`` -- taking ``neg_ll``, ``aic``,
        ``bic`` and ``aic_c`` with it.
        """
        x = np.asarray(x, dtype=float)
        inside = (x >= a) & (x <= b)
        return np.where(inside, -np.log(b - a), -np.inf)

    def Hf(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Instantaneous hazard rate for the Uniform Distribution:

        .. math::
            H(x) = \ln \left ( b - a \right ) - \ln \left ( b - x \right )

        Parameters
        ----------

        x : numpy array or scalar
            The values at which the function will be calculated
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        Hf : scalar or numpy array
            The value(s) of the cumulative hazard rate at x.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Uniform
        >>> x = np.array([1, 2, 3, 4, 5])
        >>> Uniform.Hf(x, 0, 6)
        array([0.18232156, 0.40546511, 0.69314718, 1.09861229, 1.79175947])
        """
        return 0.0 - self.log_sf(x, a, b)

    @staticmethod
    def _log_ff_sf(x: Numeric, a: Boxable, b: Boxable) -> tuple:
        r"""
        :math:`\ln F` and :math:`\ln R`, each from the distance to the
        nearer edge of the support: :math:`\ln(x - a) - \ln(b - a)` and
        ``log1p`` of minus its ratio, and the mirror image above the
        middle. ``-log(1 - F)`` rounded to -0.0, and ``log F`` to -inf,
        near the lower edge (#442, #443).
        """
        # (a law of the user's own is differentiated in x too)
        x = x * 1.0 if isbox(x) else np.asarray(x, dtype=float)
        # full-shaped: autograd's ``where`` does not unbroadcast its
        # gradient
        width = b - a + np.zeros_like(x)
        inside = (x > a) & (x < b)
        # the points outside (a, b) are evaluated at stand-ins inside it
        x_in = np.where(inside, x, a + 0.5 * width)
        lower = x_in - a <= b - x_in
        x_lo = np.where(lower, x_in, a + 0.25 * width)
        x_hi = np.where(lower, a + 0.75 * width, x_in)
        log_width = np.log(width)
        log_ff = np.where(
            lower,
            np.log(x_lo - a) - log_width,
            np.log1p(-(b - x_hi) / width),
        )
        log_sf = np.where(
            lower,
            np.log1p(-(x_lo - a) / width),
            np.log(b - x_hi) - log_width,
        )
        nan = np.isnan(x)
        log_ff = np.where(
            inside,
            log_ff,
            np.where(nan, np.nan, np.where(x <= a, -np.inf, 0.0)),
        )
        log_sf = np.where(
            inside,
            log_sf,
            np.where(nan, np.nan, np.where(x <= a, 0.0, -np.inf)),
        )
        return log_ff[()], log_sf[()]

    def log_ff(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        return self._log_ff_sf(x, a, b)[0]

    def log_sf(self, x: Numeric, a: Boxable, b: Boxable) -> Boxable:
        return self._log_ff_sf(x, a, b)[1]

    def qf(self, u: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Quantile function for the Uniform Distribution:

        .. math::
            q(u) = a + u(b - a)

        Parameters
        ----------

        u : numpy array or scalar
            The percentiles at which the quantile will be calculated
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        q : scalar or numpy array
            The quantiles for the Uniform distribution at each value u.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Uniform
        >>> u = np.array([.1, .2, .3, .4, .5])
        >>> Uniform.qf(u, 0, 6)
        array([0.6, 1.2, 1.8, 2.4, 3. ])
        """
        return a + u * (b - a)

    def isf(self, s: Numeric, a: Boxable, b: Boxable) -> Boxable:
        r"""The inverse survival function: the time at which the survival
        function is ``s``.

        .. math::
            t(s) = b - s (b - a)

        Examples
        --------
        >>> from surpyval import Uniform
        >>> Uniform.isf([0.5, 1e-300], 0, 10)
        array([ 5., 10.])
        """
        # from the nearer end: b - s (b - a) cancels as s nears 1
        s = np.asarray(s, dtype=float)
        return np.where(s < 0.5, b - s * (b - a), a + (1.0 - s) * (b - a))

    def mean(self, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Mean of the Uniform distribution

        .. math::
            E = \frac{1}{2} \left ( a + b \right )

        Parameters
        ----------

        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        mean : scalar or numpy array
            The mean(s) of the Uniform distribution

        Examples
        --------
        >>> from surpyval import Uniform
        >>> Uniform.mean(0, 6)
        3.0
        """
        return 0.5 * (a + b)

    def moment(self, m: int, a: Boxable, b: Boxable) -> Boxable:
        r"""

        m-th (non central) moment of the Uniform distribution

        .. math::
            M(m) = \frac{1}{m +1} \sum_{i=0}^{m}a^ib^{m-i}

        Parameters
        ----------

        m : integer
            The ordinal of the moment to calculate
        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        moment : scalar or numpy array
            The moment(s) of the Uniform distribution

        Examples
        --------
        >>> from surpyval import Uniform
        >>> Uniform.moment(2, 0, 6)
        np.float64(12.0)
        """
        if m == 0:
            return 1
        else:
            # over the larger end, whose power is put back last: a sum of
            # powers that overflow with opposite signs is no number
            scale = np.maximum(np.abs(a), np.abs(b))
            c, d = a / scale, b / scale
            out = sum(c**i * d ** (m - i) for i in range(m + 1))
            return power_product(out / (m + 1), (scale, m))

    def _var(self, a: Any, b: Any) -> Any:
        return power_product(1.0 / 12.0, (b - a, 2))

    def entropy(self, a: Boxable, b: Boxable) -> Boxable:
        r"""

        Calculates the entropy of the Uniform distribution.

        .. math::
            S = \ln \left ( b - a \right )

        Parameters
        ----------

        a : numpy array or scalar
            The lower parameter for the Uniform distribution
        b : numpy array or scalar
            The upper parameter for the Uniform distribution

        Returns
        -------

        entropy : scalar or numpy array
            The entropy(ies) of the Uniform distribution

        Examples
        --------
        >>> from surpyval import Uniform
        >>> Uniform.entropy(0, 6)
        np.float64(1.791759469228055)
        """
        return np.log(b - a)

    def _closed_form_mle(self, data: SurpyvalData) -> npt.NDArray | None:
        # Only exactly observed values: the MLE is then (min, max), and
        # truncation does not change that (each term
        # 1 / (min(b, tr) - max(a, tl)) only improves as the range shrinks
        # onto the data). With censored values the MLE still exists but
        # sits on a wall of the likelihood (the smallest or largest value),
        # where the Hessian says nothing about its uncertainty: a censored
        # fit carried a covariance that was not positive definite, and its
        # Wald bounds were NaN or silently several times too wide (#460).
        # A user's own fit to censored data is solved for (#2524,
        # ``fitters.direct_uniform``) and does not come here. A Uniform
        # inside another model, or a law of the user's own, does: refused;
        # MPS takes such data, and MSE intervals too.
        if np.asarray(data.x).ndim == 2 or (data.c != 0).any():
            raise ValueError(
                "Uniform distribution MLE does not support censored "
                "observations: its estimates sit on the edge of the data, "
                "where the likelihood gives no usable measure of their "
                "uncertainty. Fit with how='MPS' instead, or with "
                "how='MSE' where a row is an interval (c = 2)."
            )
        return np.array([np.min(data.x), np.max(data.x)])

    def _has_the_uniform_law(self) -> bool:
        """Whether the functions of this law are the Uniform's: a subclass
        can have others, whose best ends are not these."""
        return not any(
            name in vars(self)
            or getattr(type(self), name) is not getattr(Uniform_, name)
            for name in _LAW
        )

    def _exact_mle(
        self, data: SurpyvalData, lfp: bool, fixed: "dict | None"
    ) -> "tuple[npt.NDArray, float, bool] | None":
        r"""``(params, share, proven)`` of the fits that ``_closed_form_mle``
        is not asked of: with weights, with an end held, or with a limited
        share; ``None`` for those left to the search. (A search cannot
        follow a likelihood that drops to nothing at the first failure: it
        stopped at 0.0013 for failures at 3, 5 and 9, #2523.)

        *Failures alone.* A row adds :math:`-w \log(\min(b, t_r) -
        \max(a, t_l))`, which is never less for a narrower :math:`[a, b]`
        that still holds the failures: the ends are the first and the last,
        and an end that is held changes nothing for the other.

        *With a limited share* :math:`p`, and units still running. The
        hazard is :math:`1 / (K - t)` between the ends and 0 elsewhere, with
        :math:`K = a + (b - a) / p \ge b`. Hold :math:`K` and move ``a`` up
        to the first failure, or ``b`` down to the last: the hazard at each
        failure stays, and each unit is at risk for no longer. So the ends
        are those here too, whenever the units entered, and ``K`` alone is
        left (:func:`_best_reach`). A window that ends only adds the chance
        to fail in it, which falls; but a unit still running in one is known
        to fail by its end, which needs ``b`` past the last failure, and is
        left to the search. So are ranges and units found failed."""
        x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
        held = dict(fixed or {})
        failed = c == 0
        if (
            x.ndim != 1
            or not failed.any()
            or not np.all(failed | (lfp & (c == 1)))
            or np.any(~failed & np.isfinite(data.tr))
            or "lfp_p" in held
            or (not lfp and len(held) == self.k)
            or not self._has_the_uniform_law()
        ):
            return None
        first, last = float(np.min(x[failed])), float(np.max(x[failed]))
        a, b = float(held.get("a", first)), float(held.get("b", last))
        if not (a <= first and last <= b and a < b):
            return None
        params = np.array([a, b])
        if not lfp:
            return params, 1.0, True
        found = _best_reach(data, a, b)
        if found is None:
            return None
        beyond, proven = found
        return params, (b - a) / (b - a + beyond), proven

    @staticmethod
    def _lr_triangle(
        model: Any, crit: float
    ) -> tuple[float, float, float] | None:
        r"""The likelihood region of ``model`` at the critical value
        ``crit``, as ``(lo, hi, reach)``, or ``None`` where it is not the
        triangle below.

        The likelihood of ``n`` exact times is :math:`(b - a)^{-n}` for
        ``a <= lo``, their least, and ``b >= hi``, their greatest, and 0
        elsewhere, so the region is

        .. math:: a \le lo, \quad b \ge hi, \quad
            b - a \le (hi - lo) e^{crit / 2n} = hi - lo + reach,

        a triangle with corners ``(lo, hi)`` (the estimate), ``(lo -
        reach, hi)`` and ``(lo, hi + reach)``.

        This is the one place that says when that holds: every time exact,
        no truncation, both ends estimated, no extra parameter or hazard
        ratio, and a finite ``reach`` (a level within rounding of 1 has an
        infinite ``crit``). Counts only add to ``n``; a fit with sampling
        weights has no likelihood-ratio bound to ask for."""
        data = model.surv_data
        x = np.asarray(data.x, dtype=float)
        if (
            not model._plain()
            or model._user_fixed_idx()
            or x.ndim != 1
            or np.any(data.c != 0)
            or np.any(np.isfinite(data.t))
        ):
            return None
        lo, hi = float(np.min(x)), float(np.max(x))
        with np.errstate(over="ignore"):
            reach = (hi - lo) * float(np.expm1(crit / (2 * np.sum(data.n))))
        # (the deviance is measured from the model's own parameters)
        if tuple(model.params) != (lo, hi) or not np.isfinite(reach):
            return None
        return lo, hi, reach

    @staticmethod
    def _lr_other_end_fixed(
        model: Any, name: str, crit: float
    ) -> tuple[npt.NDArray, npt.NDArray] | None:
        r"""The likelihood-ratio interval of the end ``name`` where the
        other was fixed at the fit, or ``None`` where it is not the one
        below. The likelihood of ``n`` exact times, in one truncation
        window or none, is :math:`(b - a)^{-n}` where ``[a, b]`` holds them
        all and 0 elsewhere, so the end runs from the least time (``a``) or
        the greatest (``b``), where the search has no likelihood to cross
        on the inner side, out to a width of :math:`e^{crit / 2n}` times
        the fit's."""
        data = model.surv_data
        x = np.asarray(data.x, dtype=float)
        idx = {"a": 0, "b": 1}.get(name)
        if (
            idx is None
            or model._user_fixed_idx() != {1 - idx}
            or not model._plain()
            or x.ndim != 1
            or np.any(data.c != 0)
            or np.any(data.t != data.t[0])
        ):
            return None
        a, b = (float(v) for v in model.params)
        tl, tr = (float(v) for v in data.t[0])
        # (within one window [tl, tr] the density is of the part of [a, b]
        # in it, so an end past the window's changes nothing more)
        low, high = max(a, tl), min(b, tr)
        with np.errstate(over="ignore"):
            width = (high - low) * float(np.exp(crit / (2 * np.sum(data.n))))
        if not np.isfinite(width):
            return None
        if crit == 0:  # (one-sided at 0.5: the estimate)
            ends = (model.params[idx],) * 2
        elif idx:
            ends = (np.max(x), low + width if low + width < tr else np.inf)
        else:
            ends = (high - width if high - width > tl else -np.inf, np.min(x))
        return np.array([ends[0]]), np.array([ends[1]])

    def _lr_closed_form(
        self, model: Any, kind: str, at: Any, crit: float
    ) -> tuple[npt.NDArray, npt.NDArray] | None:
        r"""The likelihood-ratio bounds of exact times, from the triangle
        of ``_lr_triangle`` (``LikelihoodRatioMixin._lr_closed_form`` says
        what is asked and returned).

        ``a`` and ``b`` are both least at the corner ``(lo - reach, hi)``
        and both greatest at ``(lo, hi + reach)``. The parameters,
        ``sf``, the quantiles and the mean rise with both, and ``ff`` and
        ``Hf`` fall, so their extremes are there. The hazard is 0 before
        ``a``, :math:`1 / (b - x)` up to ``b`` and infinite from it: it is
        extreme at a corner too. The density, :math:`1 / (b - a)` on
        ``[a, b]`` and 0 outside, is least at a corner, and greatest on
        the narrowest ``[a, b]`` of the region that holds ``x``:
        ``[min(lo, x), max(hi, x)]``, which is a corner for an ``x`` among
        the data and a point on a side of the triangle past them."""
        if kind == "param" and model._user_fixed_idx():
            return self._lr_other_end_fixed(model, at[0], crit)
        triangle = self._lr_triangle(model, crit)
        if triangle is None:
            return None
        lo, hi, reach = triangle
        kind = {"R": "sf", "F": "ff"}.get(kind, kind)
        if kind == "param":
            ends = {"a": (lo - reach, lo), "b": (hi, hi + reach)}
            if at[0] not in ends:
                return None
            least, greatest = ends[at[0]]
            return np.array([least]), np.array([greatest])
        if kind == "mean":
            return (
                np.array([self.mean(lo - reach, hi)]),
                np.array([self.mean(lo, hi + reach)]),
            )
        at = np.asarray(at, dtype=float)
        if kind == "qf":
            return (
                np.asarray(self.qf(at, lo - reach, hi)),
                np.asarray(self.qf(at, lo, hi + reach)),
            )
        # sf and ff from their logarithms, which keep their digits next to
        # an end; the hazard as it is, for the same reason
        functions = {
            "sf": lambda a, b: np.exp(self.log_sf(at, a, b)),
            "ff": lambda a, b: np.exp(self.log_ff(at, a, b)),
            "Hf": lambda a, b: self.Hf(at, a, b),
            "hf": lambda a, b: _hazard(at, a, b),
            "df": lambda a, b: self.df(at, a, b),
        }
        if kind not in functions:
            return None
        f = functions[kind]
        corners = np.array(
            [f(lo, hi), f(lo - reach, hi), f(lo, hi + reach)], dtype=float
        )
        least, greatest = np.min(corners, axis=0), np.max(corners, axis=0)
        if kind == "df":
            held = (at >= lo - reach) & (at <= hi + reach)
            width = np.maximum(at, hi) - np.minimum(at, lo)
            greatest = np.where(held, 1.0 / width, greatest)
        return least, greatest

    def _closed_form_optimizer(self, data: SurpyvalData) -> str:
        """How ``_closed_form_mle`` solved this data, for ``optimizer``."""
        return "closed-form"

    def mpp_x_transform(self, x: npt.NDArray) -> Boxable:
        return x

    def mpp_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return y

    def mpp_inv_y_transform(self, y: npt.NDArray, *params: Boxable) -> Boxable:
        return y

    def unpack_rr(
        self, params: npt.NDArray, rr: str
    ) -> tuple[Boxable, Boxable]:
        if rr == "y":
            a = -params[1] / params[0]
            b = (1 - params[1]) / params[0]
        if rr == "x":
            a = params[1]
            b = params[0] + params[1]

        return a, b

    def _mom(self, x: npt.NDArray) -> tuple[float, float]:
        mu_1 = np.mean(x)
        # (from the distances to the mean, whose digits a sample far from 0
        # would lose in its second moment)
        d = np.sqrt(3 * np.var(x))
        a = mu_1 - d
        b = mu_1 + d
        return a, b

    def _plot_x_bounds(
        self, x: npt.NDArray, params: npt.NDArray
    ) -> tuple[float, float] | None:
        return float(np.min(params)), float(np.max(params))


Uniform: Uniform_ = Uniform_("Uniform")
