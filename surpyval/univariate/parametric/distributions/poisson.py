from typing import Any

import numpy.typing as npt
from autograd.numpy.numpy_boxes import ArrayBox
from autograd.scipy.special import gammaincc, gammaln

import surpyval.utils.boxed_numpy as np
from surpyval.univariate.parametric.discrete_fitter import (
    DiscreteParametricFitter,
    stirling2_numbers,
)
from surpyval.univariate.parametric.parametric import draw_state
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    OptimisedFitMixin,
)
from surpyval.utils.autograd_gamma_compat import gammainccln, gammaincln
from surpyval.utils.saddle_point import log_poisson_mass
from surpyval.utils.surpyval_data import SurpyvalData

from ._discrete_tails import poisson_log_tails, refine_quantile
from ._stable import _value


class Poisson_(OptimisedFitMixin, DiscreteParametricFitter):
    r"""

    The Poisson distribution as a discrete count model on the non-negative
    integers :math:`\{0, 1, 2, \dots\}`. It models the number of events in a
    fixed interval when events occur independently at a constant rate
    :math:`\mu`:

    .. math::
        P(T = k) = \frac{\mu^{k} e^{-\mu}}{k!}, \quad k = 0, 1, 2, \dots

    This is the count *distribution*, distinct from the Poisson *process*
    fitters in :mod:`surpyval.recurrent`. Its survival :math:`P(T > k)` and
    discrete hazard are defined so it plugs into the same fit/predict API as
    every other distribution.

    .. code:: python

        from surpyval import Poisson
    """

    #: ``mu = 0``: every count is 0 (``_mle_at_an_end``)
    _law_at_end = 0.0

    def __init__(self, name: str) -> None:
        super().__init__(
            name=name,
            k=1,
            bounds=((0, None),),
            # The first mass point is at k = 0; the support lower bound is
            # declared just below it (-1) so observations at k = 0 pass the
            # ``x <= support[0]`` interior check (see ``Geometric`` for the
            # same convention, with its first mass at k = 1).
            support=(-1.0, np.inf),
            parameter_names=["mu"],
            param_map={"mu": 0},
            plot_x_scale="linear",
        )

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        # The Poisson mean is mu, so the sample mean is the moment seed.
        x = data.x
        finite = x[np.isfinite(x)]
        mu = finite.mean() if finite.size else 1.0
        return np.array([max(float(mu), 1e-3)])

    def sf(self, x: Numeric, mu: Boxable) -> Boxable:
        r"""Survival function :math:`R(k) = P(T > k)`."""
        # P(X > k) = P(X >= k + 1) is the regularised lower incomplete gamma
        # ``gammainc(k + 1, mu)``.
        #
        # The first mass point is k = 0, so R = 1 below it. The gamma form
        # only reaches that far by accident: its first argument is
        # floor(k) + 1, which is 0 at k = -1 (where gammainc returns 1) but
        # negative below that, where it returns NaN.
        # 1 - F where F is below 1/2, and the upper tail itself (from its
        # log) where it is small (#442).
        ff = self.ff(x, mu)
        return np.where(ff < 0.5, 1.0 - ff, np.exp(self.log_sf(x, mu)))

    def ff(self, x: Numeric, mu: Boxable) -> Boxable:
        r"""CDF :math:`F(k) = P(T \le k)`."""
        safe_a = np.where(x < 0.0, 1.0, np.floor(x) + 1.0)
        return np.where(x < 0.0, 0.0, gammaincc(safe_a, mu))

    def df(self, x: Numeric, mu: Boxable) -> Boxable:
        r"""PMF :math:`P(T = k) = \mu^{k} e^{-\mu} / k!`."""
        return np.exp(self.log_df(x, mu))

    def hf(self, x: Numeric, mu: Boxable) -> Boxable:
        r"""Discrete hazard :math:`h(k) = P(T = k)/R(k - 1)`."""
        # On the log scale: df/sf was 0/0 = nan once both underflowed
        # (#444).
        if isinstance(mu, ArrayBox):
            return np.exp(self.log_df(x, mu) - self.log_sf(x - 1.0, mu))
        # (-inf - -inf at k = inf, which the tail below replaces)
        with np.errstate(invalid="ignore"):
            log_hf = self.log_df(x, mu) - self.log_sf(x - 1.0, mu)
        # Beyond the mean both logs grow like k log k and their difference
        # loses the hazard's digits. There R(k - 1) = P(T = k) S with
        # S = sum_n mu^n / ((k + 1) ... (k + n)), so h = 1 / S exactly;
        # its terms shrink by mu / (k + n) (values only: a fit
        # differentiates the log form above).
        x = np.asarray(x, dtype=float)
        k = np.floor(x)
        tail = k > 2.0 * mu
        if np.any(tail):
            kt = np.where(tail, k, 2.0 * mu + 1.0)
            total = np.ones_like(kt)
            term = np.ones_like(kt)
            for n in range(1, 200):
                term = term * mu / (kt + n)
                total = total + term
                if np.all(term <= 1e-17 * total):
                    break
            log_hf = np.where(tail, -np.log(total), log_hf)
        return np.exp(log_hf)

    def Hf(self, x: Numeric, mu: Boxable) -> Boxable:
        r"""Cumulative hazard :math:`H(k) = -\ln R(k)`."""
        return -self.log_sf(x, mu)

    def qf(self, u: Numeric, mu: Boxable) -> Boxable:
        r"""Quantile: the smallest integer ``k`` with :math:`F(k) \geq u`."""
        from scipy.stats import poisson

        u_arr = np.asarray(u, dtype=float)
        k = refine_quantile(
            poisson.ppf(u_arr, mu),
            u_arr,
            lambda k: self.log_sf(k, mu),
            lambda k: self.log_ff(k, mu),
            first=0.0,
        ).reshape(u_arr.shape)
        # (with a mean of 0 every count is 0, the largest too)
        k = np.where((_value(mu) == 0.0) & (k == np.inf), 0.0, k)
        return k[()] if k.ndim == 0 else k

    def mean(self, mu: Boxable) -> Boxable:
        r"""Mean count, :math:`E[T] = \mu`.

        Examples
        --------
        >>> from surpyval import Poisson
        >>> Poisson.mean(3.0)
        3.0
        """
        return mu

    def moment(self, m: int, mu: Boxable) -> Boxable:
        r"""The ``m``-th raw moment :math:`E[T^{m}]`, exactly: the
        Touchard polynomial :math:`\sum_{j} S(m, j)\,\mu^{j}` (the
        factorial moments of a Poisson are :math:`\mu^{j}`; :math:`S` are
        the Stirling numbers of the second kind), so ``moment(1)`` is
        ``mean()``.

        Examples
        --------
        >>> from surpyval import Poisson
        >>> Poisson.moment(2, 3.0)
        12.0
        """
        if m == 1:
            return self.mean(mu)
        # A sum over the mass function to the 1 - 1e-9 quantile used to
        # stand in for this, and lost the eighth digit.
        return float(
            sum(s * mu**j for j, s in enumerate(stirling2_numbers(m)))
        )

    def _var(self, mu: Any) -> Any:
        return 1.0 * mu

    def random(  # type: ignore[override]
        self,
        size: int | tuple[int, ...],
        mu: Boxable,
        *,
        random_state: Any = None,
    ) -> npt.NDArray:
        """Draw ``size`` Poisson counts (as floats); ``random_state`` is as
        for :meth:`ParametricFitter.random`.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Poisson
        >>> np.random.seed(1)
        >>> Poisson.random(5, 3.0)
        array([2., 1., 1., 3., 3.])
        """
        from scipy.stats import poisson

        state = draw_state(random_state)
        return poisson.rvs(mu, size=size, random_state=state).astype(float)

    def log_df(self, x: Numeric, mu: Boxable) -> Boxable:
        if not isinstance(mu, ArrayBox) and not isinstance(x, ArrayBox):
            # The saddle-point form (#1300): k log mu - mu - log k! is a
            # sum of terms of size k log k, whose rounding was 7e-10 of
            # the mass at mu = 1e6. (Values only: a fit differentiates
            # the direct form below.)
            x_arr = np.asarray(x, dtype=float)
            inside = x_arr >= 0.0
            out = log_poisson_mass(np.where(inside, x_arr, 0.0), mu)
            out = np.where(
                inside, out, np.where(np.isnan(x_arr), np.nan, -np.inf)
            )
            return out[()] if out.ndim == 0 else out
        return np.where(
            x < 0.0, -np.inf, x * np.log(mu) - mu - gammaln(x + 1.0)
        )

    def _log_tails(self, x: Numeric, mu: Boxable) -> tuple[Boxable, Boxable]:
        """log R and log F: the incomplete gamma P(k + 1, mu) and its
        complement on their own log scale (log(gammainc) was capped at
        -708, #443, and lost R near 1, #442), with the small tail summed
        from the mass where scipy's is not accurate (see
        ``poisson_log_tails``; values only, a fit differentiates the
        incomplete gamma)."""
        none = _value(mu) == 0.0
        if np.any(none):
            # (every count is 0)
            log_sf, log_ff = self._log_tails(x, np.where(none, 1.0, mu))
            here = np.where(x < 0.0, 0.0, -np.inf)
            return (
                np.where(none, here, log_sf),
                np.where(none, np.where(x < 0.0, -np.inf, 0.0), log_ff),
            )
        safe_a = np.where(x < 0.0, 1.0, np.floor(x) + 1.0)
        log_sf = gammaincln(safe_a, mu)
        log_ff = gammainccln(safe_a, mu)
        if not isinstance(mu, ArrayBox):
            log_sf, log_ff = poisson_log_tails(
                np.where(x < 0.0, -1.0, safe_a - 1.0), mu, log_sf, log_ff
            )
        return (
            np.where(x < 0.0, 0.0, log_sf),
            np.where(x < 0.0, -np.inf, log_ff),
        )

    def log_sf(self, x: Numeric, mu: Boxable) -> Boxable:
        return self._log_tails(x, mu)[0]

    def log_ff(self, x: Numeric, mu: Boxable) -> Boxable:
        return self._log_tails(x, mu)[1]


Poisson = Poisson_("Poisson")
