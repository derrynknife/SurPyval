from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
)
from surpyval.univariate.regression._aliasing import dataframe_covariates
from surpyval.univariate.regression._penalty_argument import penalty_argument
from surpyval.utils.distribution_argument import require_distribution
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit

from .._fit_skeleton import (
    HazardIdentitiesMixin,
    LogLinearPhi,
    draws_by_row,
    split_log_linear,
)
from .._how_argument import how_from_df
from .._log_age import by_the_log_age, by_the_rate, in_range, takes_logs
from .._regression_fitter import LogLinearRegressionFitter
from ..kinds import ACCELERATED_FAILURE_TIME
from ..parametric_regression_model import ParametricRegressionModel
from ..regression_data import DataFrameRegressionMixin
from .aft_tvc_fit import AFTTVCFitMixin, _aft_tvc_neg_ll


class AFTFitter(
    HazardIdentitiesMixin,
    AFTTVCFitMixin,
    LogLinearRegressionFitter,
):
    """
    Accelerated Failure Time fitter using :math:`e^{\\beta' Z}` as the
    acceleration factor. The covariates rescale time:

    .. math::
        H(x \\mid Z) = H_0\\left(e^{\\beta' Z} x\\right), \\qquad
        R(x \\mid Z) = R_0\\left(e^{\\beta' Z} x\\right).

    A positive beta coefficient means higher covariate values accelerate
    failure (shorter life), consistent with the PH sign convention. (Many
    texts write the AFT model with :math:`e^{-\\beta' Z}`, so their
    coefficients have the opposite sign.)

    Use the pre-built instances (``WeibullAFT``, ``LogNormalAFT``, ...) or
    the ``AFT`` factory.
    """

    #: The ``repr`` (#614)
    fitter_kind = "accelerated failure time fitter"
    name_suffix = "AFT"
    _penalised_kind = ACCELERATED_FAILURE_TIME
    _baseline_functions = ("Hf", "hf", "sf", "ff")

    def __init__(self, distribution: Any) -> None:
        self._take_distribution(distribution)

    def _phi(self, Z: Numeric, *phi_params: Boxable) -> Boxable:
        return LogLinearPhi.phi(Z, *phi_params)

    def Hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Cumulative hazard :math:`H_0(e^{\\beta' Z} x)` at ``x`` for
        covariates ``Z``; ``params`` are the distribution parameters
        followed by the covariate coefficients.
        """
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        by_log = self._by_the_log_age(x, Z, phi, params)
        if by_log is not None:
            law, y, own = by_log
            return law.Hf(y, *own)
        by_rate = by_the_rate(self.dist, x, phi, dist_params)
        if by_rate is not None:
            return self.Hf_dist(x, *by_rate)
        return self.Hf_dist(phi * x, *dist_params)

    def hf(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """
        Hazard rate :math:`e^{\\beta' Z} h_0(e^{\\beta' Z} x)` at ``x`` for
        covariates ``Z``; ``params`` as for :meth:`Hf`.
        """
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        by_log = self._by_the_log_age(x, Z, phi, params)
        if by_log is not None:
            law, y, own = by_log
            return law.hf(y, *own) / x
        by_rate = by_the_rate(self.dist, x, phi, dist_params)
        if by_rate is not None:
            return self.hf_dist(x, *by_rate)
        return phi * self.hf_dist(phi * x, *dist_params)

    def _log_ff_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """``log F`` where ``F`` is below the smallest numbers, from the
        baseline's own (``_likelihood.log_window``)."""
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        by_log = self._by_the_log_age(x, Z, phi, params)
        if by_log is not None:
            law, y, own = by_log
            return law.log_ff(y, *own)
        by_rate = by_the_rate(self.dist, x, phi, dist_params)
        if by_rate is not None:
            return self.dist.log_ff(x, *by_rate)
        return self.dist.log_ff(phi * x, *dist_params)

    def _log_df_far(self, x: Numeric, Z: Numeric, *params: Boxable) -> Boxable:
        """The log density there, from the baseline's own."""
        x, dist_params, phi = split_log_linear(self, x, Z, params)
        by_log = self._by_the_log_age(x, Z, phi, params)
        if by_log is not None:
            law, y, own = by_log
            return law.log_df(y, *own) - np.log(x)
        by_rate = by_the_rate(self.dist, x, phi, dist_params)
        if by_rate is not None:
            return self.dist.log_df(x, *by_rate)
        return self.dist.log_df(phi * x, *dist_params) + anp.log(phi)

    def _by_the_log_age(
        self, x: Numeric, Z: Numeric, phi: Boxable, params: tuple
    ) -> tuple[Any, Any, tuple] | None:
        """:func:`~.._log_age.by_the_log_age` at these rows."""

        def log_phi() -> Boxable:
            rows = np.atleast_2d(np.asarray(Z, dtype=float))
            return anp.dot(rows, anp.array(params[self.k_dist :]))

        return by_the_log_age(
            self.dist, x, phi, log_phi, params[: self.k_dist]
        )

    def _ages_in_range(
        self, x: npt.NDArray, Z: npt.NDArray, *params: float
    ) -> npt.NDArray:
        """``RegressionFitter._ages_in_range``, of the scaled age."""
        ages, dist_params, phi = split_log_linear(self, x, Z, params)
        if takes_logs(self.dist, dist_params):
            return np.ones(x.shape, dtype=bool)  # (never formed)
        phi = np.asarray(phi, dtype=float)
        return in_range(self.dist.name, phi * ages, [phi], dist_params)

    def random(
        self,
        size: int,
        Z: npt.ArrayLike,
        *params: float,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` samples for each covariate row of ``Z``.

        ``S(x | Z) = S0(phi x)``, so a draw ``U`` of the survival is
        reached at ``x = q / phi``, where ``q`` is the baseline's time with
        survival ``U`` (on a baseline over the whole real line, ``q`` and
        so the draw can be below 0). Returns the draws and a 2-D array of
        the covariate row each was drawn at, row by row, as the
        proportional hazards ``random``. ``random_state`` seeds the draw:
        ``None`` (the default) draws from numpy's global generator, so
        ``np.random.seed`` reproduces it; an int or a
        ``numpy.random.Generator`` gives a stream of its own.

        Examples
        --------
        A unit with ``Z = 1`` and ``beta = 0.5`` ages ``e^0.5`` times as
        fast, so its median life is the baseline's divided by ``e^0.5``:

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullAFT
        >>> x, Z = WeibullAFT.random(20000, [[1.0]], 10.0, 2.0, 0.5,
        ...                          random_state=1)
        >>> float(np.median(x).round(2))
        5.06
        >>> float((Weibull.qf(0.5, 10.0, 2.0) / np.exp(0.5)).round(2))
        5.05
        """
        dist_params = np.array(params[: self.k_dist], dtype=float)
        coefs = params[self.k_dist :]

        def invert(U: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
            phi = self._phi(row, *coefs)
            q = self._invert_cumulative_hazard(-np.log(U), dist_params)
            return q / phi

        return draws_by_row(size, Z, random_state, invert)

    @penalty_argument("_fit_penalised", groups=True)
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        init: npt.ArrayLike | None = None,
        fixed: dict[str, float] | None = None,
        center: bool = False,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        w: npt.ArrayLike | float | None = None,
        *,
        how: str = "MLE",
    ) -> ParametricRegressionModel:
        """
        Fit the accelerated failure time model by maximum likelihood.

        Parameters
        ----------

        x : array_like
            The observed event times.
        Z : array_like
            The covariate matrix, one row per observation (a 1-D array is
            read as a single covariate). Rows with a missing or infinite
            covariate are dropped, with a warning.
        c : array_like, optional
            The censoring indicators (0 observed, 1 right, -1 left, 2
            interval). Defaults to all observed.
        n : array_like, optional
            The count of observations at each time. Defaults to 1.
        t : array_like, optional
            Truncation bounds: an (N, 2) array of the left and right
            truncation times of each observation.
        tl, tr : array_like or float, optional
            The left / right truncation times of each observation (or one
            for every observation), the columns of ``t``, which they
            replace (#662).
        init : array_like, optional
            Initial parameter values: the distribution parameters followed
            by the covariate coefficients.
        fixed : dict, optional
            Parameters to hold fixed, by name (a distribution parameter
            such as ``"beta"``, or a coefficient: its covariate's column
            name, else ``"coef_0"``, ...).
        center : bool, optional
            ``False`` (the default) reports the baseline at ``Z = 0``.
            ``True`` reports the baseline at the covariate means (stored as
            ``model.center``) instead: the fit runs on ``Z - center``, and
            ``init`` and ``fixed`` are read there too. Use it for
            covariates far from 0 (a year, a date), where the baseline at
            ``Z = 0`` cannot be represented or fitted, which the default
            fit refuses with a ``ValueError`` saying so.

        w : array_like or float, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``). The fit maximises the weighted
            (pseudo) likelihood and ``covariance()``, behind every Wald
            bound, is the robust (sandwich) covariance, as R's
            ``survreg(..., weights = w, robust = TRUE)``; the
            likelihood-ratio bounds and the information criteria refuse,
            and the bootstrap bounds resample the units with their
            weights (see :doc:`/Weighted Data`).

        how : {'MLE', 'MOM', 'MPS'}, optional
            How the model is fitted. ``'MLE'`` (the default) is maximum
            likelihood. For a Weibull, a LogNormal and a LogLogistic there
            are two more, for units that all failed at known ages above 0,
            with no window and no weights:

            - ``'MOM'``, moments: the coefficients make the ages, each over
              its fitted mean, 1 on average and unrelated to every
              covariate; the shape is from how much these ratios spread. A
              LogLogistic gets a shape above 2, whatever the ages are. For a
              LogNormal the moments are those of the logs of the ages, as in
              ``LogNormal.fit``, and the answer is that of ``'MLE'``.
            - ``'MPS'``: the same coefficients for a Weibull, and those of
              least squares on the logs of the ages for the other two; the
              baseline is that with the highest product of spacings of the
              ages brought to one value of the covariates.

            Both have one answer, found without a search or a start. Such a
            model has bounds by the bootstrap alone, which refits by the
            same method. See :doc:`/Regression Modelling with SurPyval`.

        Returns
        -------

        ParametricRegressionModel
            The fitted model.

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullAFT
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullAFT.fit(x, Z)
        >>> model.params.round(3)
        array([9.629, 1.751, 0.473])
        """
        return self._fit(x, Z, c, n, t, init, fixed, center, tl, tr, w, how)

    fit_from_df = how_from_df(DataFrameRegressionMixin.fit_from_df)


class AFTTVCFitter(AFTFitter):
    """The fitter a ``fit_tvc`` model carries: an :class:`AFTFitter` whose
    ``neg_ll`` is the accumulated-age likelihood of the episodes it holds
    (``_tvc``), so the model's bounds use that likelihood. A class rather
    than a method bound onto one instance, so the model pickles
    (#573)."""

    _tvc: dict
    neg_ll = _aft_tvc_neg_ll  # type: ignore[assignment]


def AFT(distribution: Any) -> AFTFitter:
    """
    Create an Accelerated Failure Time fitter for the given distribution.

    Uses exp(beta'Z) as the acceleration factor — the standard statistical
    parameterisation for AFT models.

    Parameters
    ----------
    distribution : ParametricFitter
        A surpyval parametric distribution (e.g. ``Weibull``, ``LogNormal``).

    Returns
    -------
    AFTFitter
        A configured fitter with a ``.fit(x, Z, ...)`` method.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Weibull
    >>> from surpyval import AFT
    >>> np.random.seed(1)
    >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
    >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
    >>> model = AFT(Weibull).fit(x, Z=Z)
    >>> model.params.round(3)
    array([9.629, 1.751, 0.473])
    """
    require_distribution(distribution, "AFT", "AFT({})")
    return AFTFitter(distribution)
