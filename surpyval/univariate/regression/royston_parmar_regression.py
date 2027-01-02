"""Royston-Parmar (flexible parametric) regression: a restricted cubic
spline baseline in log time with covariates.

The baseline is the Royston-Parmar model of
:mod:`surpyval.univariate.parametric.royston_parmar`, a restricted cubic
spline :math:`s(\\log t; \\gamma)` on a link scale, and the covariates
shift it (Royston and Parmar 2002):

* ``scale="hazard"``: :math:`\\log H(t \\mid Z) = s(\\log t; \\gamma) +
  \\beta' Z`, proportional hazards; :math:`e^{\\beta}` are hazard ratios.
  It is ``PH`` on the spline baseline, and R's
  ``flexsurvspline(..., scale = "hazard")`` and ``rstpm2::stpm2``.
* ``scale="odds"``: the survival odds :math:`S / F` multiplied by
  :math:`e^{\\beta' Z}`, so :math:`\\operatorname{logit} F(t \\mid Z) =
  s(\\log t; \\gamma) - \\beta' Z`: ``PO`` on the spline baseline, whose
  :math:`e^{\\beta}` are survival-odds ratios as for every SurPyval
  proportional odds model (flexsurv's odds-scale coefficients are these
  with the sign changed).

A covariate shift on the normal (probit) scale is neither proportional
hazards nor proportional odds, so ``scale="normal"`` is refused here; the
univariate ``RoystonParmar`` fits it without covariates.

The knots are placed as the univariate model places them, at quantiles of
the log event times (exactly observed failures; else the ends of the
interval and left censored rows), the boundary knots at the extremes, and
are then held: the bounds, the bootstrap and the likelihood-ratio searches
are conditional on them, as R's are.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
from autograd.scipy.special import expit

import surpyval.utils.boxed_numpy as anp
from surpyval.univariate.parametric.parametric_fitter import (
    Boxable,
    Numeric,
    ParametricFitter,
)
from surpyval.univariate.parametric.royston_parmar import (
    SCALES,
    FallingCurveError,
    RoystonParmar,
    RoystonParmarModel,
    check_knots,
    falling_curve_allowed,
    place_knots,
    rcs_basis,
    rcs_deriv,
    refuse_falling,
)
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
)
from surpyval.utils.fitter_repr import FitterRepr
from surpyval.utils.linalg import fixed_order_dot
from surpyval.utils.no_maximum import estimates_only
from surpyval.utils.surpyval_data import SurpyvalData, accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import check_option
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import refuses_other_letters

from ._aliasing import dataframe_covariates
from .parametric_regression_model import ParametricRegressionModel
from .regression_data import DataFrameRegressionMixin, truncation_window

#: The scales a spline regression takes (the univariate model's less the
#: normal, whose covariate shift is neither PH nor PO).
REGRESSION_SCALES = ("hazard", "odds")


class SplineBaseline(ParametricFitter):
    """The Royston-Parmar baseline on fixed ``knots`` (in log time) and
    ``scale``, as a distribution of the spline coefficients
    ``gamma_0, ..., gamma_m`` that the ``PH`` (hazard scale) and ``PO``
    (odds scale) families take. Built by :class:`RoystonParmarRegression`
    for each fit; not for direct use."""

    def __init__(
        self,
        knots: npt.ArrayLike,
        scale: str,
        knots_given: bool | None = None,
    ) -> None:
        check_option("scale", scale, REGRESSION_SCALES)
        self.knots = np.asarray(knots, dtype=float)
        self.scale = scale
        #: Whether the fit's knots were given to the fitter (``True``) or
        #: placed on its data by the fitter's rule (``False``); ``None``
        #: where it is not known (a baseline built otherwise, or restored).
        #: The coverage check places them again in each refit only where
        #: the fitter placed them.
        self.knots_given = knots_given
        k = self.knots.size
        names = [f"gamma_{i}" for i in range(k)]
        super().__init__(
            name="RoystonParmar",
            k=k,
            bounds=((None, None),) * k,
            support=(0, np.inf),
            parameter_names=names,
            param_map={nm: i for i, nm in enumerate(names)},
            plot_x_scale="log",
        )
        # The Wald band's scale (utils.linalg.cb_link): the spline's own.
        self._cb_link = "loglog" if scale == "hazard" else "logit"

    def __repr__(self) -> str:
        return "RoystonParmar spline baseline ({} scale, {} knots)".format(
            self.scale, self.knots.size
        )

    def __reduce__(self) -> Any:
        return (SplineBaseline, (self.knots, self.scale, self.knots_given))

    # -- the spline --------------------------------------------------------

    def _spline(self, x: Numeric, gamma: tuple, bases: tuple) -> list:
        """The spline of coefficients ``gamma`` on each of ``bases``
        (``rcs_basis``, ``rcs_deriv``) at ``x``, in its shape."""
        x = np.asarray(x, dtype=float)
        lx = np.log(x.reshape(-1))
        g = anp.array(list(gamma))
        # Each time's sum in a fixed order (``fixed_order_dot``), so that
        # permuting the query permutes the result to the last bit.
        sums = [fixed_order_dot(basis(lx, self.knots), g) for basis in bases]
        return [anp.reshape(value, x.shape) for value in sums]

    def _eta_and_slope(self, x: Numeric, gamma: tuple) -> tuple[Any, Any]:
        """``(s(log x), s'(log x))`` at ``x``, in its shape."""
        eta, slope = self._spline(x, gamma, (rcs_basis, rcs_deriv))
        return eta, slope

    def _eta(self, x: Numeric, gamma: tuple) -> Any:
        """``s(log x)`` alone: all that ``Hf`` and ``log_ff`` need."""
        return self._spline(x, gamma, (rcs_basis,))[0]

    def Hf(self, x: Numeric, *gamma: Boxable) -> Boxable:
        eta = self._eta(x, gamma)
        if self.scale == "hazard":
            return anp.exp(eta)
        return anp.logaddexp(0.0, eta)

    def hf(self, x: Numeric, *gamma: Boxable) -> Boxable:
        eta, slope = self._eta_and_slope(x, gamma)
        x = np.asarray(x, dtype=float)
        if self.scale == "hazard":
            return anp.exp(eta) * slope / x
        return expit(eta) * slope / x

    def sf(self, x: Numeric, *gamma: Boxable) -> Boxable:
        return anp.exp(-self.Hf(x, *gamma))

    def ff(self, x: Numeric, *gamma: Boxable) -> Boxable:
        return -anp.expm1(-self.Hf(x, *gamma))

    def df(self, x: Numeric, *gamma: Boxable) -> Boxable:
        return self.hf(x, *gamma) * self.sf(x, *gamma)

    def log_sf(self, x: Numeric, *gamma: Boxable) -> Boxable:
        return -self.Hf(x, *gamma)

    def log_ff(self, x: Numeric, *gamma: Boxable) -> Boxable:
        eta = self._eta(x, gamma)
        if self.scale == "hazard":
            # log(1 - exp(-e^eta)), accurate in both tails. Where e^eta
            # is too small for a double (eta below -700) it is eta
            # itself, to the last bit: the formula gave log(0) there,
            # and a proportional hazards model built on it a survival
            # of 1 at any covariates, however large their effect.
            tiny = eta < -700.0
            H = anp.exp(anp.where(tiny, 0.0, eta))
            value = anp.where(
                H < 0.6931,
                anp.log(-anp.expm1(-H)),
                anp.log1p(-anp.exp(-H)),
            )
            return anp.where(tiny, eta, value)
        return -anp.logaddexp(0.0, -eta)

    def log_df(self, x: Numeric, *gamma: Boxable) -> Boxable:
        eta, slope = self._eta_and_slope(x, gamma)
        lx = np.log(np.asarray(x, dtype=float))
        if self.scale == "hazard":
            return eta + anp.log(slope) - lx - anp.exp(eta)
        return eta - 2 * anp.logaddexp(0.0, eta) + anp.log(slope) - lx

    def qf(self, u: Numeric, *gamma: Boxable) -> Boxable:
        model = self._univariate(gamma)
        return model.qf(u)

    def _univariate(self, gamma: tuple) -> RoystonParmarModel:
        model = RoystonParmarModel()
        model.scale = self.scale
        model.knots = self.knots
        model.params = np.array([float(g) for g in gamma], dtype=float)
        return model

    def mpp_x_transform(self, x: Any) -> Any:
        return np.log(x)

    def _fit_from_surpyval_data(
        self, data: SurpyvalData, **kwargs: Any
    ) -> Any:
        """The univariate Royston-Parmar fit on these knots: the start of
        a regression fit."""
        # (only a start: the regression's own best baseline need not fall
        # where the one without covariates does)
        with falling_curve_allowed(), estimates_only():
            model = RoystonParmar.fit(
                x=data.x,
                c=data.c,
                n=data.n,
                t=data.t,
                knots=self.knots,
                scale=self.scale,
            )
        return SimpleNamespace(params=np.asarray(model.params, dtype=float))

    def check_fitted(self, params: npt.NDArray, neg_ll: float) -> None:
        """Refuse a regression whose fitted baseline ``params`` are no
        survival distribution. The covariates shift the spline and leave
        its slope, so the baseline's check is every row's, covariates that
        vary with time included."""
        refuse_falling(self.knots, params, neg_ll, self.knots_given)

    def _parameter_initialiser(
        self, data: SurpyvalData, offset: bool = False
    ) -> npt.NDArray:
        return self._fit_from_surpyval_data(data).params


def regression_knots(
    x: npt.ArrayLike,
    Z: npt.ArrayLike,
    c: npt.ArrayLike | None,
    n: npt.ArrayLike | None,
    t: npt.ArrayLike | None,
    df: int,
) -> npt.NDArray:
    """The knots (log time) for ``df``: quantiles of the log event times
    of the rows the fit uses (those with every covariate finite), each
    time counted ``n`` times, as flexsurv places them (the exactly
    observed failures; else the ends of the interval and left censored
    rows)."""
    data = SurpyvalData(x=x, c=c, n=n, t=t, group_and_sort=False)
    if not np.isfinite(data.x_o).all():
        # (the knots were nan, and refused as though they had been given)
        raise ValueError(
            "Exactly observed values (c=0) must be finite in 'x'; an item "
            "that had not failed by the end of observation is right "
            "censored (c=1)."
        )
    if np.ndim(Z) and len(np.asarray(Z)) != len(data):
        # (numpy's "cannot reshape array" otherwise)
        raise ValueError(
            f"'Z' must have one row of covariates per time in 'x': got "
            f"{len(np.asarray(Z))} rows for {len(data)} times."
        )
    Z_arr = np.asarray(Z, dtype=float).reshape(len(data), -1)
    finite = np.isfinite(Z_arr).all(axis=1)
    if not finite.all() and finite.any():
        data = data[finite]
    event = np.repeat(data.x_o, data.n_o.astype(int))
    if event.size == 0:
        n_i = data.n_i.astype(int)
        event = np.concatenate(
            [
                np.repeat(data.x_il, n_i),
                np.repeat(data.x_ir, n_i),
                np.repeat(data.x_l, data.n_l.astype(int)),
            ]
        )
        event = event[np.isfinite(event) & (event > 0)]
    n_internal = max(int(df) - 1, 0)
    distinct = np.unique(event).size
    if distinct < n_internal + 2:
        raise ValueError(
            "A Royston-Parmar fit with df={} needs at least {} distinct "
            "event times to place its knots; the data have {}. Reduce "
            "`df` or pass `knots`.".format(df, n_internal + 2, distinct)
        )
    knots = place_knots(event, n_internal)
    if np.unique(knots).size != knots.size:
        raise ValueError(
            "The knots placed at quantiles of the event times coincide "
            "(tied event times); reduce `df` or pass `knots`."
        )
    return knots


def _no_entry_at_zero(t: Any) -> Any:
    """``t`` with each left truncation at or below 0 read as none (-inf):
    the spline is in log time, so its value at 0 is not finite, and an
    entry at 0 (the usual "no late entry") made the truncation term, its
    derivatives and so the fit's verdict and covariance ``nan``, where it
    is exactly 0 (S(0) = 1)."""
    if t is None:
        return t
    arr = np.array(t, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return t
    arr[:, 0] = np.where(arr[:, 0] <= 0, -np.inf, arr[:, 0])
    return arr


class RoystonParmarRegression(FitterRepr, DataFrameRegressionMixin):
    """
    Royston-Parmar (flexible parametric) regression: a restricted cubic
    spline baseline in log time, with ``df`` degrees of freedom (``df -
    1`` internal knots), and covariates acting as proportional hazards
    (``scale="hazard"``) or proportional odds (``scale="odds"``).

    The model is

    .. math::
        \\log H(t \\mid Z) = s(\\log t; \\gamma) + \\beta' Z

    on the hazard scale, and :math:`\\operatorname{logit} F(t \\mid Z) =
    s(\\log t; \\gamma) - \\beta' Z` on the odds scale (the survival odds
    multiplied by :math:`e^{\\beta' Z}`, as ``PO``). ``df=1`` on the
    hazard scale is the Weibull proportional hazards model. The fitted
    model is a
    :class:`~surpyval.univariate.regression.parametric_regression_model.ParametricRegressionModel`
    whose baseline parameters are the spline coefficients ``gamma_j``,
    with every bound (Wald, likelihood ratio and bootstrap, conditional on
    the knots), ``summary``, ``fit_from_df`` and saving.

    Parameters
    ----------
    df : int, optional
        Degrees of freedom of the spline: the number of terms beyond the
        intercept. Default 3. Compare a few by AIC.
    scale : {"hazard", "odds"}, optional
        How the covariates act. Default ``"hazard"``.
    knots : array_like, optional
        Explicit knots in *log* time, the boundary knots included,
        instead of the quantiles of the event times. They are sorted (the
        spline coefficients follow the sorted knots, as for
        ``RoystonParmar.fit``) and must be finite and distinct.

    Examples
    --------
    >>> from surpyval import RoystonParmarPH
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> df["censored"] = 1 - df["arrest"]
    >>> model = RoystonParmarPH.fit_from_df(
    ...     df, x_col="week", c_col="censored", Z_cols=["fin", "age", "prio"]
    ... )
    >>> model.params[-3:].round(4)
    array([-0.3488, -0.067 ,  0.0974])
    """

    fitter_kind = "flexible parametric (spline) regression fitter"

    def __init__(
        self,
        df: int = 3,
        scale: str = "hazard",
        knots: npt.ArrayLike | None = None,
    ) -> None:
        if scale == "normal":
            raise ValueError(
                "scale='normal' is not available with covariates: a shift "
                "of the probit of F is neither proportional hazards nor "
                "proportional odds. Use scale='hazard' or 'odds', "
                "LogNormalAFT for a log-normal model with covariates, or "
                "RoystonParmar.fit(..., scale='normal') without them."
            )
        check_option("scale", scale, SCALES)
        if int(df) != df or df < 1:
            raise ValueError(
                f"`df` must be a whole number at least 1; got {df!r}."
            )
        self.df = int(df)
        self.scale = scale
        self.knots = None if knots is None else check_knots(knots)
        self.name = "RoystonParmar{}".format(
            "PH" if scale == "hazard" else "PO"
        )

    def __repr__(self) -> str:
        return "{}: {} (df={}, {} scale)".format(
            self.name, self.fitter_kind, self.df, self.scale
        )

    def family(
        self, knots: npt.ArrayLike, knots_given: bool | None = None
    ) -> Any:
        """The ``PH`` (hazard scale) or ``PO`` (odds scale) fitter on the
        spline baseline with these ``knots`` (``knots_given``: whether
        they were the fitter's own ``knots``, or placed on the data)."""
        from .proportional_hazards import PH
        from .proportional_odds import PO

        baseline = SplineBaseline(knots, self.scale, knots_given)
        return (PH if self.scale == "hazard" else PO)(baseline)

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
    ) -> ParametricRegressionModel:
        """
        Fit by maximum likelihood: the knots are placed on the data (or
        taken from the fitter), then the spline coefficients and the
        covariate coefficients are fitted together, by the ``PH`` or
        ``PO`` family's fit.

        Parameters
        ----------
        x, Z, c, n, t, tl, tr : array_like
            As for ``WeibullPH.fit``: every kind of censoring (``x`` an
            ``(N, 2)`` array for intervals) and left and right
            truncation.
        init : array_like, optional
            Initial values: the spline coefficients, then the covariate
            coefficients. Default the univariate fit's and zeros.
        fixed : dict, optional
            Parameters to hold, by name (``"gamma_1"``, a coefficient's
            column name or ``"coef_j"``).
        center : bool, optional
            As for ``WeibullPH.fit``.
        w : array_like or float, optional
            Sampling, propensity or censoring weights, one positive
            finite weight per row (or one for every row), as for
            ``WeibullPH.fit``: the weighted estimates with the robust
            (sandwich) covariance. The knots are placed on the event
            times counted by ``n`` alone, not weighted (so that they do not
            depend on the weights at all); pass ``knots`` to choose them.

        Returns
        -------
        ParametricRegressionModel
            The fitted model.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import RoystonParmarRegression
        >>> rng = np.random.default_rng(2)
        >>> Z = rng.binomial(1, 0.5, (300, 1))
        >>> x = 10 * rng.weibull(1.5, 300) * np.exp(-0.4 * Z[:, 0])
        >>> model = RoystonParmarRegression(df=2).fit(x, Z)
        >>> model.parameter_names
        ['gamma_0', 'gamma_1', 'gamma_2', 'coef_0']
        """
        t = _no_entry_at_zero(truncation_window(x, t, tl, tr))
        knots = self.knots
        if knots is None:
            knots = regression_knots(x, Z, c, n, t, self.df)
        family = self.family(knots, self.knots is not None)
        options: dict[str, Any] = {"c": c, "n": n, "t": t, "fixed": fixed}
        options.update(center=center, w=w)
        try:
            return family.fit(x, Z, init=init, **options)
        except FallingCurveError as error:
            if fixed:
                raise
            # Did the search stop short of a baseline that does not fall?
            # Once more, from the model with no internal knot
            ends = np.asarray(knots, dtype=float)[[0, -1]]
            try:
                with ignoring_warnings():
                    line = self.family(ends, True).fit(x, Z, **options)
                    start = np.asarray(line.params, dtype=float)
                    start = np.where(np.isnan(start), 0.0, start)
                    bends = np.zeros(np.size(knots) - 2)
                    start = np.r_[start[:2], bends, start[2:]]
                    model = family.fit(x, Z, init=start, **options)
            except ValueError:
                raise error from None
            if model.neg_ll() > error.neg_ll:
                raise error from None
            return model

    @refuses_other_letters()
    @accepts_surpyval_data
    def fit_bayes(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        *,
        priors: Any = None,
        fixed: dict[str, float] | None = None,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        importance: bool = False,
        method: str = "auto",
        **options: Any,
    ) -> Any:
        """
        Fit the regression by Bayes' rule: priors on the spline
        coefficients and on the covariates' coefficients, times the
        likelihood ``fit`` uses, on the knots ``fit`` places (fixed from
        the data, or the fitter's), approximated by a normal at the
        posterior's peak (the Laplace engine) whose draws are reweighted
        by the exact posterior.

        In words: a proportional hazards (or proportional odds) model
        whose baseline is a smooth curve through a few knots in place
        of a Weibull's straight line or Cox's steps, with a full
        posterior: a credible interval for a hazard ratio, and for the
        survival, the hazard, the cumulative hazard and a quantile at
        any covariates.

        Not every set of spline coefficients is a survival curve: the
        spline must not fall anywhere in log time, or the cumulative
        hazard would decrease. The posterior is on the coefficients
        that are (0 elsewhere), so a draw of the normal that is not a
        survival curve gets no weight and is left out
        (``diagnostics["outside_model"]`` counts them); every credible
        interval is then of survival curves. Where the posterior is cut
        off so close to its peak that the engine's check does not allow
        the reweighting, or peaks on that edge, the fit refuses and says
        to use a smaller ``df``.

        The priors SurPyval chooses, each listed on the result
        (``default_priors``) and in its summary:

        - a covariate's coefficient given none: ``Normal(0, 2.5 / sd)``,
          ``sd`` the covariate's standard deviation in the data, on the
          log hazard ratio (hazard scale) or the log odds ratio (odds
          scale): the same whatever the covariate's unit;
        - a spline coefficient given none: flat (over the survival
          curves). The coefficients have no unit: the same data in
          hours and in days give the same posterior, ``gamma_0`` moved
          by ``-gamma_1 log k`` for times multiplied by ``k``.

        Parameters
        ----------
        x, Z, c, n, t, tl, tr, fixed
            The data and fixed parameters, as for :meth:`fit`.
        priors : dict, joint prior or list, optional
            A prior for each parameter it names (``"gamma_1"``,
            ``"coef_0"`` or a covariate's column name).
        importance : bool, optional
            The Laplace engine's draws are always reweighted for this
            model (see above), whatever is passed.
        method : {'auto', 'laplace', 'grid'}, optional
            ``'auto'`` is the Laplace approximation.

        Returns
        -------
        surpyval.bayes.BayesianRegression
            ``params`` (posterior medians), ``param_cri``, the
            predictive ``sf``/``ff``/``hf``/``Hf``/``qf`` and ``cri`` at
            covariates, ``quantile_cri``, ``compare``, ``summary``,
            ``waic``, ``loo``, ``diagnose`` and ``to_dict``.

        Not taken, each refused with what to use: weights ``w``, a
        penalty, ``init``, ``center`` and time-varying covariates.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import RoystonParmarRegression
        >>> rng = np.random.default_rng(2)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> x = 10 * rng.weibull(1.5, 200) * np.exp(-0.4 * Z[:, 0])
        >>> model = RoystonParmarRegression(df=2).fit_bayes(x, Z)
        >>> model.parameter_names
        ['gamma_0', 'gamma_1', 'gamma_2', 'coef_0']
        >>> lo, hi = model.param_cri("coef_0")
        >>> bool(lo < model.params[-1] < hi)
        True
        >>> lo, hi = model.cri(8.0, [[1.0]], on="Hf")
        >>> bool(0 < lo < model.Hf(8.0, [[1.0]]) < hi)
        True
        """
        from surpyval.bayes.regression import fit as _fit

        # (the posterior is on the survival curves alone; the maximum it
        # starts from need not be one)
        with falling_curve_allowed():
            return _fit(
                self,
                x,
                Z,
                c,
                n,
                t,
                priors=priors,
                fixed=fixed,
                tl=tl,
                tr=tr,
                importance=importance,
                method=method,
                **options,
            )

    @refuses_other_letters()
    def fit_bayes_from_df(
        self,
        df: Any,
        x_col: str | None = None,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        xl_col: str | None = None,
        xr_col: str | None = None,
        tl_col: str | None = None,
        tr_col: str | None = None,
        *,
        priors: Any = None,
        importance: bool = False,
        method: str = "auto",
        **columns: Any,
    ) -> Any:
        """:meth:`fit_bayes` on the columns of a DataFrame, named as
        ``fit_from_df`` names them (``x_col``, ``Z_cols``, ``c_col``,
        ``n_col``, ``tl_col``, ``tr_col``, ``xl_col``, ``xr_col``); a
        coefficient is then named by its covariate's column.

        Examples
        --------
        >>> from surpyval import RoystonParmarRegression
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]
        >>> model = RoystonParmarRegression(df=2).fit_bayes_from_df(
        ...     df, x_col="week", c_col="censored", Z_cols=["fin", "prio"])
        >>> model.parameter_names
        ['gamma_0', 'gamma_1', 'gamma_2', 'fin', 'prio']
        """
        from surpyval.bayes.regression import fit_from_df as _fit_from_df
        from surpyval.utils.dataframe import as_pandas as _as_pandas

        with falling_curve_allowed():
            return _fit_from_df(
                self,
                _as_pandas(df),
                priors=priors,
                importance=importance,
                method=method,
                x_col=x_col,
                Z_cols=Z_cols,
                c_col=c_col,
                n_col=n_col,
                **{
                    k: v
                    for k, v in (
                        ("xl_col", xl_col),
                        ("xr_col", xr_col),
                        ("tl_col", tl_col),
                        ("tr_col", tr_col),
                    )
                    if v is not None
                },
                **columns,
            )

    fit_penalised = penalised_entry(
        "_fit_penalised",
        "call fit(..., penalizer=...); its default was penalizer=0.1",
    )

    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def _fit_penalised(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        t: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tl: npt.ArrayLike | None = None,
        tr: npt.ArrayLike | None = None,
        tol: float = 1e-10,
        w: npt.ArrayLike | float | None = None,
        penalty_groups: Any = None,
    ) -> ParametricRegressionModel:
        """
        Fit with a ridge, lasso or elastic-net penalty on the covariate
        coefficients (the spline coefficients are not penalised): the
        knots are placed as :meth:`fit` places them, then the ``PH`` or
        ``PO`` family on the spline baseline is fitted by its
        ``fit_penalised`` (see ``WeibullPH.fit_penalised`` for the
        objective). The model has no covariance, standard errors, bounds
        or tests.

        Parameters
        ----------
        x, Z, c, n, t, tl, tr : array_like
            As for :meth:`fit`.
        penalizer, l1_ratio, standardise, tol, penalty_groups, w
            As for ``WeibullPH.fit_penalised`` (weights ``w`` are
            refused).

        Returns
        -------
        ParametricRegressionModel
            The fitted model, with ``penalty`` set.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import RoystonParmarPH
        >>> rng = np.random.default_rng(2)
        >>> Z = rng.normal(size=(300, 3))
        >>> x = 10 * rng.weibull(1.5, 300) * np.exp(-0.4 * Z[:, 0])
        >>> model = RoystonParmarPH.fit(
        ...     x, Z, penalizer=0.05, l1_ratio=1
        ... )
        >>> model.params[-3:].round(3)
        array([ 0.572,  0.017, -0.028])
        """
        from ._penalised import refuse_weights

        refuse_weights(w)
        t = truncation_window(x, t, tl, tr)
        knots = self.knots
        if knots is None:
            knots = regression_knots(x, Z, c, n, t, self.df)
        return self.family(knots, self.knots is not None)._fit_penalised(
            x,
            Z,
            c=c,
            n=n,
            t=t,
            penalizer=penalizer,
            l1_ratio=l1_ratio,
            standardise=standardise,
            tol=tol,
            penalty_groups=penalty_groups,
        )


#: Royston-Parmar proportional hazards regression with three degrees of
#: freedom; ``RoystonParmarRegression(df=..., scale=...)`` for others.
RoystonParmarPH = RoystonParmarRegression(3, "hazard")
#: Royston-Parmar proportional odds regression with three degrees of
#: freedom.
RoystonParmarPO = RoystonParmarRegression(3, "odds")
