from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from surpyval import plotting
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.recurrent import diagnostics
from surpyval.recurrent.inference import (
    LikelihoodInferenceMixin,
    check_alpha_ci,
)
from surpyval.recurrent.serialisation import (
    intensity_dist_by_name,
    saved_dist,
)
from surpyval.recurrent.simulation import (
    SIMULATED_HISTORIES,
    RecurrenceSimulationMixin,
)
from surpyval.serialisation import (
    ARRAY,
    LIST,
    Field,
    Maximum,
    SerialisableMixin,
)
from surpyval.univariate.regression._aliasing import (
    Rows,
    aliased_columns,
    constant_columns,
    not_estimated_bound,
    warn_aliased,
)
from surpyval.univariate.regression._penalised import (
    PENALTY,
    PenalisedModelMixin,
)
from surpyval.univariate.regression.regression_data import (
    check_covariate_width,
    named_covariates,
)
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.covariates import coefficient_names
from surpyval.utils.linalg import delta_method_se, log_transformed_cb
from surpyval.utils.model_data import RecurrentData, event_data
from surpyval.utils.recurrent_data import notes_text
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
    numeric_array,
    one_value_per_row,
)
from surpyval.utils.units import label_axes
from surpyval.utils.validation import (
    BOUNDS,
    check_bound_method,
    check_option,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.ways_out import names_its_missing_bounds

from ._tvc_evaluation import TVCEvaluationMixin, refuse_schedule


def alias_covariates(Z: ArrayLike, intercept: bool) -> np.ndarray:
    """The columns of ``Z`` whose coefficients a proportional-intensity
    fit cannot determine (#502), with one warning naming them.

    The intensity is :math:`\\Lambda_0(t) e^{\\beta' Z}`, so a column that
    is a linear combination of the others leaves the likelihood flat along
    a combination of their coefficients, and a constant column one along
    its coefficient and the baseline's scale, where the baseline has one
    (``intercept``: the HPP's rate, or an NHPP baseline with
    ``has_scale``); otherwise only a column of zeros is aliased. The check
    is the regressions' (:mod:`surpyval.univariate.regression._aliasing`),
    on the (centred) rows of ``Z``, the later of two collinear columns
    aliased, as in R.
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim != 2 or Z.shape[0] == 0 or Z.shape[1] == 0:
        return np.array([], dtype=int)
    if intercept:
        Zc = Z - Z.mean(axis=0)
        constant = constant_columns(Z)
    else:
        Zc = Z
        constant = np.all(Z == 0, axis=0)
    aliased = aliased_columns(
        Zc.T @ Zc, Rows(Z, intercept=bool(intercept)), constant
    )
    if aliased.size:
        warn_aliased(
            aliased,
            (
                "they are constant (the baseline intensity's scale is the "
                "model's intercept) or a linear combination of the other "
                "columns"
                if intercept
                else "they are all zero or a linear combination of the "
                "other columns"
            ),
        )
    return aliased


@names_its_missing_bounds
class ProportionalIntensityModel(
    ParameterBoundsMixin,
    TVCEvaluationMixin,
    PenalisedModelMixin,
    DiagnoseMixin,
    SerialisableMixin,
    RecurrenceSimulationMixin,
    LikelihoodInferenceMixin,
):
    """
    Model to provide methods and attributes when using a fitted proportional
    intensity model.

    Simulation reuses the shared :class:`RecurrenceSimulationMixin` (seeding,
    ``max_events`` backstop and the count/time-terminated drivers); the only
    addition here is the per-item covariate vector ``Z``, which the simulation
    entry points take and thread through to the sampler. When the model was
    fitted by maximum likelihood it also carries the likelihood-inference
    behaviour (``log_likelihood``, ``aic``, ``bic``, ``standard_errors``) from
    :class:`LikelihoodInferenceMixin`.

    ``params`` holds the base-rate parameters and ``coeffs`` the covariate
    coefficients; ``parameter_names`` names both, base rate first, the order
    of :meth:`covariance` and :meth:`standard_errors`, so
    ``parameter_names[:len(params)]`` names ``params``. A coefficient the
    data cannot determine is ``nan`` and listed in :attr:`aliased`.

    A model fitted to covariates that change over time (``fit_tvc``) has
    ``is_tvc`` set. ``cif_tvc``, ``iif_tvc`` and ``cb_tvc`` predict along a
    covariate schedule (for any model, however fitted), while ``cif``,
    ``iif`` and the simulation methods answer for an item held at one
    covariate vector. The methods that read one covariate row per fitted
    item (``residuals``, ``cramer_von_mises``, ``trend_test``,
    ``diagnose``, ``plot``) refuse for such a fit, saying so.

    Examples
    --------
    >>> from surpyval.datasets import load_rossi_static
    >>> from surpyval.recurrent import CrowAMSAA
    >>> from surpyval.recurrent import ProportionalIntensityNHPP
    >>> import numpy as np
    >>> data = load_rossi_static()
    >>> x = data['week'].values
    >>> # ``arrest`` is 1 for an arrest, so the censoring flag is its
    >>> # complement (1 for a subject still free at week 52)
    >>> c = 1 - data['arrest'].values
    >>> i = np.arange(len(x))  # one item per subject
    >>> Z = data[["fin", "age", "race", "wexp", "mar", "paro", "prio"]].values
    >>> model = ProportionalIntensityNHPP.fit(
    ...     x, Z, i=i, c=c, baseline=CrowAMSAA
    ... )
    >>> type(model).__name__
    'ProportionalIntensityModel'
    >>> model.cif([1, 2, 3], Z.mean(axis=0))
    array([0.00107511, 0.00284451, 0.00502557])
    """

    # What the fit made of the data it was given (from a SurpyvalData:
    # how the terminal flags a were read), shown by the repr; empty
    # for a fit from arrays.
    notes: tuple = ()

    # Populated by the fitters; declared for the type checker.
    kind: str
    parameterization: str
    support: tuple
    _fitter_dist: Any
    dist: Any
    params: "np.ndarray"
    coeffs: "np.ndarray"
    _rate_names: list
    bounds: tuple
    name: str
    #: The fitted histories as a SurpyvalData with units i
    #: (``_event_data`` keeps what the fits work on).
    data = RecurrentData()
    how: str
    res: Any
    #: Whether the model was fitted to covariates that change over time
    #: (``fit_tvc``), whose start-stop rows are then ``_tvc_fit_rows``
    #: and whose number of items is ``n_items``; it has no ``data``.
    is_tvc: bool = False
    _tvc_fit_rows: dict
    n_items: int
    #: The covariates at which the baseline is held, where the model was
    #: fitted to covariates less them (a Bayesian fit's at their means,
    #: where the baseline at 0 has no number): its predictions take the
    #: covariates as they are, less ``center``. ``None``: at 0.
    center: "np.ndarray | None" = None
    #: What the fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``), as its warnings say; ``"not
    #: applicable"`` for a model built from its parameters, ``"unknown"``
    #: for one restored from a dict saved without it.
    maximum: str = "not applicable"
    #: The most the log-likelihood can be below its maximum, where that is
    #: proven; otherwise ``None``.
    maximum_gap: "float | None" = None
    #: The covariates' column names (``fit_from_df`` or a DataFrame
    #: ``Z``), which name the coefficients (#614); ``None`` for an array
    #: ``Z``, whose coefficients are ``coef_0``, ``coef_1``, ...
    feature_names: "list[str] | None" = None

    def __repr__(self) -> str:
        out = (
            "Proportional Intensity Recurrence Model"
            + "\n======================================="
            + "\nType                : Proportional Intensity"
            + "\nKind                : {kind}"
            + "\nParameterization    : {parameterization}"
        ).format(kind=self.kind, parameterization=self.parameterization)

        out += f"\nHazard Rate Model   : {self.dist.name}"
        out += getattr(self.dist, "_printed_note", "") + "\n"

        out = out + "Base Rate Parameters:\n"
        for i, p in zip(self._rate_names, self.params):
            out += f"    {i}  :  {p}\n"

        out = out + "\nCovariate Coefficients:\n"
        for name, p in zip(self._coefficient_names(), self.coeffs):
            out += f"   {name}  :  {p}\n"
        if self.penalty is not None:
            out += self._penalty_printout().lstrip("\n") + "\n"
        return out + notes_text(self).lstrip("\n")

    # -- serialisation -----------------------------------------------------

    _model_tag = "ProportionalIntensityModel"
    _model_kind = "a proportional-intensity model"
    _dict_notes = """
        The base-rate intensity model's name, the base-rate ``params``
        and the covariate ``coeffs``; the reloaded model reproduces
        ``cif``/``iif`` (``Lambda_0(t; params) * exp(Z . coeffs)``)
        exactly. A fit's parameter covariance is stored too
        (``"covariance"``), so the reloaded model gives the same
        ``covariance()``, ``standard_errors()``, ``summary()``,
        ``param_cb`` and Wald bounds (``cif_cb``, ``iif_cb``,
        ``cb_tvc``). The data and the likelihood are not stored: the
        likelihood, the information criteria and the diagnostics need a
        refit, and say so.
    """
    _fields = (
        Field("kind"),
        Field("parameterization"),
        Field("dist", get=lambda model: saved_dist(model.dist)),
        Field("param_names", LIST, attr="_rate_names"),
        Field("params", ARRAY),
        Field("coeffs", ARRAY),
        # What the Wald bounds need (null for a model with no likelihood,
        # and for a penalised fit, which has no covariance); optional on
        # reading.
        Field(
            "covariance",
            get=lambda model: (
                None
                if model.penalty is not None
                else model._covariance_entry()
            ),
            restore=lambda model, d: model._restore_covariance(
                d, np.r_[model.params, model.coeffs]
            ),
        ),
        Maximum(),
        # The coefficients' names (#614)
        Field("feature_names", LIST, optional=True, default=None),
        PENALTY,
    )

    @classmethod
    def _from_fields(
        cls, values: dict[str, Any]
    ) -> "ProportionalIntensityModel":
        out = cls()
        name = values.pop("dist")
        if values["kind"] == "HPP":
            # the constant-rate baseline is the PI-HPP fitter itself
            import surpyval.recurrent as recurrent

            out.dist = recurrent.ProportionalIntensityHPP
            out.bounds = ((0, None),)
            out.support = (-np.inf, np.inf)
            out.name = "Homogeneous Poisson Process"
        else:
            out.dist = intensity_dist_by_name(name)
            out.name = "Non-Homogeneous Poisson Process"
        return out

    def _penalised_coefficients(self) -> tuple[list, np.ndarray]:
        # The covariate coefficients (the base rate is not penalised).
        return list(self._coefficient_names()), np.asarray(self.coeffs, float)

    def _ic_k(self) -> float:
        # A penalised fit counts its effective number of parameters.
        penalised_k = self._penalised_ic_k()
        if penalised_k is not None:
            return penalised_k
        return super()._ic_k()

    @says_its_state
    def covariance(self) -> np.ndarray:
        """The parameters' covariance (see the likelihood-inference
        mixin); a penalised fit (``fit_penalised``) has none, and raises
        an error that says why."""
        self._refuse_if_penalised()
        return super().covariance()

    def summary(self, alpha_ci: float = 0.05) -> Any:
        """The fitted parameters with their standard errors and Wald
        intervals (see the likelihood-inference mixin); for a penalised
        fit the estimates with ``nan`` for the rest."""
        check_alpha_ci(alpha_ci)
        if self.penalty is None:
            return super().summary(alpha_ci)
        import pandas as pd

        level = f"{100 * (1 - alpha_ci):g}%"
        return pd.DataFrame(
            {
                "estimate": np.asarray(self._mle, dtype=float),
                "se": np.nan,
                f"lower {level}": np.nan,
                f"upper {level}": np.nan,
            },
            index=self.parameter_names,
        )

    @property
    def aliased(self) -> np.ndarray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine (#502): a constant column (where the baseline has a
        scale, which is the intercept) or a linear combination of the
        others. Their coefficients are ``nan`` in ``coeffs`` (R's ``NA``),
        as are their standard errors, and predictions take them as 0."""
        return np.flatnonzero(np.isnan(np.asarray(self.coeffs, dtype=float)))

    def _coef(self) -> np.ndarray:
        """``coeffs`` with an aliased coefficient as 0, as the model
        predicts with it."""
        coeffs = np.asarray(self.coeffs, dtype=float)
        return np.where(np.isnan(coeffs), 0.0, coeffs)

    def _query_rows(self, x: Any, Z: Any) -> Any:
        """``Z`` as the predictions read it, checked against the model's
        covariates and the times ``x`` (numpy's matmul and broadcast
        errors otherwise)."""
        Z = named_covariates(Z, self.feature_names)
        rows = numeric_array(Z, "Z")
        p = np.size(self.coeffs)
        names = self.feature_names or [f"coef_{k}" for k in range(p)]
        check_covariate_width(rows, [str(name) for name in names])
        n_rows = covariate_rows(rows, p).shape[0]
        check_paired_rows(np.size(x), n_rows, grid=False)
        out = one_value_per_row(Z, p)
        # (read by models that borrow these methods without the attribute)
        center = getattr(self, "center", None)
        if center is None:
            return out
        return np.asarray(out, dtype=float) - center

    @keeps_query_shape
    def cif(self, x: ArrayLike, Z: ArrayLike) -> np.ndarray:
        """
        Compute the cumulative incidence function of the model with the
        parameters found by the fit method.


        Parameters
        ----------

        x : array_like
            The times to compute the CIF at.

        Z : array_like
            The covariates for the item.
        """
        Z = self._query_rows(x, Z)
        return self.dist.cif(x, *self.params) * np.exp(Z @ self._coef())

    @keeps_query_shape
    def iif(self, x: ArrayLike, Z: ArrayLike) -> np.ndarray:
        """
        Compute the instantaneous incidence function of the model with the
        parameters found by the fit method.


        Parameters
        ----------

        x : array_like
            The times to at which  to compute the iif.

        Z : array_like
            The covariates for the item.
        """
        Z = self._query_rows(x, Z)
        return self.dist.iif(x, *self.params) * np.exp(Z @ self._coef())

    @keeps_query_shape
    def inv_cif(self, x: ArrayLike, Z: ArrayLike) -> np.ndarray:
        """
        The inverse of :meth:`cif` in its times: the time by which ``x``
        events are expected of a unit with covariates ``Z``.

        Parameters
        ----------

        x : array_like
            Expected numbers of events.

        Z : array_like
            The covariates, paired with ``x`` as :meth:`cif` pairs them
            with its times.

        Returns
        -------

        array_like
            The times, in the shape of ``x``: a scalar for one number and
            one covariate row.
        """
        if hasattr(self.dist, "inv_cif"):
            Z = np.asarray(self._query_rows(x, Z), dtype=float)
            return self.dist.inv_cif(
                np.asarray(x, dtype=float) / np.exp(Z @ self._coef()),
                *self.params,
            )
        else:
            raise ValueError(f"Inverse cif undefined for {self.dist.name}")

    def _refuse_tvc(self, what: str, instead: str) -> None:
        """Refuse ``what`` for a model fitted to time-varying covariates
        (``fit_tvc``), saying what to do ``instead``; anything else
        passes."""
        if self.is_tvc:
            raise ValueError(
                f"{what} is not available for a model fitted to "
                "time-varying covariates (fit_tvc, fit_tvc_timeline): it "
                "reads one covariate row per item, and these items' "
                f"covariates change over time. {instead}"
            )

    def diagnose(self, *args: Any, **kwargs: Any) -> Any:
        self._refuse_tvc(
            "diagnose()",
            "Compare candidate baselines and covariates with aic() and "
            "bic(), and observed with expected failures over a period "
            "with cif_tvc along an item's own schedule.",
        )
        return super().diagnose(*args, **kwargs)

    diagnose.__doc__ = DiagnoseMixin.diagnose.__doc__

    def _item_cif_map(self) -> dict:
        # Each item's cumulative intensity is the baseline scaled by its own
        # ``exp(Z'beta)`` factor. The covariates are per item (static), so the
        # item's Z is taken from its first row. Returns ``{item: cif(x)}`` for
        # the recurrence diagnostics.
        data = event_data(self)
        cif_map = {}
        for item in np.unique(data.i):
            Z_item = np.asarray(data.Z[data.i == item][0], dtype=float)
            cif_map[item] = lambda x, Z=Z_item: self.cif(
                np.asarray(x, dtype=float), Z
            )
        return cif_map

    def residuals(self, kind: str = "cumulative_hazard") -> np.ndarray:
        """
        Residual diagnostics for the fitted model, from the time-rescaling
        theorem applied per item (each item's intensity is the baseline
        scaled by its covariate factor ``exp(Z'beta)``).

        Parameters
        ----------

        kind: {'cumulative_hazard', 'pit', 'martingale'}, optional
            ``'cumulative_hazard'`` returns the rescaled interarrival times
            ``cif(t_k) - cif(t_{k-1})`` of every observed event (pooled across
            items); see below for how far they are iid Exp(1). ``'pit'``
            applies the probability integral transform ``1 - exp(-e)`` to
            those residuals (U(0, 1) under the same conditions).
            ``'martingale'`` returns one residual per item: its observed
            event count minus the count the model expects over its
            observation window.

            Only complete gaps (event to event) are returned. When an
            item's observation ends at a window close rather than at an
            event, its final gap is censored and left out, and that
            selection makes the returned residuals smaller than Exp(1) on
            average -- noticeably so with few events per item (a mean
            near 0.66 with about three events per item). So they are
            exactly iid Exp(1) only for failure-truncated items; otherwise
            read a Q-Q plot against Exp(1) with this downward bias in
            mind, or use ``cramer_von_mises``, which conditions on each
            item's window correctly.

        Returns
        -------

        numpy array
            The residuals.
        """
        self._refuse_tvc(
            "residuals()",
            "Compare an item's observed failures over a period with the "
            "expected number, cif_tvc(end, schedule, given=start) along "
            "its own schedule.",
        )
        self._check_has_data("residuals")
        cif_map = self._item_cif_map()
        return diagnostics.intensity_residuals(event_data(self), cif_map, kind)

    def trend_test(
        self,
        test: str = "laplace",
        alternative: str = "two-sided",
        *,
        alpha_ci: float = 0.05,
    ) -> Any:
        """
        Run a trend test on the data this model was fitted to. The null
        hypothesis is a *homogeneous* Poisson process (no trend); the
        statistic uses only the event times and windows, not the covariates,
        so it checks whether a time-varying intensity was warranted at all.
        Each item is tested on its own observation window, from its entry
        (``tl``; 0 without one) to its close, so data with delayed entry is
        tested as it was fitted.

        Parameters
        ----------

        test: {'laplace', 'mil_hdbk_189c'}, optional
            The trend test to run. Default is 'laplace'.
        alternative: {'two-sided', 'increasing', 'decreasing'}, optional
            The alternative hypothesis. Default is 'two-sided'.
        alpha_ci: float, optional
            The significance level at which the result's ``trend`` is
            judged (default 0.05, keyword only): a trend is named only when
            ``p_value < alpha_ci``.

        Returns
        -------

        TrendTestResult
            The test result, carrying the statistic, p-value, the
            direction of the statistic and the trend concluded at
            ``alpha_ci``.
        """
        self._refuse_tvc(
            "trend_test()",
            "Test the failure times themselves for a trend with "
            "surpyval.recurrent.laplace or mil_hdbk_189c (which take no "
            "covariates), or compare this fit with the constant-baseline "
            "one (ProportionalIntensityHPP.fit_tvc) by aic().",
        )
        self._check_has_data("trend_test")
        return diagnostics.trend_test(
            event_data(self),
            test=test,
            alternative=alternative,
            alpha_ci=alpha_ci,
        )

    def cramer_von_mises(
        self, n_boot: int = 1000, random_state: "int | None" = None
    ) -> Any:
        """
        Cramer-von Mises goodness-of-fit test of the fitted proportional-
        intensity model.

        Conditional on the number of events an item shows in its window, the
        transforms ``[cif(t) - cif(entry)] / [cif(close) - cif(entry)]`` under
        the item's own covariate-scaled intensity ``Lambda_0(t) exp(Z'beta)``
        are iid U(0, 1) when the fitted model is the true one; the statistic
        measures their departure from uniformity. Because the parameters
        (base-rate and coefficients) were estimated from the same data, the
        p-value is a parametric bootstrap: data is simulated from the fitted
        model over the same per-item windows and covariates, the full
        regression model is refitted, and the statistic recomputed.

        Parameters
        ----------

        n_boot: int, optional
            Number of bootstrap replicates for the p-value. Default is 1000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible p-value.

        Returns
        -------

        GoodnessOfFitResult
            The observed statistic and its bootstrap p-value.
        """
        self._refuse_tvc(
            "cramer_von_mises()",
            "Its bootstrap would need to simulate each item along its own "
            "covariate history, which is not available yet; compare "
            "candidate baselines and covariates with aic() and bic().",
        )
        self._check_has_data("cramer_von_mises")
        if self.penalty is not None:
            raise ValueError(
                "cramer_von_mises is not available for a penalised fit: "
                "its bootstrap refits the model to each simulated data "
                "set, and the penalised estimates' bias would be counted "
                "as lack of fit. Check the fit of the unpenalised model "
                "(fit) on the covariates you keep."
            )
        return diagnostics.cramer_von_mises_regression(
            self, n_boot=n_boot, random_state=random_state
        )

    @keeps_query_shape
    @wald_needs_a_maximum
    def cif_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the fitted CIF at ``x`` for covariates ``Z``,
        from the delta method.

        The variance of the fitted CIF is propagated from the joint
        covariance of the base-rate parameters and covariate coefficients
        (the inverse observed information) through the CIF's gradient, and
        the bounds are computed on the log scale so they cannot go negative.

        Parameters
        ----------

        x : array_like
            Values at which to compute the confidence bounds.
        Z : array_like
            The covariates for the item.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` or
            ``'parametric_bootstrap'``.
            The kind of bound. ``'wald'`` (the default) is the delta-method
            (normal-approximation) interval described above. ``'lr'``: the
            extreme of the function over the likelihood-ratio region of the
            base rate's parameters and the coefficients (Cox and Hinkley
            1974, section 9.3; Meeker and Escobar 1998, section 8.3), on
            its log scale. ``'bootstrap'`` and ``'bca'``: the percentile
            and BCa intervals of the function of the model refitted to
            resamples of the systems, each drawn with all its failures and
            covariates (Cook and Lawless 2007, section 3.6); one system
            refuses them. ``'parametric_bootstrap'``: the percentile
            interval of the model refitted to data simulated from the fit,
            each item's windows from its own intensity, as the data
            recorded them (Efron and Tibshirani 1993, section 6.5;
            Davison and Hinkley 1997, section 2.2); conditional on the
            model, it needs no independent systems, so one system has it
            (exact event times and constant covariates). A penalised fit
            has none of these but the estimate.
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------

        numpy array
            The confidence bounds on the CIF.
        """
        self._check_inference()
        method = self._bound_kind("cif_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method != "wald":
            return self._other_cb(
                "cif", x, Z, alpha_ci, bound, method, n_boot, random_state
            )
        return self._delta_cb("cif", x, Z, alpha_ci, bound)

    @keeps_query_shape
    @wald_needs_a_maximum
    def iif_cb(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bounds on the fitted intensity (``iif``) at ``x`` for
        covariates ``Z``, from the delta method on the log scale, as
        :meth:`cif_cb` (#578).

        Parameters
        ----------

        x : array_like
            Values at which to compute the confidence bounds.
        Z : array_like
            The covariates for the item.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default is 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as an ``(len(x), 2)`` array with
            columns ``[lower, upper]``; one-sided bounds have the shape of
            ``x``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` or
            ``'parametric_bootstrap'``.
            The kind of bound. ``'wald'`` (the default) is the delta-method
            (normal-approximation) interval described above. ``'lr'``: the
            extreme of the function over the likelihood-ratio region of the
            base rate's parameters and the coefficients (Cox and Hinkley
            1974, section 9.3; Meeker and Escobar 1998, section 8.3), on
            its log scale. ``'bootstrap'`` and ``'bca'``: the percentile
            and BCa intervals of the function of the model refitted to
            resamples of the systems, each drawn with all its failures and
            covariates (Cook and Lawless 2007, section 3.6); one system
            refuses them. ``'parametric_bootstrap'``: the percentile
            interval of the model refitted to data simulated from the fit,
            each item's windows from its own intensity, as the data
            recorded them (Efron and Tibshirani 1993, section 6.5;
            Davison and Hinkley 1997, section 2.2); conditional on the
            model, it needs no independent systems, so one system has it
            (exact event times and constant covariates). A penalised fit
            has none of these but the estimate.
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------

        numpy array
            The confidence bounds on the intensity.

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval.recurrent import ProportionalIntensityNHPP
        >>> x = [3, 8, 12, 15, 20, 4, 6, 9, 11, 13, 20]
        >>> i = [1] * 5 + [2] * 6
        >>> c = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]
        >>> Z = [[0.0]] * 5 + [[1.0]] * 6
        >>> model = ProportionalIntensityNHPP.fit(x, Z, i, c)
        >>> cb = model.iif_cb(10.0, [1.0])
        >>> bool(cb[0] < model.iif(10.0, [1.0]) < cb[1])
        True
        """
        self._check_inference()
        method = self._bound_kind("iif_cb", method)
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        check_alpha_ci(alpha_ci)
        if method != "wald":
            return self._other_cb(
                "iif", x, Z, alpha_ci, bound, method, n_boot, random_state
            )
        return self._delta_cb("iif", x, Z, alpha_ci, bound)

    def _bound_kind(self, name: str, method: Any) -> str:
        """The ``method`` of the bound method ``name``, checked: the delta
        method, the likelihood ratio and the case bootstrap over the
        systems (``"bootstrap"``, ``"bca"``), which one system refuses
        (D2)."""
        from surpyval.recurrent.parametric._bounds import (
            ONE_SYSTEM,
            ONE_SYSTEM_BCA,
            ONE_SYSTEM_FIX,
        )

        from ._bounds import one_system, parametric_refusal

        has_data = event_data(self) is not None or getattr(
            self, "is_tvc", False
        )
        one = has_data and one_system(self)
        simulated = parametric_refusal(self)
        offered = ("wald", "lr") + (() if one else ("bootstrap", "bca"))
        offered += ("parametric_bootstrap",) if simulated is None else ()
        refusals: dict[str, Any] = (
            {
                "bootstrap": (
                    ONE_SYSTEM[0],
                    ONE_SYSTEM_FIX if simulated is None else ONE_SYSTEM[1],
                ),
                "bca": ONE_SYSTEM_BCA,
            }
            if one
            else {}
        )
        if simulated is not None:
            refusals["parametric_bootstrap"] = simulated
        method = check_bound_method(self, name, method, offered, **refusals)
        if method != "wald":
            # The likelihood and the data, which a model restored from a
            # dict does not keep (it says to refit); a penalised fit's is
            # not a likelihood whose ratio has the chi-squared law
            self._check_fitted()
            self._refuse_if_penalised()
        return method

    def _other_cb(
        self,
        function: str,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float,
        bound: str,
        method: str,
        n_boot: int,
        random_state: Any,
    ) -> np.ndarray:
        """The ``"lr"``, ``"bootstrap"`` or ``"bca"`` bound(s) on the
        ``cif`` or the ``iif`` (``function``) at ``x`` for covariates
        ``Z``."""

        from . import _bounds

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        x = np.atleast_1d(np.asarray(x, dtype=float)).reshape(-1)
        Z = np.asarray(named_covariates(Z, self.feature_names), dtype=float)
        if method == "lr":
            k = len(self.params)
            baseline = getattr(self.dist, function)

            def f(
                t: np.ndarray, theta: np.ndarray, z: np.ndarray
            ) -> np.ndarray:
                return baseline(t, *theta[:k]) * np.exp(z @ theta[k:])

            return _bounds.lr_paired_cb(
                self,
                f,
                x,
                self._query_rows(x, Z),
                np.size(self.coeffs),
                alpha_ci,
                bound,
                zero=(
                    (lambda at: at == 0)
                    if function == "cif"
                    else (lambda at: False)
                ),
                region=_bounds.region(self),
            )

        def value(model: Any) -> np.ndarray:
            return _bounds.defined(
                self, model, getattr(model, function)(x, Z), Z
            )

        if method == "parametric_bootstrap":
            return _bounds.parametric_cb(
                self, value, alpha_ci, bound, n_boot, random_state
            )
        return _bounds.bootstrap_cb(
            self,
            value,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        )

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound (``utils.wald_maximum``), where the
        model has the data for it."""
        return "method='lr'" if hasattr(self, "_neg_ll") else ""

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> np.ndarray:
        """
        Confidence bound(s) on a fitted parameter: a base rate parameter
        or a coefficient.

        ``method="wald"`` (the default): the delta method, on the log scale
        of a positive parameter. ``"lr"``: its profile-likelihood interval
        (Cox and Hinkley 1974, section 9.3). ``"bootstrap"`` and ``"bca"``:
        the percentile and BCa intervals of the parameter refitted to
        resamples of the systems (see :meth:`cif_cb`); one system refuses
        them, and has ``method="parametric_bootstrap"``. An aliased
        coefficient's bound is ``nan`` by every method.

        Parameters
        ----------
        name : str
            One of :attr:`parameter_names`.
        alpha_ci : float, optional
            The total tail probability of the bound(s). Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are returned as ``[lower, upper]``.
        method : str, optional
            ``'wald'``, ``'lr'``, ``'bootstrap'``, ``'bca'`` or
            ``'parametric_bootstrap'``.
            As above.
        n_boot, random_state : optional
            The bootstrap's refits (default 1000) and seed.

        Returns
        -------
        numpy array
            The confidence bound(s) on the parameter.
        """
        check_alpha_ci(alpha_ci)
        self._check_inference()
        method = self._bound_kind("param_cb", method)
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name in names:  # (any other is refused below)
            warn_past_tested(alpha_ci, method)
        if name in names and self.aliased.size:
            k = names.index(name)
            if k >= len(self.params) and not self._estimated()[k]:
                # An aliased coefficient (held at 0 in the fit) has no
                # bound by any method: nan with one warning that says so,
                # before a method's own nan answers in its place.
                check_option("bound", bound, BOUNDS)
                # What the method refuses is refused first (#1985).
                if method not in ("wald", "lr"):
                    from surpyval._bootstrap import check_refits

                    check_refits(n_boot, random_state)
                return not_estimated_bound(name, bound)
        if method == "wald":
            return super().param_cb(name, alpha_ci, bound)
        check_option("bound", bound, BOUNDS)
        names = self.parameter_names
        if name not in names:
            raise ValueError(
                "Unknown parameter {!r}; expected one of {}".format(
                    name, names
                )
            )
        k = names.index(name)
        from surpyval.recurrent.parametric._bounds import lr_param_cb

        from . import _bounds

        if method == "lr":
            return lr_param_cb(
                self, name, alpha_ci, bound, region=_bounds.region(self)
            )

        if not self._estimated()[k]:
            # aliased in the fit itself, as by every method
            return np.full(2 if bound == "two-sided" else 1, np.nan)

        def estimate(model: Any) -> np.ndarray:
            # (nan in a refit whose resample has its covariate all 0)
            return np.asarray(model._mle, dtype=float)[k : k + 1]

        if method == "parametric_bootstrap":
            out = _bounds.parametric_cb(
                self, estimate, alpha_ci, bound, n_boot, random_state
            )
            return np.atleast_1d(out[0])
        out = _bounds.bootstrap_cb(
            self,
            estimate,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method == "bca",
        )
        return np.atleast_1d(out[0])

    def __getstate__(self) -> dict:
        """The state to pickle, without the likelihood-ratio searches,
        which are rebuilt when needed."""
        state = dict(vars(self))
        state.pop("_lr_region_kept", None)
        return state

    def _delta_cb(
        self,
        function: str,
        x: ArrayLike,
        Z: ArrayLike,
        alpha_ci: float,
        bound: str,
    ) -> np.ndarray:
        """Delta-method bounds, on the log scale, on the ``cif`` or the
        ``iif`` (``function``) at ``x`` for covariates ``Z``."""
        check_alpha_ci(alpha_ci)
        self._check_inference()
        x = np.atleast_1d(np.asarray(x, dtype=float))
        Z = np.asarray(self._query_rows(x, Z), dtype=float)
        n_dist_params = len(self.params)
        baseline = getattr(self.dist, function)

        def function_at(theta: np.ndarray) -> np.ndarray:
            return baseline(x, *theta[:n_dist_params]) * np.exp(
                Z @ theta[n_dist_params:]
            )

        # An aliased coefficient is held at 0 and has no variance (#502).
        held = ~self._estimated()
        cov = self.covariance()
        cov[held, :] = 0.0
        cov[:, held] = 0.0
        se = delta_method_se(
            function_at, self._mle_values(), cov, scale_free=True
        )
        estimate = getattr(self, function)(x, Z)
        return log_transformed_cb(estimate, se, alpha_ci, bound)

    # Extends the mixin plot with covariates -- same known divergence.
    def plot(  # type: ignore[override]
        self,
        ax: Any = None,
        plot_bounds: bool = True,
        *,
        alpha_ci: float = 0.05,
    ) -> Any:
        """
        PLots the CIF of the model against the data used to fit it.

        To do this, the plot method takes the average of the covariates, and
        uses them to calculate the CIF of the model. This is then plotted
        against the non-parametric MCF of the raw data. That is, the raw
        MCF is created without considering the covariates. A delta-method
        confidence band is drawn around the fitted CIF.

        Parameters
        ----------

        ax : matplotlib.axes.Axes, optional
            The axes to plot the data on. If None, the current axes will be
            used.
        plot_bounds : bool, optional
            Whether to draw the confidence band around the fitted CIF.
            Default is True.
        alpha_ci : float, optional
            The total tail probability of the band: a
            ``1 - alpha_ci`` confidence band. Default is 0.05. Keyword
            only.

        Returns
        -------

        ax : matplotlib.axes.Axes
            The axes the data was plotted on.
        """
        check_alpha_ci(alpha_ci)
        self._refuse_tvc(
            "plot()",
            "Plot cif_tvc (with cb_tvc) along a schedule of interest "
            "against time instead.",
        )
        self._check_has_data("plot")
        x, r, d = event_data(self).to_xrd()
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gcf().gca()

        x_plot = np.linspace(0, event_data(self).x.max(), 1000)
        Z_0 = event_data(self).Z.mean(axis=0)

        band = None
        if plot_bounds and hasattr(self, "_neg_ll"):
            band = self.cif_cb(x_plot, Z_0, alpha_ci=alpha_ci)
        plotting.observed_and_fitted(
            ax,
            (x, (d / r).cumsum()),
            (x_plot, self.cif(x_plot, Z_0)),
            band,
            observed_label="Observed MCF",
            fitted_label="Model, at the mean covariates",
            band_label=f"{(1 - alpha_ci) * 100:g}% confidence band",
        )
        label_axes(ax, self.unit, "Mean cumulative function")
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax

    def _parameter_names(self) -> list:
        # The base-rate (intensity) parameters lead ``_mle``, followed by the
        # covariate coefficients.
        return [*self._rate_names, *self._coefficient_names()]

    def _coefficient_names(self) -> "list[str]":
        """The coefficients' names (#614): their covariates' columns,
        else ``coef_0``, ``coef_1``, ..."""
        return coefficient_names(
            len(self.coeffs), self.feature_names, self._rate_names
        )

    def _parameter_bounds(self) -> list:
        # The base-rate bounds come from the intensity model (PI-HPP stores
        # them on the fitted model directly; PI-NHPP's live on ``dist``); the
        # covariate coefficients are unbounded.
        dist_bounds = getattr(self, "bounds", None) or self.dist.bounds
        return [*dist_bounds, *[(None, None)] * len(self.coeffs)]

    def _unit_covariates(self, Z: ArrayLike) -> np.ndarray:
        """
        Validate ``Z`` as the covariate vector of one unit, for the
        simulation entry points and :meth:`mcf`.

        ``Z`` describes one unit's covariate history, so a missing value
        raises (the package's missing-value rule, in the Conventions page)
        rather than being simulated: a NaN intensity ran every sequence to
        ``max_events`` and then failed on the NaN event times. A covariate
        schedule is refused: simulation is at one fixed covariate vector.
        """
        refuse_schedule(Z, "this method")
        try:
            Z_arr = np.atleast_1d(
                np.asarray(
                    named_covariates(Z, self.feature_names), dtype=float
                )
            )
        except (TypeError, ValueError):
            raise ValueError(
                "Z must be one unit's covariate vector of numbers; got "
                "{!r}".format(Z)
            ) from None
        n_coeffs = np.size(self.coeffs)
        # One row (1, p) is the same unit's vector as (p,).
        if Z_arr.ndim > 1 and Z_arr.shape[0] == 1:
            Z_arr = Z_arr.reshape(-1)
        if Z_arr.ndim > 1 or Z_arr.size != n_coeffs:
            raise ValueError(
                "Z must be one unit's covariate vector with {} value(s), "
                "one per coefficient; got shape {}".format(
                    n_coeffs, np.shape(Z_arr)
                )
            )
        if np.isnan(Z_arr).any():
            raise ValueError(
                "Z has a missing (NaN) value; it is one unit's covariate "
                "vector, so every value is needed to simulate its events."
            )
        center = getattr(self, "center", None)
        if center is not None:
            return Z_arr - center
        return Z_arr

    def _cif_args(self) -> tuple:
        # The shared inverse-CIF sampler threads these into cif/inv_cif; the
        # covariate vector for the run is stashed on ``_sim_Z`` by the public
        # simulation entry points below. (CoxLewis post-processing is handled
        # by the shared mixin.)
        return (self._sim_Z,)

    # Extends the mixin signature with the covariate vector ``Z``
    # -- a known signature divergence in the simulation API.
    def count_terminated_simulation(  # type: ignore[override]
        self,
        events: int,
        Z: ArrayLike,
        items: int = 1,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Simulate count-terminated recurrence data based on the fitted model.

        Parameters
        ----------

        events: int
            Each sequence is simulated to its ``events + 1``-th event, and
            the returned MCF is kept only where it is below ``events``.
        Z: array_like
            Covariate vector applied to every simulated sequence. A missing
            (NaN) value raises a ``ValueError``.
        items: int, optional
            Number of items (or sequences) to simulate. Default is 1.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible simulation.

        Returns
        -------

        NonParametricCounting
            An NonParametricCounting model built from the simulated data.
        """
        self._sim_Z = self._unit_covariates(Z)
        return super().count_terminated_simulation(
            events, items=items, random_state=random_state
        )

    # Extends the mixin signature with the covariate vector ``Z``
    # -- a known signature divergence in the simulation API.
    def time_terminated_simulation(  # type: ignore[override]
        self,
        T: float,
        Z: ArrayLike,
        items: int = 1,
        tol: "float | None" = None,
        max_events: int = 10_000,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Simulate time-terminated recurrence data based on the fitted model.

        Parameters
        ----------

        T: float
            Time termination value.
        Z: array_like
            Covariate vector applied to every simulated sequence. A missing
            (NaN) value raises a ``ValueError``.
        items: int, optional
            Number of items (or sequences) to simulate. Default is 1.
        tol: float, optional
            End a sequence at its first interarrival time below this value,
            in the model's time unit. By default a sequence is ended early
            only where its events pile up towards a time below T (a possible
            asymptote): where 50 of them in a row have not moved the time at
            all in double precision.
        max_events: int, optional
            Hard per-sequence event cap that guarantees termination.
            Default is 10000.
        random_state: int or numpy.random.Generator, optional
            Seed for a reproducible simulation.

        Returns
        -------

        NonParametricCounting
            An NonParametricCounting model built from the simulated data.

        Warnings
        --------

        A sequence is ended early at its last event, which is kept as an
        observed event (no censoring row at ``T``), if its events pile up
        (or an interarrival time falls below ``tol``, where one is given) or
        it reaches ``max_events`` before T. A warning is raised in either
        case.
        """
        self._sim_Z = self._unit_covariates(Z)
        return super().time_terminated_simulation(
            T,
            items=items,
            tol=tol,
            max_events=max_events,
            random_state=random_state,
        )

    # Extends the mixin signature with the covariate vector ``Z``
    # -- a known signature divergence in the simulation API.
    def count_terminated_simulation_data(  # type: ignore[override]
        self,
        events: int,
        Z: ArrayLike,
        items: int = 1,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Simulate count-terminated recurrence data and return the raw events.
        Like :meth:`count_terminated_simulation` but yields the simulated
        data (a ``SurpyvalData`` with units ``i``) rather than the fitted
        MCF.
        """
        self._sim_Z = self._unit_covariates(Z)
        return super().count_terminated_simulation_data(
            events, items=items, random_state=random_state
        )

    # Extends the mixin signature with the covariate vector ``Z``
    # -- a known signature divergence in the simulation API.
    def time_terminated_simulation_data(  # type: ignore[override]
        self,
        T: float,
        Z: ArrayLike,
        items: int = 1,
        tol: "float | None" = None,
        max_events: int = 10_000,
        random_state: "int | None" = None,
    ) -> Any:
        """
        Simulate time-terminated recurrence data and return the raw events.
        Like :meth:`time_terminated_simulation` but yields the simulated
        data (a ``SurpyvalData`` with units ``i``) rather than the fitted
        MCF.
        """
        self._sim_Z = self._unit_covariates(Z)
        return super().time_terminated_simulation_data(
            T,
            items=items,
            tol=tol,
            max_events=max_events,
            random_state=random_state,
        )

    # Extends the mixin signature with the covariate vector ``Z``
    # -- a known signature divergence in the simulation API.
    @keeps_query_shape
    def mcf(
        self,
        x: ArrayLike,
        Z: ArrayLike,
        items: "int | None" = None,
        random_state: "int | None" = None,
        *,
        method: "str | None" = None,
    ) -> Any:
        """
        The mean cumulative function (MCF): the expected number of events by
        ``x`` of a unit with covariates ``Z``.

        The events are a Poisson process, whose expected number is its
        cumulative intensity, so it is :meth:`cif` at ``Z``, with nothing
        simulated. Giving ``items`` or ``random_state`` asks for an average
        over simulated histories instead, a check on the simulation.

        Parameters
        ----------

        x : array_like
            Times at which to evaluate the MCF.
        Z : array_like
            One unit's covariate vector. A missing (NaN) value in it raises
            a ``ValueError``, as it does for the simulation methods.
        items : int, optional
            Number of histories to simulate, 10,000 if not given.
        random_state : int or numpy.random.Generator, optional
            Seed for a reproducible simulation.
        method : {"exact", "simulation"}, optional
            If not given, ``"exact"`` unless ``items`` or ``random_state``
            is given.

        Returns
        -------

        numpy.ndarray
            The MCF at each value of ``x``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.recurrent import CrowAMSAA, ProportionalIntensityNHPP
        >>> x = [9, 14, 18, 20, 7, 12, 16, 19, 20, 5, 9, 13, 16, 18, 20]
        >>> i = np.repeat([1, 2, 3], [4, 5, 6])
        >>> c = np.isin(np.arange(15), [3, 8, 14]).astype(int)
        >>> Z = (i == 3).astype(float).reshape(-1, 1)
        >>> model = ProportionalIntensityNHPP.fit(
        ...     x, Z, i=i, c=c, baseline=CrowAMSAA
        ... )
        >>> model.mcf([10, 20], [1.0]).round(4)
        array([1.2614, 5.    ])
        """
        Z_unit = self._unit_covariates(Z)
        simulating = items is not None or random_state is not None
        if method is not None:
            check_option("method", method, ("exact", "simulation"))
            if method == "exact" and simulating:
                raise ValueError(
                    "method='exact' simulates nothing, so it takes no items "
                    "or random_state: leave them out, or use "
                    "method='simulation'."
                )
            simulating = method == "simulation"
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if x.size == 0:
            return np.empty(0)
        if not simulating:
            flat = x.ravel()
            return self.cif(flat, np.tile(Z_unit, (flat.size, 1))).reshape(
                x.shape
            )
        self._sim_Z = Z_unit
        np_model = self.time_terminated_simulation(
            float(x.max()),
            Z,
            items=SIMULATED_HISTORIES if items is None else items,
            random_state=random_state,
        )
        return np_model.mcf(x)
