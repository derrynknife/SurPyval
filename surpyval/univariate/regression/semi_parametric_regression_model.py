from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as onp
import numpy.typing as npt
from scipy.stats import norm

import surpyval.utils.boxed_numpy as np
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.univariate.information_criteria import InformationCriteriaMixin
from surpyval.utils import is_missing_event
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.data_summary import data_summary
from surpyval.utils.linalg import standard_errors_of
from surpyval.utils.no_maximum import (
    maximum_entry,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.record_predict import PredictsRecordsMixin
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
)
from surpyval.utils.validation import (
    canonical_bound_method,
    check_alpha_ci,
    check_bound_method,
    no_covariance_error,
    refuse_unused_bootstrap_options,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.ways_out import names_its_missing_bounds

from ._concordance import ConcordanceMixin
from ._fit_skeleton import draws_by_row
from ._partial_effects import PartialEffectsMixin
from ._penalised import PenalisedModelMixin
from ._prediction import (
    ConditionalSurvivalMixin,
    paired_probabilities,
    step_draws,
    step_quantiles,
    unique_rows,
)
from ._ran_off import at_its_limit, rows_that_stay
from ._step_mean import StepRestrictedMeanMixin
from ._summary import (
    coefficient_names,
    coefficient_repr,
    coefficient_table,
    firth_table,
)
from .life_at import AtCovariatesMixin, LifeAtCovariates
from .regression_data import (
    LinearPredictorMixin,
    restore_covariate_meta,
    serialise_covariate_meta,
)

if TYPE_CHECKING:
    import pandas as pd


def hazard_steps(
    bx: npt.ArrayLike, h0: npt.ArrayLike
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    The baseline times ``bx`` and hazard increments ``h0`` (one per time,
    on the last axis) that ``hf`` reads, with a zero increment appended at
    the next float after the last time. A time strictly after the last
    baseline time therefore reads 0, where ``Hf`` is flat: the fit adds no
    hazard where it has no data (#1623). At the last time itself it is
    still that time's increment, ``inf`` where the baseline survival falls
    to 0 there. A nan baseline (a missing stratum) stays nan.
    """
    bx = onp.asarray(bx, dtype=float)
    h0 = onp.asarray(h0, dtype=float)
    last = h0[..., -1:]
    after = onp.where(onp.isnan(last), onp.nan, 0.0)
    return onp.append(bx, onp.nextafter(bx[-1:], onp.inf)), onp.concatenate(
        [h0, after], axis=-1
    )


@names_its_missing_bounds
class SemiParametricRegressionModel(
    AtCovariatesMixin,
    StepRestrictedMeanMixin,
    PenalisedModelMixin,
    ConditionalSurvivalMixin,
    PartialEffectsMixin,
    InformationCriteriaMixin,
    LinearPredictorMixin,
    ConcordanceMixin,
    DiagnoseMixin,
    SerialisableMixin,
    PredictsRecordsMixin,
):
    """
    The fitted Cox proportional hazards model returned by ``CoxPH.fit``,
    ``fit_from_df``, ``fit_tvc`` and ``fit_tvc_timeline``.

    ``params`` (also ``beta``) are the coefficients, ``p_values`` their
    Wald p-values, and ``x``, ``h0``, ``H0`` the baseline hazard
    increments (Breslow's estimator, with Efron's tie correction after an
    Efron fit) and cumulative hazard at the distinct observed times (the
    increment is 0 at a censoring time). The baseline is that of a unit
    at ``center``: ``Z = 0`` by default (zeros), or the covariate means
    for a fit with ``center=True``; ``phi(Z)``, the hazard multiplier, is
    relative to it, :math:`e^{\\beta' (Z - \\text{center})}`. ``r`` is
    each time's risk-set weight, the sum of ``n e^{beta'(Z - center)}``
    over the units at risk, and ``d`` its deaths (Breslow's increment is
    ``d / r``). Far along a coefficient that runs off, ``r`` is beyond
    floating point and is ``inf`` (or ``0``); the increments are computed
    from its log, so they are right there (#777). The
    survival functions take
    the covariates as a second argument, ``sf(x, Z)`` (and a ``stratum``
    for a stratified fit); ``sf_tvc`` / ``Hf_tvc`` follow a time-varying
    covariate path. The model also provides residuals, the
    proportional-hazards test (in ``diagnose()``), cluster-robust standard
    errors and serialisation.

    Examples
    --------
    Fitted to the Rossi recidivism data, where ``arrest`` is 1 for an
    arrest (so ``c = 1 - arrest``); ``exp(params)`` are the hazard ratios:

    >>> import numpy as np
    >>> from surpyval import CoxPH
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> x, c = df["week"].values, 1 - df["arrest"].values
    >>> Z = df[["fin", "age", "prio"]].values
    >>> model = CoxPH.fit(x, Z, c=c)
    >>> np.exp(model.params).round(4)
    array([0.7068, 0.9351, 1.1017])

    The chance of no arrest in the first year, without and with
    financial aid, for a 25-year-old with three prior convictions:

    >>> model.sf([52], [0, 25, 3]).round(4)
    array([0.7246])
    >>> model.sf([52], [1, 25, 3]).round(4)
    array([0.7963])
    """

    _optimises = "partial likelihood"

    # Covariate metadata populated when the model is fit from a pandas
    # DataFrame via ``CoxPH.fit_from_df``.
    feature_names: list[str] | None = None
    formula: str | None = None
    _model_spec: Any = None
    #: Covariates of the wrong width are refused by name (#657).
    _CHECKS_WIDTH = True
    #: True when fitted from time-varying-covariate (start-stop) data via
    #: ``CoxPH.fit_tvc``; enables :meth:`predict_tvc`.
    is_tvc: bool = False
    #: True when fitted with ``strata=...`` (a separate baseline hazard per
    #: stratum, shared coefficients). Prediction then requires a ``stratum``.
    is_stratified: bool = False
    #: For a stratified fit, the list of stratum labels.
    strata_labels: Any = None
    #: For a stratified fit, ``{label: {"x", "r", "d", "h0", "H0"}}``.
    strata_baselines: Any = None
    #: The covariate values the baseline is at: zeros (``Z = 0``) by
    #: default, the ``n``-weighted column means of the fitted rows for a
    #: fit with ``center=True`` (#459, #463). The fit centres on the means
    #: either way. ``None`` (a model built by hand) is read as zeros.
    center: npt.NDArray | None = None
    #: The covariate means the fit centred on, which the residuals and
    #: diagnostics centre on too; not saved (they need the fitted data).
    _fit_center: npt.NDArray | None = None
    #: The ``tol`` a Cox fit was made with, which its bootstrap refits
    #: keep (#1745); the default for a model saved before it was kept.
    _fit_tol: float = 1e-10
    #: What the fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``): ``"verified"`` (proven),
    #: ``"not proven"`` (a zero score and a positive-definite
    #: information), ``"unverified"`` or ``"no finite maximum"`` (a
    #: monotone partial likelihood), the last two as the fit's warnings
    #: say; ``"unknown"`` for a model restored from a dict saved
    #: without it.
    maximum: str = "unknown"
    #: The most the log-likelihood can be below its maximum, over every
    #: parameter value, where that is proven (at most 1e-6, or 1e-6 times
    #: the mean weight for a fit with weights, whose ``neg_ll()`` has them
    #: as given); ``None`` where it is not.
    maximum_gap: "float | None" = None
    #: For a fit by ``CoxPH.fit_firth``, its intervals, tests and
    #: penalised log-likelihoods (a ``FirthResult``, in
    #: ``proportional_hazards.cox_firth``); ``None`` otherwise.
    firth: Any = None

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``, entry by entry: each covariate's
        column (a formula, ``fit_from_df`` or a DataFrame ``Z``), else
        ``coef_0``, ``coef_1``, ... (#614), as in the parametric
        regression models."""
        return coefficient_names(self, len(self.params))

    #: How the coefficients were estimated: Cox's partial likelihood.
    #: (``CoxPH``'s full-likelihood route returns a ``CoxNPMLEModel``,
    #: whose ``estimator`` is ``"NPMLE"``.)
    estimator: str = "partial likelihood"
    # Attributes populated by the fitter (``CoxPH.fit`` / ``fit_from_df``).
    params: npt.NDArray
    beta: npt.NDArray
    x: npt.NDArray
    r: npt.NDArray
    d: npt.NDArray
    tl: Any
    h0: npt.NDArray
    H0: npt.NDArray
    p_values: npt.NDArray
    #: The coefficients' covariance, ``covariance()``: the inverse of the
    #: observed information (#613; ``None`` for a model saved before it
    #: was stored).
    _covariance: npt.NDArray | None = None
    #: The coefficients' standard errors, ``standard_errors()`` (``None``
    #: for a model saved before they were stored).
    _se: npt.NDArray | None = None
    #: The fit's score/Hessian closure, ``jac(beta) -> (score,
    #: information)``, and the negative partial log-likelihood as a
    #: function of the coefficients, ``neg_ll_of(beta)`` (``None`` for a
    #: model restored from a dict); its value at the fit is ``neg_ll()``.
    jac: Callable
    hess: Callable
    res: Any
    neg_ll_of: Callable | None = None
    #: Whether the model was fitted with weights ``w``: its covariance is
    #: the robust (Lin-Wei) one, and the information criteria, the
    #: residuals and the proportional-hazards test (diagnose()) refuse.
    weighted: bool = False
    #: The effective sample size of the weights of a weighted fit.
    effective_n: float | None = None
    #: The weighted partial likelihood of a weighted fit
    #: (``proportional_hazards._weighted_cox.WeightedCox``).
    _weighted_cox: Any = None
    #: The columns of ``Z`` a weighted fit estimated (the others aliased).
    _weighted_kept: npt.NDArray | None = None
    #: The cluster of each row of a weighted fit's likelihood (a weighted
    #: time-varying fit's subjects), the default of robust_covariance().
    _weighted_cluster: npt.NDArray | None = None
    #: Each row's influence on the coefficients, for one unit of it and times
    #: its weight; not saved.
    _weighted_dfbeta: npt.NDArray | None = None
    tie_method: str
    baseline_method: str
    #: Per-observation training data (``x``/``c``/``n``/``Z``/``tl``) retained
    #: by ``CoxPH.fit`` for residuals and the proportional-hazards test.
    _fit_data: dict
    #: The printout's "Data" line of a model restored by ``from_dict``
    #: (#508), which does not hold its data.
    _data_summary: str | None = None
    #: For a TVC (start-stop) fit: subject id per *internal* (sorted) row,
    #: and the permutation from the caller's row order to the internal order
    #: (#259 — used to align user-supplied cluster labels).
    tvc_subject_ids: npt.NDArray | None = None
    tvc_row_order: npt.NDArray | None = None
    #: The running sums of the variance of the predicted cumulative
    #: hazard, by stratum, kept by :meth:`cb` once computed.
    _curve_cache: dict | None = None

    #: The model (``"Cox"``) and ``"Semi-Parametric"``, which the
    #: printout shows and ``to_dict`` stores.
    kind: str
    parameterization: str

    _ALIASED_WHY = (
        "a constant column, one constant within each stratum, or a linear "
        "combination of the others"
    )

    def __init__(self, kind: str, parameterization: str) -> None:
        self.kind = kind
        self.parameterization = parameterization

    # -- plot_partial_effects (PartialEffectsMixin) ------------------------

    #: The Breslow baseline is a step function, drawn as steps.
    _PARTIAL_EFFECTS_STEP = True

    def _partial_effects_refusal(self) -> str | None:
        if self.is_stratified:
            return (
                "A stratified Cox model has a baseline per stratum, and "
                "plot_partial_effects does not take a stratum: draw each "
                "stratum's curves with sf(x, Z, stratum=...)."
            )
        return None

    def _partial_effects_width(self) -> int:
        return int(np.size(self.params))

    def _covariate_width(self) -> int:
        """The number of covariates a prediction takes, one per column of
        ``Z`` (a time-varying-coefficient fit has more coefficients)."""
        return int(np.asarray(self.beta).shape[0])

    def _partial_effects_rows(
        self,
    ) -> tuple[npt.NDArray, npt.NDArray] | str:
        data = getattr(self, "_fit_data", None)
        if not data:
            return "the model does not hold the data it was fitted to"
        return (
            onp.asarray(data["Z"], dtype=float),
            onp.asarray(data["n"], dtype=float),
        )

    def _partial_effects_times(self) -> npt.NDArray | None:
        data = getattr(self, "_fit_data", None)
        fitted = [] if not data else [onp.ravel(data["x"])]
        return onp.concatenate([onp.ravel(self.x)] + fitted)

    # -- model comparison (#604) -------------------------------------------

    def neg_ll(self) -> float:
        """The negative partial log-likelihood at the fitted coefficients:
        a number, as every model's ``neg_ll()`` is (#604), so that
        :meth:`aic`, :meth:`bic` and :meth:`aic_c`, and ``log_likelihood``
        (its negative, R's ``logLik(fit)``), compare Cox models with each
        other. The partial likelihood is not the likelihood of the data,
        so these do not compare a Cox model with a parametric one.

        As a function of the coefficients it is ``neg_ll_of(beta)``
        (``neg_ll(beta)`` before v0.23).

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "age", "prio"]].values, c=c)
        >>> round(model.log_likelihood, 3), round(model.aic(), 3)
        (-660.857, 1327.714)
        """
        if getattr(self, "_neg_ll", None) is None:
            raise ValueError("Must have been fit with data")
        return float(self._neg_ll)

    def likelihood_ratio_test(self) -> dict:
        """
        The global likelihood-ratio test of the model: do the covariates,
        taken together, explain anything? It compares the fit with the
        model in which every coefficient is 0 (no covariate has an
        effect): twice the gain in the log partial likelihood is
        chi-squared on as many degrees of freedom as there are estimated
        coefficients when none has an effect. It is the "Likelihood ratio
        test" line of R's ``summary(coxph)``. A stratified fit is
        compared with the stratified model without covariates, and a
        time-varying-covariate fit with the same start-stop rows.

        Returns
        -------
        dict
            ``{"statistic", "df", "p_value", "log_likelihood",
            "log_likelihood_null"}``.

        Raises
        ------
        ValueError
            For a model restored with ``from_dict`` (it does not carry the
            data), or one with no estimated coefficient. For a fit with
            weights ``w`` (a ``WeightedRefusal``): the ratio of a weighted
            partial pseudo-likelihood is not chi-squared, and changes with
            the scale of the weights; use the Wald tests of
            :meth:`summary`, on the robust covariance.

        Examples
        --------
        The Rossi recidivism data, with all seven covariates (R's
        ``coxph`` gives 33.27 on 7 df, p = 2.4e-05):

        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> Z = df[["fin", "age", "race", "wexp", "mar", "paro", "prio"]]
        >>> model = CoxPH.fit(df["week"], Z.values, c=1 - df["arrest"])
        >>> res = model.likelihood_ratio_test()
        >>> round(res["statistic"], 2), res["df"], round(res["p_value"], 7)
        (33.27, 7, 2.36e-05)
        """
        from ._global_test import cox_likelihood_ratio_test

        return cox_likelihood_ratio_test(self)

    def _refuse_ic(self, name: str) -> None:
        # Firth's fit has no criteria (decided 5 Nov 2026): its estimate
        # maximises the penalised likelihood, which does not compare
        # models; the weighted refusal is the mixin's.
        if self.firth is not None:
            from .proportional_hazards.cox_firth import (
                refuse_firth_information_criterion,
            )

            raise refuse_firth_information_criterion(name)
        super()._refuse_ic(name)

    def _ic_k(self) -> float:
        # A penalised fit counts its effective number of parameters.
        penalised_k = self._penalised_ic_k()
        if penalised_k is not None:
            return penalised_k
        # The estimated coefficients: an aliased one (nan) is not, as R's
        # logLik(coxph) counts sum(!is.na(coef)).
        return int(onp.isfinite(onp.asarray(self.params, float)).sum())

    def _ic_sample_size_from_data(self) -> float:
        # A model restored from a dict saved without "ic_n": the events,
        # which the baseline counts at each time (R's ``nevent``).
        return float(onp.sum(self.d))

    def phi(self, Z: npt.ArrayLike | pd.DataFrame) -> npt.NDArray:
        """
        The hazard multiplier :math:`e^{\\beta' (Z - \\text{center})}` for
        covariates ``Z``: the hazard ratio of ``Z`` against a unit at
        ``center``, whose hazard the baseline ``h0`` is -- :math:`e^{\\beta'
        Z}`, against ``Z = 0``, by default, and against the covariate means
        for a fit with ``center=True`` (R's ``predict(fit, type =
        "risk")``). ``Z`` is a single row, one row per prediction, a
        DataFrame for a model fitted with ``fit_from_df``, or a scalar for a
        one-covariate model (as the parametric families accept; it used to
        fail in the matrix product). The ratio of two multipliers is the
        hazard ratio of the two rows. On covariates far from ``center`` the
        multiplier can overflow to ``inf`` (the predictions do not: they
        combine it with the baseline on the log scale).
        """
        with np.errstate(over="ignore"):
            return np.exp(self._log_phi(Z))

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        if getattr(self, "is_stratified", False):
            raise ValueError(
                "concordance is not available for a stratified Cox model: "
                "its strata have separate baselines, so risk scores rank "
                "subjects only within a stratum. Score each stratum's rows "
                "with surpyval.metrics.concordance_index."
            )
        Z_arr = np.asarray(self._prepare_Z(Z), dtype=float)
        return self._log_risk(Z_arr.reshape(x.size, -1))

    def _concordance_data(self) -> tuple | None:
        data = getattr(self, "_fit_data", None)
        if data is None or self.is_tvc:
            return None
        return data["x"], data["c"], data["n"], data["Z"]

    def concordance(
        self,
        x: npt.ArrayLike | None = None,
        c: npt.ArrayLike | None = None,
        Z: Any = None,
        tie_tol: float = 1e-8,
        ties: str = "therneau",
        strata: npt.ArrayLike | None = None,
        *,
        weighting: str = "harrell",
        tau: float | None = None,
        alpha_ci: float = 0.05,
        ci_method: str = "normal",
    ) -> Any:
        """Harrell's concordance index (C) of the model's risk scores,
        the linear predictor :math:`\beta'Z`; see
        :meth:`ConcordanceMixin.concordance
        <surpyval.univariate.regression._concordance.ConcordanceMixin.concordance>`
        for the arguments and the treatment of ties.

        For a stratified fit the pairs are formed within each stratum
        only, and pooled: C is the concordant pairs of every stratum over
        their usable pairs, as R's ``concordance`` of a stratified
        ``coxph`` gives it (each stratum has its own baseline, so a risk
        score ranks subjects only within its stratum). With no arguments
        it scores the data the model was fitted to; to score other data
        pass ``strata``, a stratum label per row, with ``x``, ``c`` and
        ``Z``. ``strata`` is for a stratified model only. Uno's weighting
        (``weighting="uno"``) and a horizon ``tau`` are for an unstratified
        model.

        Examples
        --------
        >>> import surpyval as sp
        >>> from surpyval.datasets import load_lung
        >>> lung = load_lung().dropna(subset=["ph.ecog"])
        >>> lung["censored"] = 1 - lung["status"]
        >>> model = sp.CoxPH.fit_from_df(
        ...     lung, x_col="time", c_col="censored",
        ...     Z_cols=["age", "ph.ecog"], strata_col="sex",
        ... )
        >>> round(model.concordance(), 4)
        0.6058
        """
        check_alpha_ci(alpha_ci)
        if not self.is_stratified:
            if strata is not None:
                raise ValueError(
                    "'strata' is for a stratified Cox model (fitted with "
                    "strata=); this model has one baseline, so leave "
                    "'strata' out."
                )
            return super().concordance(
                x,
                c,
                Z,
                tie_tol,
                ties,
                weighting=weighting,
                tau=tau,
                alpha_ci=alpha_ci,
                ci_method=ci_method,
            )
        if (
            weighting != "harrell"
            or tau is not None
            or alpha_ci != 0.05
            or ci_method != "normal"
        ):
            raise ValueError(self._STRATIFIED_ESTIMATE)
        return self._stratified_concordance(x, c, Z, tie_tol, ties, strata)

    _STRATIFIED_ESTIMATE = (
        "Uno's weighting, a horizon 'tau' and the standard error and "
        "interval of the concordance are not available for a stratified "
        "Cox model, whose concordance is a plain number: call "
        "concordance() with the defaults for its pooled Harrell's C, or "
        "score each stratum's rows with "
        "surpyval.metrics.concordance_index."
    )

    def _stratified_concordance(
        self,
        x: npt.ArrayLike | None,
        c: npt.ArrayLike | None,
        Z: Any,
        tie_tol: float,
        ties: str,
        strata: npt.ArrayLike | None,
    ) -> float:
        """The pooled within-stratum concordance (see :meth:`concordance`)."""
        from surpyval.metrics.concordance import concordance_counts

        given = [v is not None for v in (x, c, Z, strata)]
        if any(given) and not all(given):
            raise ValueError(
                "Pass x, c, Z and strata together to score new data with "
                "a stratified Cox model, or none of them to score the data "
                "it was fitted to."
            )
        if all(given):
            x_arr = onp.asarray(x, dtype=float).ravel()
            c_arr = onp.asarray(c).ravel()
            Z_arr = onp.asarray(self._prepare_Z(Z), dtype=float).reshape(
                x_arr.size, -1
            )
            labels = onp.asarray(strata, dtype=object).ravel()
            if labels.size != x_arr.size:
                raise ValueError(
                    "'strata' must have a label for each row: got {} "
                    "labels for {} rows".format(labels.size, x_arr.size)
                )
            unknown = [
                s for s in set(labels) if s not in self.strata_baselines
            ]
            if unknown:
                raise ValueError(
                    "unknown stratum {!r}; known strata are {}".format(
                        unknown[0], self.strata_labels
                    )
                )
            n_arr = onp.ones(x_arr.size)
            groups = [labels == s for s in self.strata_labels]
        else:
            data = getattr(self, "_fit_data", None)
            if data is None or self.is_tvc or "strata" not in data:
                raise ValueError(
                    "This stratified Cox model does not keep the data it "
                    "was fitted to (it was restored with from_dict, fitted "
                    "with time-varying covariates or penalised); pass x, "
                    "c, Z and strata to score data."
                )
            x_arr = onp.asarray(data["x"], dtype=float)
            c_arr = onp.asarray(data["c"])
            Z_arr = onp.asarray(data["Z"], dtype=float)
            n_arr = onp.asarray(data["n"], dtype=float)
            codes = onp.asarray(data["strata"])
            groups = [codes == k for k in range(len(self.strata_labels))]
        risk = onp.asarray(self._log_risk(Z_arr), dtype=float)
        if onp.isnan(risk).any():
            return float("nan")
        concordant = usable = 0.0
        for rows in groups:
            if not rows.any():
                continue
            take = onp.repeat(onp.flatnonzero(rows), n_arr[rows].astype(int))
            counts = concordance_counts(
                x_arr[take], c_arr[take], risk[take], tie_tol, ties
            )
            if counts is None:
                return float("nan")
            concordant += counts[0]
            usable += counts[1]
        if usable == 0:
            raise ValueError(
                "No usable pairs within any stratum: the concordance index "
                "needs, in some stratum, an event that is earlier than "
                "another subject's time, or at the time of a censored one."
            )
        return float(concordant / usable)

    def _data_repr(self) -> str:
        """The data the model was fitted to, in one line, for the printout
        (#508): units weighted by ``n``, by kind of censoring and left
        truncation. A restored model gives the line it was saved with."""
        data = getattr(self, "_fit_data", None)
        if not isinstance(data, dict) or "c" not in data:
            return getattr(self, "_data_summary", None) or ""
        ids = getattr(self, "tvc_subject_ids", None)
        if getattr(self, "is_tvc", False) and ids is not None:
            # Start-stop rows are intervals of a unit, not units.
            c = np.asarray(data["c"])
            n = np.asarray(data.get("n", np.ones(len(c))))
            k = int(np.sum(n[c == 0]))
            units = len(np.unique(np.asarray(ids)))
            return "{} unit{} in {} start-stop intervals: {} event{}".format(
                units,
                "" if units == 1 else "s",
                len(c),
                k,
                "" if k == 1 else "s",
            )
        tl = data.get("tl")
        x = data.get("x")
        if tl is None:
            return data_summary(data["c"], data.get("n"), x=x)
        # Times are non-negative, where an entry at 0 truncates nothing.
        return data_summary(data["c"], data.get("n"), tl=tl, lower=0.0, x=x)

    def __repr__(self) -> str:
        out = (
            "Semi-Parametric Regression SurPyval Model"
            + "\n========================================="
            + "\nType                : Proportional Hazards"
            + "\nKind                : {kind}"
            + "\nParameterization    : {parameterization}"
        ).format(kind=self.kind, parameterization=self.parameterization)
        data_line = self._data_repr()
        if data_line:
            out += "\nData                : " + data_line
        if np.any(self._center()):
            out += (
                "\nBaseline at         : the covariate means, Z = {}".format(
                    np.array2string(self._center(), separator=", ")
                )
            )

        tie_method = getattr(self, "tie_method", None)
        if tie_method is not None:
            out += f"\nTie method          : {tie_method}"
        out += self._penalty_printout()
        if self.firth is not None:
            out += "\nPenalty             : " + self.firth.line()
            out += "\nAIC and BIC         : " + self.firth.ic_line()
        if self.weighted:
            # A penalised fit has no covariance, robust or not
            out += (
                "\nWeights             : effective sample size "
                f"{self.effective_n:.4g}"
                + ("; robust covariance" if self.penalty is None else "")
            )
        kind = "Wald"
        alpha = 0.05
        if self.firth is not None:
            alpha = self.firth.alpha_ci
            if self.firth.profile:
                kind = "profile penalised-likelihood"
        out += (
            "\nCoefficients        : exp(coef) is the hazard ratio; "
            "{} {:g}% intervals\n".format(kind, 100 * (1 - alpha))
        )
        return (
            out + coefficient_repr(self.summary(alpha_ci=alpha), alpha) + "\n"
        )

    def summary(
        self,
        alpha_ci: float | None = None,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> pd.DataFrame:
        """
        The coefficient table, as R's ``summary(coxph)`` and lifelines'
        ``summary`` give it (#484): one row per covariate (named by
        ``feature_names`` for a model fitted with ``fit_from_df``), with the
        coefficient, the hazard ratio ``exp(coef)``, the standard error, a
        two-sided ``1 - alpha_ci`` Wald interval for both, the Wald
        statistic ``z`` and its two-sided p-value. An aliased coefficient
        (#476) is ``nan`` throughout. For a fit by ``CoxPH.fit_firth`` the
        intervals and ``p`` are its own (``model.firth``: by the profile
        penalised likelihood unless fitted with ``profile=False``), at the
        level it was fitted at; ``z`` stays Wald's.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05 (for a
            Firth fit, the level it was fitted at; another level raises a
            ``ValueError``: refit with that ``alpha_ci``).
        robust : bool, optional
            Use the cluster-robust (sandwich) standard errors of
            :meth:`robust_summary` instead of the model-based ones.
        cluster : array_like, optional
            With ``robust=True``, the cluster label of each row (as for
            :meth:`robust_covariance`).

        Returns
        -------
        pandas.DataFrame
            Columns ``coef``, ``exp(coef)``, ``se(coef)``, ``coef lower
            95%``, ``coef upper 95%``, ``exp(coef) lower 95%``, ``exp(coef)
            upper 95%``, ``z`` and ``p`` (the level follows ``alpha_ci``).

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]  # arrest is 1 for an arrest
        >>> model = CoxPH.fit_from_df(
        ...     df, x_col="week", c_col="censored", Z_cols=["fin", "age"]
        ... )
        >>> model.summary()[["coef", "exp(coef)", "se(coef)", "p"]].round(4)
                     coef  exp(coef)  se(coef)       p
        covariate
        fin       -0.3279     0.7204    0.1899  0.0841
        age       -0.0715     0.9310    0.0209  0.0006
        """
        firth = self.firth
        if alpha_ci is None:
            alpha_ci = 0.05 if firth is None else firth.alpha_ci
        check_alpha_ci(alpha_ci)
        beta = np.asarray(self.beta, dtype=float)
        names = coefficient_names(self, beta.size)
        if firth is not None and not robust:
            if not abs(alpha_ci - firth.alpha_ci) < 1e-12:
                raise ValueError(
                    "This Firth fit's intervals are at alpha_ci={:g}; the "
                    "profile penalised-likelihood bounds at another level "
                    "need a refit: CoxPH.fit(..., firth=True, "
                    "alpha_ci={:g})."
                    "".format(firth.alpha_ci, alpha_ci)
                )
            return firth_table(names, beta, self.standard_errors(), firth)
        if robust:
            se = np.asarray(self.robust_summary(cluster)["se"], dtype=float)
            return coefficient_table(names, beta, se, alpha_ci)
        se = self._se
        p_values = getattr(self, "p_values", None)
        if se is None and p_values is None:
            se = np.full(beta.shape, np.nan)
        elif se is None:
            # A model saved before the standard errors were: they follow
            # from the Wald p-values, |beta| / z.
            with np.errstate(divide="ignore", invalid="ignore"):
                z = norm.isf(np.asarray(p_values, dtype=float) / 2)
                se = np.abs(beta) / z
        return coefficient_table(names, beta, se, alpha_ci, p=p_values)

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise this fitted Cox model to a plain, JSON-serialisable dict.

        The Cox model is a proportional-hazards fit with a *nonparametric*
        baseline, so what is stored is the covariate coefficients ``beta`` and
        the fitted baseline step arrays (event times ``x`` and the baseline
        hazard ``h0`` / cumulative hazard ``H0``); the hazard multiplier
        ``phi(Z) = exp(beta'(Z - center))`` is rebuilt from ``beta`` on load,
        with the covariate means ``center`` for a fit with ``center=True``
        (stored only then, which makes the dict schema 2). Everything
        needed for ``hf``/``Hf``/``sf``/``ff``/``df`` (and, for a
        time-varying-covariate fit, ``predict_tvc``) round-trips exactly. The
        optimiser objects (the ``neg_ll_of`` closure, ``jac``, ``hess``,
        ``res``) are not stored; the fitted ``neg_ll()`` and the sample
        size of ``bic()`` (``"ic_n"``) are.

        A stratified fit stores each stratum's baseline under
        ``"strata"``, a list of ``{"label", "x", "r", "d", "h0", "H0"}`` in
        the order of ``strata_labels`` (a label as JSON keeps it: a numpy
        value as the plain value it holds). Such a dict is schema 4, which
        an older reader refuses rather than reading the first stratum's
        baseline as the model's. Its rows are not stored, so the restored
        model predicts but has no residuals or ``diagnose()``.

        See Also
        --------
        from_dict, to_json, from_json
        """
        out: dict[str, Any] = {
            "model": "SemiParametricRegressionModel",
            "kind": self.kind,
            "parameterization": self.parameterization,
            "beta": np.asarray(self.beta, dtype=float).tolist(),
            "params": np.asarray(self.params, dtype=float).tolist(),
            "x": np.asarray(self.x, dtype=float).tolist(),
            "r": np.asarray(self.r, dtype=float).tolist(),
            "d": np.asarray(self.d, dtype=float).tolist(),
            "h0": np.asarray(self.h0, dtype=float).tolist(),
            "H0": np.asarray(self.H0, dtype=float).tolist(),
            "tie_method": self.tie_method,
            "baseline_method": self.baseline_method,
            "is_tvc": bool(self.is_tvc),
        }
        if self.is_stratified:
            from surpyval.utils.data_json import label

            out["strata"] = [
                {
                    "label": label(s),
                    **{
                        key: np.asarray(
                            self.strata_baselines[s][key], dtype=float
                        ).tolist()
                        for key in ("x", "r", "d", "h0", "H0")
                    },
                }
                for s in self.strata_labels
            ]
        if np.any(self._center()):
            # A baseline at the covariate means (center=True, #459): stored,
            # which makes the dict schema 2, as a schema-1 reader would read
            # the baseline as at Z = 0.
            out["center"] = self._center().tolist()
        if getattr(self, "tl", None) is not None:
            tl = np.asarray(self.tl, dtype=float)
            # No delayed entry is stored as -inf. Omit the array when no
            # row has an entry time; otherwise stamp_schema writes each
            # -inf as null with a "non_finite" record, like every other
            # model's non-finite values.
            if np.isfinite(tl).any():
                out["tl"] = tl.tolist()
        if getattr(self, "p_values", None) is not None:
            out["p_values"] = np.asarray(self.p_values, dtype=float).tolist()
        if self._se is not None:
            out["se"] = np.asarray(self._se, dtype=float).tolist()
        if self._covariance is not None:
            # The key every model's dict stores it under (#605).
            out["covariance"] = np.asarray(
                self._covariance, dtype=float
            ).tolist()
        if getattr(self, "_neg_ll", None) is not None:
            # The key every model's dict stores it under (#605).
            out["_neg_ll"] = float(self._neg_ll)
        ic_n = self._ic_sample_size_or_none()
        if ic_n is not None:
            out["ic_n"] = ic_n
        out.update(maximum_entry(self.maximum, self.maximum_gap))
        out.update(self._penalty_entry())
        if self.firth is not None:
            # Read by a reader without it as the plain Cox model it is.
            out["firth"] = self.firth.to_dict()
        # The printout's "Data" line (#508), so the restored model prints
        # the same; the data themselves are not stored.
        if self._data_repr():
            out["data_summary"] = self._data_repr()
        if self.weighted:
            # Schema 4: a reader without weights would offer the
            # information criteria.
            out["weighted"] = True
            out["effective_n"] = self.effective_n
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> SemiParametricRegressionModel:
        """
        Rebuild a Cox model from a :meth:`to_dict` dictionary.

        See Also
        --------
        to_dict, to_json, from_json
        """
        require_model_tag(
            model_dict, "SemiParametricRegressionModel", "a Cox model"
        )
        out = cls(model_dict["kind"], model_dict["parameterization"])
        # Plain numpy: autograd's ``array`` inspects a list item by item
        # for its boxes, 90% of reading a Cox model of 1e5 rows.
        beta = onp.array(model_dict["beta"], dtype=float)
        out.beta = beta
        out.params = onp.array(model_dict["params"], dtype=float)
        # A dict without a "center" (the default fit, or one written
        # before #459) has its baseline at Z = 0.
        out.center = onp.array(
            model_dict.get("center", np.zeros(beta.shape[0])), dtype=float
        )
        out.x = onp.array(model_dict["x"], dtype=float)
        out.r = onp.array(model_dict["r"], dtype=float)
        out.d = onp.array(model_dict["d"], dtype=float)
        out.h0 = onp.array(model_dict["h0"], dtype=float)
        out.H0 = onp.array(model_dict["H0"], dtype=float)
        if model_dict.get("strata") is not None:
            from surpyval.utils.data_json import label_back

            out.is_stratified = True
            out.strata_labels = [
                label_back(e["label"]) for e in model_dict["strata"]
            ]
            out.strata_baselines = {
                label_back(e["label"]): {
                    key: onp.array(e[key], dtype=float)
                    for key in ("x", "r", "d", "h0", "H0")
                }
                for e in model_dict["strata"]
            }
        # phi is fully determined by beta and center (the ``phi`` method).
        out.tie_method = model_dict["tie_method"]
        out.baseline_method = model_dict["baseline_method"]
        out.is_tvc = bool(model_dict.get("is_tvc", False))
        out._data_summary = model_dict.get("data_summary")
        if model_dict.get("weighted") is True:
            out.weighted = True
            out.effective_n = model_dict.get("effective_n")
        # A bare null (no "non_finite" record) is how schema-1 dicts wrote
        # a row without delayed entry; it still reads as -inf.
        out.tl = (
            onp.array(
                [-np.inf if v is None else v for v in model_dict["tl"]],
                dtype=float,
            )
            if model_dict.get("tl") is not None
            else None
        )
        if "p_values" in model_dict:
            out.p_values = onp.array(model_dict["p_values"], dtype=float)
        if "se" in model_dict:
            out._se = onp.array(model_dict["se"], dtype=float)
        # A dict written before v0.23 has the standard errors only.
        if "covariance" in model_dict:
            out._covariance = onp.array(model_dict["covariance"], dtype=float)
        # "_neg_log_like" is the key of a dict written before v0.23.
        for key in ("_neg_ll", "_neg_log_like"):
            if key in model_dict:
                out._neg_ll = float(model_dict[key])
                break
        out._ic_n = cls._restored_ic_n(model_dict)
        out.maximum = restored_maximum(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out._restore_penalty(model_dict)
        if model_dict.get("firth") is not None:
            from .proportional_hazards.cox_firth import FirthResult

            out.firth = FirthResult.from_dict(model_dict["firth"])
        restore_covariate_meta(out, model_dict)
        return out

    def _missing_stratum(self, stratum: Any) -> bool:
        """Whether ``stratum`` is a missing label (``NaN`` or pandas
        ``NA``) for a stratified fit. ``None`` is not: it is the default
        and means no stratum was given."""
        return (
            self.is_stratified
            and stratum is not None
            and is_missing_event(stratum)
        )

    def _baseline_arrays(
        self, stratum: Any
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        """Baseline ``(x, h0, H0)`` arrays, selecting a stratum if needed."""
        if self.is_stratified:
            if self._missing_stratum(stratum):
                # A missing stratum label predicts nan, as a missing
                # covariate does; the first stratum's times only give the
                # output its shape.
                b = self.strata_baselines[self.strata_labels[0]]
                nan = np.full(np.shape(b["h0"]), np.nan)
                return b["x"], nan, nan
            if stratum is None:
                raise ValueError(
                    "this is a stratified Cox model; pass stratum=... to "
                    "select which stratum's baseline hazard to use "
                    "(one of {})".format(self.strata_labels)
                )
            if stratum not in self.strata_baselines:
                raise ValueError(
                    "unknown stratum {!r}; known strata are {}".format(
                        stratum, self.strata_labels
                    )
                )
            b = self.strata_baselines[stratum]
            return b["x"], b["h0"], b["H0"]
        if stratum is not None:
            raise ValueError(
                "'stratum' was given but this model is not stratified"
            )
        return self.x, self.h0, self.H0

    @staticmethod
    def _baseline_step(
        bx: npt.NDArray, values: npt.NDArray, x: npt.ArrayLike
    ) -> npt.NDArray:
        """
        The baseline step function ``values`` (jumping at the event times
        ``bx``) evaluated at ``x``, in the order ``x`` was given. Before the
        first event time nothing has happened yet, so the value is 0 (nan
        where ``values`` is all nan, for a missing stratum). A missing
        (``NaN``) time gives nan: ``searchsorted`` places it after every
        event time, which read it as the value at ``t = inf``.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        if not values.size:
            # (a resample in which no unit failed: it stays at 0)
            return np.where(np.isnan(x), np.nan, 0.0)
        idx = np.searchsorted(bx, x, side="right") - 1
        before = 0.0 * values[0]
        out = np.where(idx >= 0, values[np.maximum(idx, 0)], before)
        return np.where(np.isnan(x), np.nan, out)

    def _scaled_step(
        self,
        values: npt.NDArray,
        bx: npt.NDArray,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        grid: bool,
    ) -> npt.NDArray:
        """The baseline step function ``values`` at ``x`` times ``phi(Z)``:
        paired (row ``i`` of ``Z`` with ``x[i]``, or one of them single),
        or on the grid of every row by every time, ``(len(Z), len(x))``."""
        base = self._baseline_step(bx, values, x)
        if grid:
            rows = covariate_rows(self._prepare_Z(Z), self._covariate_width())
            log_risk = self._log_risk(rows)
            return self._times_risk(base[None, :], log_risk[:, None])
        log_risk = self._log_phi(Z)
        check_paired_rows(base.size, np.size(log_risk))
        return self._times_risk(base, log_risk)

    @keeps_query_shape
    def hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        Hazard at ``x`` for covariates ``Z``: the baseline hazard
        increment at the latest baseline time at or before ``x``, times
        ``phi(Z)``. It is a step size, not a smooth hazard rate; the
        baseline times ``self.x`` include the censoring times, where the
        increment is 0. Strictly after the last baseline time (of the
        stratum) it is 0: ``Hf`` is flat there, so the fit adds no hazard
        where it has no data, whether the last observation is a failure
        or a censoring (#1623). ``Z`` is one row (used for every ``x``)
        or one row per ``x``, paired in the order given.
        With ``grid=True`` every time is evaluated for every row of ``Z``
        (a survival curve per subject, lifelines'
        ``predict_survival_function``): the result has shape ``(len(Z),) +
        x.shape``, row ``i`` for row ``i`` of ``Z``, as a survival
        forest's. Without, rows and times of different counts (neither
        one) are refused (#488).
        """
        bx, bh0, _ = self._baseline_arrays(stratum)
        bx, bh0 = hazard_steps(bx, bh0)
        return self._scaled_step(bh0, bx, x, Z, grid)

    @keeps_query_shape
    def Hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        Cumulative hazard at ``x`` for covariates ``Z``: the baseline
        ``H0(x)`` (0 before the first event time) times
        ``phi(Z)``. ``Z`` is one row (used for every ``x``) or one row per
        ``x``, paired in the order given.
        With ``grid=True`` every time is evaluated for every row of ``Z``
        (a survival curve per subject, lifelines'
        ``predict_survival_function``): the result has shape ``(len(Z),) +
        x.shape``, row ``i`` for row ``i`` of ``Z``, as a survival
        forest's. Without, rows and times of different counts (neither
        one) are refused (#488).
        """
        bx, _, bH0 = self._baseline_arrays(stratum)
        return self._scaled_step(bH0, bx, x, Z, grid)

    @keeps_query_shape
    def sf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        Survival :math:`e^{-H_0(x) e^{\\beta' Z}}` at ``x`` for covariates
        ``Z`` (one row, or one row per ``x``); ``stratum`` selects the
        baseline of a stratified fit. A missing (``NaN``) time, covariate
        or stratum label gives ``nan`` in its place.
        With ``grid=True`` every time is evaluated for every row of ``Z``
        (a survival curve per subject, lifelines'
        ``predict_survival_function``): the result has shape ``(len(Z),) +
        x.shape``, row ``i`` for row ``i`` of ``Z``, as a survival
        forest's. Without, rows and times of different counts (neither
        one) are refused (#488).

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "age"]].values, c=c)
        >>> subjects = [[0, 20], [1, 20], [0, 40]]
        >>> model.sf([10, 30, 50], subjects, grid=True).round(3)
        array([[0.949, 0.8  , 0.641],
               [0.963, 0.851, 0.726],
               [0.987, 0.948, 0.899]])
        """
        return np.exp(-self.Hf(x, Z, stratum, grid=grid))

    @keeps_query_shape
    def ff(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        Failure probability ``1 - sf`` at ``x`` for covariates ``Z``;
        arguments as for :meth:`sf`.
        """
        return -np.expm1(-self.Hf(x, Z, stratum, grid=grid))

    @keeps_query_shape
    def df(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        ``hf * sf`` at ``x`` for covariates ``Z``: the probability mass at
        each baseline event time (the baseline is a step function);
        arguments as for :meth:`sf`. It is 0 where ``sf`` has underflowed
        to 0, also where the hazard step has overflowed to ``inf`` (a
        risk score far beyond the data's): the step is at most the
        cumulative hazard ``H``, and ``H e^{-H}`` tends to 0 (#714).
        """
        h = self.hf(x, Z, stratum, grid=grid)
        sf = self.sf(x, Z, stratum, grid=grid)
        gone = np.isposinf(h) & (sf == 0)
        if not np.any(gone):
            return h * sf
        with np.errstate(invalid="ignore"):
            return np.where(gone, 0.0, h * sf)

    @keeps_query_shape
    def qf(
        self,
        p: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        """
        The quantile function: the first baseline time at which the
        predicted failure probability ``ff(x, Z)`` reaches ``p`` (#662),
        ``nan`` where it never does -- the curve stops at the last
        observed time, above ``1 - p`` where the data end censored -- as
        the non-parametric estimates' ``qf`` gives it. The median life of
        a unit with covariates ``Z`` is ``qf(0.5, Z)`` (R's
        ``quantile(survfit(fit, newdata))``, lifelines'
        ``predict_median``), its B10 life ``qf(0.1, Z)``.

        ``Z`` is paired with ``p`` as :meth:`sf` pairs it with ``x``: one
        row for every ``p``, or one ``p`` for every row; ``grid=True``
        gives every ``p`` for every row, with shape ``(len(Z),) +
        p.shape``. ``stratum`` selects the baseline of a stratified fit.
        A predicted curve within ``1e-9`` of ``p`` counts as reaching it
        (round-off would otherwise put the quantile a step late), and
        ``qf(0, Z)`` is the first time the curve rises above 0. A
        probability outside [0, 1] gives ``nan``, with a warning, as every
        model's ``qf``.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "prio"]].values, c=c)
        >>> model.qf(0.1, [[0, 0], [1, 0], [0, 10]])
        array([25., 36., 12.])
        >>> model.ff([24.0, 25.0], [0, 0]).round(4)
        array([0.0942, 0.1003])

        Fewer than half are arrested within the year, so the median is
        not reached:

        >>> model.qf(0.5, [0, 0])
        np.float64(nan)
        """
        bx, _, _ = self._baseline_arrays(stratum)
        rows = covariate_rows(self._prepare_Z(Z), self._covariate_width())
        u, rows, shape = paired_probabilities(p, rows, grid)
        uniq, which = unique_rows(rows)
        F = np.atleast_2d(self.ff(bx, uniq, stratum, grid=True))
        out = step_quantiles(F[which], bx, u)
        return out if shape is None else out.reshape(shape)

    def _curve_ages(self, **given: Any) -> tuple[npt.NDArray, float]:
        ages = onp.asarray(self._baseline_arrays(**given)[0], dtype=float)
        return ages, float(ages[-1])

    def rmst(
        self,
        tau: float | None,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
    ) -> dict:
        """
        Restricted mean survival time up to ``tau`` of a unit with
        covariates ``Z`` (in ``stratum``, for a stratified fit): the
        expected time it lives within the first ``tau`` of its life, the
        area under its predicted survival curve :meth:`sf` up to ``tau``.

        The curve is a step function, so the area is a sum of rectangles,
        exact. The curve stops at the last observed time, and a ``tau``
        past it is refused where the curve is still above 0 there: the
        area beyond is not known (so the model has no mean life).

        There is no bound on it for this model. :meth:`cb` bounds the
        curve itself, and a parametric regression (``WeibullPH``) gives
        its ``rmst`` with an interval.

        Parameters
        ----------
        tau : scalar or None
            The horizon; ``None`` takes the last observed time (of the
            stratum).
        Z : array like or DataFrame
            One covariate row, or several (a result for each).
        stratum : object, optional
            The stratum of a stratified fit.

        Returns
        -------
        dict
            ``{"rmst", "tau"}``: a number for one row of ``Z``, an array
            (one entry per row) for several.

        Examples
        --------
        The weeks out of prison before an arrest, within the year:

        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "prio"]].values, c=c)
        >>> model.rmst(52, [[0, 0], [0, 10]])["rmst"].round(2)
        array([46.72, 38.96])
        """
        return self._rmst(tau, Z, stratum=stratum)

    def random(
        self,
        size: int,
        Z: npt.ArrayLike | pd.DataFrame,
        random_state: Any = None,
        *,
        stratum: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Draw ``size`` lifetimes for each covariate row of ``Z`` from the
        fitted model, by inverse transform on its step survival curve: a
        draw ``U`` of the survival is the first baseline event time at
        which the row's cumulative hazard ``H0(x) exp(beta'Z)`` reaches
        ``-log(U)``.

        The estimated curve stops at the last baseline time, where it is
        above 0 when the data end censored; a draw beyond it is ``inf``
        (the unit outlives the data), as often as ``sf`` at the last
        time says. Censor the draws at a time of your choosing to use
        them as data. ``stratum=`` selects the baseline of a stratified
        fit (a keyword, so the arguments line up with the other
        regressions' ``random(size, Z, random_state)``); a missing
        covariate or stratum label gives ``nan`` draws.
        ``random_state`` seeds the draw: ``None`` (the default) draws from
        numpy's global generator, so ``np.random.seed`` reproduces it; an
        int or a ``numpy.random.Generator`` gives a stream of its own.

        Returns the draws and a 2-D array of the covariate row each was
        drawn at, row by row, as the parametric regressions' ``random``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "prio"]].values, c=c)
        >>> draws, rows = model.random(5, [[0, 10]], random_state=1)
        >>> draws
        array([49.,  8., inf,  8., inf])

        About half of such men are not arrested within the year (week
        52, the last time observed), and about half of the draws are
        beyond it:

        >>> model.sf(52, [0, 10]).round(3)
        np.float64(0.475)
        >>> draws, _ = model.random(10000, [[0, 10]], random_state=1)
        >>> float(np.isinf(draws).mean())
        0.4715
        """
        bx, _, _ = self._baseline_arrays(stratum)
        rows = covariate_rows(self._prepare_Z(Z), self._covariate_width())

        def invert(U: npt.NDArray, row: npt.NDArray) -> npt.NDArray:
            H = np.atleast_2d(self.Hf(bx, row[None, :], stratum, grid=True))
            return step_draws(H[0], bx, U)

        return draws_by_row(size, rows, random_state, invert)

    def at(self, Z: Any, stratum: Any = None) -> LifeAtCovariates:
        """
        The life of a unit with the covariates ``Z`` (and, for a
        stratified fit, in ``stratum``), as a plain life model: its
        ``sf``, ``ff``, ``df``, ``hf``, ``Hf``, ``qf``, ``random``,
        ``rmst`` and ``cb`` take times (or probabilities) only, each this
        model's own at ``Z`` (``at(Z).sf(x)`` is ``sf(x, Z)``). The
        baseline is a step function that stops at the last observed time,
        so it has no ``mean``; use ``qf(0.5)`` or ``rmst(tau)``.

        Parameters
        ----------
        Z : array like or DataFrame
            One covariate row; several are refused (call it once per
            row).
        stratum : object, optional
            The stratum of a stratified fit.

        Returns
        -------
        LifeAtCovariates
            A view on this model at ``Z``.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "prio"]].values, c=c)
        >>> model.at([0, 10]).sf(52).round(3)
        np.float64(0.475)
        """
        return LifeAtCovariates(self, Z, stratum=stratum)

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """Which rows' curves, of a fit with no finite maximum, do not
        depend on the coefficients that ran off (``utils.wald_maximum``):
        those that agree in their columns with every unit that failed
        (``_ran_off`` has the argument). The fit marks those coefficients
        with a ``nan`` variance."""
        data = getattr(self, "_fit_data", None)
        if not isinstance(data, dict) or "tl" not in data:
            return False
        estimated = onp.isfinite(onp.atleast_1d(self.params))
        lost = onp.isnan(onp.diag(onp.atleast_2d(self.covariance())))
        columns = onp.flatnonzero(estimated & lost).tolist()
        if not at_its_limit(self, columns, data):
            return False
        if name == "param_cb":
            names = list(self.parameter_names)
            asked = given["name"]
            return asked in names and names.index(asked) not in columns
        rows = covariate_rows(self._prepare_Z(given["Z"]), self.params.size)
        return rows_that_stay(rows, columns, data["Z"], data["c"])

    @keeps_query_shape
    @wald_needs_a_maximum
    def cb(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Pointwise confidence bounds on the predicted survival ``sf``,
        failure probability ``ff`` or cumulative hazard ``Hf`` of a unit
        with covariates ``Z``: R's ``survfit(fit, newdata)`` bounds.

        The predicted curve is uncertain for two reasons: the baseline
        hazard is estimated from the deaths in the data, and so are the
        coefficients that move it to ``Z``. The standard error of the
        cumulative hazard :math:`\hat H(t \mid Z)` adds the two (Tsiatis
        1981; Link 1984):

        .. math::
            \widehat{\mathrm{Var}}\,\hat H(t \mid Z) = e^{2 \beta' (Z - c)}
            \Big[ \sum_{s \le t} \frac{dN(s)}{S_0(s)^2}
            + q(t)' V q(t) \Big], \quad
            q(t) = \sum_{s \le t} \big(Z - \bar Z(s)\big)\,
            d\hat H_0(s),

        :math:`S_0(s)` the sum of :math:`n\,w\,e^{\beta'(Z_i - c)}` over
        the units at risk at the event time :math:`s`, :math:`\bar Z(s)`
        the covariates' mean over them, weighted the same way,
        :math:`dN(s)` its (weighted) deaths and :math:`V` the
        coefficients' :meth:`covariance` (the robust one of a fit with
        weights ``w``). After an Efron fit each time's tied deaths are
        spread over the shrinking risk sets of Efron's approximation, as
        the baseline is. This is the ``std.err`` of R's ``survfit.coxph``,
        with which the bounds agree to rounding (at its ``conf.type``,
        ``bound_type`` here).

        A fit with weights ``w`` departs from R here. The formula above takes
        a weight for a count, so that R's bounds change with the scale of the
        weights. Its variance is instead the sum of the squares of the units'
        influences on the curve, on the baseline and the coefficients
        together, as their robust covariance is; those of a time-varying
        fit's rows are added within each subject first. Where one unit has
        more than half of the risk of all at risk, as at the last ages, its
        failure has the variance of its count. (Units of a great weight that
        fail at one time, while a light one survives, still have bounds that
        are too narrow. See :doc:`/Weighted Data`.)

        The bound is then a normal one on a scale set by ``bound_type``,
        R's ``conf.type``:

        - ``"log-log"`` (the default): on :math:`\log H`, :math:`H
          e^{\pm z\,\mathrm{se} / H}`, which keeps both bounds inside
          (0, 1). It is the default of the Kaplan-Meier and
          Nelson-Aalen bounds too (``bound_type="exp"`` until v0.30,
          refused since v0.31), so curves drawn together get bounds by
          the same rule;
        - ``"log"`` (R's default ``conf.type``, to match R's
          ``survfit`` printout): on :math:`\log S = -H`,
          :math:`S e^{\pm z\,\mathrm{se}}`, the upper bound at most 1;
        - ``"plain"``: on :math:`S` itself, :math:`S \pm z S\,
          \mathrm{se}`, cut to [0, 1] (``"normal"`` until v0.30,
          refused since v0.31).

        The bounds on ``ff`` are one minus those on ``sf``, and those on
        ``Hf`` are minus their logarithm. Before the first event time the
        curve is known (1) and both bounds are the estimate.

        ``method='bootstrap'`` gives the case bootstrap's percentile
        interval instead (Efron 1981; Efron and Tibshirani 1993, ch. 13;
        Davison and Hinkley 1997, sections 3.5, 5.3.1 and 7.3): the units
        (a row of count ``n`` is ``n`` units), each with its time,
        censoring, entry, covariates and stratum, are drawn with
        replacement ``n_boot`` times, the model is refitted to each
        resample as it was fitted (its ties, strata and ``tol``; a
        penalised fit with the same penalty, Firth's fit with Firth's
        penalty; a fit to time-varying covariates draws its subjects, each
        with all its (start, stop] rows, a subject drawn twice being two),
        and the
        bounds at each time are the ``alpha_ci / 2`` and ``1 - alpha_ci /
        2`` levels of the refits' ``on`` there, each the ``(n_boot + 1)
        p``-th smallest. A refit's value is missing, and left out of that
        time's interval, where it does not have one: the stratum has no
        unit in the resample; a coefficient the resample cannot estimate
        (its covariate does not vary there; counted, by coefficient, in one
        warning) where ``Z`` uses it (is not 0); a time past the
        refit's own last observed time (no unit is at risk there); or,
        with delayed entry, a time before the refit's earliest entry at
        which the model has units at risk (counted in one warning).
        Past the model's last time the bounds are those at it, as the
        curve holds its value. ``bound_type`` does not apply to it. A fit
        with weights refuses it (a case bootstrap of a survey-weighted fit
        needs the design, which the model does not have), as does a model
        restored by ``from_dict``.

        There is no likelihood-ratio bound: the baseline has no likelihood
        of its own to profile. The Wald bounds need the data the model
        was fitted to, so a model restored by ``from_dict`` refuses them
        (refit it), as does a penalised fit, which has no covariance.

        Parameters
        ----------
        x : array like or scalar
            The times.
        Z : array like or pandas.DataFrame
            The covariates: one row, used at every ``x``, or one row per
            ``x``, paired in the order given, as :meth:`sf` takes them.
        stratum : optional
            The stratum of a stratified fit, whose baseline the curve is
            on, as for :meth:`sf`.
        on : {'sf', 'ff', 'Hf'}, optional
            The function to bound (``'R'`` and ``'F'`` are aliases of
            ``'sf'`` and ``'ff'``). Default ``'sf'``. The baseline is a
            step function, so ``hf`` and ``df`` are its jumps and have no
            bounds here.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis. A
            one-sided bound puts all of ``alpha_ci`` on one side.
        bound_type : {'log-log', 'log', 'plain'}, optional
            The scale of the normal bound, as above. Default
            ``'log-log'``; ``'log'`` gives R's ``survfit`` bounds.
        method : ('wald', 'bootstrap'), optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000 if left out); refused with the Wald bound.
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``;
            refused with the Wald bound.

        Returns
        -------
        numpy array
            The bounds, with the shape of ``x`` (and a last axis of 2 for
            two-sided bounds).

        Examples
        --------
        The chance of no arrest in the first year, with 95% bounds, for a
        25-year-old with three prior convictions, without and with
        financial aid (on the log-log scale, the default):

        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "age", "prio"]].values, c=c)
        >>> model.cb(52, [0, 25, 3]).round(4)
        array([0.6575, 0.7807])
        >>> model.cb(52, [1, 25, 3]).round(4)
        array([0.736 , 0.8444])

        The log bounds, which R's ``survfit(fit, newdata)`` prints:

        >>> model.cb(52, [1, 25, 3], bound_type="log").round(4)
        array([0.7442, 0.8521])
        """
        from surpyval.utils.validation import check_option

        from .proportional_hazards._curve_variance import (
            cumulative_hazard_se,
            survival_bounds,
        )
        from .proportional_hazards._sampled_curves import warn_where_no_bounds

        check_option("on", on, ("sf", "R", "ff", "F", "Hf"))
        on = {"R": "sf", "F": "ff"}.get(on, on)
        check_option("bound", bound, ("two-sided", "lower", "upper"))
        from surpyval.univariate.nonparametric._scales import scale_name

        bound_type = scale_name(f"{type(self).__name__}.cb", bound_type)
        check_option("bound_type", bound_type, ("log", "log-log", "plain"))
        method = self._check_cb_method(method)
        check_alpha_ci(alpha_ci)
        if method == "bootstrap":
            return self._bootstrap_cb(
                x, Z, stratum, on, alpha_ci, bound, n_boot, random_state
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        # A missing stratum label predicts nan, as sf does: the bounds of
        # the first stratum's curve only give the output its shape.
        missing = self._missing_stratum(stratum)
        parts = self._curve_parts(
            self.strata_labels[0] if missing else stratum
        )
        covariance = self.covariance()

        t = onp.atleast_1d(onp.asarray(x, dtype=float)).ravel()
        rows = covariate_rows(self._prepare_Z(Z), onp.size(self.params))
        check_paired_rows(t.size, rows.shape[0], grid=False)
        H = onp.atleast_1d(onp.asarray(self.Hf(t, Z, stratum), dtype=float))
        log_risk = onp.atleast_1d(onp.asarray(self._log_risk(rows), float))
        size = max(t.size, log_risk.size)
        t = onp.broadcast_to(t, (size,))
        rows = onp.broadcast_to(rows, (size, rows.shape[1]))
        log_risk = onp.broadcast_to(log_risk, (size,))
        H = onp.broadcast_to(H, (size,))
        se = cumulative_hazard_se(
            parts, t, rows, log_risk, self._center(), covariance
        )
        if missing:
            se = onp.full(se.shape, onp.nan)
        warn_where_no_bounds(parts, t)

        if bound == "two-sided":
            z = norm.isf(alpha_ci / 2)
        else:
            z = norm.isf(alpha_ci)
        H_lo, H_hi = survival_bounds(H, se, z, bound_type)
        if bound != "two-sided":
            # sf falls as H rises: its lower bound is H's upper one
            upper_H = (bound == "upper") != (on == "sf")
            H_lo = H_hi = H_hi if upper_H else H_lo
        if on == "Hf":
            lo, hi = H_lo, H_hi
        elif on == "sf":
            lo, hi = onp.exp(-H_hi), onp.exp(-H_lo)
        else:
            lo, hi = -onp.expm1(-H_lo), -onp.expm1(-H_hi)
        if bound == "two-sided":
            return onp.stack([lo, hi], axis=-1)
        return lo

    @keeps_query_shape
    @wald_needs_a_maximum
    def quantile_cb(
        self,
        p: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        stratum: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        bound_type: str = "log-log",
        method: str = "wald",
        n_boot: int | None = None,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence bounds on the quantile :meth:`qf` of a unit with
        covariates ``Z``: at ``p=0.5``, those on its median life.

        ``method='wald'`` (the default) is Brookmeyer and Crowley's (1982)
        interval, by the predicted curve's own bounds: the times at which
        the pointwise bounds of :meth:`cb` on ``sf``, on the scale
        ``bound_type``, hold :math:`1 - p`. R's
        ``quantile(survfit(fit, newdata))`` gives the same (at its
        ``conf.type``). Each end is one of the event times, as the
        quantile is.

        ``method='bootstrap'`` is the percentile interval of the refits'
        own quantiles, the refits those of :meth:`cb`'s bootstrap. A refit
        whose curve does not come down to :math:`1 - p` has its quantile
        beyond its data, at ``inf``.

        An end that the data do not reach is ``nan``, with no warning, as
        for the Kaplan-Meier estimate: where the curve's upper bound is
        still above :math:`1 - p` at the last time, the interval is open
        there.

        Parameters
        ----------
        p : array like or scalar
            The probabilities, in [0, 1]; outside it the bounds are
            ``nan``, with a warning.
        Z : array like or pandas.DataFrame
            The covariates: one row, used at every ``p``, or one row per
            ``p``, paired in the order given, as :meth:`qf` takes them.
        stratum : optional
            The stratum of a stratified fit, whose baseline is used.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds put ``[lower, upper]`` on the last axis. A
            one-sided bound puts all of ``alpha_ci`` on one side.
        bound_type : {'log-log', 'log', 'plain'}, optional
            The scale of the curve's normal bound, as in :meth:`cb`.
        method : {'wald', 'bootstrap'}, optional
            The kind of bound, as above. There is no likelihood-ratio
            bound, as for :meth:`cb`.
        n_boot : int, optional
            The number of bootstrap resamples, with ``method='bootstrap'``
            (1000 if left out).
        random_state : int or numpy.random.Generator, optional
            The seed of the resampling, with ``method='bootstrap'``.

        Returns
        -------
        numpy array
            The bounds, one row per probability (a last axis of 2 for
            two-sided bounds).

        Examples
        --------
        The week by which a fifth are arrested, without and with financial
        aid. The data end at week 52, before the second's upper bound:

        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "age", "prio"]].values, c=c)
        >>> model.qf(0.2, [[0, 25, 3], [1, 25, 3]])
        array([40., 52.])
        >>> model.quantile_cb(0.2, [[0, 25, 3], [1, 25, 3]])
        array([[33., 49.],
               [42., nan]])
        """
        from surpyval._bootstrap import percentile_interval
        from surpyval.univariate.nonparametric._scales import scale_name
        from surpyval.utils.quantile_bounds import inverted_bounds
        from surpyval.utils.validation import check_option

        check_option("bound", bound, ("two-sided", "lower", "upper"))
        bound_type = scale_name(
            f"{type(self).__name__}.quantile_cb", bound_type
        )
        check_option("bound_type", bound_type, ("log", "log-log", "plain"))
        method = self._check_cb_method(method, "quantile_cb")
        check_alpha_ci(alpha_ci)
        rows = covariate_rows(self._prepare_Z(Z), self._covariate_width())
        u, rows, _ = paired_probabilities(p, rows)
        if method == "bootstrap":
            n_boot = 1000 if n_boot is None else n_boot
            draws = self._quantile_draws(
                u, rows, stratum, n_boot, random_state
            )
            # (an end at inf is the interval open there)
            out = percentile_interval(
                draws,
                alpha_ci,
                bound,
                nan_skip=True,
                instead="method='wald'",
                names=[f"p = {v:g}" for v in u],
            )
            out = onp.where(onp.isinf(out), onp.nan, out)
            missing = onp.isnan(u)
            return onp.where(
                missing[:, None] if bound == "two-sided" else missing,
                onp.nan,
                out,
            )
        refuse_unused_bootstrap_options(n_boot, random_state, method)
        times = self._baseline_arrays(stratum)[0]

        def sf_bound(k: int, side: str, level: float) -> npt.NDArray:
            return self.cb(
                times,
                uniq[k],
                stratum,
                alpha_ci=level,
                bound=side,
                bound_type=bound_type,
            )

        uniq, which = unique_rows(rows)
        return inverted_bounds(sf_bound, times, u, which, alpha_ci, bound)

    def _quantile_draws(
        self,
        u: npt.NDArray,
        rows: npt.NDArray,
        stratum: Any,
        n_boot: Any,
        random_state: Any,
    ) -> npt.NDArray:
        """The refits' quantiles at the probabilities ``u``, each paired
        with its row of ``rows``: one refit a row, ``inf`` where its curve
        does not reach ``u``, and ``nan`` where it has no curve there (its
        stratum has no unit, or it could not estimate a coefficient that
        the row uses)."""
        from surpyval._bootstrap import bootstrap_draws, check_n_boot

        from .proportional_hazards._cox_bootstrap import (
            cox_resampling,
            warn_unestimated,
        )

        n_boot = check_n_boot(n_boot)
        self._baseline_arrays(stratum)  # checks the stratum
        if self._missing_stratum(stratum):
            return onp.full((2, u.size), onp.nan)
        known = onp.isnan(onp.asarray(self.params, dtype=float))
        counts = onp.zeros(known.size, dtype=int)

        def value(fit: Any) -> npt.NDArray:
            lost = onp.isnan(onp.asarray(fit.params, dtype=float)) & ~known
            counts[lost] += 1
            if fit.is_stratified and stratum not in fit.strata_baselines:
                return onp.full(u.shape, onp.nan)
            out = onp.asarray(fit.qf(u, rows, stratum), dtype=float)
            out = onp.where(onp.isnan(out), onp.inf, out)
            return onp.where(onp.any(rows[:, lost] != 0, axis=1), onp.nan, out)

        fits = bootstrap_draws(
            cox_resampling(self), value, n_boot, random_state
        )
        fits.warn(
            likelihood=False,
            advice="the resamples that fail are left out; if many are, use "
            "method='wald'",
        )
        warn_unestimated(
            counts,
            fits.values.shape[0],
            list(getattr(self, "feature_names", None) or []),
        )
        return fits.values.reshape(len(fits.fits), u.size)

    @wald_needs_a_maximum
    def param_cb(
        self,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        r"""
        Confidence bound(s) on a coefficient, a log hazard ratio;
        ``exp`` of them are those on the hazard ratio.

        - ``"wald"`` (the default): the estimate and a normal quantile of
          its :meth:`standard_errors`, the interval of :meth:`summary`
          (after a fit with weights ``w``, from the robust ones).
        - ``"lr"``: the partial likelihood ratio (Cox 1972; Venzon and
          Moolgavkar 1988): the values :math:`b` at which
          :math:`2 [\ell(\hat\beta) - \max_{\beta_j = b} \ell(\beta)]`,
          the other coefficients refitted, is below the
          :math:`\chi^2_1` critical value. It needs no standard error, so
          it holds where the likelihood is lopsided (few events, a strong
          effect), and where the fit has no finite maximum: a coefficient
          that runs off to infinity, as where a group has no event, has a
          finite bound on one side and ``inf`` on the other. After Firth's
          fit it is the penalised likelihood ratio (Heinze and Schemper
          2001), as in :meth:`summary`.
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of the case bootstrap (Efron 1981; Efron and Tibshirani 1993,
          ch. 13 and 14), the units resampled and the model refitted as in
          :meth:`cb`. A coefficient that runs off in a resample is
          infinite there.

        A penalised fit has no bound, and a fit with weights only the Wald
        one. A model restored by ``from_dict`` has the Wald one alone: the
        others need its data.

        Parameters
        ----------
        name : str
            The coefficient, one of :attr:`parameter_names`.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            The kind of bound, as above. Default ``'wald'``.
        n_boot : int, optional
            The number of bootstrap refits. Default 1000.
        random_state : int or numpy.random.Generator, optional
            The seed of the bootstrap's resamples.

        Returns
        -------
        numpy array
            The bound(s): two for two-sided bounds, else one.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]  # arrest is 1 for an arrest
        >>> model = CoxPH.fit_from_df(
        ...     df, x_col="week", c_col="censored", Z_cols=["fin", "prio"]
        ... )
        >>> model.param_cb("prio").round(4)
        array([0.0517, 0.1565])
        >>> model.param_cb("prio", method="lr").round(4)
        array([0.049 , 0.1542])
        """
        from surpyval.utils.linalg import wald_bound_on_support
        from surpyval.utils.validation import (
            BOUNDS,
            check_option,
            warn_past_tested,
        )

        from ._aliasing import aliased_bound
        from .proportional_hazards._coefficient_bounds import (
            case_bootstrap,
            lr_bound,
            resampled_bound,
        )

        check_alpha_ci(alpha_ci)
        self._refuse_if_penalised()
        method = self._check_param_method(method)
        names = list(self.parameter_names)
        if name not in names:
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of {names}"
            )
        check_option("bound", bound, BOUNDS)
        warn_past_tested(alpha_ci, method)
        column = names.index(name)

        def check() -> None:
            if method == "wald":
                self.covariance()
            elif method != "lr":
                case_bootstrap(self).check(n_boot, random_state)

        aliased = aliased_bound(self, name, bound, check)
        if aliased is not None:
            return aliased
        if method == "lr":
            return lr_bound(self, name, alpha_ci, bound)
        if method != "wald":
            return resampled_bound(
                self, column, method, alpha_ci, bound, n_boot, random_state
            )
        return wald_bound_on_support(
            float(self.params[column]),
            float(self.standard_errors()[column]) ** 2,
            None,
            None,
            alpha_ci,
            bound,
            name=name,
        )

    def _parameter_bounds(self) -> list[tuple[None, None]]:
        """The support of each coefficient: unbounded."""
        return [(None, None)] * int(np.size(self.params))

    def _check_param_method(self, method: Any) -> str:
        """``param_cb``'s ``method``: those the fit has the data, and the
        likelihood, for."""
        from .proportional_hazards._cox_bootstrap import bootstrap_reason

        every = ("wald", "lr", "bootstrap", "bca")
        if self.weighted and canonical_bound_method(method, every) != "wald":
            from surpyval.utils.weights import refuse_weighted

            asked = canonical_bound_method(method, every)
            if asked in every:
                why = (
                    "a weighted partial likelihood is not one, and its "
                    "ratio has no chi-squared law"
                    if asked == "lr"
                    else "a weighted bootstrap of the Cox model is not built"
                )
                raise refuse_weighted(
                    f"param_cb(method={asked!r})",
                    why,
                    "Use method='wald' (the default), whose covariance is "
                    "the robust one.",
                )
        if self.weighted:
            return check_bound_method(self, "param_cb", method, ("wald",))
        reason = bootstrap_reason(self)
        if reason is None:
            return check_bound_method(self, "param_cb", method, every)
        why = (
            "it needs the data the model was fitted to, which a model "
            "restored by from_dict does not keep"
        )
        wald = "method='wald' (the default), or refit the model to its data"
        gone = why, wald
        return check_bound_method(
            self,
            "param_cb",
            method,
            ("wald",),
            lr=gone,
            bootstrap=gone,
            bca=gone,
        )

    def __getstate__(self) -> dict:
        # (the searches and refits kept for param_cb are made again)
        state = dict(self.__dict__)
        state.pop("_lr_search", None)
        state.pop("_refit_bounds", None)
        return state

    def _check_cb_method(self, method: Any, name: str = "cb") -> str:
        """The ``method`` of ``cb``, or of the bound ``name``: ``'wald'``,
        or ``'bootstrap'`` where the model can be refitted
        (:mod:`.proportional_hazards._cox_bootstrap`)."""
        from surpyval.utils.quantile_bounds import NO_BCA_QUANTILE

        from .proportional_hazards._cox_bootstrap import bootstrap_reason

        if self.weighted and (
            canonical_bound_method(method, ("wald", "bootstrap"))
            == "bootstrap"
        ):
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                f"{name}(method='bootstrap')",
                "a weighted bootstrap of the Cox model's curves is not "
                "built",
                "Use method='wald' (the default), whose covariance is the "
                "robust one.",
            )
        reason = bootstrap_reason(self)
        return check_bound_method(
            self,
            name,
            method,
            ("wald",) if reason else ("wald", "bootstrap"),
            lr="the baseline has no likelihood of its own to profile (the "
            "partial likelihood does not hold it)",
            bootstrap=reason,
            bca=(
                NO_BCA_QUANTILE
                if name == "quantile_cb" and reason is None
                else None
            ),
        )

    def _bootstrap_refit(self, resample: Any) -> Any:
        """The model refitted to one bootstrap ``resample`` of its rows
        (what ``cb(method='bootstrap')`` draws from)."""
        from .proportional_hazards._cox_bootstrap import cox_resampling

        return cox_resampling(self).refit(resample)

    def _bootstrap_cb(
        self,
        x: npt.ArrayLike,
        Z: Any,
        stratum: Any,
        on: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        units: npt.ArrayLike | None = None,
        eventless_missing: bool = False,
        alternative: str | None = "method='wald'",
    ) -> npt.NDArray:
        """``cb(method='bootstrap')``: the percentile interval of the
        refits' curve at each time (see :meth:`cb` and
        :mod:`.proportional_hazards._cox_bootstrap`); ``units`` codes each
        fitted row's cluster, drawn with every row it has. With
        ``eventless_missing``, a refit's stratum with no event is missing
        (a stratum its own fit would not have: a Wei-Lin-Weissfeld event
        number no item drawn reached). ``alternative`` is the bound that
        needs no refits which the caller offers, for the warnings about
        the refits and the refusal of a value more than half of them
        lack (``None``: a recurrent-event model with
        an aliased column, whose robust bound is refused)."""
        from surpyval._bootstrap import check_n_boot, percentile_interval

        from .proportional_hazards._cox_bootstrap import (
            WITHOUT_ALIASED,
            cox_resampling,
            curve_draws,
            first_entry,
            last_time,
            on_scale,
        )

        n_boot = check_n_boot(1000 if n_boot is None else n_boot)
        self._baseline_arrays(stratum)  # checks the stratum
        t = onp.atleast_1d(onp.asarray(x, dtype=float)).ravel()
        rows = covariate_rows(self._prepare_Z(Z), onp.size(self.params))
        check_paired_rows(t.size, rows.shape[0], grid=False)
        size = max(t.size, rows.shape[0])
        t = onp.broadcast_to(t, (size,))
        rows = onp.broadcast_to(rows, (size, rows.shape[1]))
        if self._missing_stratum(stratum):
            shape = (size, 2) if bound == "two-sided" else (size,)
            return onp.full(shape, onp.nan)
        # Past the model's last time the curve holds its value there.
        q = onp.minimum(t, last_time(self, stratum))

        def curve(fit: Any) -> Any:
            if fit.is_stratified and (
                stratum not in fit.strata_baselines
                or (
                    eventless_missing
                    and not onp.sum(fit.strata_baselines[stratum]["d"])
                )
            ):
                return onp.full(q.shape, onp.nan)
            return fit.Hf(q, rows, stratum)

        draws = curve_draws(
            cox_resampling(self, units),
            q,
            rows != 0,
            on,
            n_boot,
            random_state,
            curve,
            lambda fit: onp.isnan(onp.asarray(fit.params, dtype=float)),
            lambda fit: last_time(fit, stratum),
            list(getattr(self, "feature_names", None) or []),
            onp.isnan(onp.asarray(self.params, dtype=float)),
            lambda fit: first_entry(self if fit is None else fit, stratum),
            alternative,
        )
        estimate = on_scale(onp.asarray(self.Hf(q, rows, stratum)), on)
        return percentile_interval(
            draws,
            alpha_ci,
            bound,
            estimate,
            nan_skip=True,
            instead=alternative or WITHOUT_ALIASED,
            alternative=alternative,
            names=[f"time {v:g}" for v in t],
        )

    def _curve_parts(self, stratum: Any) -> dict:
        """The running sums of the variance of the predicted cumulative
        hazard in ``stratum`` (see
        ``proportional_hazards._curve_variance``, and ``_weighted_curve``
        for a fit with weights), computed from the fitted data once and
        kept."""
        return self._curve_parts_by(stratum, None)

    def _curve_parts_by(self, stratum: Any, cluster: Any) -> dict:
        """:meth:`_curve_parts`, for a fit with weights by the ``cluster``
        given (not kept), else by the fit's own."""
        from .proportional_hazards._curve_variance import curve_components
        from .proportional_hazards._weighted_curve import (
            weighted_curve_components,
        )

        self._refuse_if_penalised()
        data = getattr(self, "_fit_data", None)
        mean = getattr(self, "_fit_center", None)
        if not data or mean is None:
            raise ValueError(
                "The confidence bounds on a Cox model's predicted curve "
                "(cb) need the data it was fitted to, which a model "
                "restored by from_dict does not keep. Refit the model to "
                "its data for them."
            )
        # Checks the stratum, as the predictions do
        self._baseline_arrays(stratum)
        key = stratum if self.is_stratified else None
        cache = self.__dict__.get("_curve_cache")
        if cache is None:
            cache = self._curve_cache = {}
        if key in cache and cluster is None:
            return cache[key]
        take = slice(None)
        if self.is_stratified:
            code = list(self.strata_labels).index(stratum)
            take = onp.asarray(data["strata"]) == code
        tl = data.get("tl")
        w = data.get("w")
        rows = (
            onp.asarray(data["x"], float)[take],
            onp.asarray(data["c"])[take],
            onp.asarray(data["n"], float)[take],
            None if w is None else onp.asarray(w, float)[take],
            None if tl is None else onp.asarray(tl, float)[take],
            onp.asarray(data["Z"], float)[take],
            self._coef(),
            onp.asarray(mean, float),
            self._center(),
            str(self.tie_method).lower(),
        )
        if w is None:
            parts = curve_components(*rows)
        else:
            assert self._weighted_dfbeta is not None
            by = self._weighted_cluster if cluster is None else cluster
            parts = weighted_curve_components(*rows, self._weighted_dfbeta, by)
        if cluster is None:
            cache[key] = parts
        return parts

    def compute_residuals(self, kind: str = "martingale") -> npt.NDArray:
        """
        Residuals for a fitted Cox proportional-hazards model.

        ``kind`` is one of ``"schoenfeld"``, ``"scaled_schoenfeld"``,
        ``"martingale"``, ``"deviance"``, ``"score"`` or ``"dfbeta"``. See
        :func:`~surpyval.univariate.regression.proportional_hazards.
        diagnostics.compute_residuals` for the definitions and uses.
        """
        from .proportional_hazards.diagnostics import compute_residuals

        self._refuse_weighted("compute_residuals")
        return compute_residuals(self, kind)

    def _refuse_weighted(self, what: str) -> None:
        """Refuse ``what``, which takes the data as counted units, for a
        fit with weights ``w``."""
        if self.weighted:
            from surpyval.utils.weights import refuse_weighted

            raise refuse_weighted(
                what,
                "its residuals and tests treat the rows as counted units",
                "Use covariance(), the coefficients' robust covariance, or "
                "robust_covariance(cluster) for clustered units.",
            )

    #: Removed in v0.28 (deprecated in v0.26): :meth:`diagnose` runs the
    #: same test, its ``tables["proportional_hazards"]`` the same table.
    check_ph = RemovedName(
        "use 'diagnose()', whose tables['proportional_hazards'] is the "
        "same test",
        "0.28",
    )

    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The coefficients' covariance: the inverse of the observed
        information of the partial likelihood at the fit, R's
        ``vcov(coxph)`` (#613). An aliased coefficient's row and column
        are ``nan``. :meth:`robust_covariance` gives the sandwich.

        Raises a ``ValueError`` for a model saved before the covariance
        was stored, whose :meth:`standard_errors` are still available.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "age"]].values, c=c)
        >>> model.covariance().round(6)
        array([[ 0.036044, -0.000149],
               [-0.000149,  0.000436]])
        """
        self._refuse_if_penalised()
        if self._covariance is None:
            raise no_covariance_error(
                "it was saved before the covariance was stored; "
                "standard_errors() still gives the standard errors"
            )
        return self._covariance

    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """
        The coefficients' standard errors, the square roots of the diagonal
        of :meth:`covariance` in the order of ``params`` (``nan`` for an
        aliased coefficient), R's ``se(coef)``. They were the attribute
        ``se`` before v0.23.

        Examples
        --------
        >>> from surpyval import CoxPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> x, c = df["week"].values, 1 - df["arrest"].values
        >>> model = CoxPH.fit(x, df[["fin", "age"]].values, c=c)
        >>> model.standard_errors().round(4)
        array([0.1899, 0.0209])
        """
        self._refuse_if_penalised()
        if self._covariance is not None:
            return standard_errors_of(self._covariance)
        if self._se is not None:
            # A model saved before the covariance was stored
            return onp.asarray(self._se, dtype=float)
        return standard_errors_of(self.covariance())

    def robust_covariance(
        self, cluster: npt.ArrayLike | None = None
    ) -> npt.NDArray:
        """
        Cluster-robust ("sandwich") covariance of the coefficients.

        Pass ``cluster`` (one label per observation) for correlated /
        clustered data; ``None`` gives the ordinary robust variance. See
        :func:`~surpyval.univariate.regression.proportional_hazards.
        diagnostics.robust_covariance`.
        """
        self._refuse_if_penalised()
        lik = getattr(self, "_weighted_cox", None)
        if self.weighted and lik is not None:
            from .proportional_hazards._weighted_cox import (
                robust_covariance as weighted_robust,
            )

            beta = onp.asarray(self.params, dtype=float)
            p = beta.shape[0]
            kept = getattr(self, "_weighted_kept", None)
            kept = onp.arange(p) if kept is None else kept
            # An aliased coefficient (nan) is not estimated: the sandwich
            # is of the others, with nan rows and columns at it.
            sub = lik if kept.size == p else lik.columns(kept)
            if cluster is None:
                cluster = self._weighted_cluster
            out = onp.full((p, p), onp.nan)
            if kept.size:
                b = beta[kept]
                bread = onp.linalg.inv(sub.derivatives(b)[2])
                out[onp.ix_(kept, kept)] = weighted_robust(
                    sub, b, bread, cluster
                )
            return out
        if self.weighted:
            if cluster is None:
                return self.covariance()
            raise ValueError(
                "The cluster-robust covariance of a weighted Cox fit needs "
                "the data it was fitted to, which a restored model does "
                "not hold: refit it."
            )
        from .proportional_hazards.diagnostics import robust_covariance

        return robust_covariance(self, cluster)

    def robust_summary(self, cluster: npt.ArrayLike | None = None) -> dict:
        """
        Cluster-robust standard errors, z-scores and p-values for the
        coefficients. See :func:`~surpyval.univariate.regression.
        proportional_hazards.diagnostics.robust_summary`.
        """
        from .proportional_hazards.diagnostics import robust_summary

        self._refuse_if_penalised()
        return robust_summary(self, cluster)

    def predict_tvc(
        self,
        xl: npt.ArrayLike,
        xr: npt.ArrayLike,
        Z: npt.ArrayLike,
        times: npt.ArrayLike | None = None,
        stratum: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
        r"""
        Survival for a subject whose covariates vary over time.

        With a time-varying covariate the survival function depends on the
        whole covariate path, not a single vector:

        .. math::
            H(t \mid Z(\cdot)) = \int_0^t e^{\beta' Z(u)}\, dH_0(u)
            = \sum_{u_j \le t} h_0(u_j)\, e^{\beta' Z(u_j)},

        summing the fitted baseline-hazard jumps ``h0`` weighted by the hazard
        multiplier of the covariate value *active* at each jump time (the
        baseline is that of a unit at ``center``, so the multiplier is
        :meth:`phi`, :math:`e^{\beta' (Z(u_j) - \text{center})}`). With a
        single constant interval this reduces exactly to ``sf(t, Z)``.

        Parameters
        ----------
        xl, xr : array_like
            The subject's covariate-path intervals ``(xl, xr]``, one per row
            (as given to :meth:`~...CoxPH.fit_tvc`). Usually contiguous from
            ``0``.
        Z : array_like
            The covariate row active on each interval, one row per interval.
        times : array_like, optional
            Times at which to return survival. Defaults to the fitted baseline
            jump times that fall within the covariate path.
        stratum : optional
            For a stratified fit, the stratum whose baseline hazard to use
            (required there, as for :meth:`sf`).

        Returns
        -------
        times, sf, Hf : ndarray
            The evaluation times and the survival and cumulative-hazard values
            of the subject along its covariate path. Outside the supplied path
            the nearest interval's covariate is held constant.
        """
        xl_a = np.atleast_1d(np.asarray(xl, dtype=float))
        xr_a = np.atleast_1d(np.asarray(xr, dtype=float))
        Z_a = np.asarray(Z, dtype=float)
        if Z_a.ndim == 1:
            Z_a = Z_a.reshape(-1, 1)
        if not (xl_a.shape[0] == xr_a.shape[0] == Z_a.shape[0]):
            raise ValueError("xl, xr and Z must have the same number of rows")
        # The intervals and covariates describe one subject's history, so a
        # missing value in them is refused rather than predicted around: a
        # nan interval end was ignored and a nan covariate made every time
        # nan, including those before it applied.
        for name, arr in (("xl", xl_a), ("xr", xr_a), ("Z", Z_a)):
            if np.isnan(arr).any():
                raise ValueError(
                    "'{}' has a missing (NaN) value; the covariate path "
                    "of one subject must be complete.".format(name)
                )
        if np.any(xl_a >= xr_a):
            raise ValueError("every interval must have xl < xr")

        order = np.argsort(xl_a)
        xl_a, xr_a, Z_a = xl_a[order], xr_a[order], Z_a[order]

        # The active interval at a baseline jump time u follows the fitted
        # (xl, xr] convention: the interval with xl < u <= xr, i.e. the OLD
        # covariate is still at risk at exactly its stop time (#259 —
        # ``side="right"`` credited a jump at a change time to the NEW
        # covariate, contradicting the likelihood). Times outside the path
        # are clamped to the first/last interval (covariate held constant).
        # A stratified fit has one baseline per stratum; the first stratum's
        # used to be taken silently.
        base_t, base_h0, _ = self._baseline_arrays(stratum)
        if times is None:
            within = (base_t > xl_a[0]) & (base_t <= xr_a[-1])
            query = base_t[within]
        else:
            query = np.atleast_1d(np.asarray(times, dtype=float))

        Hf = self._tvc_cumhaz(query, xl_a, Z_a, base_t, base_h0)
        return query, np.exp(-Hf), Hf

    def _tvc_cumhaz(
        self,
        query: npt.NDArray,
        starts: npt.NDArray,
        Zseg: npt.NDArray,
        base_t: npt.NDArray,
        base_h0: npt.NDArray,
    ) -> npt.NDArray:
        r"""
        Cumulative hazard of the fitted baseline at each ``query`` time for a
        covariate that takes value ``Zseg[i]`` on the segment starting at
        ``starts[i]``:

        .. math::
            H(t) = \sum_{u_j \le t} h_0(u_j)\, e^{\beta' (Z(u_j) - c)},

        summing the baseline-hazard jumps ``h0`` at the fitted event times
        weighted by the multiplier of the covariate *active* at each jump
        (``c`` the model's ``center``).
        ``base_t``/``base_h0`` are the baseline (of the stratum, if any).
        """
        # (xl, xr] convention, matching the fit: the old covariate is at
        # risk at exactly its stop time (#259).
        active = np.searchsorted(starts, base_t, side="left") - 1
        active = np.clip(active, 0, starts.shape[0] - 1)
        H_cum = np.cumsum(
            self._times_risk(base_h0, self._log_risk(Zseg[active]))
        )
        idx = np.searchsorted(base_t, query, side="right") - 1
        last = H_cum.shape[0] - 1
        out = np.where(idx >= 0, H_cum[np.clip(idx, 0, last)], 0.0)
        # A missing query time is nan, not the value after the last jump.
        return np.where(np.isnan(query), np.nan, out)

    @keeps_query_shape
    def Hf_tvc(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None = None,
        stratum: Any = None,
    ) -> npt.NDArray:
        r"""
        Cumulative hazard for a covariate following a path ``Z(t)``: a step
        schedule, or a continuously varying path.

        The Cox analogue of :meth:`predict_tvc` written to the shared
        time-varying-covariate convention used by the parametric families:
        ``Z`` is a
        :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`,
        a :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`, or
        an array of per-segment covariate rows with ``xl`` giving the segment
        start times. The cumulative hazard sums the fitted baseline-hazard
        jumps weighted by the covariate active at each jump (see
        :meth:`_tvc_cumhaz`). The baseline is a step function, so along a
        continuously varying path this is still exact, with no quadrature:
        only the covariate just before each jump time counts (the value
        before a jump in the path, as for ``(start, stop]`` rows). The path
        is measured from time zero (a path starting after zero is refused,
        as is one starting at or after a baseline jump before zero that a
        query counts, #952), and any
        time is a valid query: ``H`` is ``0`` up to the first baseline jump.

        Parameters
        ----------
        x : array_like
            Times at which to evaluate the cumulative hazard.
        Z : StepSchedule, CovariatePath or array_like
            The covariate path -- a
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`,
            a :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`,
            or per-segment covariate rows (with ``xl`` giving the segment start
            times).
        xl : array_like, optional
            Segment start times, required only when ``Z`` is an array.
        stratum : optional
            For a stratified fit, the stratum whose baseline hazard to use
            (required there, as for :meth:`sf`).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxPH, CovariatePath
        >>> x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        >>> Z = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]])
        >>> model = CoxPH.fit(x, Z)
        >>> ramp = CovariatePath.from_points([0, 6], [0.0, 1.0])
        >>> H = model.Hf_tvc([2.5, 6.0], ramp)

        The same as the baseline jumps weighted by the ramp at each jump:

        >>> w = model.h0 * np.exp(model.beta[0] * model.x / 6)
        >>> bool(np.allclose(H, [w[model.x <= 2.5].sum(), w.sum()]))
        True
        """
        return self._hf_tvc(x, Z, xl, stratum)

    def _hf_tvc(
        self,
        x: npt.ArrayLike,
        Z: Any,
        xl: npt.ArrayLike | None,
        stratum: Any,
        given: float | None = None,
    ) -> npt.NDArray:
        """:meth:`Hf_tvc`, less its value at ``given`` for a
        ``CovariatePath`` given one (summed from ``given`` on)."""
        base_t, base_h0, _ = self._baseline_arrays(stratum)
        from .tvc_path import CovariatePath
        from .tvc_schedule import as_covariate_path, segments_from

        schedule = as_covariate_path(
            Z, xl, getattr(self, "feature_names", None)
        )
        n_cov = np.asarray(self.beta).shape[0]
        if schedule.p != n_cov:
            raise ValueError(
                "the {} has {} covariate(s) but the model was fit with "
                "{}".format(
                    (
                        "path"
                        if isinstance(schedule, CovariatePath)
                        else "schedule"
                    ),
                    schedule.p,
                    n_cov,
                )
            )
        xq = np.atleast_1d(np.asarray(x, dtype=float))
        if np.isnan(xq).all():
            # Nothing to evaluate: a missing time is nan (the schedule
            # cannot be materialised to a nan horizon).
            return np.full(xq.shape, np.nan)
        t_max = float(np.nanmax(xq))
        _check_jumps_covered(schedule.start, base_t, t_max, given)
        if isinstance(schedule, CovariatePath):
            return self._tvc_cumhaz_path(xq, schedule, base_t, base_h0, given)
        # From the schedule's own start (at or before 0, and before every
        # baseline jump that counts, #952). A horizon at or below 0
        # materialises the segment in force at 0.
        lo = min(schedule.start, 0.0)
        starts, _, Zseg = segments_from(schedule, lo, max(t_max, 0.0))
        return self._tvc_cumhaz(xq, starts, Zseg, base_t, base_h0)

    def _tvc_cumhaz_path(
        self,
        query: npt.NDArray,
        path: Any,
        base_t: npt.NDArray,
        base_h0: npt.NDArray,
        given: float | None = None,
    ) -> npt.NDArray:
        r"""
        :meth:`_tvc_cumhaz` along a continuously varying ``path`` (#172):

        .. math::
            H(t) = \sum_{u_j \le t} h_0(u_j)\, e^{\beta' (Z(u_j-) - c)},

        exact, with the path's value just before each jump time (its value
        at its start for a jump there).
        With ``given`` the jumps in ``(given, t]`` are summed (negated for
        ``t < given``).
        """
        from .tvc_path import sum_between

        # The value just before each jump; for a jump at or before the
        # path's start, which no query counts (_check_jumps_covered) unless
        # it is the start itself, the value there.
        start = path.start
        Z_at = np.asarray(path._values(np.maximum(base_t, start)), dtype=float)
        early = base_t <= start
        if early.any():
            Z_at[early] = path._values(np.array([start]), left=False)[0]
        weight = self._times_risk(base_h0, self._log_risk(Z_at))
        # The jumps between baseline times: panel i is (t_{i-1}, t_i], so
        # a time's cumulative sum is that of the last baseline time at or
        # before it.
        edges = np.concatenate([[-np.inf], base_t])
        origin = -np.inf if given is None else float(given)

        def at_edge(t: npt.NDArray) -> npt.NDArray:
            # The last baseline time at or before t (-inf before the first).
            idx = np.searchsorted(base_t, t, side="right") - 1
            return np.where(idx >= 0, base_t[np.clip(idx, 0, None)], -np.inf)

        out = sum_between(
            edges,
            weight,
            float(at_edge(np.array([origin]))[0]),
            at_edge(np.where(np.isnan(query), -np.inf, query)),
        )
        # A missing query time is nan, not the value after the last jump.
        return np.where(np.isnan(query), np.nan, out)

    @keeps_query_shape
    def sf_tvc(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | Any,
        xl: npt.ArrayLike | None = None,
        given: float | None = None,
        stratum: Any = None,
    ) -> npt.NDArray:
        r"""
        Survival for a covariate following a path ``Z(t)``: a step
        (piecewise-constant) schedule, or a continuously varying path.

        The Cox counterpart of the parametric ``sf_tvc``: ``S(x) = exp(-H(x))``
        with ``H`` the baseline-jump sum of :meth:`Hf_tvc`, so every regression
        family -- parametric proportional/additive hazards and semi-parametric
        Cox -- shares one calling convention. ``predict_tvc`` remains for the
        interval-oriented ``(xl, xr, Z)`` form and returning the baseline jump
        times.

        Parameters
        ----------
        x : array_like
            Times at which to evaluate survival.
        Z : StepSchedule, CovariatePath or array_like
            The covariate path. A
            :class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule`
            (change-points, intervals, a cyclic pattern, or a step-valued
            expression), a
            :class:`~surpyval.univariate.regression.tvc_path.CovariatePath`
            (a covariate that changes continuously; exact for Cox, see
            :meth:`Hf_tvc`), or an array of per-segment covariate rows with
            ``xl`` giving the segment start times.
        xl : array_like, optional
            Segment start times, required only when ``Z`` is an array.
        given : float, optional
            If supplied, return the *conditional* survival given the item has
            survived to age ``given``:
            ``S(x | given) = exp(-(H(x) - H(given)))`` for ``x > given``,
            and 1 for ``x <= given`` (survival to those times is certain).
            Along a ``CovariatePath`` the baseline jumps after ``given``
            are summed, so nothing is subtracted. This depends on the
            covariate from ``given`` on only, so ``Z`` need only start by
            then (#962). A ``nan`` ``given`` gives ``nan``.
        stratum : optional
            For a stratified fit, the stratum whose baseline hazard to use
            (required there, as for :meth:`sf`).

        Returns
        -------
        ndarray
            Survival at each ``x`` (conditional on ``given`` when supplied).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import CoxPH, CovariatePath
        >>> x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        >>> Z = np.array([[0.0], [1.0], [0.0], [1.0], [0.0], [1.0]])
        >>> model = CoxPH.fit(x, Z)
        >>> ramp = CovariatePath.from_points([0, 6], [0.0, 1.0])
        >>> S = model.sf_tvc([2.5, 4.5], ramp)
        >>> S_given = model.sf_tvc([2.5, 4.5], ramp, given=2.5)
        >>> bool(np.allclose(S_given, S / S[0]))
        True
        """
        from .tvc_path import CovariatePath
        from .tvc_schedule import (
            given_covariates,
            less_at_given,
            survival_given,
        )

        g = None if given is None else float(given)
        # Given an age, the covariates need only start by then (#962).
        names = getattr(self, "feature_names", None)
        Z, xl = given_covariates(Z, xl, names, g)
        if isinstance(Z, CovariatePath) and g is not None and not np.isnan(g):
            # Summed from given on.
            H = self._hf_tvc(x, Z, xl, stratum, given=g)
        else:
            H = less_at_given(
                self._hf_tvc(x, Z, xl, stratum),
                g,
                lambda t: self._hf_tvc(t, Z, xl, stratum),
            )
        return survival_given(x, H, g)


def _check_jumps_covered(
    start: float, base_t: npt.NDArray, t_max: float, given: float | None
) -> None:
    """Refuse a covariate path that starts at or after a baseline jump
    before 0 that a query counts (the jumps up to the largest query time,
    after ``given``): the hazard there needs the covariate just before the
    jump (#952). A jump at the start itself, 0, takes the value there."""
    counted = base_t <= t_max
    if given is not None and not np.isnan(given):
        counted &= base_t > given
    early = base_t[counted & (base_t <= start) & (base_t < 0)]
    if early.size:
        raise ValueError(
            f"The covariates start at {start:g}, but the baseline has a "
            f"jump at {float(early[0]):g}, before it: the hazard there "
            "needs the covariate just before that time. Give their values "
            f"from before {float(early[0]):g} (from -np.inf, say)."
        )
