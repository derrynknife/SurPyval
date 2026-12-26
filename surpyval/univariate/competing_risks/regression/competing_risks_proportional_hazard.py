"""
This code was created for and sponsored by Cartiga (www.cartiga.com).
Cartiga makes no representations or warranties in connection with the code
and waives any and all liability in connection therewith. Your use of the
code constitutes acceptance of these terms.

Copyright 2022 Cartiga LLC
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.linalg import block_diag
from scipy.stats import norm

from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
    to_native,
)
from surpyval.univariate.competing_risks._assembly import (
    aalen_johansen_steps,
)
from surpyval.univariate.competing_risks.labels import (
    label_from_native,
    label_mask,
    ordered_labels,
)
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.univariate.regression import CoxPH
from surpyval.univariate.regression._aliasing import (
    collect_aliased,
    dataframe_covariates,
    warn_collected,
)
from surpyval.univariate.regression._partial_effects import (
    CompetingRisksPartialEffectsMixin,
)
from surpyval.univariate.regression._penalised import PenalisedModelMixin
from surpyval.univariate.regression._penalty_argument import (
    penalised_entry,
    penalty_argument,
    penalty_from_df,
)
from surpyval.univariate.regression._summary import (
    coefficient_names,
    coefficient_repr,
    coefficient_table,
)
from surpyval.univariate.regression.proportional_hazards.cox_separation import (  # noqa: E501
    LEAVE_OUT,
    refused_as,
)
from surpyval.univariate.regression.regression_data import (
    LinearPredictorMixin,
    check_covariate_width,
    restore_covariate_meta,
    serialise_covariate_meta,
)
from surpyval.univariate.regression.semi_parametric_regression_model import (
    hazard_steps,
)
from surpyval.utils._value_method import value_method
from surpyval.utils.covariance_state import says_its_state
from surpyval.utils.dataframe import cause_column, fit_from_columns
from surpyval.utils.ipcw import step_at as _step
from surpyval.utils.linalg import standard_errors_of
from surpyval.utils.no_bayes import NO_FINITE_BASELINE, refuses_fit_bayes
from surpyval.utils.no_maximum import (
    combined_gap,
    combined_maximum,
    maximum_entry,
    restored_gap,
    restored_maximum,
)
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
    one_value_per_row,
)
from surpyval.utils.surpyval_data import accepts_surpyval_data
from surpyval.utils.units import takes_unit
from surpyval.utils.validation import (
    check_alpha_ci,
    check_option,
    entry_times,
    late_entry,
    missing_cause_error,
    no_covariance_error,
    unknown_cause_error,
)
from surpyval.utils.ways_out import names_its_missing_bounds
from surpyval.utils.weights import (
    effective_sample_size,
    few_effective_said_later,
)

from ._cause_specific_bounds import CauseSpecificBoundsMixin
from .fine_gray import (
    FineGrayModel,
    _fit_cause,
    _validated,
    _warn_if_monotone,
    paired_covariate_rows,
)

if TYPE_CHECKING:
    import pandas as pd


#: The ways out of data on which a covariate separates the failures from one
#: cause, of a fit without weights and of one with them.
CAUSE_WAYS = (
    f"{LEAVE_OUT}; or keep it with CompetingRisksProportionalHazards.fit("
    "..., penalizer=0.1), or fit that cause alone with CoxPH.fit(..., "
    "firth=True), the other causes as right censored (c=1), whose estimates "
    "are finite, with profile-likelihood intervals and a likelihood-ratio "
    "test of each covariate (p_values)."
)
CAUSE_WAYS_WEIGHTED = (
    f"{LEAVE_OUT}; or fit that cause alone with CoxPH.fit(..., w=w, "
    "penalizer=0.1), the other causes as right censored (c=1)."
)


def _entry_or_none(tl: Any) -> Any:
    """``tl`` as given, or ``None`` where no row has a finite entry time:
    a ``SurpyvalData`` without truncation passes ``tl`` of ``-inf``, and
    the fit is then the one without ``tl``, to the last bit."""
    if tl is None or np.isfinite(np.asarray(tl, dtype=float)).any():
        return tl
    return None


def _check_interp(interp: str) -> None:
    # The baselines are step functions and are only evaluated as steps:
    # any other interp, even 'bogus', used to be accepted and ignored, so
    # interp='linear' silently gave the step curve (#416).
    check_option("interp", interp, ("step",))


@refuses_fit_bayes(
    "CompetingRisksProportionalHazards",
    NO_FINITE_BASELINE,
    "Use ParametricCompetingRisksRegression.fit_bayes, each cause's "
    "hazard a parametric regression, with credible intervals on its "
    "predictions at covariates.",
)
@names_its_missing_bounds
class CompetingRisksProportionalHazards(
    CauseSpecificBoundsMixin,
    PenalisedModelMixin,
    CompetingRisksPartialEffectsMixin,
    InformationCriteriaMixin,
    LinearPredictorMixin,
    DiagnoseMixin,
    SerialisableMixin,
):
    """
    Competing-risks proportional-hazards regression.

    Fits either a cause-specific proportional-hazards model (``model="Cox"``,
    one Cox model per cause with the other causes treated as censored) or a
    Fine-Gray subdistribution-hazards model (``model="Fine-Gray"``). The
    naming follows the package convention (compare ``CompetingRisks`` and
    ``ProportionalHazards``).

    Call the class method ``CompetingRisksProportionalHazards.fit`` (or
    ``fit_from_df``); it returns a fitted instance. Every prediction takes
    the covariates ``Z`` and, for one cause, its label ``event``: an array
    in the fitted column order or, for a model fitted with ``fit_from_df``,
    a DataFrame of the raw covariate columns (a ``formula`` is applied to
    it, as for ``CoxPH``). The baselines are step functions, so the
    ``interp`` of ``sf``, ``ff``, ``Hf``, ``hf`` and ``df`` takes only
    ``"step"``; another value raises a ``ValueError``. A fitted model can
    be saved with ``to_dict``/``to_json`` and restored with
    ``from_dict``/``from_json`` (or ``surpyval.from_dict``).

    For ``model="Cox"``, ``log_likelihood`` is the sum of the causes'
    maximised partial log-likelihoods, which is the partial likelihood of
    the cause-specific hazards model (it factorises by cause), ``neg_ll()``
    its negative, and :meth:`aic`, :meth:`aic_c` and :meth:`bic` penalise
    it by the estimated coefficients of every cause, BIC's sample size
    being the events of every cause (#604). The Fine-Gray causes' weighted
    partial likelihoods are separate estimating functions, not the parts
    of one likelihood, so for ``model="Fine-Gray"`` these raise a
    ``ValueError`` (``log_likelihood``, a property, an
    ``AttributeError``, so ``getattr(model, "log_likelihood", None)``
    works); each cause's ``FineGray`` model has its own.

    The coefficients are per cause: ``betas`` has one row per cause, in
    the order of ``event_idx_map``, and ``params`` is them flattened, cause
    by cause, named by ``parameter_names`` (``"a: grp"``, the cause and the
    covariate). :meth:`covariance` (block-diagonal across the causes,
    each block that cause's fit's), :meth:`standard_errors`, ``p_values``
    and :meth:`summary` describe them, as ``CoxPH``'s do.
    """

    _optimises = "partial likelihood"

    # Populated by ``fit``; declared for the type checker. ``model`` is
    # ``"Cox"`` or ``"Fine-Gray"``, the ``model`` argument of ``fit``.
    model: str
    x: npt.NDArray
    #: Each cause's optimiser result, in ``event_idx_map`` order (``None``
    #: for a model restored from a dict: the optimiser objects are not
    #: serialised).
    results: list | None
    betas: npt.NDArray
    event_idx_map: dict
    n_event_types: int
    h0_e: npt.NDArray
    H0_e: npt.NDArray
    #: The covariate point the baselines ``h0_e`` are at, and ``phi_e``
    #: relative to: zeros (``Z = 0``) by default, the covariate means for a
    #: fit with ``center=True`` (#459, #463). The per-cause fits centre on
    #: the means either way.
    center: npt.NDArray
    _fg_models: dict
    #: Each cause's fitted model, by cause label (#874): its ``CoxPH``
    #: model (with the other causes censored) for ``model="Cox"``, which
    #: has ``compute_residuals`` and ``diagnose()``, or its
    #: ``FineGrayModel`` for ``model="Fine-Gray"``. ``diagnose()`` checks
    #: them. ``None`` on a model restored with ``from_dict``, which does
    #: not store them (only their coefficients and baselines).
    models: dict | None = None
    #: How the coefficients were estimated: each cause's partial
    #: likelihood (``CoxPH``'s full-likelihood route, for interval data
    #: or right truncation, returns a ``CoxNPMLEModel`` instead).
    estimator: str = "partial likelihood"
    #: Each cause's coefficients' covariance, in ``event_idx_map`` order
    #: (``None`` for a Cox model restored from a dict saved before they
    #: were stored).
    _covariances: list | None = None
    #: What the fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``): the worst of the causes' fits, as
    #: their warnings say; ``"unknown"`` for a model restored from a dict
    #: saved without it.
    maximum: str = "unknown"
    #: The most the log-likelihood can be below its maximum, where that is
    #: proven of every cause's fit
    maximum_gap: "float | None" = None
    # Covariate metadata, set by ``fit_from_df``; ``None`` after ``fit``.
    feature_names: list | None = None
    formula: str | None = None
    _model_spec: Any = None
    #: Whether the model was fitted with weights ``w``: each cause's
    #: covariance is then the robust one, and the information criteria
    #: refuse.
    weighted: bool = False
    #: The effective sample size of the weights (``None`` unweighted).
    effective_n: float | None = None

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict:
        """
        Serialise this fitted model to a plain, JSON-serialisable dict.

        Stores the causes (``event_idx_map``), the per-cause coefficients
        ``betas`` and the per-cause baseline step arrays on the shared time
        grid ``x`` (with the covariate ``center`` they are at); for
        ``model="Fine-Gray"`` also each cause's
        :class:`FineGrayModel` (its own ``to_dict``), from which the
        Fine-Gray predictions come. The reloaded model reproduces every
        prediction (``cif``, ``sf``, ``ff``, ``Hf``, ``hf``, ``df``) for any
        ``Z``. The optimiser results (``results``) are not stored.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval
        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> Z = [[0], [1], [0], [1], [0], [1], [0], [1], [0], [1]]
        >>> e = ["a", "b", "a", None, "b", "a", "a", None, "b", "a"]
        >>> model = CompetingRisksProportionalHazards.fit(x, Z, e)
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool(np.allclose(restored.cif([5, 9], [1], "a"),
        ...                  model.cif([5, 9], [1], "a")))
        True
        """
        out: dict = {
            "model": "CompetingRisksProportionalHazards",
            # Stored under "how", the argument's old name, so files written
            # before the rename still load.
            "how": self.model,
            # list of [event, index] pairs to preserve the event key types
            "event_idx_map": [
                [to_native(k), int(v)] for k, v in self.event_idx_map.items()
            ],
            "n_event_types": int(self.n_event_types),
            "x": np.asarray(self.x, dtype=float).tolist(),
            "betas": np.asarray(self.betas, dtype=float).tolist(),
            "h0_e": np.asarray(self.h0_e, dtype=float).tolist(),
            **maximum_entry(self.maximum, self.maximum_gap),
        }
        if getattr(self, "_neg_ll", None) is not None:
            out["_neg_ll"] = float(self._neg_ll)
            out["ic_n"] = float(self._ic_sample_size())
        if np.any(self.center):
            # A baseline at the covariate means (center=True) is stored,
            # which makes the dict schema 2 (#459): a schema-1 reader would
            # read the baselines as at Z = 0.
            out["center"] = np.asarray(self.center, dtype=float).tolist()
        if self.model == "Cox" and self._covariances is not None:
            out["covariances"] = [
                np.asarray(cov, dtype=float).tolist()
                for cov in self._covariances
            ]
        if self.model == "Fine-Gray":
            # The Fine-Gray predictions come from the per-cause models (the
            # shared grid only mirrors their baselines), so store them whole,
            # in ``event_idx_map`` order.
            out["fg_models"] = [
                self._fg_models[event].to_dict()
                for event in self.event_idx_map
            ]
        out.update(self._penalty_entry())
        if self.weighted:
            # Schema 4: a reader without weights would offer the
            # information criteria.
            out["weighted"] = True
            assert self.effective_n is not None
            out["effective_n"] = float(self.effective_n)
        serialise_covariate_meta(self, out)
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> CompetingRisksProportionalHazards:
        """Rebuild a competing-risks proportional-hazards model from a
        :meth:`to_dict` dictionary."""
        require_model_tag(
            model_dict,
            "CompetingRisksProportionalHazards",
            "a competing-risks proportional-hazards model",
        )
        model = cls()
        model.model = model_dict["how"]
        model.event_idx_map = {
            label_from_native(k): int(v)
            for k, v in model_dict["event_idx_map"]
        }
        model.n_event_types = int(model_dict["n_event_types"])
        model.x = np.array(model_dict["x"], dtype=float)
        if model.model == "Fine-Gray":
            model._fg_models = {
                event: FineGrayModel.from_dict(fg)
                for event, fg in zip(
                    model.event_idx_map, model_dict["fg_models"]
                )
            }
        model.results = None
        if model.model == "Fine-Gray":
            # (None where a cause's model was saved before v0.27, with
            # only its model-based covariance: covariance() then refuses)
            robust = [fg._covariance for fg in model._fg_models.values()]
            model._covariances = (
                None if any(cov is None for cov in robust) else robust
            )
        elif "covariances" in model_dict:
            model._covariances = [
                np.array(cov, dtype=float) for cov in model_dict["covariances"]
            ]
        betas = np.array(model_dict["betas"], dtype=float)
        model._finish(
            betas,
            np.array(model_dict["h0_e"], dtype=float),
            # No "center" (a default fit, or one saved before #459): the
            # baselines are at Z = 0.
            np.array(
                model_dict.get("center", np.zeros(betas.shape[1])),
                dtype=float,
            ),
        )
        model.maximum = restored_maximum(model_dict)
        model.maximum_gap = restored_gap(model_dict)
        if "_neg_ll" in model_dict:
            model._neg_ll = float(model_dict["_neg_ll"])
        model._ic_n = cls._restored_ic_n(model_dict)
        model._restore_penalty(model_dict)
        if model_dict.get("weighted") is True:
            model.weighted = True
            model.effective_n = model_dict.get("effective_n")
        restore_covariate_meta(model, model_dict)
        return model

    # -- model comparison (#604) ------------------------------------------

    def neg_ll(self) -> float:
        """The negative of the maximised partial log-likelihood, the sum
        of the causes' (``model="Cox"``); see the class docstring. A
        ``ValueError`` for ``model="Fine-Gray"``, which has none."""
        if self.model == "Fine-Gray":
            raise ValueError(
                "A Fine-Gray competing-risks model has no likelihood: each "
                "cause's weighted partial likelihood is a separate "
                "estimating function. Compare each cause's FineGray model "
                "instead (FineGray.fit(..., event=...).aic())."
            )
        if getattr(self, "_neg_ll", None) is None:
            raise ValueError(
                "This model was saved before v0.23 without its partial "
                "log-likelihood; refit it."
            )
        return float(self._neg_ll)

    @property
    def log_likelihood(self) -> float:
        """The maximised partial log-likelihood, ``-neg_ll()``
        (``model="Cox"``). Where there is none (``model="Fine-Gray"``, or
        a model saved before v0.23 without it) it raises an
        ``AttributeError`` saying why, so ``hasattr`` and ``getattr(model,
        "log_likelihood", None)`` work; it was a ``ValueError``."""
        try:
            return -self.neg_ll()
        except ValueError as error:
            raise AttributeError(str(error)) from None

    @log_likelihood.setter
    def log_likelihood(self, value: float) -> None:
        mixin: Any = InformationCriteriaMixin
        mixin.log_likelihood.fset(self, value)

    # -- inference (#656) ---------------------------------------------------

    @property
    def params(self) -> npt.NDArray:
        """The coefficients, ``betas`` flattened cause by cause (in the
        order of ``event_idx_map``), named by ``parameter_names``."""
        return np.asarray(self.betas, dtype=float).ravel()

    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``: each cause's label and covariate,
        ``"<cause>: <covariate>"``, the covariate named by its column (a
        formula, ``fit_from_df`` or a DataFrame ``Z``), else ``coef_0``,
        ``coef_1``, ... (#614).

        Examples
        --------
        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        >>> Z = [[0], [1], [0], [1], [0], [1], [0], [1], [0], [1]]
        >>> e = ["a", "b", "a", None, "b", "a", "a", None, "b", "a"]
        >>> CompetingRisksProportionalHazards.fit(x, Z, e).parameter_names
        ['a: coef_0', 'b: coef_0']
        """
        names = coefficient_names(self, np.shape(self.betas)[1])
        return [
            f"{cause}: {name}"
            for cause in self.event_idx_map
            for name in names
        ]

    @value_method
    @says_its_state
    def covariance(self) -> npt.NDArray:
        """
        The covariance of ``params``: block-diagonal across the causes,
        each block that cause's fit's, as the causes' fits are separate.
        For ``model="Cox"`` a block is the inverse information of the
        cause's Cox partial likelihood; for ``model="Fine-Gray"`` it is
        the cause's robust (sandwich) covariance, Fine and Gray's, as
        ``FineGray``'s ``covariance()`` (the model-based one is
        ``models[cause].covariance(robust=False)``). An aliased
        coefficient's row and column are ``nan``. For a fit with weights
        ``w`` each block is the cause's robust (sandwich) covariance (see
        :meth:`fit`).

        Raises a ``ValueError`` for a ``model="Cox"`` model restored from a
        dict saved before the covariances were stored, for a
        ``model="Fine-Gray"`` model restored from a dict saved before
        v0.27 (which stored only the model-based covariances, and the
        robust ones need the data), and for a penalised
        fit (:meth:`fit_penalised`), which has none.
        """
        self._refuse_if_penalised()
        if self._covariances is None:
            raise no_covariance_error(
                "it was saved before the causes' covariances were stored; "
                "refit it"
                if self.model == "Cox"
                else "the robust one: it was saved before v0.27, which "
                "stored only each cause's model-based covariance; refit it"
            )
        return block_diag(*[np.atleast_2d(c) for c in self._covariances])

    @value_method
    @says_its_state
    def standard_errors(self) -> npt.NDArray:
        """The standard errors of ``params``, the square roots of the
        diagonal of :meth:`covariance` (``nan`` for an aliased
        coefficient)."""
        return standard_errors_of(self.covariance())

    @property
    def p_values(self) -> npt.NDArray:
        """The two-sided Wald p-values of ``params``."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return 2 * norm.sf(np.abs(self.params / self.standard_errors()))

    def summary(self, alpha_ci: float = 0.05) -> pd.DataFrame:
        """
        The coefficient table, as ``CoxPH.summary``: one row per cause and
        covariate (named by ``parameter_names``), with the coefficient,
        ``exp(coef)`` (the cause-specific hazard ratio for ``model="Cox"``,
        the subdistribution hazard ratio for ``model="Fine-Gray"``), the
        standard error, a two-sided ``1 - alpha_ci`` Wald interval for both,
        the Wald statistic ``z`` and its two-sided p-value.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.exponential(1 / (0.1 * np.exp(0.7 * Z[:, 0])))
        >>> t_b = rng.exponential(1 / 0.05, 200)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = CompetingRisksProportionalHazards.fit(x, Z, e)
        >>> model.summary()[["coef", "se(coef)", "p"]].round(4)
                     coef  se(coef)       p
        covariate
        a: coef_0  0.8460    0.1783  0.0000
        b: coef_0  0.1377    0.2811  0.6242
        """
        check_alpha_ci(alpha_ci)
        # A penalised fit has estimates and no inference: nan columns.
        se = (
            np.full(self.params.size, np.nan)
            if self.penalty is not None
            else self.standard_errors()
        )
        return coefficient_table(
            self.parameter_names, self.params, se, alpha_ci
        )

    def __repr__(self) -> str:
        kind = (
            "Cause-specific proportional hazards (one Cox model per cause)"
            if self.model == "Cox"
            else "Fine-Gray subdistribution hazards (one model per cause)"
        )
        out = (
            "Competing Risks Proportional Hazards SurPyval Model"
            "\n==================================================="
            f"\nModel               : {kind}"
            "\nCauses              : "
            + ", ".join(str(cause) for cause in self.event_idx_map)
        )
        if np.any(self.center):
            out += (
                "\nBaseline at         : the covariate means, Z = {}".format(
                    np.array2string(np.asarray(self.center), separator=", ")
                )
            )
        out += self._penalty_printout()
        if self.weighted:
            out += (
                "\nWeights             : effective sample size "
                f"{self.effective_n:.4g}; robust covariance"
            )
        try:
            table = self.summary()
        except ValueError:
            return out
        ratio = "hazard" if self.model == "Cox" else "subdistribution hazard"
        out += f"\nCoefficients        : exp(coef) is the {ratio} ratio; " + (
            "no intervals\n"
            if self.penalty is not None
            else "Wald 95% intervals\n"
        )
        return out + coefficient_repr(table) + "\n"

    def _penalised_coefficients(self) -> tuple[list, npt.NDArray]:
        # Every cause's coefficients (the penalty is per column, shared).
        return list(self.parameter_names), np.asarray(self.params, float)

    def _ic_k(self) -> float:
        # A penalised fit counts its effective number of parameters, the
        # sum over the causes.
        penalised_k = self._penalised_ic_k()
        if penalised_k is not None:
            return penalised_k
        # Every cause's estimated coefficients (an aliased one, nan, is
        # not).
        return int(np.isfinite(np.asarray(self.betas, dtype=float)).sum())

    def _ic_sample_size_from_data(self) -> float:
        self.neg_ll()  # A Fine-Gray model says it has no likelihood
        raise ValueError(
            "This model was saved before v0.23 without the number of "
            "events, BIC's sample size; refit it."
        )

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine in some cause's fit (#476): a constant column, which
        the cause's baseline hazard absorbs, or a linear combination of
        the others. Their coefficients are
        ``nan`` in that cause's row of ``betas`` (R's ``NA``), and
        predictions take them as 0."""
        betas = np.atleast_2d(np.asarray(self.betas, dtype=float))
        return np.flatnonzero(np.isnan(betas).any(axis=0))

    def _finish(
        self,
        betas: npt.NDArray,
        baselines: npt.NDArray,
        center: npt.NDArray,
    ) -> None:
        # The attributes derived from the per-cause coefficients and baseline
        # increments, shared by ``fit`` and ``from_dict`` so a reloaded model
        # is rebuilt exactly as the fitted one was.
        self.betas = betas
        self.center = center
        self.h0_e = baselines
        self.H0_e = baselines.cumsum(axis=1)

    # The sum of the causes' coefficients, deprecated in v0.24: not a
    # quantity of the model, and it read like a coefficient.
    beta = RemovedName(
        "use 'betas' (one row per cause) or 'params' (named by "
        "'parameter_names')",
        "0.25",
    )

    def _beta_sum(self) -> npt.NDArray:
        return np.asarray(self.betas, dtype=float).sum(axis=0)

    def _cause_index(self, event: Any) -> int:
        """The row of ``betas`` of the cause labelled ``event``."""
        if event in self.event_idx_map:
            return self.event_idx_map[event]
        if (
            isinstance(event, (int, np.integer))
            and not isinstance(event, bool)
            and 0 <= event < self.n_event_types
        ):
            # The row index ``phi_e`` took before v0.24, removed in v0.25
            cause = list(self.event_idx_map)[int(event)]
            raise ValueError(
                "phi_e: {} is not a cause's label; passing the row index "
                "of betas was removed in v0.25. Pass the cause's label, "
                "{!r}, as for cif.".format(int(event), cause)
            )
        raise unknown_cause_error(event, self.event_idx_map)

    # ``phi_e`` and ``phi`` are methods, not lambdas set by ``_finish``,
    # so the model pickles (#573).
    def phi_e(self, Z: Any, event: Any) -> npt.NDArray:
        """Cause ``event``'s hazard multiplier at ``Z``, relative to a
        unit at ``center`` (where the baselines are, #459). ``event`` is the
        cause's label, as for :meth:`cif`.

        .. versionchanged:: 0.24
           It takes the cause's label; the row index of ``betas`` it took
           before is refused since v0.25.
        """
        return np.exp(self._log_phi_e(Z, self._cause_index(event)))

    @value_method
    def phi(self, Z: Any) -> npt.NDArray:
        """The multiplier of the summed coefficients (``beta``, removed in
        v0.25) at ``Z`` (kept for backward compatibility; no prediction
        uses it)."""
        # An aliased coefficient (nan, #476) is predicted with as 0.
        beta = self._beta_sum()
        coef = np.where(np.isnan(beta), 0.0, beta)
        return np.exp(self._prepare_Z(Z) @ coef)

    def _prepare_Z(self, Z: Any) -> npt.NDArray:
        """``Z`` as numbers, by the names the model was fitted with; with
        one covariate, several values in a 1-D array are one a row, as
        ``CoxPH`` reads them (#2043)."""
        return one_value_per_row(
            super()._prepare_Z(Z), np.shape(self.betas)[1]
        )

    def _log_phi_e(self, Z: Any, e_i: int) -> npt.NDArray:
        """The log of cause ``e_i``'s hazard multiplier ``phi_e``."""
        beta = self.betas[e_i, :]
        prepared = self._prepare_Z(Z)
        # (numpy's matmul "mismatch in its core dimension" otherwise)
        check_covariate_width(
            prepared, coefficient_names(self, np.shape(self.betas)[1])
        )
        return (prepared - self.center) @ np.where(np.isnan(beta), 0.0, beta)

    def _fg_model(self, event: Any) -> Any:
        # Resolve the per-cause Fine-Gray subdistribution model, requiring an
        # explicit cause (the Fine-Gray CIF is defined one cause at a time).
        if event is None:
            raise missing_cause_error("A Fine-Gray model's prediction")
        if event not in self._fg_models:
            raise unknown_cause_error(event, self._fg_models)
        return self._fg_models[event]

    def _f(
        self,
        arr: npt.NDArray,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any = None,
        interp: str = "step",
        times: npt.ArrayLike | None = None,
    ) -> npt.NDArray:
        # The baseline step at each time (``times``, the fit's own by
        # default), in the order the times were given,
        # so that one covariate row per time pairs row ``i`` with ``x[i]``
        # (the steps used to be read at the *sorted* times and multiplied by
        # the rows in the given order, mismatching them for unsorted ``x``).
        x_arr = np.atleast_1d(np.asarray(x, dtype=float))
        times = self.x if times is None else times
        idx = np.searchsorted(times, x_arr, side="right") - 1
        # Query times before the first event have index -1, which would
        # otherwise wrap to the last step value; the step functions are all
        # zero there (#253). A missing (NaN) time is nan: searchsorted puts
        # it after the last event, the value at t = inf.
        base = np.where(idx[None, :] < 0, 0.0, arr[:, np.maximum(idx, 0)])
        base = np.where(np.isnan(x_arr), np.nan, base)

        if event is not None and event not in self.event_idx_map:
            raise unknown_cause_error(event, self.event_idx_map)
        # (numpy's "operands could not be broadcast together" otherwise)
        rows = covariate_rows(
            np.asarray(self._prepare_Z(Z), dtype=float),
            np.shape(self.betas)[1],
        )
        check_paired_rows(x_arr.size, rows.shape[0], grid=False)
        if event is not None:
            e_i = self.event_idx_map[event]
            return self._times_risk(base[e_i], self._log_phi_e(Z, e_i))
        # All causes combined: each cause contributes with its OWN
        # coefficients, so the all-cause (cumulative) hazard is the sum of
        # H0_e(t) * exp(beta_e'Z), not a single summed-coefficient term.
        return np.sum(
            [
                self._times_risk(base[e_i], self._log_phi_e(Z, e_i))
                for e_i in self.event_idx_map.values()
            ],
            axis=0,
        )

    @keeps_query_shape
    def hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any = None,
        interp: str = "step",
    ) -> npt.NDArray:
        """
        Cause-specific hazard increments at ``x`` for covariates ``Z``: one
        cause's (``event``) or the sum over causes (``event=None``), 0
        strictly after the last baseline time, where ``Hf`` is flat, as
        ``CoxPH``'s ``hf`` (#1623). Not available for a Fine-Gray model.
        """
        _check_interp(interp)
        if self.model == "Fine-Gray":
            raise ValueError(
                "The Fine-Gray subdistribution hazard has no pointwise "
                "density from the step baseline; use `cif` or `Hf`."
            )
        Z = self._prepare_Z(Z)
        times, h0_e = hazard_steps(self.x, self.h0_e)
        return self._f(h0_e, x, Z, event=event, interp=interp, times=times)

    @keeps_query_shape
    def Hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any = None,
        interp: str = "step",
    ) -> npt.NDArray:
        """
        Cumulative hazard at ``x`` for covariates ``Z``: one cause's
        cause-specific cumulative hazard (``event``) or the all-cause sum
        (``event=None``). For a Fine-Gray model, the cumulative
        subdistribution hazard of ``event``.
        """
        _check_interp(interp)
        Z = self._prepare_Z(Z)
        if self.model == "Fine-Gray":
            # Cumulative subdistribution hazard H0_k(x) * exp(beta'Z) = -log S
            # (0.0 - log: where S is 1, -log(1) is -0.0, #746).
            return 0.0 - np.log(self.sf(x, Z, event=event))
        return self._f(self.H0_e, x, Z, event=event, interp=interp)

    @keeps_query_shape
    def sf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any = None,
        interp: str = "step",
    ) -> npt.NDArray:
        """
        :math:`e^{-H}` at ``x`` for covariates ``Z``: the all-cause survival
        (``event=None``), which is one minus the sum of the causes'
        :meth:`cif`, or one cause's net survival (the other causes
        treated as censoring). For a Fine-Gray model, ``1 - cif``.
        """
        _check_interp(interp)
        Z = self._prepare_Z(Z)
        if self.model == "Fine-Gray":
            return self._fg_model(event).sf(x, Z)
        return np.exp(-self.Hf(x, Z, event=event, interp=interp))

    @keeps_query_shape
    def ff(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any = None,
        interp: str = "step",
    ) -> npt.NDArray:
        """
        ``1 - sf`` at ``x`` for covariates ``Z``. For a Fine-Gray model,
        the cumulative incidence of ``event``.
        """
        _check_interp(interp)
        Z = self._prepare_Z(Z)
        if self.model == "Fine-Gray":
            return self.cif(x, Z, event)
        return 1 - self.sf(x, Z, event=event, interp=interp)

    @keeps_query_shape
    def df(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        event: Any = None,
        interp: str = "step",
    ) -> npt.NDArray:
        """
        ``hf * sf`` at ``x`` for covariates ``Z``. Not available for a
        Fine-Gray model.
        """
        _check_interp(interp)
        if self.model == "Fine-Gray":
            raise ValueError(
                "The Fine-Gray subdistribution density has no pointwise form "
                "from the step baseline; use `cif`."
            )
        Z = self._prepare_Z(Z)
        return self.hf(x, Z, event=event, interp=interp) * self.sf(
            x, Z, event=event, interp=interp
        )

    @keeps_query_shape
    def cif(
        self, x: npt.ArrayLike, Z: npt.ArrayLike, event: Any
    ) -> npt.NDArray:
        """
        Cumulative incidence of cause ``event`` at ``x`` for covariates
        ``Z``: the probability of failing from that cause by ``x`` with the
        other causes acting. The cause-specific (``model="Cox"``) model
        builds it step by step from the causes' hazard increments, as R's
        ``survfit`` does for a multi-state ``coxph`` (the Aalen-Johansen
        estimate with each step's matrix exponential), so the causes'
        incidences sum to ``ff = 1 - exp(-H)``; the Fine-Gray model
        evaluates the subdistribution directly.

        ``Z`` is one covariate vector (a 1-D array or a single row), used
        at every time, or one row per time in ``x`` (row ``i`` with
        ``x[i]``), as for :meth:`sf` and :meth:`Hf`; a DataFrame of raw
        covariates for a model fitted with ``fit_from_df``. ``event`` must
        be one of the fitted causes.
        """
        if event is None:
            raise missing_cause_error("The CIF")
        if event not in self.event_idx_map:
            raise unknown_cause_error(event, self.event_idx_map)
        Z = self._prepare_Z(Z)
        if self.model == "Fine-Gray":
            # Direct subdistribution CIF: 1 - exp(-H0_k(x) exp(beta'Z)).
            return self._fg_model(event).cif(x, Z)

        e_i = self.event_idx_map[event]

        def incidence(z: npt.NDArray) -> npt.NDArray:
            return self._incidence_steps(z)[e_i].cumsum()

        return self._per_covariate_row(x, Z, incidence, 0.0)

    # -- plot_partial_effects (CompetingRisksPartialEffectsMixin) ----------

    def _partial_effects_width(self) -> int:
        return int(np.atleast_2d(np.asarray(self.betas)).shape[1])

    def _partial_effects_times(self) -> npt.NDArray | None:
        return np.asarray(self.x, dtype=float)

    def _partial_effects_curve(
        self, on: str, x: npt.NDArray, row: npt.NDArray, event: Any
    ) -> npt.NDArray:
        return np.asarray(self.cif(x, row, event), dtype=float)

    def _per_covariate_row(
        self, x: npt.ArrayLike, Z: npt.ArrayLike, curve: Any, start: float
    ) -> npt.NDArray:
        """A step function of the shared time grid ``self.x`` that depends
        on the covariates, ``curve(z)``, read at each time in ``x`` with
        its paired covariate row: ``Z`` is one row for every time or one
        row per time. ``start`` is its value before the first time."""
        x_flat = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
        rows = paired_covariate_rows(Z, x_flat.size, self.betas.shape[1])
        out = np.empty(x_flat.size)
        # One curve per distinct covariate row, read at the times paired
        # with that row.
        uniq, inverse = np.unique(rows, axis=0, return_inverse=True)
        inverse = np.ravel(inverse)
        for u, z in enumerate(uniq):
            at = np.flatnonzero(inverse == u)
            values = curve(z)
            idx = np.searchsorted(self.x, x_flat[at], side="right") - 1
            # Times before the first event would wrap to the last value
            # (#253).
            out[at] = np.where(idx < 0, start, values[np.maximum(idx, 0)])
        # A missing (NaN) time is nan, not the value at t = inf.
        return np.where(np.isnan(x_flat), np.nan, out)

    def _incidence_steps(self, Z: npt.ArrayLike) -> npt.NDArray:
        """
        Each cause's step in cumulative incidence at the event times, for
        one covariate row: an array of shape ``(n_causes, len(self.x))``.

        Over a step the causes' hazards add ``dH_k`` each and ``dH`` in
        all, and the transition probabilities are those of the matrix
        exponential of the step's hazards, as R's ``survfit`` computes
        them for a multi-state ``coxph``: a unit still event-free before
        the step, with probability ``S(t-) = exp(-H(t-))``, fails from
        cause ``k`` over it with probability
        ``S(t-) (dH_k / dH) (1 - exp(-dH))``. The incidences then sum to
        ``1 - exp(-H) = ff`` exactly, and a step stays a probability
        however large the increment (a Breslow increment times a large
        multiplier can exceed 1). The incidence used to be built on the
        product-limit survival ``prod (1 - dH)`` while ``sf`` is
        ``exp(-H)``, so the two disagreed (1.0 against 0.975, #384); the
        product ``prod (1 - dH)`` also needs a clip where ``dH > 1``.
        """
        increments = np.array(
            [
                np.broadcast_to(
                    self._times_risk(self.h0_e[e_i], self._log_phi_e(Z, e_i)),
                    self.x.shape,
                )
                for e_i in range(self.n_event_types)
            ],
            dtype=float,
        )
        return aalen_johansen_steps(increments)

    @classmethod
    @penalty_from_df
    @takes_unit
    def fit_from_df(
        cls,
        df: Any,
        x_col: str,
        e_col: str,
        Z_cols: str | list[str] | None = None,
        c_col: str | None = None,
        n_col: str | None = None,
        formula: str | None = None,
        model: str = "Cox",
        tie_method: str = "efron",
        center: bool = False,
        w_col: str | None = None,
        tl_col: str | None = None,
    ) -> CompetingRisksProportionalHazards:
        """
        Fit a competing-risks proportional-hazards model from a pandas
        DataFrame.

        Parameters
        ----------
        df : pandas.DataFrame
            The data.
        x_col : str
            Column of observed times.
        e_col : str
            Column of event-type (cause) labels. Use ``None`` (or a blank/NaN
            cell) for a censored observation.
        Z_cols : str or list of str, optional
            Covariate columns. Either ``Z_cols`` or ``formula`` must be given.
        c_col : str, optional
            Column of censoring flags (0 observed, 1 right-censored).
        n_col : str, optional
            Column of counts per row.
        formula : str, optional
            A patsy/formulaic formula for the covariates, as an alternative to
            ``Z_cols``.
        model : {'Cox', 'Fine-Gray'}, optional
            Cause-specific proportional hazards or Fine-Gray subdistribution
            hazards. Default 'Cox'.
        tie_method : str, optional
            Tie handling for the ``model='Cox'`` path, passed to
            :meth:`CoxPH.fit`: ``'efron'`` (default), ``'breslow'``,
            ``'exact'`` or ``'kalbfleisch-prentice'`` (alias ``'kp'``).
        center : bool, optional
            Report the baselines at the covariate means (``model.center``)
            instead of at ``Z = 0``; see :meth:`fit`.
        w_col : str, optional
            Column of weights per row (``w`` of :meth:`fit`). A row dropped
            for a missing covariate drops its weight with it.
        tl_col : str, optional
            Column of entry times (delayed entry, ``tl`` of :meth:`fit`).

        Returns
        -------
        CompetingRisksProportionalHazards
            The fitted model. Its prediction methods take a DataFrame of
            the raw covariate columns (the ``formula`` is applied to it) or
            a covariate array in the fitted column order.

        Examples
        --------
        A categorical covariate through a formula; the model predicts
        from a DataFrame of raw covariates, before and after saving:

        >>> import numpy as np
        >>> import pandas as pd
        >>> import surpyval
        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> rng = np.random.default_rng(1)
        >>> g = rng.choice(["a", "b", "c"], 300)
        >>> rate = 0.1 * np.exp(np.select([g == "b", g == "c"], [0.8, -0.5]))
        >>> t_a = rng.exponential(1 / rate)
        >>> t_b = rng.exponential(1 / 0.05, 300)
        >>> df = pd.DataFrame({
        ...     "time": np.minimum(t_a, t_b).round(3),
        ...     "cause": np.where(t_a < t_b, "a", "b"),
        ...     "g": g,
        ... })
        >>> model = CompetingRisksProportionalHazards.fit_from_df(
        ...     df, "time", "cause", formula="g"
        ... )
        >>> model.feature_names
        ['g[T.b]', 'g[T.c]']
        >>> new = pd.DataFrame({"g": ["a", "b", "c"]})
        >>> model.cif(np.full(3, 5.0), new, "a").round(4)
        array([0.3752, 0.6449, 0.2551])
        >>> restored = surpyval.from_dict(model.to_dict())
        >>> bool(np.allclose(restored.cif(np.full(3, 5.0), new, "a"),
        ...                  model.cif(np.full(3, 5.0), new, "a")))
        True
        """
        return fit_from_columns(
            cls,
            locals(),
            read={"e_col": cause_column},
            design=True,
            drop_missing=True,
        )

    fit_penalised = penalised_entry(
        "_fit_penalised",
        "call fit(..., penalizer=...); its default was penalizer=0.1",
    )

    @classmethod
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def _fit_penalised(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        e: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        penalizer: float | npt.ArrayLike = 0.1,
        l1_ratio: float = 0.0,
        standardise: bool = True,
        tie_method: str = "efron",
        center: bool = False,
        tol: float = 1e-10,
        w: npt.ArrayLike | float | None = None,
        tl: npt.ArrayLike | float | None = None,
    ) -> CompetingRisksProportionalHazards:
        """
        Fit the cause-specific proportional-hazards model (``model="Cox"``
        of :meth:`fit`) with a ridge, lasso or elastic-net penalty: each
        cause's Cox model, the other causes censored, is fitted by
        ``CoxPH.fit_penalised`` with the same ``penalizer`` and
        ``l1_ratio``, as glmnet's ``family = "cox"`` fitted cause by cause.

        Each cause's objective is its negative partial log-likelihood over
        ``N`` (every row's count, as each cause's fit takes every row)
        plus the penalty on the coefficients of the covariates divided by
        their standard deviations (``standardise=True``). The model has
        no covariance, standard errors, bounds or p-values (they raise an
        error that says why; ``summary()`` shows them as ``nan``), and its
        ``aic`` and ``bic`` count the causes' effective degrees of freedom.
        The Fine-Gray model's penalised fit is ``FineGray.fit_penalised``,
        one cause at a time.

        Parameters
        ----------
        x, Z, e, c, n : array_like
            As for :meth:`fit`.
        penalizer : float or array_like, optional
            One value, or one per column of ``Z``, for every cause.
            Default 0.1.
        l1_ratio, standardise, tol, w
            As for ``CoxPH.fit_penalised`` (weights ``w`` are refused).
        tie_method, center, tl
            As for :meth:`fit`.

        Returns
        -------
        CompetingRisksProportionalHazards
            The fitted model, with ``penalty`` (its ``effective_df`` the
            sum over the causes); ``models`` holds each cause's penalised
            ``CoxPH`` model.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.normal(size=(300, 4))
        >>> t_a = rng.exponential(1 / (0.1 * np.exp(0.7 * Z[:, 0])))
        >>> t_b = rng.exponential(1 / 0.05, 300)
        >>> x = np.minimum(t_a, t_b).round(3)
        >>> e = np.where(t_a < t_b, "a", "b")
        >>> model = CompetingRisksProportionalHazards.fit(
        ...     x, Z, e, penalizer=0.05, l1_ratio=1
        ... )
        >>> model.betas.round(3)
        array([[0.646, 0.   , 0.   , 0.   ],
               [0.   , 0.   , 0.   , 0.   ]])
        """
        from surpyval.univariate.regression._penalised import (
            Penalty,
            refuse_weights,
        )

        refuse_weights(w)
        x, Z, e, c, n, _, tl = _validated(
            x, Z, e, c, n, None, _entry_or_none(tl)
        )
        causes = ordered_labels(e)
        if not causes:
            raise ValueError("No observed events: every row is censored.")
        unique_x = np.unique(x)
        betas = np.zeros((len(causes), Z.shape[1]))
        baselines = np.zeros((len(causes), len(unique_x)))
        at = np.zeros(Z.shape[1])
        out = cls()
        out.n_event_types = len(causes)
        out.event_idx_map = {state: i for i, state in enumerate(causes)}
        out.model = "Cox"
        neg_ll = 0.0
        results, states, cox_models, dfs = [], [], {}, []
        penalty = None
        for i, event in enumerate(causes):
            c_e = np.where(label_mask(e, event), 0, 1)
            cox_model = CoxPH._fit_penalised(
                x,
                Z,
                c=c_e,
                n=n,
                tl=tl,
                penalizer=penalizer,
                l1_ratio=l1_ratio,
                standardise=standardise,
                tie_method=tie_method,
                center=center,
                tol=tol,
            )
            cox_models[event] = cox_model
            results.append(cox_model.res)
            states.append(cox_model.maximum)
            neg_ll += cox_model.neg_ll()
            betas[i, :] = cox_model.beta
            at = np.asarray(cox_model.center, dtype=float)
            H_grid = _step(cox_model.x, cox_model.H0, unique_x, before=0.0)
            baselines[i, :] = np.diff(H_grid, prepend=0.0)
            cause_penalty = cox_model.penalty
            assert cause_penalty is not None
            penalty = cause_penalty
            dfs.append(float(cause_penalty.effective_df))
        assert penalty is not None
        # Every cause penalises the same columns of the same rows, so they
        # share the penalty and the scale; the effective df is summed.
        out.penalty = Penalty(
            penalty.penalizer,
            penalty.l1_ratio,
            penalty.standardise,
            penalty.scale,
            float(np.sum(dfs)),
        )
        out.models = cox_models
        out._neg_ll = neg_ll
        out._ic_n = ic_sample_size(c, n)
        out.maximum = combined_maximum(states)
        out.results = results
        out._covariances = None
        out._finish(betas, baselines, at)
        out.x = unique_x
        return out

    @classmethod
    @penalty_argument("_fit_penalised")
    @dataframe_covariates
    @takes_unit
    @accepts_surpyval_data
    def fit(
        cls,
        x: npt.ArrayLike,
        Z: npt.ArrayLike,
        e: npt.ArrayLike,
        c: npt.ArrayLike | None = None,
        n: npt.ArrayLike | None = None,
        model: str = "Cox",
        tie_method: str = "efron",
        center: bool = False,
        w: npt.ArrayLike | float | None = None,
        tl: npt.ArrayLike | float | None = None,
    ) -> CompetingRisksProportionalHazards:
        r"""
        Fit the competing-risks proportional-hazards model.

        Parameters
        ----------

        x : array like
            Failure or censoring times.

        Z : ndarray like
            Covariate matrix, one row per observation. Rows with a missing
            (``NaN``) or infinite covariate are dropped, with a warning.

        e : array like
            The cause of each failure; ``None`` (or ``NaN``) for a
            right-censored observation.

        c : array like, optional
            Censoring flags: 0 a failure, 1 right-censored. Derived from
            ``e`` if not given (a missing cause is censored). Left and
            interval censoring are not supported.

        n : array like, optional
            Array of counts for each x. If data is provided as counts, then
            this can be provided. If :code:`None` will assume each
            observation is 1.

        model : {'Cox', 'Fine-Gray'}, optional
            ``'Cox'`` (default) fits cause-specific proportional hazards --
            one Cox model per cause, the other causes treated as censored;
            ``'Fine-Gray'`` fits one subdistribution-hazards model per cause.

        tie_method : str, optional
            Tie handling for the ``'Cox'`` path, passed to
            :meth:`CoxPH.fit`. Default ``'efron'``.

        center : bool, optional
            ``False`` (the default) reports each cause's baseline at
            ``Z = 0``; ``True`` at the covariate means, stored as
            ``model.center``, with ``phi_e`` then relative to them. Passed
            to each cause's fit (:meth:`CoxPH.fit`, ``FineGray.fit``),
            which centres either way; the default refuses covariates so far
            from 0 that the baseline there over- or underflows.

        w : array like or float, optional
            Sampling, propensity or censoring weights, one positive number
            per row (beside its count ``n``), or one for every row. For
            ``model="Cox"`` each cause's Cox model is fitted with them
            (:meth:`CoxPH.fit` with ``w``: R's ``coxph(Surv(x, e == k) ~
            Z, weights = w, robust = TRUE)``, ties ``'efron'`` or
            ``'breslow'``); for ``model="Fine-Gray"`` each cause's
            ``FineGray`` fit (the weights multiply its censoring weights,
            and its censoring distribution is the weighted Kaplan-Meier).
            Each cause's covariance is then the robust (sandwich) one, and
            ``aic``, ``bic``, ``aic_c`` and the diagnostics refuse the
            model. See :doc:`/Weighted Data`.

        tl : array like or float, optional
            Entry times (delayed entry, left truncation): an item is at
            risk at time ``t`` only once it has entered, ``tl < t <= x``,
            as for :meth:`CoxPH.fit`. Each cause's Cox model is fitted
            with them, as R's ``coxph(Surv(tl, x, e == k) ~ Z)``, so its
            coefficients and its baseline (and so ``cif``, ``sf`` and the
            other predictions) use the entry-adjusted risk sets. The
            predictions are then conditional on being event-free at the
            earliest entry. With ``model='Fine-Gray'`` each cause's model
            is ``FineGray.fit(..., tl=tl)``: the subdistribution risk sets
            weighted by the censoring and the entry distributions
            (Geskus, 2011).

        Returns
        -------

        model : CompetingRisksProportionalHazards
            A competing-risks proportional-hazards model. ``betas`` holds one
            row of coefficients per cause, in the order of ``event_idx_map``
            (causes sorted); ``phi_e(Z, event)`` is cause ``event``'s hazard
            multiplier, relative to a unit at ``center`` (where its
            baseline is: ``Z = 0`` unless ``center=True``).
            ``params``, ``parameter_names``, :meth:`covariance`,
            :meth:`standard_errors`, ``p_values`` and :meth:`summary`
            give the per-cause coefficients' inference, and ``models``
            each cause's own fitted model (its ``CoxPH`` model, or its
            ``FineGrayModel``), which :meth:`diagnose` checks. ``phi`` (the
            multiplier of the sum of the per-cause coefficients) is kept
            for backward compatibility, and ``beta`` (that sum) was
            removed in v0.25: neither is a model quantity.

        Examples
        --------
        Two causes; the covariate doubles cause ``a``'s hazard and leaves
        cause ``b``'s alone:

        >>> from surpyval.univariate.competing_risks import (
        ...     CompetingRisksProportionalHazards,
        ... )
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> Z = rng.binomial(1, 0.5, (200, 1)).astype(float)
        >>> t_a = rng.exponential(1 / (0.1 * np.exp(0.7 * Z[:, 0])))
        >>> t_b = rng.exponential(1 / 0.05, 200)
        >>> t_c = rng.uniform(0, 20, 200)  # censoring times
        >>> x = np.minimum(np.minimum(t_a, t_b), t_c).round(3)
        >>> first = np.where(t_a < t_b, "a", "b")
        >>> e = np.where(t_c < np.minimum(t_a, t_b), None, first)
        >>> model = CompetingRisksProportionalHazards.fit(x, Z, e)
        >>> model.betas.round(3)
        array([[0.985],
               [0.005]])
        >>> model.cif([5, 10], [[1]], "a").round(4)
        array([0.59  , 0.7369])
        """
        check_option("model", model, ("Cox", "Fine-Gray"))
        # Checked for both models: the Fine-Gray fit, which has its own
        # ties, ignored an unknown value (principle 2).
        CoxPH._resolve_func_generator(tie_method)
        if model == "Fine-Gray":
            tl = entry_times(tl, "The Fine-Gray model (model='Fine-Gray')", x)
            if not late_entry(x, tl):
                # Entries all before the first time change no
                # subdistribution risk set: the fit without them, to the
                # last bit.
                tl = None
        x, Z, e, c, n, w_kept, tl = _validated(
            x, Z, e, c, n, w, _entry_or_none(tl)
        )
        if model == "Fine-Gray" and tl is not None and not late_entry(x, tl):
            # (the rows that entered late were dropped)
            tl = None

        # A fixed order for the causes (a set's iteration order depends on
        # the hash seed for strings), so ``betas`` rows are reproducible.
        causes = ordered_labels(e)
        if not causes:
            raise ValueError("No observed events: every row is censored.")

        n_event_types = len(causes)

        event_idx_map = {state: i for i, state in enumerate(causes)}

        betas = np.zeros((n_event_types, Z.shape[1]))
        unique_x = np.unique(x)

        baselines = np.zeros((n_event_types, len(unique_x)))
        # The baselines are at the point the per-cause fits share (they
        # fit the same rows): Z = 0, or the means with center=True.
        at = np.zeros(Z.shape[1])
        # Best initial assumption is to assume there is no risk
        # beta_init = np.zeros(Z.shape[1])

        out = cls()
        out.n_event_types = n_event_types
        out.event_idx_map = event_idx_map
        out.model = model
        neg_ll = 0.0

        # One warning for the columns aliased in any cause's fit (#476).
        found: list = []
        if model == "Cox":
            # Cause-specific proportional hazards: one Cox model per cause,
            # treating every other cause (and censoring) as right-censored.
            results = []
            states = []
            covariances: list = []
            cox_models = {}
            for i, event in enumerate(causes):
                c_e = np.where(label_mask(e, event), 0, 1)
                with (
                    collect_aliased() as aliased,
                    few_effective_said_later(),
                    refused_as(
                        CAUSE_WAYS if w_kept is None else CAUSE_WAYS_WEIGHTED,
                        event=f"every failure from cause {to_native(event)!r}",
                    ),
                ):
                    cox_model = CoxPH.fit(
                        x,
                        Z,
                        c_e,
                        n,
                        tl=tl,
                        tie_method=tie_method,
                        center=center,
                        w=w_kept,
                    )
                found += aliased
                # Kept whole (#874): its residuals and proportional-hazards
                # test are the cause's diagnostics.
                cox_models[event] = cox_model

                results.append(cox_model.res)
                covariances.append(cox_model.covariance())
                states.append(cox_model.maximum)
                neg_ll += cox_model.neg_ll()
                # nan where aliased, as the Cox model reports it.
                betas[i, :] = cox_model.beta
                at = np.asarray(cox_model.center, dtype=float)
                # Cause-specific baseline hazard: reuse the fitted Cox model's
                # own baseline (Efron's after an Efron fit, else Breslow's),
                # which is built from c_e (the cause-specific event
                # indicator) and the standard risk set.
                # Map its cumulative hazard onto the shared unique_x grid and
                # store increments so H0_e = baselines.cumsum stays coherent.
                H_grid = _step(cox_model.x, cox_model.H0, unique_x, before=0.0)
                baselines[i, :] = np.diff(H_grid, prepend=0.0)
            out.models = cox_models
            # The rows fitted and the options, for cb's refits
            out._fit_data = {
                "x": x,
                "Z": Z,
                "e": e,
                "c": c,
                "n": n,
                "tl": tl,
                "tie_method": tie_method,
                "center": center,
            }

        else:
            # Delegate to the IPCW Fine-Gray fitter, one subdistribution model
            # per cause. The authoritative predictions come from these models
            # (see ``_fg_models`` and the ``cif``/``sf`` branches below); the
            # ``baselines`` grid is filled with each cause's cumulative
            # subdistribution hazard for a coherent ``H0_e``.
            fg_models = {}
            results = []
            fits = []
            covariances = []
            for i, event in enumerate(causes):
                with collect_aliased() as aliased:
                    fits.append(
                        _fit_cause(x, Z, e, c, n, event, center, w_kept, tl=tl)
                    )
                found += aliased
                fg = FineGrayModel(fits[-1])
                fg_models[event] = fg
                results.append(fg.res)
                covariances.append(fg.covariance())
                betas[i, :] = fg.beta
                at = np.asarray(fg.center, dtype=float)
                # Store increments so the shared ``H0_e = baselines.cumsum``
                # equals this cause's cumulative subdistribution hazard.
                H_grid = _step(fg._times, fg._cumhaz, unique_x, before=0.0)
                baselines[i, :] = np.diff(H_grid, prepend=0.0)
            out._fg_models = fg_models
            out.models = dict(fg_models)
            # One warning for every cause whose partial likelihood has no
            # finite maximum (#392).
            states = [_warn_if_monotone(fits)]
        if model == "Cox":
            # The cause-specific partial likelihoods factorise: their sum is
            # the model's, over the events of every cause.
            out._neg_ll = neg_ll
            out._ic_n = ic_sample_size(c, n)
        warn_collected(found, "in the fit of each cause")
        out.maximum = combined_maximum(states)
        out.maximum_gap = combined_gap(out.models.values())

        out.results = results
        out._covariances = covariances
        out._finish(betas, baselines, at)
        out.x = unique_x
        if w_kept is not None:
            out.weighted = True
            out.effective_n = effective_sample_size(n, w_kept)
        return out
