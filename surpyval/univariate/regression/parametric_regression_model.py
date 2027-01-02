from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import numpy.typing as npt

import surpyval.utils.boxed_numpy as np
from surpyval import plotting
from surpyval._parameter_bounds import ParameterBoundsMixin
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import SerialisableMixin, stamp_schema
from surpyval.univariate.information_criteria import (
    InformationCriteriaMixin,
    ic_sample_size,
)
from surpyval.univariate.parametric._other_peaks import (
    OtherPeak,
)
from surpyval.univariate.parametric._other_peaks import (
    from_entry as saved_peaks,
)
from surpyval.utils.covariates import loaded_coefficient_names
from surpyval.utils.data_summary import data_summary
from surpyval.utils.errors import NotAvailable
from surpyval.utils.linalg import wald_bound_on_support
from surpyval.utils.maximum_check import existence
from surpyval.utils.no_maximum import (
    held_entry,
    maximum_entry,
    maximum_line,
    restored_gap,
    restored_held,
    restored_maximum,
)
from surpyval.utils.record_predict import PredictsRecordsMixin
from surpyval.utils.shapes import (
    check_paired_rows,
    covariate_rows,
    keeps_query_shape,
    one_value_per_row,
)
from surpyval.utils.silent_rows import silent_rows
from surpyval.utils.units import label_axes
from surpyval.utils.validation import (
    check_alpha_ci,
    warn_outside_unit_interval,
)
from surpyval.utils.wald_maximum import taking_the_limit
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings

from ._accelerated_analysis import AcceleratedLifeAnalysisMixin
from ._concordance import ConcordanceMixin
from ._count_life import check_saved_on_counts, is_discrete
from ._covariate_link import CovariateLink
from ._inference import InferenceMixin
from ._optima import HasOptimaMixin
from ._partial_effects import PartialEffectsMixin
from ._penalised import PenalisedModelMixin
from ._prediction import (
    ConditionalBoundsMixin,
    ConditionalSurvivalMixin,
    RestrictedMeanMixin,
    _baseline_kind,
    ph_model_named,
    times_at_probability,
)
from ._ran_off import at_its_limit, failures_at, rows_that_stay
from ._tvc_evaluation import TVCEvaluationMixin
from .kinds import (
    ACCELERATED_FAILURE_TIME,
    ACCELERATED_LIFE,
    ADDITIVE_HAZARD,
    PROPORTIONAL_HAZARD,
    PROPORTIONAL_ODDS,
)
from .life_at import AtCovariatesMixin, checked_params, rebuilt
from .regression_data import (
    check_covariate_width,
    prepare_Z,
    restore_covariate_meta,
    serialise_covariate_meta,
)

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes

    from surpyval.univariate.parametric._bound_check import BoundCheck
    from surpyval.univariate.parametric._coverage_check import CoverageCheck
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )
    from surpyval.utils.surpyval_data import SurpyvalData

    from .accelerated_life.lifemodel import LifeModel


# Regression families whose fitted model round-trips through ``to_dict`` /
# ``from_dict``: each has a fixed-form covariate link (a log-linear multiplier
# ``exp(beta'Z)`` or an additive ``beta'Z`` term) that is fully determined by
# the ``kind`` plus the distribution and coefficients, so the fitter -- and
# therefore every prediction -- can be rebuilt from the distribution's name.
# Maps kind -> (public fitter factory name, covariate-link form).
_SERIALISABLE_KINDS: dict[str, tuple[str, str]] = {
    ACCELERATED_FAILURE_TIME: ("AFT", "exp"),
    PROPORTIONAL_HAZARD: ("PH", "exp"),
    PROPORTIONAL_ODDS: ("PO", "exp"),
    ADDITIVE_HAZARD: ("AH", "additive"),
}

# The covariate-link (``reg_model``) names those families produce. A model
# carrying any other link is a bespoke/custom link that cannot be rebuilt from
# a name alone, so serialisation refuses it rather than round-trip it wrongly.
_SERIALISABLE_REG_NAMES = {
    "Log Linear [exp(beta'Z)]",  # AFT, PO
    "Log Linear [e^(beta'Z)]",  # PH
    "Additive [beta'Z]",  # AH
}


def _second_piece(where: str, short: str) -> str:
    """Why a baseline of ``LR_GAP_ADDITIVE`` is there whose region has a
    second piece, apart from the estimate's, at ``where``."""
    return (
        f"its likelihood-ratio region can hold a second piece, at {where}, "
        "where the bounded function takes values that overlap and pass those "
        "of the estimate's piece, and the search can stop at the first with "
        "no warning (a 95% upper bound on the hazard was found "
        f"{short} short of a point inside the region); it is a known gap, "
        "refused until the search reaches the second piece"
    )


#: The additive hazards baselines whose likelihood-ratio bounds are offered:
#: those where each bound compared with an independent search of the region
#: was right, or warned: the Exponential, whose hazard at a covariate row is
#: a constant. On every other baseline they are refused, one nobody has
#: measured included (``_lr_gap``). The family is read from the baseline's
#: class (``_baseline_kind``), so a baseline under another name (``Gauss``)
#: is taken as its family.
LR_CHECKED_ADDITIVE = ("Exponential",)

#: Those whose own bounds are offered, but not those of a model built on
#: them (competing risks, multi-state), whose searches can still stop short.
#: With a Rayleigh baseline the hazard is linear in ``1 / sigma^2`` and the
#: coefficients, so its region is convex and each bound is found in it
#: directly (``additive_hazards/_linear_region``), where the likelihood is
#: concave; with a Weibull or a Gompertz it is so at each shape, and the
#: bounds are of the piece of the region that holds the estimate
#: (``additive_hazards/_shape_region``).
LR_LINEAR_ADDITIVE = ("Rayleigh", "Weibull", "Gompertz")

#: Why such a baseline's bounds are refused where the likelihood is not
#: concave.
_NOT_CONCAVE = (
    "some of its lives could only be seen if they ended before some time "
    "(tr), where the likelihood-ratio region is not known to be in one piece, "
    "and its search can stop short of the region's extreme with no warning"
)

#: What was found on the refused baselines that were compared, by family:
#: the reason their refusal gives.
LR_GAP_ADDITIVE: dict[str, str] = {
    "Weibull": (
        "its likelihood-ratio region can hold a second optimum, at a large "
        "Weibull shape, and the search can stop at the first, short of the "
        "region's extreme with no warning (a 95% upper bound on the hazard "
        "was found 7.8% short of a point inside the region); it is a known "
        "gap, refused until the search reaches the second optimum"
    ),
    "Normal": (
        "its likelihood-ratio search can stop short of the region's "
        "extreme with no warning (a 95% upper bound on the hazard was "
        "found 21% short of a point inside the region, joined to the "
        "estimate by a path inside the region); it is a known gap, refused "
        "until the search reaches the region's extreme"
    ),
    "Logistic": (
        "its likelihood-ratio search can stop short of the region's "
        "extreme with no warning (a 95% upper bound on the cumulative "
        "hazard was found 7.3% short of a point inside the region, joined "
        "to the estimate by a path inside the region); it is a known gap, "
        "refused until the search reaches the region's extreme"
    ),
    "Gamma": (
        "its likelihood-ratio region can hold a second piece, at a large "
        "Gamma shape, which at high levels joins the estimate's, and the "
        "search can stop short of it with no warning (95% upper bounds on "
        "the cumulative hazard and the density were found 23% and 15% short "
        "of a point inside the region); it is a known gap, refused until "
        "the search reaches the region's extreme"
    ),
    "LogNormal": _second_piece("a small sigma", "17%"),
    "BirnbaumSaunders": _second_piece("a small alpha", "17%"),
    "InverseGaussian": _second_piece("a large lam", "16%"),
    "GumbelLEV": _second_piece("a late location with a small sigma", "20%"),
    "LogLogistic": _second_piece("a large LogLogistic shape", "18%"),
    "Gumbel": (
        "its likelihood-ratio search can stop short of the region's extreme "
        "with no warning at high levels (a 99% lower bound on the hazard was "
        "found 4.5% above its value at a point inside the region); it is a "
        "known gap, refused until the search reaches the region's extreme"
    ),
    "Gompertz": (
        "its likelihood-ratio search can stop short of the region's extreme "
        "with no warning (a 95% lower bound on the hazard was found 21% "
        "above its value at a point inside the region, joined to the "
        "estimate by a path inside the region); it is a known gap, refused "
        "until the search reaches the region's extreme"
    ),
    "Rayleigh": (
        "on a fit with center=True its likelihood-ratio search can stop at "
        "the estimate, short of the region's extreme with no warning (a 95% "
        "upper bound on the hazard was found 53% short of a point inside the "
        "region, joined to the estimate by a path inside the region); it is "
        "a known gap, refused until the search reaches the region's extreme"
    ),
}
#: The reason on a baseline that was not compared.
_NOT_CHECKED = (
    "they have not been checked on this baseline, and on others the search "
    "was found to stop short of the likelihood-ratio region's extreme with "
    "no warning"
)
#: What to use instead: the case bootstrap, and on a fit to time-varying
#: covariates (which has no bootstrap) the Wald bound alone.
LR_GAP_USE = "method='bootstrap' or method='bca' (the case bootstrap)"
#: The alternative where a model offers no bootstrap (a composite with no
#: rows to resample).
LR_GAP_USE_WALD = (
    "method='wald' (the default), which is approximate in small samples"
)
LR_GAP_USE_TVC = (
    "method='wald' (the default), the only bound this fit to time-varying "
    "covariates offers, which is approximate in small samples"
)


class ParametricRegressionModel(
    AcceleratedLifeAnalysisMixin,
    ParameterBoundsMixin,
    AtCovariatesMixin,
    PenalisedModelMixin,
    ConditionalSurvivalMixin,
    ConditionalBoundsMixin,
    RestrictedMeanMixin,
    PartialEffectsMixin,
    TVCEvaluationMixin,
    InferenceMixin,
    ConcordanceMixin,
    InformationCriteriaMixin,
    HasOptimaMixin,
    DiagnoseMixin,
    SerialisableMixin,
    PredictsRecordsMixin,
):
    """
    The fitted model returned by every parametric regression fitter: the
    proportional hazards (``WeibullPH``, ``PH(dist)``), accelerated failure
    time (``AFT``), proportional odds (``PO``), parametric additive hazards
    (``AH``) and accelerated life (``AcceleratedLife``) families.

    ``params`` holds the distribution parameters followed by the covariate
    coefficients (``dist_params`` and ``phi_params`` split them), named in
    order by ``parameter_names``. In an accelerated life model the life
    parameter (``life_parameter``, e.g. the Weibull's ``alpha``) is not
    estimated: the life model gives it at each stress, and its slot in
    ``params`` holds a placeholder 1, which the printed model does not show
    as a value. The
    survival functions take the covariates as a second argument,
    ``sf(x, Z)``; ``sf_tvc`` / ``Hf_tvc`` evaluate them along a
    time-varying covariate path. The model also provides parameter
    standard errors and confidence bounds, information criteria, plotting
    and serialisation.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import Weibull, WeibullPH
    >>> np.random.seed(1)
    >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
    >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
    >>> model = WeibullPH.fit(x, Z)
    >>> model.params.round(3)
    array([9.629, 1.751, 0.829])
    >>> model.sf(5, [[0], [1]]).round(4)
    array([0.728 , 0.4833])
    """

    # Every attribute a fitted model carries. The model is created empty
    # and filled in by its builder: ``assemble_regression_model`` (every
    # ``fit``, the time-varying-covariate fits and ``AcceleratedLife``),
    # then ``fit_from_df`` / ``fit_tvc`` add theirs, and ``from_dict``
    # (for a model restored without its data). An attribute with a value
    # here is optional: the builders that have nothing to say leave the
    # default. ``conformance/test_attributes.py`` checks that every
    # builder gives the same set, and nothing undeclared.

    # -- set by every builder ---------------------------------------------
    #: The fitted parameters: the distribution's, then the covariate
    #: coefficients (or life-model parameters); an aliased one is nan.
    params: npt.NDArray
    #: ``params[:k_dist]``, the baseline distribution's parameters.
    dist_params: npt.NDArray
    #: ``params[k_dist:]``, the covariate coefficients (or life-model
    #: parameters).
    phi_params: npt.NDArray
    #: The number of estimated parameters (fixed and aliased ones are not
    #: counted), the ``k`` of the information criteria.
    k: int
    #: The number of baseline distribution parameters.
    k_dist: int
    #: The family, one of the names in
    #: ``surpyval.univariate.regression.kinds``: ``"Proportional
    #: Hazard"``, ``"Accelerated Failure Time"``, ``"Proportional Odds"``,
    #: ``"Additive Hazard"``, ``"Accelerated Life"`` or
    #: ``"Distributional"``.
    kind: str
    #: ``{name: value}`` of the parameters held fixed in the fit (an
    #: accelerated life model's placeholder for its life parameter
    #: included; the aliased coefficients are not).
    fixed: dict[str, float]
    #: The baseline distribution (``Weibull``, ...).
    distribution: ParametricFitter
    #: The same distribution, under the name the fitters use.
    dist: ParametricFitter
    #: ``{name: position}`` of the baseline distribution's parameters.
    distribution_param_map: dict[str, int]
    #: ``{name: position}`` of the covariate coefficients (life-model
    #: parameters), counted from the first of them.
    phi_param_map: dict[str, int]
    #: How the covariates act: a :class:`CovariateLink` (its ``name``,
    #: ``phi_param_map`` and ``phi``), or the life model of an
    #: accelerated life model.
    reg_model: CovariateLink | LifeModel
    #: The regression fitter that built the model; its ``sf(x, Z,
    #: *params)`` and the others (and ``neg_ll``) are the model's.
    model: Any
    #: The fitted negative log-likelihood.
    _neg_ll: float

    # -- set by the fits from data (absent on a model from ``from_dict``) --
    #: The data fitted to, with its covariates ``Z``: for the PH, AFT, PO,
    #: additive hazards and accelerated life fits, its rows sorted by every
    #: column, the order the fit runs in whatever order they were given in
    #: (#728, #746).
    data: SurpyvalData
    #: The optimiser's result (``scipy.optimize.OptimizeResult``).
    res: Any
    #: The objective the search minimised, in the transformed search
    #: space; set by the accelerated life fit only.
    fun: Callable[[npt.NDArray], Any]

    # -- optional ----------------------------------------------------------
    #: Not parameters of a regression model; kept at the univariate
    #: models' neutral values (no offset, no defective fraction, no zero
    #: inflation), which ``to_dict`` stores.
    gamma: float = 0.0
    lfp_p: float = 1.0
    f0: float = 0.0
    #: The covariate point the baseline parameters are at: zeros (or
    #: ``None``, for an accelerated life model) when they are those of a
    #: unit with ``Z = 0``, the default. A fit with ``center=True`` keeps
    #: its baseline at the ``n``-weighted covariate means (#463), stored
    #: here, and every prediction uses ``Z - center``.
    center: npt.NDArray | None = None
    #: Covariate metadata of a model fitted from a pandas DataFrame (see
    #: ``DataFrameRegressionMixin.fit_from_df``): the coefficients'
    #: column names, the formula, and the formulaic model spec that
    #: encodes a DataFrame's columns. ``None`` for a fit from arrays.
    feature_names: list[str] | None = None
    formula: str | None = None
    _model_spec: Any = None
    #: What the fit reached, one of ``MAXIMUM_STATES``
    #: (``surpyval.utils.no_maximum``): ``"verified"`` (proven, by
    #: ``maximum_gap``), ``"not proven"`` (a zero gradient and a
    #: positive-definite Hessian), ``"unverified"`` or ``"no finite
    #: maximum"``, the last two as the fit's warnings say (principles 12 and
    #: 13);
    #: ``"local maximum"`` for an additive hazards fit that is one, on a
    #: likelihood that is unbounded as the baseline concentrates at the
    #: last failure (``additive_hazards._ridge``), and for a fit to
    #: truncated data whose likelihood is higher at another peak
    #: (``_second_peak``);
    #: ``"unknown"`` for a model restored from a dict saved without it.
    maximum: str = "unknown"
    #: Whether ``maximum`` is ``"local maximum"`` because the likelihood of
    #: the data has no highest point (``no_maximum.state_of_checks``): some
    #: ``Distributional`` fits.
    _no_highest_point: bool = False
    #: Parameters with a higher likelihood that the fit knows of and passed
    #: over; not saved.
    _higher_point: "npt.NDArray | None" = None
    #: The most the log-likelihood can be below its maximum, over every
    #: parameter value, where that is proven (at most 1e-6, or 1e-6 times
    #: the mean weight for a fit with weights, whose ``neg_ll()`` has them
    #: as given); ``None`` where it is not.
    maximum_gap: "float | None" = None
    #: ``"direct"`` for a fit worked out without a search
    #: (``_direct_weibull``, ``_direct_logistic``); ``None`` for any other.
    optimizer: "str | None" = None
    #: ``other_peaks``: the peaks that are known of the likelihood of a fit to
    #: truncated data, but for its own.
    _other_peaks: tuple[OtherPeak, ...] = ()
    #: The time of the observation that holds an additive hazards fit on the
    #: boundary of its support, where the hazard or its integral is 0 there;
    #: ``None`` for a fit inside it, and for every other family's. The
    #: answer is then no stationary point, whatever ``maximum`` says of it,
    #: and the standard errors are approximate (the fit warns so).
    held_at: "float | None" = None
    #: Whether the model was fitted to time-varying covariates
    #: (``fit_tvc``, ``fit_tvc_timeline``), one data row per interval.
    is_tvc: bool = False
    #: The number of subjects of a time-varying-covariate fit.
    n_subjects: int | None = None
    #: The subject of each row given to a time-varying-covariate fit, and
    #: the rows themselves (``i``, ``xl``, ``xr``, ``c``, ``Z``, ``n``),
    #: which ``diagnose()`` sums its residuals over and refits to; not
    #: saved by ``to_dict``.
    tvc_subject_ids: npt.NDArray | None = None
    _tvc_fit_rows: dict | None = None
    #: The weighted number of subjects of a time-varying-covariate fit,
    #: the sample size of ``bic`` / ``aic_c`` when none failed.
    _ic_n_total: float | None = None
    #: Set only on models rebuilt by :meth:`from_dict` that carried a stored
    #: parameter covariance; lets them produce confidence bounds without the
    #: original data. ``None`` on freshly fitted models.
    _restored_covariance: npt.NDArray | None = None
    #: ``(params, center, covariance)`` of the centred fit behind a model
    #: rebuilt by :meth:`from_dict` from a fit on centred covariates
    #: (``_fit_centring``): its confidence bounds are computed there, as
    #: the original's are, so they are the same to the last bit (#664).
    _restored_inference: tuple | None = None
    #: True on models rebuilt by :meth:`from_dict`, which carry no data.
    _restored: bool = False
    #: The printout's "Data" line of a model rebuilt by :meth:`from_dict`
    #: (#508).
    _data_summary: str | None = None
    #: ``(params, center, jacobian)`` of the centred fit behind a model
    #: that reports its baseline at 0 (the log-linear families whose
    #: baseline maps exactly between the two, #463): the covariance and
    #: the confidence bounds are computed there, where the parameters are
    #: well conditioned, and carried to ``params`` by the jacobian of the
    #: map.
    _fit_centring: tuple | None = None
    #: ``(point, H)``: the exact (autograd) Hessian of the negative
    #: log-likelihood in the free natural parameters at ``point`` (see
    #: ``_covariance_point``), kept by the fit
    #: (``_fit_skeleton.keep_information``) for ``_observed_covariance``.
    _information: tuple | None = None
    #: The inverse of that Hessian, where the fit was solved without a search
    #: and has worked it out itself (``_direct_weibull``,
    #: ``_direct_logistic``).
    _solved_covariance: "npt.NDArray | None" = None
    #: ``(point, covariance)`` of the last covariance computed.
    _covariance_cache: tuple | None = None
    #: The likelihood-ratio searches of ``cb`` / ``param_cb`` with
    #: ``method="lr"`` (``_likelihood_ratio.lr_search``), with what they
    #: have found, kept while the parameters and data stay as they are;
    #: not pickled (``__getstate__``).
    _lr_searches: list | None = None
    #: The case bootstrap refits of the bounds with ``method="bootstrap"``
    #: and ``method="bca"`` (``_bootstrap.refits``), by ``(n_boot,
    #: random_state)`` for an integer seed, kept while the parameters and
    #: data stay as they are; not pickled (``__getstate__``).
    _bootstrap_refits: dict | None = None
    #: The parameters a maximum-likelihood fit with no finite maximum
    #: found running off, by index in ``_eval_params``: under separation
    #: each coefficient at its sign's infinity (#1683) and the parameter
    #: the origin moves ``nan``; where any other parameter runs off,
    #: every one ``nan`` (missing); which a bootstrap's ``param_cb``
    #: reads (#1684); empty otherwise.
    _runaway: dict = {}
    #: The names of those parameters, for the Wald bounds that do not
    #: depend on them (``_ran_off``); empty where the fit does not say.
    _ran_off: frozenset = frozenset()
    #: What the warning of a fit with no finite maximum advised.
    _no_maximum_said: str | None = None
    #: How the model was fitted: ``"MLE"``, maximum likelihood; ``"MOM"``,
    #: moments; or ``"MPS"``, the coefficients by moments and the baseline by
    #: product of spacings (#2423).
    how: str = "MLE"
    #: Whether the model was fitted with weights ``w``: its covariance is
    #: the robust (sandwich) one, its bootstrap bounds resample the units
    #: with their weights, and the likelihood-ratio bounds and the
    #: information criteria refuse.
    weighted: bool = False
    #: The effective sample size of the weights of a weighted fit.
    effective_n: float | None = None
    # The information criteria's sample size ``_ic_n`` and their caches
    # ``_aic``, ``_bic``, ``_aic_c`` are InformationCriteriaMixin's.

    @property
    def _by_moments(self) -> bool:
        """Whether the fit was by moments or spacings: it has no bound but
        the bootstrap's, and no test."""
        return self.how != "MLE"

    def __getstate__(self) -> dict:
        # The likelihood-ratio searches, with the regions and bounds they
        # have found, and the bootstrap refits are rebuilt where a bound
        # is asked for again (#617).
        state = dict(self.__dict__)
        state.pop("_lr_searches", None)
        state.pop("_bootstrap_refits", None)
        return state

    # -- serialisation -----------------------------------------------------

    def _serialise_link(self) -> dict[str, Any]:
        """The link-identity head of :meth:`to_dict`.

        Encodes just enough to rebuild the covariate link: for the fixed-form
        families the link name; for Accelerated Life the built-in life-model
        name. Raises a ``ValueError`` for any link that cannot be
        reconstructed from a name.
        """
        phi_param_map = self.reg_model.phi_param_map
        if not isinstance(phi_param_map, dict):
            raise NotAvailable(
                "This model's covariate coefficients are not a fixed name map "
                "and cannot be serialised. Keep the model with pickle."
            )
        reg_name = self.reg_model.name
        base: dict[str, Any] = {
            "parameterization": "parametric-regression",
            "kind": self.kind,
            "distribution": self.distribution.name,
            "phi_param_map": {
                str(k): int(v) for k, v in phi_param_map.items()
            },
        }
        knots = getattr(self.distribution, "knots", None)
        if knots is not None and self.distribution.name == "RoystonParmar":
            # A spline baseline (RoystonParmarRegression) is rebuilt from
            # its knots and scale, not found by name.
            base["spline_baseline"] = {
                "knots": np.asarray(knots, dtype=float).tolist(),
                "scale": str(getattr(self.distribution, "scale")),
            }

        if self._is_accelerated_life():
            from surpyval.univariate.regression.accelerated_life import (
                LIFE_MODELS,
            )

            if reg_name not in LIFE_MODELS:
                raise NotAvailable(
                    "Serialisation of an Accelerated Life model requires a "
                    "built-in life model (one of {}); the {!r} life model "
                    "cannot be rebuilt from a name. Keep the model with "
                    "pickle, or refit it with a built-in one.".format(
                        sorted(LIFE_MODELS), reg_name
                    )
                )
            base["life_model_name"] = reg_name
            if LIFE_MODELS[reg_name].n_stresses is None:
                # A parameter per stress column (GeneralLogLinear): the
                # reader resolves the model for this many columns.
                life_model = cast("LifeModel", self.reg_model)
                base["n_stresses"] = int(cast(int, life_model.n_stresses))
            return base

        if self.kind not in _SERIALISABLE_KINDS:
            raise NotAvailable(
                "Serialisation is implemented for the fixed-form regression "
                "families (Accelerated Failure Time, Proportional Hazard, "
                "Proportional Odds, Additive Hazard) and Accelerated Life; "
                "the {!r} model's covariate link cannot be rebuilt from a "
                "name. Keep the model with pickle.".format(self.kind)
            )
        if reg_name not in _SERIALISABLE_REG_NAMES:
            raise NotAvailable(
                "This {} model carries a non-standard covariate link ({!r}) "
                "that cannot be serialised; only the built-in log-linear / "
                "additive links round-trip. Keep the model with "
                "pickle.".format(self.kind, reg_name)
            )
        base["reg_model_name"] = reg_name
        return base

    def to_dict(self) -> dict:
        """
        Serialise this fitted regression model to a plain ``dict``.

        The returned dictionary is JSON-serialisable and captures everything
        needed to rebuild the model for prediction (``sf``/``ff``/``df``/
        ``hf``/``Hf``/``phi``/``random``): the ``kind``, the distribution's
        name, the covariate-link identity, the fitted parameters, and the
        covariate-coefficient names. If the model was fit from data and its
        parameter covariance can be computed, that is stored too, so the
        restored model can also produce confidence bounds
        (``cb``/``param_cb``/``standard_errors``).

        Two link forms round-trip. The fixed-form parametric families --
        Accelerated Failure Time, Proportional Hazards, Proportional Odds and
        (parametric) Additive Hazards -- whose covariate link is fully
        determined by the ``kind`` and coefficients; and Accelerated Life
        parameter-substitution models built on a built-in life model
        (``Power``, ``Eyring``, ``Arrhenius``-style ``Exponential``, ...),
        which are rebuilt from the distribution and life-model names. A model
        with a genuinely bespoke covariate link (e.g. a custom life model whose
        parameterisation is not a fixed name map) cannot be rebuilt from a name
        and raises a ``ValueError``.

        See Also
        --------
        from_dict, to_json, from_json
        """
        out: dict[str, Any] = self._serialise_link()
        out["params"] = np.asarray(self.params, dtype=float).tolist()
        out["k"] = int(self.k)
        out["k_dist"] = int(self.k_dist)
        out["fixed"] = {str(k): float(v) for k, v in self.fixed.items()}
        out["gamma"] = float(self.gamma)
        # The proportion's key before v0.23, kept for every reader (#608).
        out["p"] = float(self.lfp_p)
        out["f0"] = float(self.f0)
        if self._has_center():
            # Only a baseline at the covariate means (center=True, #463) is
            # stored, which makes the dict schema 2: a schema-1 reader
            # would take it for the baseline at Z = 0.
            out["center"] = np.asarray(self.center, dtype=float).tolist()
        serialise_covariate_meta(self, out)
        if is_discrete(self.distribution):
            # Fitted by the probability of each count (#2236)
            out["counts_likelihood"] = True

        # Store the parameter covariance so the restored model can produce
        # confidence bounds without the original data: from the fit when
        # available, else the covariance restored from a previous dict so
        # repeated save/load cycles do not silently lose it (#261).
        if hasattr(self, "data") and getattr(self, "res", None) is not None:
            try:
                cov = self._whole_covariance()
            except Exception:
                cov = None
        else:
            with ignoring_warnings():
                cov = self._restored_covariance
                if cov is not None:
                    cov = self._whole_covariance()
        if cov is not None and np.all(np.isfinite(cov)):
            out["covariance"] = np.asarray(cov, dtype=float).tolist()
            out.update(self._untold_entry(cov))
            # The parameterisation the bounds are computed in, where it is
            # the centred fit's (#463), so the restored model computes
            # them by the same route (#664).
            state = self._serialised_inference()
            if state is not None:
                out["inference_centring"] = state
        if hasattr(self, "_neg_ll"):
            out["_neg_ll"] = float(self._neg_ll)
        out.update(maximum_entry(self.maximum, self.maximum_gap))
        if self._no_highest_point:
            out["no_highest_point"] = True
        out.update(self._optima_to_save())
        if self._by_moments:
            out["how"] = self.how
        out.update(held_entry(self.held_at))
        out.update(self._penalty_entry())
        # The sample size of bic() and aic_c(), which the restored model,
        # having no data, could not otherwise compute.
        ic_n = self._ic_sample_size_or_none()
        if ic_n is not None:
            out["ic_n"] = ic_n
        # The printout's "Data" line (#508), so the restored model prints
        # the same; the data themselves are not stored.
        if self._data_repr():
            out["data_summary"] = self._data_repr()
        if self.weighted:
            # Schema 4: a reader without weights would offer the
            # likelihood-ratio bounds and the information criteria.
            out["weighted"] = True
            out["effective_n"] = self.effective_n
        return stamp_schema(out)

    def _serialised_inference(self) -> dict[str, list] | None:
        """The centred fit's ``params``, ``center`` and ``covariance``
        that the confidence bounds are computed from (see
        ``InferenceMixin._inference_state``), for :meth:`to_dict`; ``None``
        where the bounds are computed at ``params`` itself, or the
        covariance there is not finite."""
        state = self._restored_inference
        if state is None and self._fit_centring is not None:
            try:
                with ignoring_warnings():
                    state = self._inference_state()
            except Exception:
                return None
        if state is None or state[1] is None:
            return None
        params, center, cov = (np.asarray(v, dtype=float) for v in state)
        if not np.all(np.isfinite(cov)):
            return None
        # The centre as "at": a nonzero "center" marks a baseline kept at
        # the covariate means, which needs the schema-2 reader; this one
        # changes nothing a schema-1 reader predicts.
        return {
            "params": params.tolist(),
            "at": center.tolist(),
            "covariance": cov.tolist(),
        }

    @classmethod
    def from_dict(cls, model_dict: dict) -> ParametricRegressionModel:
        """
        Rebuild a regression model from a :meth:`to_dict` dictionary.

        The distribution and fitter factory are resolved from the public
        ``surpyval`` namespace by name (restricted to the known distributions
        and regression families, so an untrusted dict cannot resolve arbitrary
        attributes), then the fitted parameters are restored. The result
        predicts identically to the original model; if a covariance was stored
        it also produces confidence bounds.

        See Also
        --------
        to_dict, to_json, from_json
        """
        import surpyval
        from surpyval.univariate.parametric.parametric import (
            resolve_distribution,
        )
        from surpyval.univariate.parametric.parametric_fitter import (
            OptimisedFitMixin,
            ParametricFitter,
        )

        if model_dict.get("parameterization") != "parametric-regression":
            raise ValueError(
                "Must create a regression model from a parametric-regression "
                "model dict"
            )
        kind = model_dict["kind"]
        name = model_dict["distribution"]
        dist = getattr(surpyval, name, None)
        if str(name).startswith("Discretize("):
            dist = resolve_distribution(name)
        spline = model_dict.get("spline_baseline")
        if spline is not None:
            from .royston_parmar_regression import SplineBaseline

            dist = SplineBaseline(
                np.array(spline["knots"], dtype=float), str(spline["scale"])
            )
        if not isinstance(dist, ParametricFitter):
            raise ValueError(
                "Unknown distribution {!r}".format(model_dict["distribution"])
            )
        check_saved_on_counts(dist, kind, model_dict)

        params = np.array(model_dict["params"], dtype=float)
        k_dist = int(model_dict["k_dist"])
        # Saved coefficient names -> their names now (#614)
        renamed: dict[str, str] = {}

        reg_model: CovariateLink | LifeModel
        if kind == ACCELERATED_LIFE:
            # Rebuild the parameter-substitution fitter from the distribution
            # and the built-in life model; the fitter carries the life-model's
            # phi and the distribution's life-parameter transforms, so it
            # predicts identically. The reg_model is the life-model singleton
            # itself (its phi and phi_param_map drive phi() and __repr__).
            from surpyval.univariate.regression.accelerated_life import (
                LIFE_MODELS,
                AcceleratedLife,
            )

            life_name = model_dict.get("life_model_name")
            if life_name not in LIFE_MODELS:
                raise ValueError(
                    "Cannot deserialise Accelerated Life model with life "
                    "model {!r}".format(life_name)
                )
            # The guard above only establishes a ParametricFitter, which
            # admits Bernoulli, Binomial and ExactEventTime -- none of
            # them fittable, and an accelerated life model needs a
            # distribution it can fit. The dict is untrusted input, so a
            # name like that would otherwise get this far and fail deep
            # inside the fitter on a missing attribute.
            if not isinstance(dist, OptimisedFitMixin):
                raise ValueError(
                    "Cannot deserialise Accelerated Life model with "
                    "distribution {!r}: it has no fitting machinery.".format(
                        model_dict["distribution"]
                    )
                )
            reg_model = LIFE_MODELS[life_name]
            if reg_model.n_stresses is None:
                n_stresses = model_dict.get("n_stresses")
                if not isinstance(n_stresses, int) or n_stresses < 1:
                    raise ValueError(
                        "Cannot deserialise the {} life model without its "
                        "number of stress columns ('n_stresses', a positive "
                        "integer).".format(life_name)
                    )
                reg_model = reg_model.resolve(n_stresses)
            columns = list(reg_model.coefficient_columns())
            if columns:
                # Its column coefficients by the names saved, those of a
                # dict saved before v0.23 (beta_j) as named now (#614)
                saved = model_dict.get("phi_param_map", {})
                saved_names = sorted(saved, key=saved.__getitem__)
                others = [
                    *dist.parameter_names,
                    *(k for k in reg_model.phi_param_map if k not in columns),
                ]
                names = loaded_coefficient_names(
                    [*others, *saved_names[-len(columns) :]],
                    len(others),
                    len(columns),
                    model_dict.get("feature_names"),
                )[len(others) :]
                if len(saved_names) == len(reg_model.phi_param_map):
                    renamed.update(zip(saved_names[-len(columns) :], names))
                    reg_model = reg_model.named(names)
            fitter = AcceleratedLife(dist, reg_model)
            phi_param_map = dict(reg_model.phi_param_map)
        elif kind in _SERIALISABLE_KINDS:
            factory_name, phi_kind = _SERIALISABLE_KINDS[kind]
            factory = getattr(surpyval, factory_name)
            fitter = factory(dist)
            phi_param_map = {
                k: int(v) for k, v in model_dict["phi_param_map"].items()
            }
            # A dict saved before v0.23 named the coefficients beta_j: they
            # load with the names the model has now (#614).
            saved_names = sorted(phi_param_map, key=phi_param_map.__getitem__)
            names = loaded_coefficient_names(
                [*dist.parameter_names, *saved_names],
                len(dist.parameter_names),
                len(saved_names),
                model_dict.get("feature_names"),
            )[len(dist.parameter_names) :]
            renamed.update(zip(saved_names, names))
            phi_param_map = {
                renamed.get(k, k): v for k, v in phi_param_map.items()
            }
            if phi_kind == "exp":
                # The log-linear multiplier exp(beta'Z), the link the
                # fitter builds (#664): AFT and PO carry a LogLinearPhi,
                # PH a CovariateLink with its phi. Imported here because
                # _fit_skeleton imports this module at load time.
                from ._fit_skeleton import LogLinearPhi

                if kind == PROPORTIONAL_HAZARD:
                    reg_model = CovariateLink(
                        model_dict["reg_model_name"],
                        phi_param_map,
                        LogLinearPhi.phi,
                    )
                else:
                    reg_model = LogLinearPhi(
                        model_dict["reg_model_name"], phi_param_map
                    )
            else:
                # Additive: beta'Z is added to the hazard, no multiplier.
                reg_model = CovariateLink(
                    model_dict["reg_model_name"], phi_param_map
                )
        else:
            raise ValueError(f"Cannot deserialise regression kind {kind!r}")

        out = cls()
        out.model = fitter
        out.distribution = dist
        out.dist = dist
        out.distribution_param_map = fitter.param_map
        out.phi_param_map = phi_param_map
        out.reg_model = reg_model
        out.kind = kind
        out.params = params
        out.dist_params = params[:k_dist]
        out.phi_params = params[k_dist:]
        out.k_dist = k_dist
        out.fixed = {
            renamed.get(k, k): float(v)
            for k, v in model_dict.get("fixed", {}).items()
        }
        # The number of estimated parameters, recomputed rather than read
        # from the stored ``k``: dicts written before ``k`` excluded the
        # fixed parameters (and the accelerated-life placeholder) stored the
        # full parameter-vector length.
        out.k = len(params) - len(out.fixed)
        out._restored = True
        out._data_summary = model_dict.get("data_summary")
        if model_dict.get("weighted") is True:
            out.weighted = True
            out.effective_n = model_dict.get("effective_n")
        out.gamma = float(model_dict.get("gamma", 0.0))
        out.lfp_p = float(model_dict.get("p", 1.0))
        out.f0 = float(model_dict.get("f0", 0.0))
        if kind != ACCELERATED_LIFE:
            # A dict without one has its baseline at Z = 0 (#463).
            out.center = np.array(
                model_dict.get("center", np.zeros(len(params) - k_dist)),
                dtype=float,
            )
            if out.center.shape != (len(params) - k_dist,):
                raise ValueError(
                    "The model dict's 'center' has {} value(s) for {} "
                    "covariate coefficient(s).".format(
                        out.center.size, len(params) - k_dist
                    )
                )
        else:
            # Fitted at Z = 0 always, one entry a stress column
            out.center = np.zeros(out._n_covariates())
        restore_covariate_meta(out, model_dict)

        if "covariance" in model_dict:
            out._restored_covariance = np.array(
                model_dict["covariance"], dtype=float
            )
            out._restore_untold(model_dict)
        state = model_dict.get("inference_centring")
        if isinstance(state, dict) and "covariance" in model_dict:
            n_par = len(params)
            restored = (
                np.array(state.get("params", ()), dtype=float),
                np.array(state.get("at", ()), dtype=float),
                np.array(state.get("covariance", ()), dtype=float),
            )
            if (
                restored[0].shape != (n_par,)
                or restored[1].shape != (n_par - k_dist,)
                or restored[2].shape != (n_par, n_par)
            ):
                raise ValueError(
                    "The model dict's 'inference_centring' does not match "
                    "its {} parameter(s).".format(n_par)
                )
            out._restored_inference = restored
        if "_neg_ll" in model_dict:
            out._neg_ll = float(model_dict["_neg_ll"])
        out.maximum = restored_maximum(model_dict)
        out._other_peaks = saved_peaks(model_dict)
        out._restore_optima(model_dict)
        out.maximum_gap = restored_gap(model_dict)
        out._no_highest_point = bool(model_dict.get("no_highest_point"))
        out.how = str(model_dict.get("how", "MLE"))
        out.held_at = restored_held(model_dict)
        out._restore_penalty(model_dict)
        # Dicts written before "ic_n" existed carry no sample size, and
        # bic() / aic_c() then say they need the data.
        out._ic_n = cls._restored_ic_n(model_dict)
        return out

    def _prepare_Z(self, Z: npt.ArrayLike | pd.DataFrame) -> npt.NDArray:
        """
        Convert ``Z`` to a numeric design matrix.

        If a pandas DataFrame is passed and the model was fit from a DataFrame,
        the covariate columns (or formula) recorded at fit time are used to
        select and encode the correct columns. Otherwise ``Z`` is returned
        as floats. Either way a ``Z`` of the wrong width is refused, naming
        the model's covariates (#657).
        """
        Zp = prepare_Z(Z, self.feature_names, self._model_spec)
        self._check_covariate_width(Zp)
        if self._is_linear_predictor():
            # (every function reads several values as rows, as qf does)
            return one_value_per_row(Zp, self._n_covariates())
        return Zp

    def _check_covariate_width(self, Z: Any) -> None:
        """Refuse covariates ``Z`` (prepared) of the wrong width (#657):
        one column per coefficient of a linear predictor, per stress
        column of an accelerated life model's life model, or per column
        of the data a custom link was fitted to."""
        what = "covariate"
        if self._is_accelerated_life():
            what = "stress column"
            names = list(getattr(self.reg_model, "coefficient_columns")())
        elif self._is_linear_predictor():
            names = self._coefficient_names()
        elif getattr(self, "data", None) is not None:
            names = []
        else:
            # A custom link without its data: its width is unknown
            return
        n = self._n_covariates()
        if len(names) != n:
            names = [f"Z[:, {j}]" for j in range(n)]
        check_covariate_width(Z, names, what)

    @property
    def aliased(self) -> npt.NDArray:
        """The columns of ``Z`` whose coefficients the data cannot
        determine (#476): a constant column where the family has an
        intercept, or a linear combination of the others. Their
        coefficients are ``nan`` in ``params`` (R's ``NA``), as are their
        standard errors, and predictions take them as 0. For an
        accelerated-life model, whose parameters are not one per column,
        they are positions in ``phi_params``: a stress effect the data
        cannot determine (#503), such as the second of two equal stress
        columns of ``DualPower``."""
        phi = np.asarray(self.params, dtype=float)[self.k_dist :]
        return np.flatnonzero(np.isnan(phi))

    def _eval_params(self) -> npt.NDArray:
        """``params`` with an aliased coefficient as 0, as the model
        predicts with it."""
        if not self.aliased.size:
            return self.params
        params = np.array(self.params, dtype=float)
        params[self.k_dist + self.aliased] = 0.0
        return params

    def _held(self) -> set:
        """The names of the parameters that were not estimated: the
        ``fixed`` ones and the aliased coefficients."""
        names = self.parameter_names
        return set(self.fixed) | {
            names[self.k_dist + j] for j in self.aliased.tolist()
        }

    def _n_covariates(self) -> int:
        """The number of columns of ``Z``: that of the fitted data where
        the model has it, else one per coefficient, or, for an
        accelerated-life model (whose life-model parameters are not one
        per column), its life model's number of stresses."""
        data = getattr(self, "data", None)
        Z = getattr(data, "Z", None)
        if Z is not None and np.ndim(Z) == 2:
            return int(np.shape(Z)[1])
        n_stresses = getattr(self.reg_model, "n_stresses", None)
        if self._is_accelerated_life() and isinstance(n_stresses, int):
            return n_stresses
        return len(self.params) - self.k_dist

    def _is_accelerated_life(self) -> bool:
        """Whether this is an accelerated life model: a life model gives
        the distribution's life parameter, and the covariate parameters
        are the life model's, not one coefficient per column."""
        return self.kind == ACCELERATED_LIFE

    def _is_additive(self) -> bool:
        """Whether the covariates add ``beta'Z`` to the hazard (additive
        hazards), which nothing keeps positive, rather than act through
        a multiplier."""
        return self.kind == ADDITIVE_HAZARD

    def _lr_gap(self, name: str | None = None) -> tuple[str, str] | None:
        """Why this model refuses ``method='lr'`` on every bound, as a
        documented gap, and what to use instead, as ``(why, use)``;
        ``None`` where it has the likelihood-ratio bounds.

        An additive hazards model has them only on the baselines of
        ``LR_CHECKED_ADDITIVE``, read by class: elsewhere the search can
        stop short of its likelihood-ratio region's extreme with no
        warning, as was found on every other baseline compared with an
        independent search (``LR_GAP_ADDITIVE`` has what was found on
        each), and a baseline not compared, a user's own included, is not
        known to be free of it. On those of ``LR_LINEAR_ADDITIVE`` the
        model's own bounds (``name`` given) are offered too, but on data
        truncated on the right, and those of a model built on it are not.
        Read by ``offered_without_data``, so every bound method that takes
        ``method=`` refuses it the same way, and by ``lr_gaps`` for the
        models built on such fits (competing risks, multi-state).

        ``None`` too on a fit with weights, whose own refusal (the
        weighted likelihood-ratio statistic is not chi-squared, and the
        Wald bound uses the robust covariance) is given, as before. A
        model without its data is refused for that first, by
        ``offered_without_data``. ``None`` too for ``mean_cb`` (``name``)
        on a baseline on the whole line, whose mean has no
        likelihood-ratio bound at all: ``mean_cb`` gives that refusal,
        which names the Wald bound, as before."""
        if getattr(self, "_by_moments", False):
            from ._moment_fit import no_likelihood_bounds

            return no_likelihood_bounds(self)
        if not self._is_additive():
            return None
        kind = _baseline_kind(self.distribution)
        if kind in LR_CHECKED_ADDITIVE:
            return None
        found = LR_GAP_ADDITIVE.get(kind, _NOT_CHECKED)
        what, having = "A model built on an", list(LR_CHECKED_ADDITIVE)
        if name is not None:
            what, having = "An", having + list(LR_LINEAR_ADDITIVE)
        if kind in LR_LINEAR_ADDITIVE and name is not None:
            tr = np.asarray(getattr(self.data, "x_tr", ()), dtype=float)
            if not np.any(np.isfinite(tr)):
                return None
            found = _NOT_CONCAVE
        first, last = ", ".join(having[:-1]), having[-1]
        why = (
            "{}. {} additive hazards model has these bounds only where they "
            "were checked against an independent search of the region: on "
            "the {}".format(
                found,
                what,
                (
                    f"{first} and {last} baselines"
                    if first
                    else f"{last} baseline"
                ),
            )
        )
        if getattr(self, "weighted", False):
            return None
        if name == "mean_cb" and not np.isfinite(
            float(self.distribution.support[0])
        ):
            return None
        return why, LR_GAP_USE_TVC if self.is_tvc else LR_GAP_USE

    def _has_center(self) -> bool:
        """Whether the baseline is at a nonzero covariate ``center``."""
        return self.center is not None and bool(np.any(self.center))

    def _centred(
        self, Z: npt.ArrayLike, center: npt.NDArray | None = None
    ) -> Any:
        """The covariate rows ``Z`` (already prepared) relative to
        ``center`` (default: the model's), where the baseline is."""
        center = self.center if center is None else center
        if center is None or not np.any(center):
            return Z
        return np.asarray(Z, dtype=float) - center

    #: What ``exp(coef)`` is, for a log-linear link, by kind.
    _EXP_MEANING = {
        PROPORTIONAL_HAZARD: "the hazard ratio",
        ACCELERATED_FAILURE_TIME: "the acceleration factor",
        PROPORTIONAL_ODDS: "the survival odds ratio",
    }

    @property
    def life_parameter(self) -> str | None:
        """The distribution parameter an accelerated life model replaces by
        its life model (``None`` for the other families)."""
        if not self._is_accelerated_life():
            return None
        return getattr(self.model, "life_parameter", None)

    def _life_relation(self) -> str:
        # How the life parameter follows from the life model, e.g.
        # "L(Z) of the Power life model", for the printed model.
        relation = getattr(self.model, "life_relation", "L(Z)")
        return f"{relation} of the {self.reg_model.name} life model"

    def _is_linear_predictor(self) -> bool:
        """Whether the covariate parameters are coefficients of a linear
        predictor ``beta'Z`` (one per column of ``Z``), which the
        coefficient table is for: a built-in link's, or a custom link's
        that names them as coefficients were named before v0.23
        (``beta_j``); an accelerated-life model's are the parameters of
        its life model."""
        if self._is_accelerated_life():
            return False
        if self.reg_model.name in _SERIALISABLE_REG_NAMES:
            return True
        n_phi = len(self.params) - self.k_dist
        pmap = dict(self.reg_model.phi_param_map or {})
        return pmap == {f"beta_{i}": i for i in range(n_phi)}

    def _coefficient_names(self) -> list[str]:
        """The names of the coefficients of the columns of ``Z``, in
        column order (#614): the linear predictor's, or an accelerated
        life model's (``GeneralLogLinear``'s); none for another life
        model."""
        if self._is_linear_predictor():
            return list(self.parameter_names[self.k_dist :])
        columns = getattr(self.reg_model, "coefficient_columns", None)
        return [] if columns is None else list(columns())

    def _exp_meaning(self) -> str | None:
        """What ``exp(coef)`` means, or ``None`` where the link is not
        log-linear (``exp(coef)`` is then not a ratio)."""
        from ._fit_skeleton import LogLinearPhi

        name = self.reg_model.name
        if name not in (LogLinearPhi.NAME_E, LogLinearPhi.NAME_EXP):
            return None
        return self._EXP_MEANING.get(self.kind)

    def _summary_se(self) -> npt.NDArray:
        """The standard errors for the summary: ``nan`` where there are
        none (a model built from parameters, or one whose information
        cannot be inverted), and for a parameter held fixed."""
        n = len(self.params)
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                se = np.array(self.standard_errors(), dtype=float)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            se = np.full(n, np.nan)
        if se.shape != (n,):
            se = np.full(n, np.nan)
        names = self.parameter_names
        se[[i for i, name in enumerate(names) if name in self.fixed]] = np.nan
        return se

    def summary(
        self,
        alpha_ci: float = 0.05,
        robust: bool = False,
        cluster: npt.ArrayLike | None = None,
    ) -> pd.DataFrame:
        """
        The parameter table (#484), in lifelines' layout: the baseline
        distribution's parameters, then the regression coefficients (or,
        for an accelerated-life model, the life model's parameters), each
        with its standard error and a two-sided ``1 - alpha_ci`` Wald
        interval; for the coefficients also ``exp(coef)`` (where the link
        is log-linear: the hazard ratio for proportional hazards, the
        acceleration factor for AFT, the survival odds ratio for
        proportional odds), the Wald statistic ``z`` and its two-sided
        p-value. A coefficient is named by its covariate's column (a
        formula, ``fit_from_df`` or a DataFrame ``Z``), else ``coef_j``
        (:attr:`parameter_names`).

        The baseline parameters' intervals are those of :meth:`param_cb`,
        which stay in the parameter's support (a positive scale's is
        computed on the log scale). A fixed parameter has no standard
        error or interval (``nan``), nor does an aliased coefficient
        (#476), whose value is ``nan`` too.

        An accelerated life model's life-model parameters are not
        log-linear coefficients: their intervals are :meth:`param_cb`'s
        too (a positive constant's on the log scale, #655), and their
        ``exp(coef)`` columns are ``nan``, as for an additive link. An
        unbounded one (a power, an activation energy, a column
        coefficient) has its Wald ``z`` and ``p`` against 0, no stress
        effect (:attr:`p_values`, #662). The life parameter the life
        model replaces has no row; its slot in ``params`` holds the
        placeholder 1 (with standard error 0), which is not a parameter.

        Parameters
        ----------
        alpha_ci : float, optional
            The intervals' total tail probability. Default 0.05.
        robust : bool, optional
            ``True`` gives the table on the robust (sandwich) standard
            errors of :meth:`robust_standard_errors` instead of the
            model-based ones: ``se(coef)``, the Wald intervals (those of
            ``param_cb(..., robust=True)``), ``z`` and ``p`` (those of
            :meth:`robust_p_values`). The estimates are the same. Pass
            ``robust=True`` to ``cb``, ``quantile_cb`` and ``param_cb`` too
            for bounds on the same covariance. Default ``False``.
        cluster : array_like, optional
            With ``robust=True``, a cluster label for each row given to
            the fit (as for :meth:`robust_covariance`).

        Returns
        -------
        pandas.DataFrame
            Indexed by ``(part, name)``, ``part`` one of ``"baseline"``,
            ``"coefficients"`` or ``"life model"``, with the columns of
            ``CoxPH``'s :meth:`summary`: ``coef`` (the estimate),
            ``exp(coef)``, ``se(coef)``, ``coef lower 95%``, ``coef upper
            95%``, ``exp(coef) lower 95%``, ``exp(coef) upper 95%``, ``z``
            and ``p``.

        Examples
        --------
        >>> from surpyval import WeibullPH
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> df["censored"] = 1 - df["arrest"]  # arrest is 1 for an arrest
        >>> model = WeibullPH.fit_from_df(
        ...     df, x_col="week", c_col="censored", Z_cols=["fin", "age"]
        ... )
        >>> model.summary()[["coef", "se(coef)", "p"]].round(4)
                               coef  se(coef)       p
        part         name
        baseline     alpha  32.2365   11.4172     NaN
                     beta    1.3801    0.1241     NaN
        coefficients fin    -0.3296    0.1898  0.0826
                     age    -0.0713    0.0209  0.0006
        """
        check_alpha_ci(alpha_ci)
        if cluster is not None and not robust:
            raise ValueError(
                "`cluster` is used only with robust=True: pass "
                "summary(robust=True, cluster=...) for standard errors "
                "clustered by it."
            )
        import pandas as pd

        from ._summary import coefficient_table

        params = np.asarray(self.params, dtype=float)
        if robust:
            se = self._robust_summary_se(cluster)
        else:
            se = self._summary_se()
        names = self.parameter_names
        k = self.k_dist
        level = f"{100 * (1 - alpha_ci):g}%"
        if self._is_linear_predictor():
            part = "coefficients"
            rows = coefficient_table(
                names[k:],
                params[k:],
                se[k:],
                alpha_ci,
                exp=self._exp_meaning() is not None,
            )
            first = k
        else:
            part, rows, first = "life model", None, len(params)
        # The other parameters: their estimate, standard error and the
        # support-respecting interval of ``param_cb``.
        # The life parameter an accelerated-life model replaces by its life
        # model is a placeholder, not a parameter (#489): no row.
        kept = [i for i in range(first) if names[i] != self.life_parameter]
        # An accelerated life model's unbounded life-model parameters (a
        # power, an activation energy, a coefficient) have a Wald test of
        # 0, no stress effect (#662).
        p_values = self._p_values_from(se)
        others = []
        for i in kept:
            bounds = np.full(2, np.nan)
            if np.isfinite(se[i]):
                try:
                    with ignoring_warnings(), np.errstate(all="ignore"):
                        bounds = self._summary_bounds(
                            i, se[i], alpha_ci, robust
                        )
                except (ValueError, ArithmeticError):
                    pass
            row = {
                "coef": params[i],
                "se(coef)": se[i],
                "coef lower " + level: bounds[0],
                "coef upper " + level: bounds[-1],
            }
            if np.isfinite(p_values[i]):
                row["z"] = params[i] / se[i]
                row["p"] = p_values[i]
            others.append(row)
        table = pd.DataFrame(
            others,
            columns=list(coefficient_table([], [], [], alpha_ci).columns),
        )
        parts = ["baseline"] * min(k, first) + [part] * (first - k)
        index = [(parts[i], names[i]) for i in kept]
        if rows is not None:
            table = pd.concat([table, rows.reset_index(drop=True)])
            index += [(part, name) for name in rows.index]
        table.index = pd.MultiIndex.from_tuples(index, names=["part", "name"])
        if not robust:
            # (the standard errors were asked for without their warnings)
            self._say_too_few()
        return table

    def _robust_summary_se(self, cluster: npt.ArrayLike | None) -> npt.NDArray:
        """The robust standard errors for ``summary(robust=True)``, with
        :meth:`_summary_se`'s ``nan`` for a fixed parameter. A model that
        cannot give them is refused (``robust_covariance`` says why)."""
        se = np.array(self.robust_standard_errors(cluster), dtype=float)
        names = self.parameter_names
        se[[i for i, name in enumerate(names) if name in self.fixed]] = np.nan
        return se

    def _summary_bounds(
        self, i: int, se: float, alpha_ci: float, robust: bool
    ) -> npt.NDArray:
        """The two-sided interval of ``params[i]`` for the summary:
        :meth:`param_cb`'s, or with ``robust`` the same Wald interval on
        the robust standard error ``se``."""
        names = self.parameter_names
        if not robust:
            return np.asarray(
                self.param_cb(names[i], alpha_ci), dtype=float
            ).ravel()
        lower, upper = self._parameter_bounds()[i]
        return np.asarray(
            wald_bound_on_support(
                float(self.params[i]),
                float(se) ** 2,
                lower,
                upper,
                alpha_ci,
                "two-sided",
                name=names[i],
            ),
            dtype=float,
        ).ravel()

    def _data_repr(self) -> str:
        """The data the model was fitted to, in one line, for the printout
        (#508): units weighted by ``n``, by kind of censoring and
        truncation. Empty for a model built from parameters; a restored
        model gives the line it was saved with."""
        data = getattr(self, "data", None)
        if data is None:
            return self._data_summary or ""
        if isinstance(data, dict):
            c, n, t = data.get("c"), data.get("n"), data.get("t")
            x = data.get("x")
        else:
            c = getattr(data, "c", None)
            n = getattr(data, "n", None)
            t = getattr(data, "t", None)
            x = getattr(data, "x", None)
        if c is None:
            return ""
        lower, upper = getattr(self.distribution, "support", (-np.inf, np.inf))
        t = None if t is None else np.asarray(t, dtype=float)
        if t is None or t.ndim != 2 or len(t) != len(np.asarray(c)):
            return data_summary(c, n, x=x)
        return data_summary(c, n, t[:, 0], t[:, 1], lower, upper, x=x)

    @property
    def _bound_label(self) -> str:
        """The name a refusal of a bound gives this model: the fitter it
        was fitted by (``WeibullPH``, ``LogNormalAFT``), as its ``repr``
        prints it (#1657), else the class's name.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        >>> Z = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        >>> sp.WeibullPH.fit(x=x, Z=Z)._bound_label
        'WeibullPH'
        """
        name = getattr(getattr(self, "model", None), "_repr_name", None)
        return name() if callable(name) else type(self).__name__

    def __repr__(self) -> str:
        if not hasattr(self, "params"):
            return "Unable to fit values"
        from ._summary import coefficient_repr, format_table

        out = (
            "Parametric Regression SurPyval Model"
            + "\n===================================="
            + "\nKind                : {kind}"
            + "\nDistribution        : {dist}"
            + "\nRegression Model    : {reg_model}"
            + "\nFitted by           : {method}"
        ).format(
            kind=self.kind,
            dist=self.distribution.name,
            reg_model=self.reg_model.name,
            # A model built by with_params was not fitted
            method=(
                "given parameters"
                if self.maximum == "not applicable" and not self._by_moments
                else self.how
            ),
        )
        if self.how == "MPS":
            from ._moment_fit import coefficients_by

            out += "\nCoefficients by     : " + coefficients_by(self)
        if self._no_highest_point and self.kind == PROPORTIONAL_HAZARD:
            out += (
                "\nMaximum             : local. The likelihood has no "
                "highest point for this data:"
                "\n                      the covariates set the first "
                "failures apart, and it"
                "\n                      rises without limit as the baseline "
                "closes on their age."
                "\n                      These are the usual estimates. To be "
                "sure of a best fit"
                "\n                      use another baseline, hold a "
                "parameter with fixed=, or"
                "\n                      use CoxPH."
            )
        elif self._no_highest_point:
            out += (
                "\nMaximum             : local. The likelihood has no "
                "highest point for this data:"
                "\n                      it rises without limit as the "
                "spread falls to 0 at the"
                "\n                      covariates of a few failures. These "
                "are the usual"
                "\n                      estimates, and nothing is wrong with "
                "your data."
            )
        elif self.maximum == "local maximum" and not self._is_additive():
            out += (
                "\nMaximum             : local. From another start the "
                "likelihood is higher"
                "\n                      (see the fit's warning)."
            )
        elif self.maximum == "local maximum" and not (
            existence(self).exists is False
        ):
            out += (
                "\nMaximum             : local. The likelihood seems to rise "
                "without limit"
                "\n                      as the baseline's failures gather at "
                "one age, which is"
                "\n                      common for additive hazards. Whether "
                "it does is not known."
            )
        elif self.maximum == "local maximum":
            out += (
                "\nMaximum             : local. The likelihood has no "
                "highest point for this data,"
                "\n                      which is common for additive "
                "hazards. These are the"
                "\n                      sensible estimates, and nothing is "
                "wrong with your data."
            )
        out += maximum_line(self)
        if self.held_at is not None:
            out += (
                "\nBoundary            : on the boundary of the model's "
                "support, held by the"
                "\n                      observation at x = "
                f"{self.held_at:.4g}. The standard errors are"
                "\n                      approximate."
            )
        data_line = self._data_repr()
        if data_line:
            out += "\nData                : " + data_line
        with ignoring_warnings():
            table = self.summary()
        if self.weighted:
            # A penalised fit has no covariance, robust or not
            out += (
                "\nWeights             : effective sample size "
                f"{self.effective_n:.4g}"
                + (
                    ""
                    if self.penalty is not None
                    else (
                        "; robust covariance"
                        if self._too_few_units is None
                        else "; too few units for standard errors"
                    )
                )
            )
        if untold := self._names_untold():
            out += (
                "\nNo standard error   : "
                + ", ".join(untold)
                + " (too few units tell of "
                + ("it)" if len(untold) == 1 else "them)")
            )
        if self._has_center():
            # A fit with center=True (#463): say where the baseline
            # parameters are.
            out += (
                "\nBaseline at         : the covariate means, "
                "Z = center = {}".format(
                    np.array2string(
                        np.asarray(self.center, dtype=float),
                        separator=", ",
                    )
                )
            )
        # The life parameter an accelerated-life model substitutes is held
        # at a placeholder value, not a parameter of the model.
        placeholder = set()
        if self._is_accelerated_life():
            placeholder = set(getattr(self.model, "fixed", None) or {})
        fixed = {k: v for k, v in self.fixed.items() if k not in placeholder}
        if fixed:
            out += "\nFixed               : {}".format(
                ", ".join(f"{k} = {v:.6g}" for k, v in fixed.items())
            )
        out += self._penalty_printout()
        estimates = {
            "coef": "estimate",
            "se(coef)": "se",
            "coef lower 95%": "lower 95%",
            "coef upper 95%": "upper 95%",
        }

        def block(part: str) -> str:
            rows = table.loc[part].rename(columns=estimates)
            rows = rows.loc[[n for n in rows.index if n not in placeholder]]
            rows.index.name = None
            return format_table(rows, list(estimates.values()))

        parts = table.index.get_level_values(0)
        out += "\nBaseline            : {} parameters".format(
            self.distribution.name
        )
        wald = "" if self._by_moments else "; Wald 95% intervals"
        if "baseline" in parts:
            out += wald + "\n" + block("baseline")
        if self.life_parameter is not None:
            # Replaced by the life model, not fitted (#489).
            out += "\n    {}: {}".format(
                self.life_parameter, self._life_relation()
            )
        if "life model" in parts:
            out += "\nLife model          : Wald 95% intervals\n" + block(
                "life model"
            )
            out += self._activation_line()
        if "coefficients" in parts:
            meaning = self._exp_meaning()
            said = f"exp(coef) is {meaning}" if meaning else ""
            out += "\nCoefficients        : {}\n".format(
                (said + wald).removeprefix("; ")
            ) + coefficient_repr(table.loc["coefficients"])
        if self._by_moments and getattr(self, "data", None) is not None:
            out += (
                "\nBounds              : by the bootstrap alone, as "
                "param_cb(..., method='bootstrap')"
            )
        return out

    def _concordance_risk(self, x: npt.NDArray, Z: Any) -> npt.NDArray:
        # H(t* | Z) at the median time scored: for a family acting through
        # a linear predictor it ranks the rows as that predictor does, with
        # the sign of a higher risk, at every t* (see ``concordance``).
        t = np.full(x.size, np.nanmedian(x))
        # The model's own values: outside an additive model's support at
        # t* the ranking is still the linear predictor's.
        return np.asarray(
            self._eval(self.model.Hf, t, Z, 0.0, raw=True), dtype=float
        )

    def _concordance_data(self) -> tuple | None:
        data = getattr(self, "data", None)
        if data is None or self.is_tvc:
            return None
        return data.x, data.c, data.n, data.Z

    def phi(self, Z: npt.ArrayLike | pd.DataFrame) -> npt.NDArray:
        Z = self._prepare_Z(Z)
        phi = self.reg_model.phi
        if phi is None:
            # Additive-hazards reg models have no multiplier: the
            # covariate effect enters as beta'Z added to the hazard, so
            # phi() is undefined rather than an AttributeError (#277).
            raise NotAvailable(
                "phi() is not defined for additive-hazards models: the "
                "covariate effect is additive (beta'Z on the hazard), "
                "not a multiplier. Read the coefficients, what each "
                "covariate adds to the hazard, from summary(), or compare "
                "hf(x, Z) at two rows of covariates."
            )
        # Relative to the centre for a baseline kept there (#463).
        return phi(self._centred(Z), *self._eval_params()[self.k_dist :])

    def _eval(
        self,
        fn: Any,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        below_support: float,
        grid: bool = False,
        raw: bool = False,
    ) -> npt.NDArray:
        # The shared body of the five distribution functions below: coerce
        # ``x``, resolve DataFrame covariates against the fit-time design,
        # and evaluate the family's function at the fitted parameters. Each
        # named method carried this verbatim.
        if isinstance(x, list):
            x = np.array(x)
        Z = self._prepare_Z(Z)
        shape = None
        if grid:
            # Every time for every row (#488): the pairs, then reshaped.
            rows = covariate_rows(Z, self._n_covariates())
            shape = (rows.shape[0], np.size(x))
            x = np.tile(np.asarray(x, dtype=float).reshape(-1), shape[0])
            Z = np.repeat(rows, shape[1], axis=0)
        else:
            # Rows and times paired (#488); a 1-D Z of an accelerated life
            # model's single stress is one per row (#657), and was a raw
            # broadcast error against the times.
            n_rows = covariate_rows(Z, self._n_covariates()).shape[0]
            check_paired_rows(np.size(x), n_rows)
        Z = self._centred(Z)
        # Below the support (a negative time for a positive distribution)
        # nothing has happened yet: survival 1, and 0 for the others. The
        # distribution functions gave nan there, with a RuntimeWarning, and
        # warned "divide by zero" at 0 itself for the log-based ones, where
        # the value is already right.
        lower = self.distribution.support[0]
        below = np.asarray(x) < lower
        if np.any(below):
            inside = lower + 1.0 if np.isfinite(lower) else 0.0
            x = np.where(below, inside, x)
        with np.errstate(divide="ignore"):
            out = fn(x, Z, *self._eval_params())
        if self._is_additive() and not raw:
            rounded = self._rounded_below_0(x, Z)
            if rounded.any():
                # The baseline's own value, not a hazard of -1e-17
                centre = np.zeros((1, self._n_covariates()))
                with np.errstate(divide="ignore"):
                    own = fn(x, centre, *self._eval_params())
                out = np.where(rounded, own, out)
            outside = self._outside_support(x, Z, ~below)
            if outside is not None:
                out = np.where(outside, np.nan, out)
        if np.any(below):
            out = np.where(below, below_support, out)
        if shape is not None:
            out = np.asarray(out, dtype=float).reshape(shape)
        return out

    def _outside_support(
        self,
        x: npt.ArrayLike,
        Z: npt.NDArray,
        valid: Any = True,
    ) -> npt.NDArray | None:
        """The queried points outside an additive model's support, warned
        of once, or None where there are none (#376, #828).

        The additive model is a distribution only where the hazard
        ``h_0(x) + beta'Z`` and its integral ``H(x | Z)`` are both
        non-negative. The fit keeps every observed point there, but for a
        protective covariate row, or far from the data, either can be
        negative -- ``sf`` above 1, ``ff`` or ``df`` negative -- and on a
        baseline over the whole real line ``H`` is negative far enough
        below 0 for any row with ``beta'Z > 0``: the support starts where
        ``H`` reaches 0. The predictions there are ``nan``.
        """
        with np.errstate(all="ignore"):
            params = self._eval_params()
            h = np.asarray(self.model.hf(x, Z, *params), dtype=float)
            H = np.asarray(self.model.Hf(x, Z, *params), dtype=float)
        valid = np.broadcast_to(valid, h.shape)
        outside = valid & ((h < 0) | (H < 0))
        outside &= ~self._rounded_below_0(x, Z)
        if not outside.any():
            return None
        self._warn_negative_hazard(int(outside.sum()), h.size)
        return outside

    def _rounded_below_0(
        self, x: npt.ArrayLike, Z: npt.NDArray
    ) -> npt.NDArray:
        """Where the additive hazard at ``x`` and the centred rows ``Z``,
        or its integral, is below 0 by rounding alone: ``beta'(Z -
        center)`` is within its rounding error (``_covariate_rounding``)
        of 0. It is no negative hazard: the covariate means of a centred
        fit, worked out again, give -1e-17, and a baseline's hazard can
        be smaller than that at 0 and just after. A row with an effect of
        its own is never one, even where its hazard crosses 0."""
        params = self._eval_params()
        rows = np.asarray(covariate_rows(Z, self._n_covariates()), float)
        with np.errstate(all="ignore"):
            b = rows @ params[self.k_dist :]
            tiny = (b != 0) & (
                np.abs(b) <= self._covariate_rounding(rows, params)
            )
            if not tiny.any():
                return np.zeros(1, dtype=bool)
            h = np.asarray(self.model.hf(x, Z, *params), dtype=float)
            H = np.asarray(self.model.Hf(x, Z, *params), dtype=float)
        return tiny & ((h < 0) | (H < 0))

    def _at_centre_where_rounded(
        self, x: npt.ArrayLike, rows: npt.NDArray, center: Any
    ) -> Any:
        """What a Wald bound at ``x`` and the covariate ``rows`` (as
        given), in the parameterisation about ``center``, reads the
        model's functions through: ``read(fn)`` is ``fn(x, Zc, *params)``,
        with the model's own centre for the row where
        :meth:`_rounded_below_0` holds, and ``fn`` itself where that is
        nowhere."""
        rounded = np.zeros(1, dtype=bool)
        if self._is_additive():
            rounded = self._rounded_below_0(x, self._centred(rows))
        if not rounded.any():
            return lambda fn: fn
        own = np.zeros((1, self._n_covariates()))
        if self.center is not None:
            own = own + self.center
        own = np.asarray(self._centred(own, center), dtype=float)

        def read(fn: Any) -> Any:
            return lambda t, Zc, *p: np.where(
                rounded, fn(t, own, *p), fn(t, Zc, *p)
            )

        return read

    def _warn_negative_hazard(self, count: int, size: int) -> None:
        warnings.warn(
            "The additive hazard h_0(x) + beta'Z or its integral H(x | Z) "
            "is negative at {} of the {} queried points: they are outside "
            "the model's support for those covariates, where it is not a "
            "distribution (sf would exceed 1, or fall and rise again), and "
            "the values there are nan. A bound there is nan too: the "
            "model's value at that covariate row is undefined, so query "
            "rows inside the support. The fit keeps every observed point "
            "inside the support; a proportional hazards model{} "
            "has no such limit.".format(
                count, size, ph_model_named(self.distribution)
            ),
            RuntimeWarning,
            stacklevel=caller_stacklevel(),
        )

    @keeps_query_shape
    def sf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        r"""
        Survival (or Reliability) function for a distribution using the
        parameters found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the survival function
            will be calculated

        Z : array like or DataFrame
            The covariates: one row per value of ``x`` (or a single row,
            broadcast to every ``x``), in the column order used in the fit. A
            model fitted with ``fit_from_df`` also accepts a DataFrame with
            the named (or formula) columns. Other row counts are refused.

        grid : bool, optional
            ``True`` evaluates every ``x`` for every row of ``Z`` (a curve
            per subject, lifelines' ``predict_survival_function``), with
            shape ``(len(Z),) + x.shape``, row ``i`` for row ``i`` of ``Z``
            (#488). Default ``False``: rows and times paired.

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
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.sf([1, 2, 3], [[0], [0], [1]]).round(4)
        array([0.9812, 0.9382, 0.7429])
        """
        return self._eval(self.model.sf, x, Z, 1.0, grid)

    @keeps_query_shape
    def ff(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        r"""
        The cumulative distribution function, or failure function, for a
        distribution using the parameters found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the failure function
            (CDF) will be calculated

        Z : array like or DataFrame
            The covariates: one row per value of ``x`` (or a single row,
            broadcast to every ``x``), in the column order used in the fit. A
            model fitted with ``fit_from_df`` also accepts a DataFrame with
            the named (or formula) columns. Other row counts are refused.

        grid : bool, optional
            ``True`` evaluates every ``x`` for every row of ``Z`` (a curve
            per subject, lifelines' ``predict_survival_function``), with
            shape ``(len(Z),) + x.shape``, row ``i`` for row ``i`` of ``Z``
            (#488). Default ``False``: rows and times paired.

        Returns
        -------

        ff : scalar or numpy array
            The scalar value of the CDF of the distribution if a scalar was
            passed. If an array like object was passed then a numpy array is
            returned with the value of the CDF at each corresponding value in
            the input array.


        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.ff([1, 2, 3], [[0], [0], [1]]).round(4)
        array([0.0188, 0.0618, 0.2571])
        """
        return self._eval(self.model.ff, x, Z, 0.0, grid)

    @keeps_query_shape
    def df(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        r"""
        The density function for a distribution using the parameters found in
        the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the density function
            will be calculated

        Z : array like or DataFrame
            The covariates: one row per value of ``x`` (or a single row,
            broadcast to every ``x``), in the column order used in the fit. A
            model fitted with ``fit_from_df`` also accepts a DataFrame with
            the named (or formula) columns. Other row counts are refused.

        grid : bool, optional
            ``True`` evaluates every ``x`` for every row of ``Z`` (a curve
            per subject, lifelines' ``predict_survival_function``), with
            shape ``(len(Z),) + x.shape``, row ``i`` for row ``i`` of ``Z``
            (#488). Default ``False``: rows and times paired.

        Returns
        -------

        df : scalar or numpy array
            The scalar value of the density function of the distribution if a
            scalar was passed. If an array like object was passed then a numpy
            array is returned with the value of the density function at each
            corresponding value in the input array.


        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.df([1, 2, 3], [[0], [0], [1]]).round(4)
        array([0.0326, 0.0524, 0.1289])
        """
        return self._eval(self.model.df, x, Z, 0.0, grid)

    @keeps_query_shape
    def hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        r"""
        The instantaneous hazard function for a distribution using the
        parameters found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the instantaneous
            hazard function will be calculated

        Z : array like or DataFrame
            The covariates: one row per value of ``x`` (or a single row,
            broadcast to every ``x``), in the column order used in the fit. A
            model fitted with ``fit_from_df`` also accepts a DataFrame with
            the named (or formula) columns. Other row counts are refused.

        grid : bool, optional
            ``True`` evaluates every ``x`` for every row of ``Z`` (a curve
            per subject, lifelines' ``predict_survival_function``), with
            shape ``(len(Z),) + x.shape``, row ``i`` for row ``i`` of ``Z``
            (#488). Default ``False``: rows and times paired.

        Returns
        -------

        hf : scalar or numpy array
            The scalar value of the instantaneous hazard function of the
            distribution if a scalar was passed. If an array like object was
            passed then a numpy array is returned with the value of the
            instantaneous hazard function at each corresponding value in the
            input array.


        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.hf([1, 2, 3], [[0], [0], [1]]).round(4)
        array([0.0332, 0.0559, 0.1735])
        """
        return self._eval(self.model.hf, x, Z, 0.0, grid)

    @keeps_query_shape
    def Hf(
        self,
        x: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        r"""

        The cumulative hazard function for a distribution using the parameters
        found in the ``.params`` attribute.

        Parameters
        ----------

        x : array like or scalar
            The values of the random variables at which the cumulative hazard
            function will be calculated

        Z : array like or DataFrame
            The covariates: one row per value of ``x`` (or a single row,
            broadcast to every ``x``), in the column order used in the fit. A
            model fitted with ``fit_from_df`` also accepts a DataFrame with
            the named (or formula) columns. Other row counts are refused.

        grid : bool, optional
            ``True`` evaluates every ``x`` for every row of ``Z`` (a curve
            per subject, lifelines' ``predict_survival_function``), with
            shape ``(len(Z),) + x.shape``, row ``i`` for row ``i`` of ``Z``
            (#488). Default ``False``: rows and times paired.

        Returns
        -------

        Hf : scalar or numpy array
            The scalar value of the cumulative hazard function of the
            distribution if a scalar was passed. If an array like object was
            passed then a numpy array is returned with the value of the
            cumulative hazard function at each corresponding value in the input
            array.


        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.Hf([1, 2, 3], [[0], [0], [1]]).round(5)
        array([0.01895, 0.0638 , 0.29716])
        """
        return self._eval(self.model.Hf, x, Z, 0.0, grid)

    @keeps_query_shape
    def qf(
        self,
        p: npt.ArrayLike,
        Z: npt.ArrayLike | pd.DataFrame,
        *,
        grid: bool = False,
    ) -> npt.NDArray:
        r"""
        The quantile function: the time by which a proportion ``p`` of the
        units with covariates ``Z`` have failed, ``ff(qf(p, Z), Z) = p``
        (the B10 life of a unit is ``qf(0.1, Z)``; #571).

        Parameters
        ----------

        p : array like or scalar
            The probabilities, in [0, 1].

        Z : array like or DataFrame
            The covariates, paired with ``p`` as :meth:`sf` pairs them with
            ``x``: one row per probability (or a single row for every
            probability, or a single probability for every row). A model
            fitted with ``fit_from_df`` also accepts a DataFrame.

        grid : bool, optional
            ``True`` gives every ``p`` for every row of ``Z``, with shape
            ``(len(Z),) + p.shape``. Default ``False``: rows and
            probabilities paired.

        Returns
        -------

        qf : scalar or numpy array
            The quantiles.

        Notes
        -----
        The quantile is the time at which :math:`H(t \mid Z)` reaches
        :math:`-\log(1 - p)`. With the log-linear link it is in closed
        form, from the baseline's own inverse: proportional hazards
        :math:`H_0^{-1}(-\log(1 - p)\, e^{-\beta' Z})`, accelerated
        failure time :math:`Q_0(p)\, e^{-\beta' Z}`, proportional odds
        the baseline's quantile at the odds :math:`e^{\beta' Z}
        p / (1 - p)`, and additive hazards on an Exponential baseline
        :math:`-\log(1 - p) / (\lambda + \beta' Z)`, for a Weibull,
        Exponential, Gumbel, Logistic, LogLogistic, Normal, LogNormal or
        Gamma baseline. Any other model (a custom link, an accelerated
        life or distributional model, another baseline) is inverted from
        its own cumulative hazard, solved to a relative ``1e-12`` for
        every probability at once. ``qf(0, Z)`` is the start of the
        distribution's support and ``qf(1, Z)`` its end; a probability
        outside [0, 1] gives NaN with a warning, as for the univariate
        models, and NaN gives NaN. Where the hazard of an additive model
        turns negative the cumulative hazard is not monotone, and the
        quantile is one of its crossings (``hf`` warns there).

        Examples
        --------

        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> b10 = model.qf(0.1, [[0], [1]])
        >>> b10.round(4)
        array([2.6636, 1.6593])
        >>> model.ff(b10, [[0], [1]]).round(12)
        array([0.1, 0.1])
        """
        u = np.asarray(p, dtype=float)
        Z = self._prepare_Z(Z)
        rows = covariate_rows(Z, self._n_covariates())
        shape = None
        if grid:
            shape = (rows.shape[0], u.size)
            u = np.tile(u, shape[0])
            rows = np.repeat(rows, shape[1], axis=0)
        else:
            check_paired_rows(u.size, rows.shape[0], at="probability")
            size = max(u.size, rows.shape[0])
            u = np.broadcast_to(u, (size,))
            rows = np.broadcast_to(rows, (size, rows.shape[1]))
        params = self._eval_params()
        rows = np.asarray(self._centred(rows), dtype=float)
        rows = self._without_rounding(rows, params)
        outside = warn_outside_unit_interval(u)
        u = np.where(outside, np.nan, u)
        out = times_at_probability(self, params, rows, u)
        if self._is_additive():
            finite = np.isfinite(out)
            beyond = self._outside_support(
                np.where(finite, out, 0.0), rows, finite
            )
            if beyond is not None:
                out = np.where(beyond, np.nan, out)
        if shape is not None:
            out = out.reshape(shape)
        return out

    def mean(self, Z: npt.ArrayLike | pd.DataFrame) -> Any:
        r"""
        The mean life of a unit with covariates ``Z``,
        :math:`\int_0^\infty S(t \mid Z)\, dt` (#662): an accelerated
        life model's MTTF at use conditions.

        An accelerated life model's distribution at a stress is the
        baseline's with its life parameter given by the life model, whose
        mean is the distribution's closed form. Every other family's is
        :meth:`mean_tvc` at the constant covariates
        (``mean_tvc(StepSchedule.constant(row))``), an adaptive integral
        of :meth:`sf`, which agrees with a closed form to about ``1e-9``.
        A survival that levels off above 0 (a hazard that dies away) has
        an infinite mean, returned with a warning, as :meth:`mean_tvc`
        does; a missing covariate gives ``nan``.

        Parameters
        ----------
        Z : array like or DataFrame
            One covariate row (a scalar for a one-covariate model), or one
            row per unit; a model fitted with ``fit_from_df`` also takes a
            DataFrame.

        Returns
        -------
        mean : float or numpy array
            The mean life of each row: a number for one row.

        Examples
        --------
        >>> import numpy as np
        >>> from scipy.special import gamma
        >>> from surpyval import AcceleratedLife, Weibull
        >>> from surpyval.life_models import Power
        >>> np.random.seed(1)
        >>> stress = np.repeat([20.0, 30.0, 40.0], 40)
        >>> x = Weibull.random(120, 10, 3) * (100.0 / stress)
        >>> model = AcceleratedLife(Weibull, Power).fit(x, Z=stress)
        >>> _, shape, a, n = model.params
        >>> mttf = model.mean(10.0)
        >>> bool(np.isclose(mttf, a * 10.0**n * gamma(1 + 1 / shape)))
        True
        >>> model.mean([10.0, 20.0]).round(2)
        array([73.93, 41.64])
        """
        rows = covariate_rows(self._prepare_Z(Z), self._n_covariates())
        out = np.full(rows.shape[0], np.nan)
        known = np.all(np.isfinite(rows), axis=1)
        if self._is_accelerated_life():
            params = self._eval_params()
            # Every fittable distribution has its mean in closed form.
            dist = cast(Any, self.distribution)
            for j in np.flatnonzero(known):
                dist_params = self.model._dist_params_at(rows[j], params)
                out[j] = float(dist.mean(*(float(v) for v in dist_params)))
        elif is_discrete(self.distribution):
            rows_c = np.asarray(self._centred(rows[known]), dtype=float)
            out[known] = self._mean_at(rows_c, self._eval_params())
        else:
            from .tvc_schedule import StepSchedule

            for j in np.flatnonzero(known):
                out[j] = self.mean_tvc(StepSchedule.constant(rows[j]))
        return out[0] if out.size == 1 else out

    def _without_rounding(
        self, rows_c: npt.NDArray, params: Any, center: Any = None
    ) -> npt.NDArray:
        """The centred covariate rows ``rows_c`` (about ``center``, the
        model's by default) with each one of an additive hazards model
        where ``beta'(Z - center)`` is below 0 by no more than its rounding
        error (``_covariate_rounding``) taken as the centre itself, where
        it is 0. A hazard read as negative by rounding alone, where the
        baseline's is smaller still, made what is read along a path, the
        mean and a far quantile ``nan`` or ``-inf`` at the covariate means
        of a centred fit. Not on a baseline whose least hazard is above 0,
        which the rounding cannot make negative."""
        params = np.asarray(params, dtype=float)
        if not self._is_additive() or self._hazard_floor(params)[0] == "param":
            return rows_c
        rows_c = np.asarray(rows_c, dtype=float)
        with np.errstate(invalid="ignore"):
            b = rows_c @ params[self.k_dist :]
            snap = (b < 0) & (
                b >= -self._covariate_rounding(rows_c, params, center)
            )
        if not np.any(snap):
            return rows_c
        return np.where(np.asarray(snap)[..., None], 0.0, rows_c)

    def likelihood_ratio_test(self) -> dict:
        """
        The global likelihood-ratio test of the model: do the covariates,
        taken together, explain anything? The null model is the baseline
        distribution fitted to the same data (every coefficient 0, where
        no covariate has an effect); twice the gain in the log-likelihood
        is chi-squared on the number of estimated coefficients when none
        has an effect. It is the "Chisq" line of R's ``survreg`` printout.

        Available for the proportional hazards, accelerated failure time,
        proportional odds and additive hazards families with their
        built-in links; an accelerated life model is refused, since its
        life model has no "no effect" value in general.

        For an additive hazards model the chi-squared distribution can be
        the wrong one, and the p-value too small: where the fit is on the
        boundary of its support, which it warns of, and more generally on a
        baseline whose hazard starts from 0, such as a Weibull of shape 2 or
        more (:doc:`/regression/parametric`).

        Returns
        -------
        dict
            ``{"statistic", "df", "p_value", "log_likelihood",
            "log_likelihood_null"}``.

        Raises
        ------
        ValueError
            For an accelerated life model or a custom link, a model
            restored with ``from_dict`` (it does not carry the data), or
            one with no estimated coefficient. For a fit with weights
            ``w`` (a ``WeightedRefusal``): the ratio of a weighted
            pseudo-likelihood is not chi-squared; use the Wald tests of
            :meth:`summary`, on the robust covariance.

        Examples
        --------
        >>> from surpyval import WeibullAFT
        >>> from surpyval.datasets import load_rossi_static
        >>> df = load_rossi_static()
        >>> Z = df[["fin", "age", "race", "wexp", "mar", "paro", "prio"]]
        >>> model = WeibullAFT.fit(df["week"], Z.values, c=1 - df["arrest"])
        >>> res = model.likelihood_ratio_test()
        >>> round(res["statistic"], 2), res["df"]
        (33.42, 7)
        """
        from ._global_test import parametric_likelihood_ratio_test

        return parametric_likelihood_ratio_test(self)

    def _wald_that_stays(self, name: str, given: dict) -> Any:
        """Which Wald bounds of a fit with no finite maximum do not depend
        on what ran off (``utils.wald_maximum``), from the fit's record of
        it: ``_ran_off`` has the argument. None where the fit has no record,
        or found a shape, an offset or a life model's parameter running off,
        with which everything moves; nor for an additive hazard, whose
        predictor is not a unit's place in its lifetime."""
        names = list(self.parameter_names)
        param = name == "param_cb" and given.get("Z") is None
        if param and given["name"] in self._held():
            return True
        off = {names.index(k) for k in self._ran_off if k in names}
        coefficients = [i for i in off if i >= self.k_dist]
        if not coefficients or len(off) == len(names) or self._is_additive():
            return False
        if not param and given.get("Z") is None:
            # (covariates given as a schedule)
            return False
        columns = self._columns_of(coefficients)
        data = self._rows_fitted()
        if not at_its_limit(self, columns, data):
            return False
        if len(coefficients) == len(off) and np.any(
            failures_at(columns, data["Z"], data["c"]) != 0
        ):
            # The baseline is that of Z = 0, where nobody failed, so it ran
            # off too, and the fit did not say which of its parameters
            return False
        with taking_the_limit():
            limit = self._limit_state()
        if limit is None or not np.all(np.isfinite(limit[2])):
            return False
        if param:
            return (
                given["name"] in names and given["name"] not in self._ran_off
            )
        rows = covariate_rows(
            self._prepare_Z(given["Z"]), self._n_covariates()
        )
        return rows_that_stay(rows, columns, data["Z"], data["c"])

    def _ways_without_wald(self, name: str, given: dict) -> str:
        """The likelihood-ratio bound, where this fit has it."""
        from ._bootstrap import bound_method

        if self._restored or getattr(self, "data", None) is None:
            return ""
        try:
            self._refuse_weighted_method("lr")
            bound_method(self, name, "lr", bca=True)
        except ValueError:
            return ""
        return "method='lr'"

    def _rows_fitted(self) -> Any:
        """The rows of the fit for :func:`_ran_off.at_its_limit`, or ``None``
        where it cannot judge them: a model without its data, covariates that
        change over a unit's life, or units only known of if they failed by
        an age."""
        data = getattr(self, "data", None)
        if data is None or self.is_tvc or getattr(data, "Z", None) is None:
            return None
        t = np.asarray(data.t, dtype=float)
        if np.any(np.isfinite(t[:, 1])):
            return None
        return {k: getattr(data, k) for k in "xZcn"} | {"tl": t[:, 0]}

    def _columns_of(self, coefficients: list[int]) -> set[int]:
        """The columns of ``Z`` that the coefficients at these places in
        ``params`` multiply."""
        return {i - self.k_dist for i in coefficients}

    def _wald_tested(self) -> list[int]:
        """The positions in ``params`` that :attr:`p_values` tests against
        0: the coefficients of a linear predictor, or an accelerated life
        model's unbounded life-model parameters."""
        n = len(self.params)
        if self._is_linear_predictor():
            return list(range(self.k_dist, n))
        if self._is_accelerated_life():
            bounds = self._parameter_bounds()
            return [
                i
                for i in range(self.k_dist, n)
                if tuple(bounds[i]) == (None, None)
            ]
        return []

    @property
    def p_values(self) -> npt.NDArray:
        r"""
        Wald p-values, as ``CoxPH``'s ``p_values`` (#662):
        :math:`2 (1 - \Phi(|\theta / se(\theta)|))` for each covariate
        coefficient, in the order of ``params`` and :attr:`parameter_names`
        (the ``p`` column of :meth:`summary`). The baseline distribution's
        parameters are not tested against 0, and are ``nan``; so are a
        fixed or aliased coefficient, and every entry of a model without
        standard errors. An accelerated life model has its unbounded
        life-model parameters tested (a power, an activation energy: 0 is
        no stress effect), not its positive constants.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> model.p_values.round(4)
        array([   nan,    nan, 0.0001])
        """
        return self._p_values_from(self._summary_se())

    def robust_p_values(
        self, cluster: npt.ArrayLike | None = None
    ) -> npt.NDArray:
        r"""
        Wald p-values on the robust (sandwich) standard errors,
        :meth:`robust_standard_errors`: :attr:`p_values` with them in place
        of the model-based ones, the ``p`` column of
        ``summary(robust=True, cluster=cluster)``. Use it with ``cb``,
        ``quantile_cb`` and ``param_cb`` given ``robust=True``, so that
        every number about a coefficient rests on one covariance.

        Parameters
        ----------
        cluster : array_like, optional
            A cluster label for each row given to the fit (as for
            :meth:`robust_covariance`).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> bool(np.isnan(model.robust_p_values()[:2]).all())
        True
        """
        return self._p_values_from(self._robust_summary_se(cluster))

    def _p_values_from(self, se: npt.NDArray) -> npt.NDArray:
        """:attr:`p_values` on the standard errors ``se``."""
        params = np.asarray(self.params, dtype=float)
        out = np.full(params.shape, np.nan)
        tested = self._wald_tested()
        if tested:
            from scipy.stats import norm

            with np.errstate(all="ignore"):
                z = params[tested] / se[tested]
                out[tested] = 2 * norm.sf(np.abs(z))
        return out

    def coverage_check(
        self,
        x: Any = None,
        Z: Any = None,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = None,
        n_sim: int = 1000,
        design: Any = None,
        n_boot: int = 200,
        bound_options: dict | None = None,
        random_state: Any = None,
    ) -> CoverageCheck:
        r"""
        Check the coverage of one of this model's bounds by simulation,
        with this model as the truth: the plain parametric models'
        :meth:`~surpyval.univariate.parametric.parametric.Parametric.coverage_check`,
        with the data's covariates.

        ``n_sim`` data sets are drawn from the fitted model with the
        data's design: the same units, **each at its own observed
        covariate row** (a row of count ``n = k`` is ``k`` units), and the
        same censoring (``design``, below). The model is refitted to each
        by its own fitter (with its fixed parameters and its centring of
        the covariates), the bound asked for is computed on each refit,
        and the share of those bounds that hold the fitted model's value
        is the coverage, with its Monte Carlo standard error. A fit from
        a DataFrame or a formula is refitted to the same design matrix,
        its named (and fixed) parameters matched by position. A
        Royston-Parmar fit's knots, where its fitter placed them, are
        placed again by the same rule on each simulated data set, as a
        user refitting would; knots given to the fitter are kept (the fit
        records which; for one that did not, they are read as placed
        where they equal the rule's). The result's ``note`` says which.

        It measures the coverage **at the fitted parameters and at the
        observed covariates**, not at the unknown true parameters, nor for
        another design of the covariates. It checks one bound at one
        design and does not replace the package's own correctness tests.

        Parameters
        ----------
        x : array like, str or None
            What is bounded, by ``on``: the times (a function), the
            parameter's name (``on="param"``), the probabilities
            (``on="quantile"``), or nothing (``on="mean"``).
        Z : scalar, array like, Series or DataFrame, optional
            The one covariate row the bound is checked at, as the bound
            takes it (a number for a one-covariate model, a 1-D row,
            ``[[...]]``, or, for a fit with named covariates, a Series,
            dict or one-row DataFrame read by name): needed for a
            function, a quantile and the mean; not for a parameter. The
            result records it (``Z``).
        on : str, optional
            ``"sf"``, ``"ff"``, ``"Hf"``, ``"hf"`` or ``"df"`` (:meth:`cb`),
            ``"param"`` (:meth:`param_cb`), ``"quantile"``
            (:meth:`quantile_cb`) or ``"mean"`` (:meth:`mean_cb`).
            Defaults to ``"sf"``.
        alpha_ci, bound, method, n_boot :
            The bound's own, passed to it; ``method=None`` is its
            default. ``n_boot`` is 200, not the bounds' 1000: there are
            ``n_sim * n_boot`` refits.
        n_sim : int, optional
            The simulated data sets. Defaults to 1000.
        design : str, float or array like, optional
            The censoring to simulate, read from the data over the whole
            sample unless given, as for the plain models: complete, type
            I, type II, or random censoring, drawn from the reverse
            Kaplan-Meier estimate of the whole sample -- which assumes the
            censoring does not depend on the covariates; the result's
            ``note`` says so. Name one to override, or give a censoring
            time (type I) or one censoring time per unit, in the order of
            the rows given to the fit (for a fit of one row a unit, none
            dropped).
        bound_options : dict, optional
            Further keywords of the bound (``robust=True``, say). Its
            ``cluster`` labels rows of the user's data, which the
            simulated data sets do not have, and is refused.
        random_state : int or numpy.random.Generator, optional
            The seed; ``None`` draws from numpy's global generator.

        Returns
        -------
        CoverageCheck
            As the plain models' check returns, with ``note`` naming the
            assumption of a random-censoring design.

        Raises
        ------
        ValueError
            For a design the check cannot reproduce yet -- time-varying
            covariates, truncated or left- or interval-censored data, a
            weighted or penalised fit, a distributional, mixture-cure,
            zero-inflated or promotion-time regression, the proportional
            odds, additive hazards and accelerated life families, a
            discrete or custom baseline, an offset or limited-failure
            regression, aliased coefficients, a model without its data --
            saying why and what to use instead; for an argument it does
            not take (``bound_options={"cluster": ...}`` among them);
            for what the bound refuses on this model, before anything is
            simulated; and when no replicate produced a bound.
        TypeError, AttributeError, NameError
            Raised on a replicate: an error in code, propagated.

        Notes
        -----
        Misses and refusals follow the plain models' rule: a replicate
        whose simulation or refit raised, whose bound raised (anything
        but the three types above), or whose bound is ``nan`` is a miss in
        the denominator, counted by kind, with one warning at the end.

        Examples
        --------
        The Wald bound on the coefficient of an exponential AFT model
        with two groups of ten, complete data:

        >>> import numpy as np
        >>> import surpyval as surv
        >>> Z = np.repeat([[0.0], [1.0]], 10, axis=0)
        >>> x = surv.Exponential.random(20, 0.1, random_state=3)
        >>> model = surv.ExponentialAFT.fit(x * np.exp(0.7 * Z[:, 0]), Z=Z)
        >>> check = model.coverage_check("coef_0", on="param", n_sim=100,
        ...                              random_state=1)
        >>> check.design, check.n
        ('complete', 20)

        Survival at 10 for the second group:

        >>> check = model.coverage_check([10.0], Z=[[1.0]], n_sim=100,
        ...                              random_state=1)
        >>> check.truth.round(3)
        array([0.61])
        """
        check_alpha_ci(alpha_ci)
        from surpyval.univariate.parametric._coverage_check import (
            coverage_check,
        )

        return coverage_check(
            self,
            x,
            on,
            alpha_ci,
            bound,
            method,
            n_sim,
            design,
            n_boot,
            bound_options,
            random_state,
            Z=Z,
        )

    def bound_check(
        self,
        x: Any = None,
        on: str = "param",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str | None = "lr",
        values: Any = None,
        bound_options: dict | None = None,
        Z: npt.ArrayLike | pd.DataFrame | None = None,
    ) -> BoundCheck:
        r"""
        Check one bound, on a parameter or on a function of them: hold it
        at the bound, refit everything else, and see how much worse the fit
        gets.

        The refit is the fitter's ``fit`` on the model's own data with the
        parameter added to ``fixed=``, so it uses none of the code that
        computed the bound. A function (``on=``) is held by a refit of its
        own, over every parameter with the function kept at the bound,
        which uses none of that code either. Twice the fall in the
        log-likelihood, ``2 * (neg_ll(held) - neg_ll(fit))``, is the
        bound's *drop*. The
        likelihood-ratio region is the values whose drop is within the
        chi-squared critical value (one degree of freedom), so at a
        likelihood-ratio bound the drop is that critical value: 3.8415 at
        a two-sided 95% bound. A smaller drop means the region goes on
        past the bound; a larger one that the bound is past the region,
        or that the held refit stopped short of its maximum.

        **What it does not show.** A matching drop shows that the bound is
        on the region's edge, not that no other piece of the region lies
        further out. ``values=`` is how to look: hold it at values past
        the bound, and one that is inside the region is said so. Nor does
        it say how often such a bound holds the truth, which
        :meth:`coverage_check` measures.

        Parameters
        ----------
        x : str or float, optional
            What to check. With ``on="param"``, the parameter, by name, as
            :meth:`param_cb` takes it: a baseline parameter or a
            coefficient that was estimated. With a function, one time;
            with ``on="quantile"``, one probability; with ``on="mean"``,
            leave it out.
        on : str, optional
            What is bounded: ``"param"`` (:meth:`param_cb`, the default),
            ``"sf"``, ``"ff"``, ``"Hf"``, ``"hf"`` or ``"df"``
            (:meth:`cb`), ``"quantile"`` (:meth:`quantile_cb`) or
            ``"mean"`` (:meth:`mean_cb`). ``"R"`` and ``"F"`` are other
            names of ``"sf"`` and ``"ff"``, as in :meth:`cb`.
        alpha_ci : float, optional
            The bound's significance level. Defaults to 0.05.
        bound : ('two-sided', 'lower', 'upper'), optional
            The bound's side. Defaults to two-sided, each side checked. A
            one-sided bound expects the critical value of its own tail
            (2.7055 at 0.05, and 0 at 0.5, where it is the estimate).
        method : str, optional
            The bound's method, any that bound takes. ``"lr"`` (the
            default) has an expected drop and a verdict. Another
            (``"wald"``, ``"bootstrap"``, ``"bca"``) has neither: its
            p-value says what level the likelihood gives that bound.
            ``None`` is the bound's own default.
        values : float or array like, optional
            Further values to hold it at: past a bound, or
            inside one that is open or that warned.
        bound_options : dict, optional
            Further keywords for the bound, such as ``{"n_boot": 999,
            "random_state": 1}``.
        Z : array like, optional
            The one covariate row a function is bounded at, as :meth:`cb`
            takes it. Not taken with ``on="param"``.

        Returns
        -------
        BoundCheck
            For each side of the bound and each of ``values``: the value
            held, the drop, its p-value and the verdict (``status``, and
            in words ``verdicts``), with ``agrees`` for the whole.
            ``print`` shows them as a table and ``plot`` draws them.

        Raises
        ------
        ValueError
            For a model without its data, a fit with weights, a
            parameter that was fixed or aliased, or that ``fixed=`` cannot
            hold, more than one time, probability or covariate row, a value
            outside the range of what is held, and whatever the bound
            itself refuses, with its message.

        Notes
        -----
        The refit with a parameter held is started from the model's
        estimate as well as from the fit's own start, and the better kept;
        where neither reaches a verified maximum it is followed from the
        estimate to the bound in steps. The refit with a function held is
        followed there in steps and started from points around the
        estimate too, and is a verified maximum where no step along the
        parameters that keep the function at its value finds a better fit.

        A drop agrees within 1e-4 of the one expected (and 1e-6 beyond
        it). A bound short of its region, or past it, by 1% of its
        distance from the estimate does not agree on an ordinary fit. On
        a side so flat that this changes the drop by less (an ExpoWeibull
        whose bound is 1e13 times its estimate) the check cannot tell the
        two apart.

        The verdicts of a likelihood-ratio bound (``status``):
        ``"agrees"``, ``"short"`` and ``"past"`` as above; ``"open"``, the
        edge of its space (0, ``inf``, an end the data set, or the most
        or the least a function can be: an Exponential's density at a
        time has a highest value over its rate), which is not judged;
        ``"not held"``, an upper bound of 0, or a lower one with all of
        its space below it: it cannot be held itself, so hold ``values``
        past it, where one inside the region shows that it is short;
        ``"better fit"``, the held refit fits better than the model, so
        the model is not at its maximum;
        ``"not confirmed"``, the held refit reached no verified maximum.
        A refit that stops short gives too large a drop, never too small,
        so ``"short"`` holds whatever the refit reached.

        The p-value is the chi-squared one, so a one-sided likelihood-ratio
        bound at ``alpha_ci`` has the p-value ``2 * alpha_ci``.

        The refit is on the model's own rows: its covariates, censoring
        and truncation, the start-stop rows of a ``fit_tvc`` fit, the
        centre of a ``center=True`` one, a spline baseline's knots and the
        parameters already fixed. Where the parameter checked is the only
        one free, the likelihood is taken there without a fit.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as surv
        >>> x = [2.9, 4.4, 5.8, 6.7, 8.1, 9.0, 10.4, 11.9, 13.6, 17.2]
        >>> Z = np.array([1, 1, 0, 1, 0, 1, 0, 0, 1, 0])
        >>> model = surv.WeibullPH.fit(x, Z)
        >>> check = model.bound_check("coef_0")
        >>> check.held.round(3), check.drop.round(4)
        (array([-0.557,  2.05 ]), array([3.8415, 3.8415]))
        >>> check.agrees
        True

        A bound on a function at a covariate row, the median here:

        >>> check = model.bound_check(0.5, on="quantile", Z=[1.0])
        >>> check.held.round(2), check.drop.round(4)
        (array([ 4.6 , 11.26]), array([3.8415, 3.8415]))
        """
        check_alpha_ci(alpha_ci)
        if on == "quantile" and is_discrete(self.distribution):
            raise ValueError(
                "bound_check does not take a quantile on a discrete "
                f"baseline ({self.distribution.name}): it moves in steps, so "
                "it cannot be held at a value. A bound k on it is read from "
                "the bounds on ff: check those with bound_check(k, on='ff', "
                "Z=...)."
            )
        from surpyval.univariate.parametric._bound_check import bound_check

        return bound_check(
            self, x, on, alpha_ci, bound, method, values, bound_options, Z
        )

    def random(
        self,
        size: int,
        Z: npt.ArrayLike | pd.DataFrame,
        random_state: Any = None,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        r"""

        A method to draw random samples from the distributions using the
        parameters found in the ``.params`` attribute.

        Parameters
        ----------
        size : int
            The number of random samples to draw for each covariate row
            (for each distinct stress, for an accelerated life model).

        Z : scalar or array like
            The covariate row(s) (or stress value(s)) at which to draw: one
            row per covariate vector, or a scalar / 1-D array of stresses
            for a single-stress accelerated life model.

        random_state : None, int or numpy.random.Generator, optional
            The seed of the draw. ``None`` (the default) draws from numpy's
            global generator, so ``np.random.seed`` reproduces it; an int
            or a ``Generator`` gives a stream of its own, which neither
            depends on nor advances the global one.

        Returns
        -------
        x : numpy array
            The ``size`` draws for each row, concatenated row by row.
        Z : numpy array
            A 2-D array giving the covariate row each draw was made at.


        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> np.random.seed(1)
        >>> x_rand, Z_rand = model.random(5, Z[:1])
        >>> x_rand.round(3)
        array([ 8.919,  5.095, 33.929, 10.666, 13.97 ])
        >>> model.random(3, Z[:1], random_state=0)[0].round(3)
        array([ 6.111, 11.235, 18.691])
        >>> Z_rand
        array([[0.],
               [0.],
               [0.],
               [0.],
               [0.]])
        """
        # Dispatch to the regression fitter's own covariate-aware sampler
        # (#261): the previous implementation ignored ``Z`` entirely and
        # read LFP/ZI attributes regression fits never set, so it crashed
        # on every path.
        Z = self._prepare_Z(Z)
        if hasattr(self.model, "random"):
            if not self._has_center():
                return self.model.random(
                    size, Z, *self._eval_params(), random_state=random_state
                )
            # A baseline at the covariate means (#463): draw at Z - center
            # and report the rows as given.
            x, Z_out = self.model.random(
                size,
                self._centred(Z),
                *self._eval_params(),
                random_state=random_state,
            )
            return x, Z_out + self.center
        raise NotAvailable(
            f"random() is not implemented for {self.kind} models. Draw "
            "by inversion instead: qf(u, Z) at uniform random numbers u."
        )

    def _require_data(self, what: str) -> None:
        """Refuse, by name, an operation that needs the fitted data.

        A model rebuilt by :meth:`from_dict` keeps its parameters, stored
        covariance and log-likelihood but not the data it was fitted to,
        and used to fail with ``AttributeError: no attribute 'data'``.
        """
        if getattr(self, "data", None) is None:
            raise ValueError(
                "{} needs the data the model was fitted to, which a model "
                "restored with from_dict / from_json, or built with "
                "with_params, does not carry. Call it on the fitted model, "
                "or refit.".format(what)
            )

    # neg_ll/aic/bic/aic_c come from InformationCriteriaMixin.
    def _ic_sample_size_from_data(self) -> float:
        self._require_data("bic() / aic_c()")
        # The observed failures (exact, left- or interval-censored), as for
        # every model's BIC and AIC_c (ic_sample_size); only exact failures
        # were counted here, unlike the univariate models. A
        # time-varying-covariate fit has one row per interval, but only a
        # subject's last interval can end in a failure, so the count is
        # unchanged by splitting its time into more intervals; the fallback
        # for data with no failure counts subjects, not interval rows.
        # (of a user's own fitter the law at the start of life is not known)
        users = getattr(self, "_users_fitter", False)
        law = None if users else self.distribution
        return ic_sample_size(
            self.data.c,
            self.data.n,
            n_rows=self._ic_n_total,
            t=self.data.t,
            silent=silent_rows(self.data, law),
        )

    # ``self.k`` is the number of estimated parameters, so the AIC/BIC
    # penalties and the AIC_c correction all use it (the mixin's defaults).
    # Fixed parameters -- and the accelerated-life placeholder for the life
    # parameter -- used to be counted as well.

    @property
    def parameter_names(self) -> list:
        """
        Names of ``params``, in order: the distribution's parameters, then
        the covariate coefficients (or life-model parameters). The list
        lines up with ``params``, :meth:`covariance` and
        :meth:`standard_errors` entry by entry, fixed parameters included.
        In an accelerated life model the slot named by ``life_parameter``
        is a placeholder, not a fitted value, and is named too.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> x = np.array([1.0, 2, 3, 4, 5, 6, 7, 8])
        >>> Z = np.array([0.0, 1, 0, 1, 0, 1, 1, 0])
        >>> model = WeibullPH.fit(x=x, Z=Z)
        >>> model.parameter_names
        ['alpha', 'beta', 'coef_0']
        """
        dist_names = list(self.distribution.parameter_names)
        phi_map = self.reg_model.phi_param_map
        phi_names = [
            k for k, _ in sorted(phi_map.items(), key=lambda kv: kv[1])
        ]
        return dist_names + phi_names

    @property
    def covariance_names(self) -> list[str]:
        """
        The names of the rows (and columns) of :meth:`covariance`, in its
        order: :attr:`parameter_names`, the distribution's parameters then
        the covariate coefficients (or life-model parameters), fixed
        parameters included (with zero rows) and an accelerated life
        model's placeholder for its life parameter too. A draw from
        :meth:`covariance` in this order is what :meth:`with_params`
        takes.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> x = np.array([1.0, 2, 3, 4, 5, 6, 7, 8])
        >>> Z = np.array([0.0, 1, 0, 1, 0, 1, 1, 0])
        >>> WeibullPH.fit(x=x, Z=Z).covariance_names
        ['alpha', 'beta', 'coef_0']
        """
        return list(self.parameter_names)

    @property
    def other_peaks(self) -> list[OtherPeak]:
        """The other peaks of the likelihood that are known, the highest
        first, each with its ``params``, in the order of the fit's own, and
        how far its log-likelihood is ``below`` that of the fit (less than 0
        where the search could not settle at a higher one, or the data are
        not known to have a best answer: the fit warns of it, its ``maximum``
        ``"local maximum"``).

        On truncated data a likelihood can have more than one. They are
        looked for along the shape or spread in the regressions that have
        one best value of the other parameters at each: a Weibull in
        proportional hazards or accelerated failure time and a Gumbel in
        proportional hazards where no unit is in the data only because it
        failed by some age, or where the covariates only name groups, one for
        each coefficient and one more; and a LogNormal in accelerated failure
        time, and a Normal or LogNormal accelerated life model, on any data.
        An Exponential or a Rayleigh has no shape: with right truncation its
        peaks are looked for along the coefficient, or, with more covariates
        than one, from up to 48 places.

        The list has every peak that the search reached: an empty one means
        that no other is known, not that there is none. The search can fail,
        leaves out a peak more than 30 lower in log-likelihood, and of more
        than 1,000 rows follows only about 1,000, and looks with all of them
        where those have a peak. For every other fit the list has at most the
        one peak that the fit was first at, and left for a higher.

        Examples
        --------
        Two groups of units found failed or still running, some of them only
        in the data because they failed in a window:

        >>> import warnings
        >>> import numpy as np
        >>> from surpyval import WeibullPH
        >>> inf = np.inf
        >>> x = np.array([[5, 5], [10, 10], [10, 10], [150, 150], [5, 250],
        ...               [5, 250], [5, 5], [10, 10]])
        >>> c = np.array([-1, -1, -1, -1, 2, 2, 1, 1])
        >>> n = np.array([2, 20, 4, 60, 12, 7, 65, 30])
        >>> t = np.array([[0, 600], [0, 30], [0, 600], [0, 600], [0, 600],
        ...               [2, inf], [2, inf], [2, inf]])
        >>> with warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")
        ...     model = WeibullPH.fit(
        ...         np.r_[x, 2 * x], Z=np.repeat([0, 1], 8), c=np.r_[c, c],
        ...         n=np.r_[n, n], t=np.r_[t, 2 * t],
        ...     )
        >>> model.params.round(2)
        array([36.23,  0.91, -0.63])
        >>> for peak in model.other_peaks:
        ...     print(peak.params.round(2), round(peak.below, 2))
        [679.47   0.13  -0.09] 1.38
        [11.24  4.58 -3.17] 9.64
        """
        return list(self._other_peaks)

    def _estimates(self) -> npt.NDArray:
        """The fitted parameters in the order of
        :attr:`covariance_names` (``params``; an aliased coefficient is
        ``nan``)."""
        return np.array(self.params, dtype=float)

    #: What a model built by :meth:`with_params` does not keep: the data,
    #: the fit and everything computed from them.
    _FIT_STATE = (
        "data",
        "res",
        "maximum_gap",
        "_other_peaks",
        "_n_optima",
        "_optima_of",
        "_optima_proven",
        "fun",
        "_neg_ll",
        "_aic",
        "_bic",
        "_aic_c",
        "_ic_n",
        "_ic_n_total",
        "n_subjects",
        "_data_summary",
        "_restored_covariance",
        "_restored_inference",
        "_fit_centring",
        "_information",
        "_solved_covariance",
        "optimizer",
        "_covariance_cache",
        "_lr_searches",
        "_bootstrap_refits",
        "how",
        "penalty",
        "weighted",
        "effective_n",
        "_too_few_units",
        "_untold",
        "_too_few_for_robust",
        "_untold_for_robust",
        "_restored_untold",
        "maximum_gap",
        "_no_highest_point",
        "held_at",
        "_restored",
    )

    def _check_with_params(self, values: npt.NDArray, held: set) -> None:
        """Refuse parameters that are not finite or are outside their
        support (a draw from the covariance can put a positive one below
        0): the model would predict ``nan`` there without a word."""
        names = self.covariance_names
        bounds = self._parameter_bounds()
        bad = []
        for i, (lower, upper) in enumerate(bounds):
            if i in held:
                continue
            v = values[i]
            if not np.isfinite(v):
                bad.append(f"{names[i]} = {v} (not finite)")
            elif (lower is not None and v <= lower) or (
                upper is not None and v >= upper
            ):
                bad.append(
                    "{} = {:.6g} (outside ({}, {}))".format(
                        names[i], v, lower, upper
                    )
                )
        if bad:
            raise ValueError(
                "with_params got parameters the model is not defined at: "
                "{}. A draw from covariance() can fall outside a "
                "parameter's support where its standard error is large; "
                "draw on a scale that keeps it inside (the log of a "
                "positive parameter), or fit with center=True, whose "
                "baseline parameters are better determined.".format(
                    "; ".join(bad)
                )
            )

    def with_params(self, params: npt.ArrayLike) -> ParametricRegressionModel:
        """
        The same regression with other parameters.

        The structure is kept: the distribution (a spline baseline's
        knots), the family and covariate link (or life model), the
        covariate names, formula and its encoding of a DataFrame, the
        centre a baseline is at, the parameters held fixed and the
        unit. So ``sf(x, Z)`` on the result takes the same raw
        covariates as the fitted model. Use it to turn a draw from
        :meth:`covariance` into a model, and so carry the fit's
        parameter uncertainty into anything computed from it.

        Parameters
        ----------
        params : array like
            Every parameter, in the order of :attr:`covariance_names`
            (that of ``params``): a draw from :meth:`covariance`, or
            :meth:`_estimates` to rebuild the fitted model. The entries of
            a parameter held fixed in the fit (and of an accelerated life
            model's placeholder for its life parameter) are ignored, the
            fixed value kept; an aliased coefficient stays ``nan`` (its
            effect taken as 0), as the fit had it.

        Returns
        -------
        ParametricRegressionModel
            A model built from parameters, of the same class: it has no
            data, covariance or fitted likelihood, since those belong to
            the fit of the original parameters, so the methods that need
            them (``cb``, ``param_cb``, ``plot``, ``aic``, ...) refuse,
            saying so. A fit with weights ``w`` gives a model without
            them: just the distribution at those parameters.

        Raises
        ------
        ValueError
            For a vector of the wrong length, naming the parameters; or a
            parameter that is not finite or is outside its support (a
            negative Weibull scale, say).

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull, WeibullPH
        >>> np.random.seed(1)
        >>> Z = np.random.binomial(1, 0.5, 100).reshape(-1, 1)
        >>> x = Weibull.random(100, 10, 2) * np.exp(-0.5 * Z[:, 0])
        >>> model = WeibullPH.fit(x, Z)
        >>> same = model.with_params(model._estimates())
        >>> bool(same.sf(5, [1]) == model.sf(5, [1]))
        True
        >>> draw = np.random.default_rng(1).multivariate_normal(
        ...     model._estimates(), model.covariance()
        ... )
        >>> other = model.with_params(draw)
        >>> other.params.round(3)
        array([9.375, 1.629, 0.702])
        """
        names = self.covariance_names
        values = checked_params(params, names)
        fitted = np.array(self.params, dtype=float)
        held = [
            i
            for i, name in enumerate(names)
            if name in self.fixed or np.isnan(fitted[i])
        ]
        values[held] = fitted[held]
        self._check_with_params(values, set(held))
        out = rebuilt(self, self._FIT_STATE)
        out.params = values
        out.dist_params = values[: self.k_dist]
        out.phi_params = values[self.k_dist :]
        out.fixed = dict(self.fixed)
        out.maximum = "not applicable"
        return out

    # -- plot_partial_effects (PartialEffectsMixin) ------------------------

    def _partial_effects_width(self) -> int:
        return self._n_covariates()

    def _partial_effects_rows(
        self,
    ) -> tuple[npt.NDArray, npt.NDArray] | str:
        data = getattr(self, "data", None)
        if data is None or getattr(data, "Z", None) is None:
            return "the model does not hold the data it was fitted to"
        return np.asarray(data.Z, dtype=float), np.asarray(data.n, float)

    def _ic_k(self) -> float:
        # A penalised fit counts its effective number of parameters.
        penalised_k = self._penalised_ic_k()
        if penalised_k is not None:
            return penalised_k
        return self.k

    def _partial_effects_times(self) -> npt.NDArray | None:
        data = getattr(self, "data", None)
        if data is None:
            return None
        return np.asarray(data.x, dtype=float).ravel()

    def plot(
        self,
        ax: Axes | None = None,
        plot_bounds: bool = True,
        alpha_ci: float = 0.05,
    ) -> Axes:
        r"""

        A method to plot the survival function of the distribution at the mean
        covariate vector against a non-parametric estimate of the pooled
        fitted data (the exponentiated Nelson-Aalen estimate, which ignores
        the covariates), with a delta-method confidence band. It needs the
        fitted data, so it is not available on a restored model.

        Parameters
        ----------
        ax : matplotlib axes, optional
            Axes to draw on; a new one is created if not provided.
        plot_bounds : bool, optional
            Whether to draw the confidence band around the fitted survival
            curve. Default True. A fit by ``how="MOM"`` or ``"MPS"`` has
            none: its bounds are by the bootstrap (``cb``).
        alpha_ci : float, optional
            Total tail probability of the band. Default 0.05.
        """
        check_alpha_ci(alpha_ci)

        self._require_data("plot()")
        if ax is None:
            import matplotlib.pyplot as plt

            ax = plt.gca()

        x, r, d = self.data.to_xrd()
        x_plot = np.linspace(self.data.x.min(), self.data.x.max(), 1000)

        Z_mean = np.asarray(self.data.Z).mean(axis=0)
        band = None
        if plot_bounds and not self._by_moments:
            band = self.cb(x_plot, Z_mean, on="sf", alpha_ci=alpha_ci)
        plotting.observed_and_fitted(
            ax,
            (x, np.exp(-(d / r).cumsum())),
            (x_plot, self.sf(x_plot, Z_mean)),
            band,
            observed_label="Nelson-Aalen, all units",
            fitted_label="Model, at the mean covariates",
            band_label=f"{(1 - alpha_ci) * 100:g}% confidence band",
        )
        label_axes(ax, self.unit, "Survival probability")
        plotting.style_axes(ax)
        plotting.style_legend(ax)
        return ax
