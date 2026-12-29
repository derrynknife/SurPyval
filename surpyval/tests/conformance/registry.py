"""The model registry behind the conformance suite (#379).

Every public model *kind* is registered here once: how to fit it on a
small deterministic fixture (and by its alternate fit paths), how its
functions are called, and which of the generic properties apply to it.
The property modules beside this file run every registered case through
every property that applies, so a new model gets the whole battery by
being registered, and ``test_completeness.py`` fails when something
public is neither registered nor listed in :data:`OUT_OF_SCOPE` with a
reason.

The registry is four modules beside this one, gathered here; import its
names from this module:

- ``registry_fixtures.py``: the deterministic fixtures;
- ``registry_families.py``: the interface constants, the properties,
  :class:`Case` and :class:`Bound`, how a case is called and fitted, and
  the family helpers (``continuous``, ``discrete``, ``regression`` and
  the regression families);
- ``registry_cases.py``: every case, with its fit paths, bound and option
  sweeps, and the starved starts of the convergence test;
- ``registry_known_failures.py``: :data:`KNOWN_FAILURES` and the other
  known failures and inconsistencies.

This module applies the known failures to the cases, and holds
:func:`cases_for` and :data:`OUT_OF_SCOPE`.

Registering a model
-------------------
Add a :class:`Case` to :data:`CASES` in ``registry_cases.py`` (the family
helpers in ``registry_families.py`` do most of the work). A case names

- ``fitters``: the public names it covers, as dotted paths
  (``"surpyval.Weibull"``); and ``model_class``, the class of the
  fitted model, which the completeness test also counts as covered;
- ``data`` and ``fit``: a function returning the fixture, a dict of
  keyword arguments, and one turning such a dict into a fitted model
  (usually ``fitter.fit(**data)``). The metamorphic properties rewrite
  the dict -- permute the per-row arrays named in ``rows``, rescale the
  times named in ``times``, replace counts ``n`` by repeated rows -- and
  refit;
- ``interface`` and ``functions``: how predictions are called (see the
  interface constants) and which functions the model has;
- ``exclude``: property -> the reason it does not hold for this model.

A property that *should* hold but fails is not excluded: it goes in
:data:`KNOWN_FAILURES` (``registry_known_failures.py``) with a one-line
description of the failure, which makes it a strict xfail -- the suite
stays green, and fails the day the bug is fixed, as the reminder to
delete the entry. A known failure of one fit path or one missing input is
keyed ``"fit_paths[<path>]"`` or ``"missing_fit[<key>]"``.

Fixtures are tiny and built without a random number generator (quantiles
of a known distribution, in a fixed order), so a failure reproduces
from the case alone.
"""

from dataclasses import replace

from surpyval.tests.conformance.registry_cases import (  # noqa: F401
    _BOOT,
    _CLOSED_FORM,
    _COPULA_FAMILIES,
    _EXACT,
    _FAST_BOUNDS,
    _FAST_ESTIMATORS,
    _INTERP,
    _LOOSE,
    _LR_NIGHTLY,
    _LR_X,
    _NO_COVARIANCE,
    _NO_STARVE,
    _NO_WALD,
    _NP_INTERP,
    _ON_ALL,
    _ON_SURVIVAL,
    _PARAM_CB,
    _PLAIN_CONTINUOUS,
    _PLAIN_DISCRETE,
    _ROTATED_COPULAS,
    _START_IS_MAXIMUM,
    _U_LARGE,
    CASES,
    CURE_LATENCIES,
    DISTRIBUTIONAL_BASELINES,
    FAR,
    GOMPERTZ,
    N_LARGE,
    NO_DF_PATH,
    _add_df_path,
    _bounds,
    _censored_sample,
    _col_df,
    _column_names,
    _comonotone,
    _competing_risks,
    _copula_df,
    _copula_sample,
    _copulas,
    _counting_draw,
    _cox_sample,
    _cr_sample,
    _degradation,
    _df_paths,
    _estimators,
    _far,
    _far_start,
    _fit_mixture,
    _frame,
    _gompertz_fun,
    _mcf_bounds,
    _no_event_level,
    _noise_free,
    _nonparametric,
    _nonparametric_bounds,
    _parametric_bounds,
    _parametric_estimators,
    _parametric_start,
    _quantile_sample,
    _recurrent,
    _recurrent_data_path,
    _recurrent_sample,
    _scaled_start,
    _starve,
    _timed_draw,
    _uni_df,
    _univariate,
    _with_convergence,
    _with_options,
)
from surpyval.tests.conformance.registry_families import (  # noqa: F401
    _APPLICABLE,
    _EVERY,
    _KINDS,
    _NO_COEFFICIENTS,
    _SURVIVAL,
    ALPHAS,
    BASELINES,
    BIVARIATE,
    CAUSES,
    CAUSES_REGRESSION,
    COUNTING,
    COUNTING_CAUSES,
    COUNTING_REGRESSION,
    DECLARED_ATTRIBUTES,
    DIFFERENTIATED,
    DUAL_LIFE_MODELS,
    FAST_REGRESSIONS,
    LIFE_MODELS,
    NOT_A_LIKELIHOOD_FIT,
    NOT_DIFFERENTIATED,
    PROPERTIES,
    Q_PROBS,
    REFIT_PROPERTIES,
    REGRESSION,
    ROBUST_COVARIANCE,
    STATES,
    STATES_REGRESSION,
    SURVIVING_LEVEL,
    UNI_FUNCTIONS,
    UNIVARIATE,
    WITH_COVARIATES,
    Bound,
    Case,
    _accelerated_life_family,
    _beta,
    _cox_paths,
    _fit,
    _fitted,
    _frailty_family,
    _parametric_paths,
    _phi,
    _regression_family,
    _seeded,
    _semi_parametric,
    _trees,
    call,
    call_native,
    calls,
    continuous,
    discrete,
    fitted,
    flat,
    predictions,
    query,
    reference,
    refit,
    regression,
    skip_without_finite_maximum,
    tvc_path,
)
from surpyval.tests.conformance.registry_fixtures import (  # noqa: F401
    N_REG,
    X_COP,
    X_CR,
    X_DESTR,
    X_DISC,
    X_PATH,
    X_PROC,
    X_REC,
    X_REG,
    X_STRESS,
    X_UNI,
    Z_AH,
    Z_CR,
    Z_REC,
    Z_REG,
    Z_STRESS,
    Z_STRESS2,
    ah_data,
    beta4_interior_data,
    beta_geometric_data,
    binary_data,
    copula_data,
    cr_data,
    cure_data,
    destructive_data,
    discrete_data,
    exact_event_data,
    grouped_reg_data,
    lfp_count_data,
    lfp_data,
    mixture_data,
    offset_data,
    path_data,
    process_data,
    quantiles,
    recurrent_data,
    reg_data,
    scramble,
    stratified_reg_data,
    stress_data,
    uni_data,
    uni_exact_data,
    uni_open_data,
    unit_interval_data,
    xcnt_data,
    zi_data,
)
from surpyval.tests.conformance.registry_known_failures import (  # noqa: F401
    _CONVERGENCE_FAILURES,
    _CONVERGENCE_ISSUES,
    _NEGATIVE_VARIANCE,
    _OPTION_FAILURES,
    _OPTION_ISSUES,
    KNOWN_FAILURE_ISSUES,
    KNOWN_FAILURES,
    KNOWN_INCONSISTENCIES,
    NON_STRICT,
    _each,
    _with_issue,
)


def cases_for(prop, needs=(), where=None):
    """The cases ``prop`` applies to, as ``pytest.param`` objects.

    ``needs`` names functions the property uses (cases without them are
    left out); ``where`` is an optional further filter. A case's
    ``xfail`` entry for ``prop`` becomes a strict xfail mark (non-strict
    where :data:`NON_STRICT` says the outcome depends on the build), and
    a slow property of a case gets the ``slow`` mark.
    """
    import pytest

    params = []
    for case in CASES:
        if not case.applies(prop) or not case.has(*needs):
            continue
        if where is not None and not where(case):
            continue
        marks = []
        if prop in case.xfail:
            strict = prop not in NON_STRICT.get(case.name, ())
            marks.append(
                pytest.mark.xfail(strict=strict, reason=case.xfail[prop])
            )
        if case.is_slow(prop):
            marks.append(pytest.mark.slow)
        params.append(pytest.param(case, id=case.name, marks=marks))
    return params


CASES = [
    replace(
        c,
        xfail={
            **c.xfail,
            **{
                prop: _with_issue(prop, reason)
                for prop, reason in KNOWN_FAILURES.get(c.name, {}).items()
            },
        },
    )
    for c in CASES
]

CASE_BY_NAME: dict[str, Case] = {case.name: case for case in CASES}
assert len(CASE_BY_NAME) == len(CASES), "case names must be unique"


# ---------------------------------------------------------------------------
# Public names that are not registered, and why
# ---------------------------------------------------------------------------
_BASE = (
    "an abstract base or mixin; its concrete fitters are registered one by "
    "one"
)
_FACTORY = "a factory returning a registered fitter"
_RESULT = "a result record (a test statistic or prediction), not a model"
_DATA = "a data container or input schedule, not a model"
_FUNCTION = (
    "a function (data handling, statistical test, metric or reader), not "
    "a model; the metrics and tests have their own reference suites"
)
_COMPONENT = (
    "a building block of a registered model rather than a model itself"
)

OUT_OF_SCOPE: dict[str, str] = {
    # abstract bases and mixins
    "surpyval.Distribution": _BASE,
    "surpyval.ParametricDistribution": _BASE,
    "surpyval.NonParametricDistribution": _BASE,
    "surpyval.MultivariateDistribution": _BASE,
    "surpyval.univariate.parametric.ParametricFitter": _BASE,
    "surpyval.univariate.parametric.OptimisedFitMixin": _BASE,
    "surpyval.univariate.parametric.DiscreteParametricFitter": _BASE,
    "surpyval.univariate.regression.AFTFitter": _BASE,
    "surpyval.ProportionalHazardsFitter": _BASE,
    "surpyval.univariate.regression.ProportionalOddsFitter": _BASE,
    "surpyval.univariate.regression.AdditiveHazardsFitter": _BASE,
    "surpyval.univariate.regression.FrailtyFitter": _BASE,
    "surpyval.univariate.regression.CoxFrailtyFitter": _BASE,
    "surpyval.univariate.regression.CoxMixedEffectsFitter": _BASE,
    "surpyval.univariate.regression.ParameterSubstitutionFitter": _BASE,
    "surpyval.life_models.LifeModel": _BASE,
    "surpyval.recurrent.CountingProcess": _BASE,
    "surpyval.multivariate.Copula": _BASE,
    "surpyval.degradation.PathModel": _BASE,
    # factories of registered fitters
    "surpyval.AFT": _FACTORY,
    "surpyval.PH": _FACTORY,
    "surpyval.PO": _FACTORY,
    "surpyval.AH": _FACTORY,
    "surpyval.JointPH": _FACTORY,
    "surpyval.JointAFT": _FACTORY,
    # data, schedules and result records
    "surpyval.SurpyvalData": _DATA,
    "surpyval.NevadaTable": _DATA,
    "surpyval.ItemHistory": _DATA,
    "surpyval.ItemLifetime": _DATA,
    "surpyval.Measurements": _DATA,
    "surpyval.TransitionMatrix": _DATA
    + ": the states and transitions of a multi-state model",
    "surpyval.multivariate.MultivariateSurpyvalData": _DATA,
    "surpyval.SecondaryClock": _DATA
    + ": the second clock of the two-clock fits (WeibullEquivalence, ...)",
    "surpyval.StepSchedule": _DATA,
    "surpyval.RateTable": _DATA
    + ": the population hazards of RelativeSurvival and ExcessHazard",
    "surpyval.landmark": _FUNCTION + ": derives landmark data from data",
    "surpyval.landmark_kaplan_meier": _FUNCTION
    + " (Kaplan-Meier fits, registered, of landmark data)",
    "surpyval.CovariatePath": _DATA,
    "surpyval.RandomEffect": _DATA,
    "surpyval.StepValuedError": "an exception type",
    "surpyval.univariate.nonparametric.LogRankResult": _RESULT,
    "surpyval.univariate.nonparametric.IntervalLogRankResult": _RESULT,
    "surpyval.univariate.nonparametric.PairwiseLogRankResult": _RESULT,
    "surpyval.univariate.nonparametric.MaxComboResult": _RESULT,
    "surpyval.univariate.nonparametric.TrendLogRankResult": _RESULT,
    "surpyval.univariate.nonparametric.PermutationLogRankResult": _RESULT,
    "surpyval.univariate.nonparametric.MaxStatResult": _RESULT,
    "surpyval.PredictionScores": _RESULT,
    "surpyval.DynamicAccuracy": _RESULT,
    "surpyval.DynamicCalibration": _RESULT,
    "surpyval.DCalibration": _RESULT,
    "surpyval.ConformalLowerBound": _RESULT,
    "surpyval.PersonYears": (
        "what person_years tabulated (an exposure table), not a model"
    ),
    "surpyval.univariate.regression.PseudoRegressionResult": _RESULT,
    "surpyval.PooledRate": (
        "what pooled_rate estimated (a population of rates from counts "
        "and exposures, covered by tests/univariate/test_pooled_rate.py), "
        "not a model of times"
    ),
    # Failures out of demands with covariates: a model of a probability
    # per demand, not of times (no sf, hazard, censoring or truncation for
    # the battery to run); its fits, every bound, refusals, saving and the
    # metamorphic properties are in tests/univariate/test_binomial_
    # regression.py, and R's glm in tests/reference.
    "surpyval.BinomialRegression": (
        "a regression of failures out of demands, not of xcnt data "
        "(tests/univariate/test_binomial_regression.py)"
    ),
    "surpyval.BinomialRegressionModel": (
        _RESULT + ": the fitted binomial regression"
    ),
    "surpyval.AdjustedCurves": _RESULT,
    "surpyval.univariate.nonparametric.NonParametricPlot": (
        "what plot_nonparametric drew (a figure and its counts), not a model"
    ),
    "surpyval.univariate.regression.CoefficientPlot": (
        "what plot_coefficients drew (a figure and its values), not a model"
    ),
    "surpyval.univariate.regression.CoefficientPlot": (
        "what plot_coefficients drew (a figure and its values), not a model"
    ),
    "surpyval.univariate.regression.LifeAtCovariates": _RESULT,
    "surpyval.LifeAtUsage": _RESULT,
    "surpyval.ServicedLife": _RESULT,
    "surpyval.univariate.regression.plot_coefficients": _FUNCTION,
    "surpyval.univariate.regression.penalty_path": _FUNCTION,
    "surpyval.penalty_path": _FUNCTION,
    "surpyval.PenaltyPath": (
        "what penalty_path fitted (one penalised model per penalty), not a "
        "model"
    ),
    "surpyval.univariate.regression.PenaltyPath": (
        "what penalty_path fitted (one penalised model per penalty), not a "
        "model"
    ),
    "surpyval.sure_screening": _FUNCTION,
    "surpyval.univariate.regression.sure_screening": _FUNCTION,
    "surpyval.Screening": (
        "what sure_screening ranked and kept (the covariates' marginal "
        "utilities), not a model"
    ),
    "surpyval.univariate.regression.Screening": (
        "what sure_screening ranked and kept (the covariates' marginal "
        "utilities), not a model"
    ),
    "surpyval.stability_selection": _FUNCTION,
    "surpyval.univariate.regression.stability_selection": _FUNCTION,
    "surpyval.StabilitySelection": (
        "what stability_selection found (selection frequencies over "
        "subsamples), not a model"
    ),
    "surpyval.univariate.regression.StabilitySelection": (
        "what stability_selection found (selection frequencies over "
        "subsamples), not a model"
    ),
    "surpyval.LikelihoodContour": _RESULT,
    "surpyval.univariate.parametric.ParametricBootstrap": _RESULT,
    "surpyval.univariate.parametric.BoundCheck": _RESULT,
    "surpyval.univariate.parametric.CoverageCheck": _RESULT,
    "surpyval.univariate.parametric.LikelihoodContourPlot": (
        "what plot_likelihood_contour drew (a figure and its contours), "
        "not a model"
    ),
    "surpyval.recurrent.TrendTestResult": _RESULT,
    "surpyval.recurrent.InterventionTestResult": _RESULT,
    "surpyval.recurrent.MCFDiffResult": _RESULT,
    "surpyval.recurrent.PredictionComparison": _RESULT,
    "surpyval.recurrent.GoodnessOfFitResult": _RESULT,
    "surpyval.degradation.RULPrediction": _RESULT,
    "surpyval.degradation.ProcessRUL": _RESULT,
    "surpyval.degradation.ProcessLevel": _RESULT,
    # degradation building blocks
    "surpyval.degradation.LinkedPathModel": _COMPONENT
    + " (the stress link of an accelerated degradation fit, covered by "
    "tests/degradation/test_process_stress.py)",
    "surpyval.degradation.get_path_model": _FUNCTION,
}
# The path shapes of DegradationAnalysis. The linear and power paths are
# registered; one fixture cannot suit every shape (a straight-line
# fixture gives the curved paths a degenerate between-unit covariance, with
# a warning), and each path has its own tests in tests/degradation.
for _path in (
    "ExponentialPath",
    "GompertzPath",
    "LinearPath",
    "LloydLipowPath",
    "LogarithmicPath",
    "MichaelisMentenPath",
    "OffsetExponentialPath",
    "PowerPath",
    "QuadraticPath",
):
    OUT_OF_SCOPE[f"surpyval.degradation.{_path}"] = (
        _COMPONENT + ": a DegradationAnalysis path shape"
    )
# The spline path is made with its knots (a class, where the other
# shapes are instances): the joint model on it is registered
# (WeibullJointPH[spline]), and its own tests are in
# tests/degradation/test_spline_path.py.
OUT_OF_SCOPE["surpyval.degradation.SplinePath"] = (
    _COMPONENT + ": a DegradationAnalysis and joint model path shape"
)
# The top-level data-format functions (fs_to_xcnt, ...) are deprecated by
# date and skipped by the completeness scan (DATED_DATA_FUNCTIONS).
for _fn in (
    "round_sig",
    "fit_best",
    "forecast",
    "from_dict",
    "from_json",
    "logrank",
    "interval_logrank",
    "pairwise_logrank",
    "maxcombo_logrank",
    "trend_logrank",
    "permutation_logrank",
    "maxstat_logrank",
    "plot_nonparametric",
    "at_risk_table",
    "plot_coefficients",
    "plot_likelihood_contour",
    "life_table",
    "person_years",
    "poisson_rate_bounds",
    "pooled_rate",
    "rmst_diff",
    "rmtl_diff",
    "sf_diff",
    "success_run",
    "weibayes",
    "gray_test",
    "auc_td",
    "brier_score",
    "compare_concordance",
    "concordance_index",
    "dynamic_auc",
    "dynamic_brier",
    "dynamic_calibration",
    "d_calibration",
    "pit_values",
    "conformal_lower_bound",
    "integrated_brier_score",
    "score_predictions",
    "survival_probability",
    "pseudo_survival",
    "pseudo_rmst",
    "pseudo_cif",
    "pseudo_regression",
    "pseudo_regression_from_df",
    "direct_adjustment",
    "weight_diagnostics",
):
    OUT_OF_SCOPE[f"surpyval.{_fn}"] = _FUNCTION
OUT_OF_SCOPE["surpyval.univariate.competing_risks.rmtl_diff"] = (
    _FUNCTION + ": compares two fitted competing-risks models"
)
for _fn in ("to_stacked", "from_stacked"):
    OUT_OF_SCOPE[f"surpyval.multistate.{_fn}"] = (
        _FUNCTION + ": converts multi-state data between its forms"
    )
for _fn in (
    "laplace",
    "mil_hdbk_189c",
    "intervention_test",
    "mcf_diff",
    "compare_predictions",
):
    OUT_OF_SCOPE[f"surpyval.recurrent.{_fn}"] = _FUNCTION
for _fn in ("change_point_cb", "change_point_test"):
    OUT_OF_SCOPE[f"surpyval.recurrent.{_fn}"] = (
        _FUNCTION + ": for a fitted change point (test_clocks.py)"
    )
for _name in ("EffortTable", "WeibullEffort"):
    OUT_OF_SCOPE[f"surpyval.recurrent.{_name}"] = _DATA + (
        ": the testing effort over time that EffortClock takes"
    )
# Growth models of success/fail counts by stage: they fit successes and
# trials per stage, not xcnt data, so the battery (sf, hazard, censoring,
# truncation) has nothing to run; their fits, both bounds and refusals are
# in tests/recurrent/test_discrete_growth.py, and the bounds' coverage in
# calibration/test_coverage_discrete_growth.py.
for _name in (
    "CrowAMSAADiscrete",
    "LloydLipow",
    "GompertzGrowth",
    "ModifiedGompertzGrowth",
):
    OUT_OF_SCOPE[f"surpyval.recurrent.{_name}"] = (
        "a growth model of successes and trials by stage, not of xcnt "
        "data (tests/recurrent/test_discrete_growth.py)"
    )
OUT_OF_SCOPE["surpyval.recurrent.DiscreteGrowthModel"] = (
    _RESULT + ": the fitted discrete growth models"
)
# Maturity projections: estimates from failure modes' counts and first
# occurrences with fix-effectiveness factors, not fits of xcnt data; tested
# in tests/recurrent/test_maturity_projection.py.
for _fn in (
    "ampm_projection",
    "ampm_stein_projection",
    "adpm_stein_projection",
):
    OUT_OF_SCOPE[f"surpyval.recurrent.{_fn}"] = (
        _FUNCTION + ": a maturity projection from failure modes and fix "
        "effectiveness (tests/recurrent/test_maturity_projection.py)"
    )
for _name in ("AMPMProjection", "SteinProjection", "DiscreteSteinProjection"):
    OUT_OF_SCOPE[f"surpyval.recurrent.{_name}"] = (
        _RESULT + ": a maturity projection"
    )
OUT_OF_SCOPE["surpyval.recurrent.phases_to_data"] = (
    _FUNCTION + ": lays out counts by phase as an intensity fit's rows"
)
for _name, _why in (
    ("JointPHFitter", _BASE),
    ("JointAFTFitter", _BASE),
    ("DynamicPrediction", _RESULT),
    ("LinkComparison", _RESULT),
):
    OUT_OF_SCOPE[f"surpyval.univariate.joint.{_name}"] = _why
OUT_OF_SCOPE["surpyval.recurrent.conditional_gaps"] = (
    _FUNCTION + ": draws residual lives from a given lifetime model"
)
for _fn in (
    "filliben",
    "plotting_positions",
):
    OUT_OF_SCOPE[f"surpyval.univariate.nonparametric.{_fn}"] = (
        _FUNCTION + " (the estimator behind a registered fitter)"
    )
# Test planning (#862-#865, #880): functions of planning values, and the
# plans and tests they return; they fit nothing, and have their own tests
# in tests/test_planning.
for _result in (
    "AcceleratedTestPlan",
    "DemonstrationPlan",
    "DixonMoodEstimate",
    "IdealisedGrowthCurve",
    "PM2ContinuousPlan",
    "PM2DiscretePlan",
    "GroupSequentialDesign",
    "LifeTestPlan",
    "LogrankGroupSequentialDesign",
    "NeyerLevel",
    "PowerCalculation",
    "SequentialDemonstrationTest",
    "SequentialMTBFTest",
    "SimulatedPrecision",
):
    OUT_OF_SCOPE[f"surpyval.test_planning.{_result}"] = _RESULT
for _fn in (
    "accelerated_test_plan",
    "accelerated_test_precision",
    "boundary_crossing",
    "cox_design",
    "cure_logrank_design",
    "equivalence_design",
    "demonstrated_mtbf",
    "demonstrated_reliability",
    "demonstration_pass_probability",
    "demonstration_plan",
    "demonstration_sample_size",
    "demonstration_test_multiple",
    "demonstration_test_time",
    "dixon_mood",
    "group_sequential_design",
    "growth_demonstration_probability",
    "growth_test_time",
    "idealised_growth_curve",
    "life_test_length",
    "life_test_precision",
    "life_test_sample_size",
    "logrank_design",
    "logrank_group_sequential",
    "mean_ratio_design",
    "mtbf_demonstration_plan",
    "mtbf_pass_probability",
    "mtbf_test_time",
    "neyer_next_level",
    "noninferiority_design",
    "pm2_continuous",
    "pm2_discrete",
    "rate_ratio_design",
    "rmst_design",
    "sequential_demonstration_test",
    "sequential_mtbf_test",
    "up_and_down_next_level",
):
    OUT_OF_SCOPE[f"surpyval.test_planning.{_fn}"] = _FUNCTION
# The go/no-go fit returns a registered distribution (Normal, Logistic,
# LogNormal or LogLogistic) fitted to left and right censored thresholds.
OUT_OF_SCOPE["surpyval.test_planning.sensitivity_fit"] = (
    _FUNCTION + " (returns a registered distribution's fit)"
)

# The Bayesian fits' building blocks: the likelihood, the posterior and the
# priors (the model, BayesianParametric, is registered).
_PRIOR = (
    "a prior, an input of the registered Bayesian fit (checked in "
    "surpyval/tests/bayes/test_fit_bayes.py), not a model"
)
OUT_OF_SCOPE["surpyval.bayes.log_likelihood_fn"] = (
    _FUNCTION + " (the likelihood the Bayesian fit uses; checked against "
    "the fitters' own in surpyval/tests/bayes/test_likelihood.py)"
)
OUT_OF_SCOPE["surpyval.bayes.LogLikelihood"] = _COMPONENT
OUT_OF_SCOPE["surpyval.bayes.Posterior"] = _COMPONENT
OUT_OF_SCOPE["surpyval.bayes.compare"] = (
    _FUNCTION + " (ranks Bayesian fits by WAIC or LOO; checked in "
    "surpyval/tests/bayes/test_criteria.py)"
)
OUT_OF_SCOPE["surpyval.bayes.PredictiveCriterion"] = _RESULT
OUT_OF_SCOPE["surpyval.bayes.PredictiveComparison"] = _RESULT
# The layer every family's Bayesian fit shares (checked on a family small
# enough to work by hand in surpyval/tests/bayes/test_shared_layer.py; the
# families' own fits are registered)
OUT_OF_SCOPE["surpyval.bayes.BayesianResult"] = (
    "the base of every family's Bayesian fit, built by fit_bayes "
    "(checked in surpyval/tests/bayes/test_shared_layer.py); the "
    "families' own results are registered"
)
# The Bayesian Wiener and gamma processes: the shared layer's result on
# the processes' own likelihood (checked against the closed form and the
# fitted models in surpyval/tests/bayes/test_process_bayes.py).
OUT_OF_SCOPE["surpyval.degradation.bayes.BayesianProcessModel"] = (
    "built by WienerProcess.fit_bayes and GammaProcess.fit_bayes (checked "
    "in surpyval/tests/bayes/test_process_bayes.py and "
    "surpyval/tests/calibration/test_sbc_process_bayes.py; no "
    "conformance case yet)"
)
OUT_OF_SCOPE["surpyval.degradation.bayes.BayesianProcessRUL"] = _COMPONENT
OUT_OF_SCOPE["surpyval.degradation.bayes.ProcessLife"] = _COMPONENT
OUT_OF_SCOPE["surpyval.degradation.bayes.ProcessTarget"] = _COMPONENT
OUT_OF_SCOPE["surpyval.bayes.Target"] = _COMPONENT
OUT_OF_SCOPE["surpyval.bayes.fit_target"] = (
    _FUNCTION + " (the engine rule behind every family's fit_bayes; "
    "checked in surpyval/tests/bayes/test_shared_layer.py)"
)
OUT_OF_SCOPE["surpyval.bayes.PredictiveCheck"] = _RESULT
OUT_OF_SCOPE["surpyval.bayes.BayesianDiagnosis"] = _RESULT
for _name in (
    "Prior",
    "JointPrior",
    "NormalOnScale",
    "DistributionPrior",
    "Flat",
    "Fixed",
    "MultivariateNormal",
    "PowerPrior",
    "FitPowerPrior",
    "OnQuantities",
    "FunctionStatement",
    "PriorSpec",
    "from_fit",
    "on_function",
    "around",
    "between",
    "uniform",
    "flat",
    "fixed",
    "from_distribution",
    "from_model",
    "from_data",
    "from_params",
    "on_quantities",
    "check",
):
    OUT_OF_SCOPE[f"surpyval.bayes.prior.{_name}"] = _PRIOR
