"""
SurPyval: survival and reliability analysis in Python.

Fit parametric distributions (``Weibull``, ``LogNormal``, ``Exponential``,
...), non-parametric estimates (``KaplanMeier``, ``NelsonAalen``,
``Turnbull``), regression models (``CoxPH``, ``WeibullPH``, the AFT, PO
and AH families, ...), competing risks, multi-state, recurrent-event,
degradation and multivariate models to data that may be censored (left,
right or interval) and truncated, in one data format: ``x`` the times,
``c`` the censoring flag, ``n`` the counts and ``t`` the truncation
(``xcnt``).

>>> import surpyval
>>> x, c = [10.0, 12.0, 15.0, 21.0, 30.0], [0, 0, 1, 0, 1]
>>> model = surpyval.Weibull.fit(x, c=c)
>>> model.dist.name
'Weibull'

The regression, competing-risks, multi-state, recurrent-event and
degradation models and the metrics load on first use;
``surpyval.recurrent``, ``surpyval.degradation``,
``surpyval.multivariate``, ``surpyval.multistate``, ``surpyval.ml``,
``surpyval.life_models``, ``surpyval.metrics`` and ``surpyval.datasets``
hold the rest. ``help(surpyval.Weibull)`` and the other classes document
each model, with examples.
"""

__version__ = "0.37"

# First: autograd's special functions without scipy.stats (#470)
from surpyval import _autograd_special  # noqa: F401  # isort: skip
import surpyval.utils.boxed_numpy as np

from surpyval.distribution import (
    Distribution,
    MultivariateDistribution,
    NonParametricDistribution,
    ParametricDistribution,
)
from surpyval.univariate.nonparametric import (
    FlemingHarrington,
    KaplanMeier,
    NelsonAalen,
    NonParametric,
    PersonYears,
    Turnbull,
    at_risk_table,
    interval_logrank,
    life_table,
    logrank,
    maxcombo_logrank,
    maxstat_logrank,
    pairwise_logrank,
    permutation_logrank,
    person_years,
    plot_nonparametric,
    poisson_rate_bounds,
    rmst_diff,
    sf_diff,
    success_run,
    trend_logrank,
)
from surpyval.univariate.parametric import (
    Bernoulli,
    Beta,
    Beta4,
    BetaGeometric,
    Binomial,
    BirnbaumSaunders,
    CustomDistribution,
    DiscreteWeibull,
    Discretize,
    ExactEventTime,
    Exponential,
    ExpoWeibull,
    FixedEventProbability,
    Galton,
    Gamma,
    Gauss,
    GeneralizedF,
    GeneralizedGamma,
    Geometric,
    Gompertz,
    Gumbel,
    GumbelLEV,
    Hypoexponential,
    InstantlyOccurs,
    InverseGaussian,
    LikelihoodContour,
    Logistic,
    LogLogistic,
    LogNormal,
    MixtureModel,
    NegativeBinomial,
    NeverOccurs,
    Normal,
    Parametric,
    Poisson,
    PromotionTime,
    Rayleigh,
    RoystonParmar,
    Uniform,
    Weibull,
    plot_likelihood_contour,
)
from surpyval.univariate.parametric.weibayes import weibayes

# A broadcast-aware derivative rule for ``np.where``, registered on import
# (autograd's does not unbroadcast; #562).
from surpyval.utils import autograd_where_compat as _where  # noqa: F401
from surpyval.utils import round_sig

from .fit_best import fit_best
from .forecasting import forecast

from surpyval.utils.surpyval_data import SurpyvalData  # isort: skip
from surpyval.utils.nevada import NevadaTable  # isort: skip
from surpyval.utils.measurements import Measurements  # isort: skip
from surpyval.utils.item_history import ItemHistory  # isort: skip
from surpyval.utils.item_lifetime import ItemLifetime  # isort: skip

# Package-level readers for serialised models: `surpyval.from_json` /
# `surpyval.from_dict` restore a model of the right class from any
# model's `to_json` file / `to_dict` dictionary.
from surpyval.serialisation import from_dict, from_json  # isort: skip

from typing import TYPE_CHECKING, Any  # isort: skip # noqa: E402
from surpyval.utils.removed_names import (  # isort: skip
    REMOVED_TOP_LEVEL as _REMOVED_TOP_LEVEL,
    from_import as _from_import,
    removed_message as _removed_message,
)

# The regression, competing-risks, recurrent-event and degradation models
# and the metrics are importable directly from `surpyval` too, but are
# imported on first use (PEP 562), with the pandas, formulaic and
# scipy.stats they need: a program that only fits and evaluates
# distributions does not pay for them (#470). They also stay in their
# packages, which is where the helper functions and result types live
# (`surpyval.recurrent.laplace`, `TrendTestResult`, ...) and the
# generically named copulas (`surpyval.multivariate.Gaussian`, `Frank`,
# ...). Competing risks lives under each paradigm it applies to:
# `surpyval.univariate.competing_risks` and
# `surpyval.recurrent.competing_risks`. The survival tree and random
# survival forest live in `surpyval.ml` (promoted from the beta tier,
# `surpyval.beta.ml`, in v0.27; the old name still imports them, with a
# warning, until the first release on or after 12 April 2027). The beta
# tier, `surpyval.beta`, is empty.
_LAZY = {
    **dict.fromkeys(
        (
            "AFT",
            "AH",
            "AalenAdditive",
            "AcceleratedLife",
            "AdditiveHazards",
            "BuckleyJames",
            "PenaltyPath",
            "Screening",
            "StabilitySelection",
            "CovariatePath",
            "CoxFrailty",
            "CoxMixedEffects",
            "CoxAalen",
            "CoxPH",
            "ExponentialAFT",
            "ExponentialAH",
            "ExponentialFrailty",
            "ExponentialPH",
            "ExponentialPO",
            "Frailty",
            "GammaAFT",
            "GammaAH",
            "GammaFrailty",
            "GammaPH",
            "GammaPO",
            "GumbelAFT",
            "GumbelAH",
            "GumbelPH",
            "GumbelPO",
            "LifeAtCovariates",
            "LogNormalAFT",
            "LogNormalAH",
            "LogNormalFrailty",
            "LogNormalPH",
            "LogNormalPO",
            "LogisticAFT",
            "LogisticAH",
            "LogisticPH",
            "LogisticPO",
            "NormalAFT",
            "NormalAH",
            "NormalPH",
            "NormalPO",
            "PH",
            "PO",
            "IntervalCoxPH",
            "ProportionalHazardsFitter",
            "ProportionalOdds",
            "QuantileRegression",
            "RankAFT",
            "RandomEffect",
            "RoystonParmarPH",
            "RoystonParmarPO",
            "RoystonParmarRegression",
            "StepSchedule",
            "StepValuedError",
            "WeibullAFT",
            "WeibullAH",
            "WeibullFrailty",
            "WeibullPH",
            "WeibullPO",
            "plot_coefficients",
            "penalty_path",
            "stability_selection",
            "sure_screening",
        ),
        "surpyval.univariate.regression",
    ),
    **dict.fromkeys(
        (
            "Distributional",
            "ExponentialDistributional",
            "GammaDistributional",
            "GumbelDistributional",
            "LogLogisticDistributional",
            "LogNormalDistributional",
            "LogisticDistributional",
            "NormalDistributional",
            "WeibullDistributional",
            "ExponentialMixtureCure",
            "GammaMixtureCure",
            "LogLogisticMixtureCure",
            "LogNormalMixtureCure",
            "MixtureCure",
            "WeibullMixtureCure",
            "ExponentialPromotionTimeCure",
            "GammaPromotionTimeCure",
            "LogLogisticPromotionTimeCure",
            "LogNormalPromotionTimeCure",
            "PromotionTimeCure",
            "WeibullPromotionTimeCure",
            "ExponentialZeroInflated",
            "GammaZeroInflated",
            "LogLogisticZeroInflated",
            "LogNormalZeroInflated",
            "WeibullZeroInflated",
            "ZeroInflated",
        ),
        "surpyval.univariate.regression.distributional",
    ),
    **dict.fromkeys(
        (
            "JointAFT",
            "JointPH",
            "WeibullJointAFT",
            "WeibullJointPH",
        ),
        "surpyval.univariate.joint",
    ),
    # Landmark analysis and dynamic prediction
    **dict.fromkeys(
        ("LandmarkCox", "landmark", "landmark_kaplan_meier"),
        "surpyval.univariate.landmark",
    ),
    # Equivalent time scales: one life on two clocks (x1 + k x2)
    **dict.fromkeys(
        (
            "Equivalence",
            "EquivalenceFitter",
            "EquivalenceModel",
            "ExponentialEquivalence",
            "GammaEquivalence",
            "LifeAtUsage",
            "LogLogisticEquivalence",
            "LogNormalEquivalence",
            "SecondaryClock",
            "WeibullEquivalence",
        ),
        "surpyval.univariate.equivalence",
    ),
    # A life that ages faster the longer since its last service
    **dict.fromkeys(
        (
            "ExponentialServiceAgeing",
            "GammaServiceAgeing",
            "LogLogisticServiceAgeing",
            "LogNormalServiceAgeing",
            "ServiceAgeing",
            "ServiceAgeingFitter",
            "ServiceAgeingModel",
            "ServicedLife",
            "WeibullServiceAgeing",
        ),
        "surpyval.univariate.service_ageing",
    ),
    # Relative survival: net survival and excess hazards beyond a
    # population's own rates (a rate table)
    **dict.fromkeys(
        ("ExcessHazard", "RateTable", "RelativeSurvival"),
        "surpyval.univariate.relative",
    ),
    # The priors of a Bayesian fit (``Weibull.fit_bayes``): the module
    # ``surpyval.bayes.prior`` (``surpyval.prior.around(...)``).
    "prior": "surpyval.bayes",
    **dict.fromkeys(
        (
            "CompetingRisks",
            "CompetingRisksFrailty",
            "CompetingRisksProportionalHazards",
            "DiscreteTimeCompetingRisks",
            "DiscreteTimeCompetingRisksModel",
            "FineGray",
            "ParametricCompetingRisks",
            "ParametricCompetingRisksRegression",
            "gray_test",
            "rmtl_diff",
        ),
        "surpyval.univariate.competing_risks",
    ),
    **dict.fromkeys(
        (
            "DiscreteTimeMultiState",
            "MultiState",
            "MultiStateProportionalHazards",
            "PanelMultiState",
            "PanelMultiStateRegression",
            "ParametricMultiState",
            "ParametricMultiStateRegression",
            "ParametricPanelMultiState",
            "ParametricPanelMultiStateRegression",
            "TransitionMatrix",
        ),
        "surpyval.multistate",
    ),
    **dict.fromkeys(
        (
            "ARA",
            "ARI",
            "AndersenGill",
            "CauseSpecificAndersenGill",
            "CauseSpecificFrailty",
            "CauseSpecificMCF",
            "CauseSpecificNHPP",
            "CauseSpecificPanelCountMCF",
            "CauseSpecificPanelCountRegression",
            "CauseSpecificProportionalIntensity",
            "ChangePoint",
            "CoxLewis",
            "CrowAMSAA",
            "Duane",
            "EffortClock",
            "GeneralizedOneRenewal",
            "GeneralizedRenewal",
            "GhoshLin",
            "GoelOkumoto",
            "HPP",
            "InflectionS",
            "JelinskiMoranda",
            "JointFrailty",
            "LittlewoodVerrall",
            "MusaOkumoto",
            "NonParametricCounting",
            "PanelCountMCF",
            "PanelCountRegression",
            "PrenticeWilliamsPeterson",
            "ProportionalIntensityARA",
            "ProportionalIntensityARI",
            "ProportionalIntensityG1Renewal",
            "ProportionalIntensityHPP",
            "ProportionalIntensityNHPP",
            "ProportionalIntensityRenewal",
            "RayleighDefects",
            "RecurrentCoxFrailty",
            "TerminalMCF",
            "WeiLinWeissfeld",
            "YamadaDelayedS",
        ),
        "surpyval.recurrent",
    ),
    **dict.fromkeys(
        (
            "DegradationAnalysis",
            "DestructiveDegradation",
            "GammaProcess",
            "WienerProcess",
        ),
        "surpyval.degradation",
    ),
    **dict.fromkeys(
        ("AdjustedCurves", "direct_adjustment", "weight_diagnostics"),
        "surpyval.univariate.adjusted",
    ),
    **dict.fromkeys(
        ("PooledRate", "pooled_rate"),
        "surpyval.univariate.pooled_rate",
    ),
    **dict.fromkeys(
        ("BinomialRegression", "BinomialRegressionModel"),
        "surpyval.univariate.binomial_regression",
    ),
    **dict.fromkeys(
        ("DiscreteTimeRegression", "DiscreteTimeRegressionModel"),
        "surpyval.univariate.discrete_time_regression",
    ),
    **dict.fromkeys(
        (
            "pseudo_cif",
            "pseudo_regression",
            "pseudo_regression_from_df",
            "pseudo_rmst",
            "pseudo_survival",
        ),
        "surpyval.univariate.pseudo",
    ),
    **dict.fromkeys(
        (
            "auc_td",
            "brier_score",
            "compare_concordance",
            "concordance_index",
            "conformal_lower_bound",
            "ConformalLowerBound",
            "d_calibration",
            "DCalibration",
            "dynamic_auc",
            "dynamic_brier",
            "dynamic_calibration",
            "DynamicAccuracy",
            "DynamicCalibration",
            "integrated_brier_score",
            "pit_values",
            "PredictionScores",
            "score_predictions",
            "survival_probability",
        ),
        "surpyval.metrics",
    ),
}

#: The public names: what ``from surpyval import *`` gives, the eager
#: imports above and the lazily imported models (not ``np``, ``Any`` or
#: ``TYPE_CHECKING``, #667). Every name the docs, tests and README import
#: from ``surpyval`` is here.
__all__ = [
    # The base classes
    "Distribution",
    "MultivariateDistribution",
    "NonParametricDistribution",
    "ParametricDistribution",
    # Non-parametric
    "FlemingHarrington",
    "KaplanMeier",
    "NelsonAalen",
    "NonParametric",
    "Turnbull",
    "logrank",
    "interval_logrank",
    "pairwise_logrank",
    "maxcombo_logrank",
    "trend_logrank",
    "permutation_logrank",
    "maxstat_logrank",
    "plot_nonparametric",
    "at_risk_table",
    "life_table",
    "person_years",
    "PersonYears",
    "poisson_rate_bounds",
    "rmst_diff",
    "sf_diff",
    "success_run",
    # Parametric
    "Bernoulli",
    "Beta",
    "Beta4",
    "BetaGeometric",
    "BirnbaumSaunders",
    "Binomial",
    "CustomDistribution",
    "DiscreteWeibull",
    "Discretize",
    "ExactEventTime",
    "Exponential",
    "ExpoWeibull",
    "FixedEventProbability",
    "Galton",
    "Gamma",
    "Gauss",
    "GeneralizedF",
    "GeneralizedGamma",
    "Geometric",
    "Gompertz",
    "Gumbel",
    "GumbelLEV",
    "Hypoexponential",
    "InstantlyOccurs",
    "InverseGaussian",
    "Logistic",
    "LogLogistic",
    "LogNormal",
    "MixtureModel",
    "NegativeBinomial",
    "NeverOccurs",
    "Normal",
    "Parametric",
    "Poisson",
    "PromotionTime",
    "Rayleigh",
    "RoystonParmar",
    "Uniform",
    "Weibull",
    "weibayes",
    "LikelihoodContour",
    "plot_likelihood_contour",
    # Data
    "round_sig",
    # Deprecated (dated): reached through __getattr__ with a FutureWarning,
    # listed so that ``from surpyval import *`` still gets them until the
    # removal date (DATED_DATA_FUNCTIONS).
    "fs_to_xcnt",
    "fs_to_xrd",
    "fsl_to_xcnt",
    "fsli_handler",
    "fsli_to_xcnt",
    "xcn_to_fs",
    "xcnt_handler",
    "xcnt_to_xrd",
    "xrd_handler",
    "xrd_to_xcnt",
    "ItemHistory",
    "ItemLifetime",
    "Measurements",
    "SurpyvalData",
    "NevadaTable",
    # Model selection, forecasting and serialisation
    "fit_best",
    "forecast",
    "from_dict",
    "from_json",
] + sorted(_LAZY)

if TYPE_CHECKING:
    from surpyval import (
        bayes,
        datasets,
        degradation,
        life_models,
        metrics,
        ml,
        multistate,
        plotting,
        recurrent,
        test_planning,
    )
    from surpyval.bayes import prior
    from surpyval.degradation import (
        DegradationAnalysis,
        DestructiveDegradation,
        GammaProcess,
        WienerProcess,
    )
    from surpyval.metrics import (
        ConformalLowerBound,
        DCalibration,
        DynamicAccuracy,
        DynamicCalibration,
        PredictionScores,
        auc_td,
        brier_score,
        compare_concordance,
        concordance_index,
        conformal_lower_bound,
        d_calibration,
        dynamic_auc,
        dynamic_brier,
        dynamic_calibration,
        integrated_brier_score,
        pit_values,
        score_predictions,
        survival_probability,
    )
    from surpyval.multistate import (
        DiscreteTimeMultiState,
        MultiState,
        MultiStateProportionalHazards,
        PanelMultiState,
        PanelMultiStateRegression,
        ParametricMultiState,
        ParametricMultiStateRegression,
        ParametricPanelMultiState,
        ParametricPanelMultiStateRegression,
        TransitionMatrix,
    )
    from surpyval.recurrent import (
        ARA,
        ARI,
        HPP,
        AndersenGill,
        CauseSpecificAndersenGill,
        CauseSpecificFrailty,
        CauseSpecificMCF,
        CauseSpecificNHPP,
        CauseSpecificPanelCountMCF,
        CauseSpecificPanelCountRegression,
        CauseSpecificProportionalIntensity,
        ChangePoint,
        CoxLewis,
        CrowAMSAA,
        Duane,
        EffortClock,
        GeneralizedOneRenewal,
        GeneralizedRenewal,
        GhoshLin,
        GoelOkumoto,
        InflectionS,
        JelinskiMoranda,
        JointFrailty,
        LittlewoodVerrall,
        MusaOkumoto,
        NonParametricCounting,
        PanelCountMCF,
        PanelCountRegression,
        PrenticeWilliamsPeterson,
        ProportionalIntensityARA,
        ProportionalIntensityARI,
        ProportionalIntensityG1Renewal,
        ProportionalIntensityHPP,
        ProportionalIntensityNHPP,
        ProportionalIntensityRenewal,
        RayleighDefects,
        RecurrentCoxFrailty,
        TerminalMCF,
        WeiLinWeissfeld,
        YamadaDelayedS,
    )
    from surpyval.univariate.adjusted import (
        AdjustedCurves,
        direct_adjustment,
        weight_diagnostics,
    )
    from surpyval.univariate.binomial_regression import (
        BinomialRegression,
        BinomialRegressionModel,
    )
    from surpyval.univariate.competing_risks import (
        CompetingRisks,
        CompetingRisksFrailty,
        CompetingRisksProportionalHazards,
        DiscreteTimeCompetingRisks,
        DiscreteTimeCompetingRisksModel,
        FineGray,
        ParametricCompetingRisks,
        ParametricCompetingRisksRegression,
        gray_test,
        rmtl_diff,
    )
    from surpyval.univariate.discrete_time_regression import (
        DiscreteTimeRegression,
        DiscreteTimeRegressionModel,
    )
    from surpyval.univariate.equivalence import (
        Equivalence,
        EquivalenceFitter,
        EquivalenceModel,
        ExponentialEquivalence,
        GammaEquivalence,
        LifeAtUsage,
        LogLogisticEquivalence,
        LogNormalEquivalence,
        SecondaryClock,
        WeibullEquivalence,
    )
    from surpyval.univariate.joint import (
        JointAFT,
        JointPH,
        WeibullJointAFT,
        WeibullJointPH,
    )
    from surpyval.univariate.landmark import (
        LandmarkCox,
        landmark,
        landmark_kaplan_meier,
    )
    from surpyval.univariate.pooled_rate import PooledRate, pooled_rate
    from surpyval.univariate.pseudo import (
        pseudo_cif,
        pseudo_regression,
        pseudo_regression_from_df,
        pseudo_rmst,
        pseudo_survival,
    )
    from surpyval.univariate.regression import *  # noqa: F401,F403
    from surpyval.univariate.regression.distributional import (
        Distributional,
        ExponentialDistributional,
        ExponentialMixtureCure,
        ExponentialPromotionTimeCure,
        ExponentialZeroInflated,
        GammaDistributional,
        GammaMixtureCure,
        GammaPromotionTimeCure,
        GammaZeroInflated,
        GumbelDistributional,
        LogisticDistributional,
        LogLogisticDistributional,
        LogLogisticMixtureCure,
        LogLogisticPromotionTimeCure,
        LogLogisticZeroInflated,
        LogNormalDistributional,
        LogNormalMixtureCure,
        LogNormalPromotionTimeCure,
        LogNormalZeroInflated,
        MixtureCure,
        NormalDistributional,
        PromotionTimeCure,
        WeibullDistributional,
        WeibullMixtureCure,
        WeibullPromotionTimeCure,
        WeibullZeroInflated,
        ZeroInflated,
    )
    from surpyval.univariate.relative import (
        ExcessHazard,
        RateTable,
        RelativeSurvival,
    )
    from surpyval.univariate.service_ageing import (
        ExponentialServiceAgeing,
        GammaServiceAgeing,
        LogLogisticServiceAgeing,
        LogNormalServiceAgeing,
        ServiceAgeing,
        ServiceAgeingFitter,
        ServiceAgeingModel,
        ServicedLife,
        WeibullServiceAgeing,
    )

# The subpackages ``import surpyval`` used to import, so that
# ``surpyval.recurrent.laplace`` works without an import of its own, and
# ``surpyval.life_models``; ``surpyval.datasets``, whose loaders the
# docs call as ``surpyval.datasets.load_...()`` (#653); and
# ``surpyval.ml``. Each is imported on first use.
_SUBPACKAGES = (
    "bayes",
    "datasets",
    "degradation",
    "life_models",
    "metrics",
    "ml",
    "multistate",
    "plotting",
    "recurrent",
    "test_planning",
)

# The package's removed names (RecurrentEventData, removed in v0.26) say
# what replaced them: ``surpyval.utils.removed_names.REMOVED_TOP_LEVEL``
# (#653).

# Names that live only in a subpackage: asking for one here
# (``surpyval.laplace``) says where it is, rather than only that
# it is missing (#485). The subpackages are not imported to find out.
_ELSEWHERE = {
    **dict.fromkeys(
        ["TrendTestResult", "laplace", "mil_hdbk_189c"], "surpyval.recurrent"
    ),
    **dict.fromkeys(["RandomSurvivalForest", "SurvivalTree"], "surpyval.ml"),
    **dict.fromkeys(
        [
            "AMH",
            "Clayton",
            "Copula",
            "Frank",
            "Gaussian",
            "Independence",
            "Joe",
            "StudentT",
        ],
        "surpyval.multivariate",
    ),
}

# Base fitters, fitted models, results and plots, which a call returns
# rather than a user types: deprecated at the top level in v0.29 and
# removed in v0.30, they live in their subpackages for type hints and
# ``isinstance``; ``surpyval.<name>`` raises an error naming the
# subpackage. The base fitters a user builds a model with
# (``ProportionalHazardsFitter``) and ``MixtureModel``, which a user
# constructs, stay here.
_MOVED = {
    **dict.fromkeys(
        ("JointModel",),
        "surpyval.univariate.joint",
    ),
    **dict.fromkeys(
        (
            "IntervalLogRankResult",
            "LogRankResult",
            "MaxComboResult",
            "MaxStatResult",
            "NonParametricPlot",
            "PairwiseLogRankResult",
            "PermutationLogRankResult",
            "TrendLogRankResult",
        ),
        "surpyval.univariate.nonparametric",
    ),
    **dict.fromkeys(
        (
            "DiscretizedFitter",
            "LikelihoodContourPlot",
            "RoystonParmarModel",
        ),
        "surpyval.univariate.parametric",
    ),
    **dict.fromkeys(
        (
            "AFTFitter",
            "AalenAdditiveModel",
            "AdditiveHazardsFitter",
            "AdditiveHazardsModel",
            "BuckleyJamesModel",
            "CoefficientPlot",
            "CoxFrailtyFitter",
            "CoxFrailtyModel",
            "CoxMixedEffectsFitter",
            "CoxMixedEffectsModel",
            "CoxNPMLEModel",
            "DistributionalFitter",
            "DistributionalRegressionModel",
            "FrailtyFitter",
            "FrailtyModel",
            "IntervalCoxPHModel",
            "MixtureCureFitter",
            "MixtureCureModel",
            "ParameterSubstitutionFitter",
            "ParametricRegressionModel",
            "ProportionalOddsFitter",
            "ProportionalOddsModel",
            "PseudoRegressionResult",
            "QuantileRegressionModel",
            "SemiParametricRegressionModel",
            "ZeroInflatedFitter",
            "ZeroInflatedModel",
        ),
        "surpyval.univariate.regression",
    ),
}

#: The public subpackages a name that is not here is looked for in, so
#: that the error says where it is.
_HOMES = (
    "surpyval.multivariate",
    "surpyval.recurrent",
    "surpyval.multistate",
    "surpyval.degradation",
    "surpyval.test_planning",
    "surpyval.univariate.regression",
    "surpyval.univariate.competing_risks",
    "surpyval.univariate.joint",
    "surpyval.univariate.nonparametric",
    "surpyval.univariate.parametric",
    "surpyval.datasets",
)


def _home_of(name: str) -> str | None:
    """The first of ``_HOMES`` with ``name`` among its public names
    (``__all__``, or without one what it has of SurPyval's own), or
    ``None``."""
    from importlib import import_module
    from types import ModuleType

    if name.startswith("_"):
        return None
    for home in _HOMES:
        module = import_module(home)
        value = getattr(module, name, None)
        if value is None or isinstance(value, ModuleType):
            continue
        made = getattr(value, "__module__", type(value).__module__)
        if name in getattr(module, "__all__", ()) or (
            not hasattr(module, "__all__")
            and str(made).startswith("surpyval.")
        ):
            return home
    return None


if not TYPE_CHECKING:  # keep the type checker's view of the module exact

    def __getattr__(name: str) -> Any:
        from importlib import import_module

        if name in _LAZY:
            value = getattr(import_module(_LAZY[name]), name)
            globals()[name] = value
            return value
        if name in _SUBPACKAGES:
            return import_module(f"surpyval.{name}")
        from surpyval.utils.deprecation import (
            DATED_DATA_FUNCTIONS,
            dated_data_function,
        )

        if name in DATED_DATA_FUNCTIONS:
            return dated_data_function(name)
        if name in _MOVED:
            message = _removed_message(
                f"module 'surpyval' has no attribute {name!r}",
                (
                    f"import it from {_MOVED[name]} (from {_MOVED[name]} "
                    f"import {name})",
                    "0.30",
                ),
            )
        elif name in _REMOVED_TOP_LEVEL:
            message = _removed_message(
                f"module 'surpyval' has no attribute {name!r}",
                _REMOVED_TOP_LEVEL[name],
            )
        elif name in _ELSEWHERE:
            message = (
                "module 'surpyval' has no attribute {n!r}: it is in "
                "{m} (from {m} import {n})".format(n=name, m=_ELSEWHERE[name])
            )
        elif (home := _home_of(name)) is not None:
            message = (
                f"module 'surpyval' has no attribute {name!r}: it is in "
                f"{home} (from {home} import {name})"
            )
        else:
            raise AttributeError(
                f"module 'surpyval' has no attribute {name!r}",
                name=name,
            )
        # ``from surpyval import Power`` would turn an AttributeError into
        # a bare "cannot import name 'Power'": an ImportError keeps the
        # message (an attribute access still gets an AttributeError).
        if _from_import():
            raise ImportError(
                message.replace(
                    "module 'surpyval' has no attribute",
                    "cannot import name",
                    1,
                ),
                name="surpyval",
            )
        raise AttributeError(message, name=name)

    def __dir__() -> list[str]:
        return sorted(set(globals()) | set(_LAZY) | set(_SUBPACKAGES))
