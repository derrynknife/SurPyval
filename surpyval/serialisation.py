"""Package-level readers for serialised SurPyval models.

Every serialisable fitted SurPyval model writes ``to_dict`` /
``to_json``; the matching class-level ``from_dict`` / ``from_json``
readers require knowing up front which class wrote the file. The
package-level readers here dispatch on the serialised dictionary
itself, so one call restores a model of the right class no matter
which model wrote it:

.. code:: python

    import surpyval

    model = surpyval.from_json("model.json")  # any model's file
    model = surpyval.from_dict(model_dict)    # any model's dict

Dispatch uses the two conventions in the serialised dictionaries:
most classes write a ``"model"`` tag equal to their class name, and
the core univariate families are identified by their
``"parameterization"`` (``"parametric"``, ``"non-parametric"`` or
``"parametric-regression"``).

The dictionaries are strict JSON: a non-finite float (``inf``, ``-inf``
or ``nan``) is written as ``null``, and the dictionary that holds it
records its meaning under ``"non_finite"`` -- ``{"inf": [...], "-inf":
[...], "nan": [...]}``, each list holding the RFC 6901 JSON Pointers
(relative to that dictionary) of the values of that kind. Every reader
puts the original values back; see :func:`encode_non_finite`.
"""

import copy
import functools
import inspect
import itertools
import json
import math
import numbers
import os
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, cast

import numpy as np

if TYPE_CHECKING:
    from surpyval.utils.maximum_check import MaximumCheck
    from surpyval.utils.solution import Solution

# ``"model"`` tag -> defining module. The tag every class writes into
# its dict is its own class name, so the registry only needs to find
# the defining module, lazily (importing everything eagerly here would
# be a heavy import and a cycle risk).
_TAGGED_MODELS: dict[str, str] = {
    "SemiParametricRegressionModel": (
        "surpyval.univariate.regression.semi_parametric_regression_model"
    ),
    "CaseCohortModel": (
        "surpyval.univariate.regression.proportional_hazards.case_cohort"
    ),
    "NestedCaseControlModel": (
        "surpyval.univariate.regression.proportional_hazards.case_cohort"
    ),
    "FrailtyModel": ("surpyval.univariate.regression.frailty.frailty_model"),
    "CoxFrailtyModel": ("surpyval.univariate.regression.frailty.cox_frailty"),
    "CoxMixedEffectsModel": (
        "surpyval.univariate.regression.frailty.cox_mixed_effects"
    ),
    "AalenAdditiveModel": (
        "surpyval.univariate.regression.additive_hazards.aalen_additive"
    ),
    "CoxAalenModel": "surpyval.univariate.regression.cox_aalen.cox_aalen",
    "AdditiveHazardsModel": (
        "surpyval.univariate.regression.additive_hazards.additive_hazards"
    ),
    "BuckleyJamesModel": (
        "surpyval.univariate.regression.buckley_james.buckley_james"
    ),
    "RankAFTModel": "surpyval.univariate.regression.rank_aft.rank_aft",
    "QuantileRegressionModel": (
        "surpyval.univariate.regression.quantile.quantile_regression"
    ),
    "CoxNPMLEModel": (
        "surpyval.univariate.regression.proportional_hazards.cox_npmle"
    ),
    "IntervalCoxPHModel": (
        "surpyval.univariate.regression.proportional_hazards.interval_cox"
    ),
    "ProportionalOddsModel": (
        "surpyval.univariate.regression.proportional_odds.proportional_odds"
    ),
    "MixtureModel": "surpyval.univariate.parametric.mixture_model",
    "DistributionalRegressionModel": (
        "surpyval.univariate.regression.distributional.model"
    ),
    "MixtureCureModel": (
        "surpyval.univariate.regression.distributional.mixture_cure"
    ),
    "PromotionTimeCureModel": (
        "surpyval.univariate.regression.distributional.promotion_time"
    ),
    "ZeroInflatedModel": (
        "surpyval.univariate.regression.distributional.zero_inflated"
    ),
    "BayesianParametric": "surpyval.bayes.model",
    "BayesianRegression": "surpyval.bayes.regression",
    "BayesianCox": "surpyval.bayes.cox",
    "BayesianMixtureCure": "surpyval.bayes.regression",
    "BayesianZeroInflated": "surpyval.bayes.regression",
    "BayesianRoystonParmar": "surpyval.bayes.spline",
    "BayesianFrailty": "surpyval.bayes.frailty",
    "BayesianResult": "surpyval.bayes.result",
    "BayesianRecurrence": "surpyval.recurrent.bayes",
    "BayesianProportionalIntensity": "surpyval.recurrent.bayes",
    "BayesianCauseSpecific": "surpyval.recurrent.bayes",
    "BayesianJelinskiMoranda": "surpyval.recurrent.software.bayes",
    "BayesianLittlewoodVerrall": "surpyval.recurrent.software.bayes",
    "BayesianRenewal": "surpyval.recurrent.renewal.bayes",
    "BayesianDegradation": "surpyval.degradation.path_bayes",
    "BayesianProcessModel": "surpyval.degradation.bayes",
    "BayesianCompetingRisks": (
        "surpyval.univariate.competing_risks.parametric.bayes"
    ),
    "BayesianMultiState": "surpyval.multistate.bayes",
    "BayesianMultiStateRegression": "surpyval.multistate.bayes",
    "BayesianPanelMultiState": "surpyval.multistate.panel_bayes",
    "BayesianPanelMultiStateRegression": "surpyval.multistate.panel_bayes",
    "BayesianCompetingRisksRegression": (
        "surpyval.univariate.competing_risks.regression.bayes"
    ),
    "JointModel": "surpyval.univariate.joint.joint_model",
    "EquivalenceModel": "surpyval.univariate.equivalence",
    "ServiceAgeingModel": "surpyval.univariate.service_ageing",
    "RoystonParmarModel": ("surpyval.univariate.parametric.royston_parmar"),
    "FineGrayModel": (
        "surpyval.univariate.competing_risks.regression.fine_gray"
    ),
    "CompetingRisksProportionalHazards": (
        "surpyval.univariate.competing_risks.regression"
        ".competing_risks_proportional_hazard"
    ),
    "ParametricCompetingRisks": (
        "surpyval.univariate.competing_risks.parametric"
        ".parametric_competing_risks"
    ),
    "ParametricCompetingRisksRegression": (
        "surpyval.univariate.competing_risks.regression"
        ".parametric_competing_risks_regression"
    ),
    "CompetingRisks": (
        "surpyval.univariate.competing_risks.nonparametric.competing_risks"
    ),
    "LandmarkCox": "surpyval.univariate.landmark.landmark_cox",
    "RelativeSurvival": "surpyval.univariate.relative.net_survival",
    "ExcessHazard": "surpyval.univariate.relative.excess_hazard",
    "RateTable": "surpyval.univariate.relative.rate_table",
    "DiscreteTimeMultiState": "surpyval.multistate.discrete_time",
    "MultiState": "surpyval.multistate.nonparametric",
    "MultiStateProportionalHazards": "surpyval.multistate.regression",
    "PanelMultiState": "surpyval.multistate.panel",
    "PanelMultiStateRegression": "surpyval.multistate.panel",
    "ParametricMultiState": "surpyval.multistate.parametric",
    "ParametricPanelMultiState": "surpyval.multistate.parametric_panel",
    "ParametricPanelMultiStateRegression": (
        "surpyval.multistate.parametric_panel"
    ),
    "ParametricMultiStateRegression": "surpyval.multistate.parametric",
    "CauseSpecificMCF": (
        "surpyval.recurrent.competing_risks.nonparametric.cause_specific_mcf"
    ),
    "CauseSpecificNHPP": (
        "surpyval.recurrent.competing_risks.parametric.cause_specific_nhpp"
    ),
    "CauseSpecificPanelCountMCF": (
        "surpyval.recurrent.competing_risks.nonparametric"
        ".cause_specific_panel_count_mcf"
    ),
    "CauseSpecificPanelCountRegression": (
        "surpyval.recurrent.competing_risks.regression"
        ".cause_specific_panel_count_regression"
    ),
    "CauseSpecificProportionalIntensity": (
        "surpyval.recurrent.competing_risks.regression"
        ".cause_specific_proportional_intensity"
    ),
    "CauseSpecificAndersenGill": (
        "surpyval.recurrent.competing_risks.regression"
        ".cause_specific_andersen_gill"
    ),
    "CauseSpecificFrailty": (
        "surpyval.recurrent.competing_risks.regression"
        ".cause_specific_frailty"
    ),
    "NonParametricCounting": "surpyval.recurrent.nonparametric.mcf",
    "TerminalMCF": "surpyval.recurrent.nonparametric.terminal_mcf",
    "DiscreteGrowthModel": "surpyval.recurrent.discrete_growth",
    "BinomialRegressionModel": "surpyval.univariate.binomial_regression",
    "DiscreteTimeRegressionModel": (
        "surpyval.univariate.discrete_time_regression"
    ),
    "CompetingRisksFrailty": (
        "surpyval.univariate.competing_risks.regression.shared_frailty"
    ),
    "DiscreteTimeCompetingRisksModel": (
        "surpyval.univariate.competing_risks.regression.discrete_time_causes"
    ),
    "JelinskiMorandaModel": "surpyval.recurrent.software.jelinski_moranda",
    "JointFrailtyModel": "surpyval.recurrent.joint_frailty",
    "LittlewoodVerrallModel": (
        "surpyval.recurrent.software.littlewood_verrall"
    ),
    "SharedFrailtyModel": "surpyval.recurrent.shared_frailty",
    "NestedFrailtyModel": "surpyval.recurrent.nested_frailty",
    "PanelCountMCF": "surpyval.recurrent.panel_count",
    "PanelCountRegression": "surpyval.recurrent.panel_count",
    "ParametricRecurrenceModel": (
        "surpyval.recurrent.parametric.parametric_recurrence"
    ),
    "ProportionalIntensityModel": (
        "surpyval.recurrent.regression.proportional_intensity"
    ),
    "GhoshLinModel": "surpyval.recurrent.regression.ghosh_lin",
    "RecurrentCoxModel": "surpyval.recurrent.regression.recurrent_cox",
    "RecurrentCoxFrailtyModel": (
        "surpyval.recurrent.regression.recurrent_cox_frailty"
    ),
    "RenewalModel": "surpyval.recurrent.renewal.renewal_model",
    "RenewalRegressionModel": (
        "surpyval.recurrent.renewal.renewal_regression"
    ),
    "DegradationModel": "surpyval.degradation.degradation_model",
    "InducedFailureDistribution": "surpyval.degradation.rul",
    "WienerProcessModel": "surpyval.degradation.process_models",
    "GammaProcessModel": "surpyval.degradation.process_models",
    "DestructiveDegradationModel": "surpyval.degradation.destructive",
    "SurvivalTree": "surpyval.ml.forest.tree",
    "RandomSurvivalForest": "surpyval.ml.forest.forest",
    # The degenerate distributions are stateless: the class is the model,
    # so they serialise by name alone.
    "NeverOccurs": ("surpyval.univariate.parametric.distributions.degenerate"),
    "InstantlyOccurs": (
        "surpyval.univariate.parametric.distributions.degenerate"
    ),
}

# ``"parameterization"`` value -> (defining module, class name), for
# the core univariate families, which carry no ``"model"`` class tag.
# (The non-parametric dicts do have a ``"model"`` key, but it holds the
# estimator name -- e.g. ``"Kaplan-Meier"`` -- not a class name.)
_PARAMETERIZATIONS: dict[str, tuple[str, str]] = {
    "parametric": (
        "surpyval.univariate.parametric.parametric",
        "Parametric",
    ),
    "non-parametric": (
        "surpyval.univariate.nonparametric.nonparametric",
        "NonParametric",
    ),
    "parametric-regression": (
        "surpyval.univariate.regression.parametric_regression_model",
        "ParametricRegressionModel",
    ),
    "copula": (
        "surpyval.multivariate.parametric.copula.copula_model",
        "CopulaModel",
    ),
    "copula-regression": (
        "surpyval.multivariate.parametric.copula.copula_regression_model",
        "CopulaRegressionModel",
    ),
    "bivariate-non-parametric": (
        "surpyval.multivariate.nonparametric.dabrowska",
        "BivariateNonParametric",
    ),
    "bivariate-turnbull": (
        "surpyval.multivariate.nonparametric.bivariate_turnbull",
        "BivariateTurnbullModel",
    ),
}


# The version of the serialised-dictionary layout, stamped into every
# ``to_dict`` output as ``"schema"``. Bump it only when a dictionary's
# shape changes incompatibly; the readers use it to recognise (and
# refuse, with a clear error) documents written by a newer SurPyval,
# and to migrate older layouts where needed. Documents with no
# ``"schema"`` key predate versioning and read as schema 0.
#
# Schema 2 writes non-finite floats as ``null`` plus a ``"non_finite"``
# record (see :func:`encode_non_finite`); schema 0 and 1 documents wrote
# them as the non-standard ``NaN`` / ``Infinity`` / ``-Infinity``
# literals, which Python's ``json`` (and BSON) read back as floats, so
# they need no migration.
#
# ``SCHEMA_VERSION`` is the newest layout this SurPyval reads and
# writes, but a document is stamped with the *oldest* version that can
# read it correctly (see :func:`stamp_schema`): a dictionary with no
# non-finite value has exactly the schema-1 layout, and a SurPyval that
# reads only schema 1 (v0.20) restores it identically, so it is stamped
# 1. A document that a schema-1 reader would get wrong is stamped 2,
# which such a reader refuses with a request to upgrade: one carrying a
# ``"non_finite"`` record (whose ``null`` values it would take for
# missing entries), a formula model whose design-matrix state is
# stored only in the schema-2 form (see ``_formula_without_levels``), or a
# non-parametric estimate with the ``"support"`` its ``set_support`` gave
# it (new in schema 2; a schema-1 reader would silently drop it, and
# with it the estimate's values outside the data), or a regression model
# fitted with ``center=True``, with a nonzero covariate ``"center"`` (new
# in schema 2, #459, #463; a schema-1 reader would ignore it and take the
# baseline, which is that of a unit at the centre, for the baseline at 0).
#
# Schema 3 is data with sampling weights ``w`` (``"w"``), and was a model
# fitted with them (``"weighted": true``) until v0.27: a schema-2 reader
# would drop the weights and give the model's bounds the classical
# meaning, so it is refused there.
#
# Schema 4 is the layout of v0.27, which a v0.26 reader (schema 3) refuses.
# It is needed by a stratified Cox model (a ``"strata"`` list of
# baselines): a schema-3 reader would read the first stratum's baseline,
# which the dict also holds at the top level, as the model's. (A
# stratified Fine-Gray model, whose dict has no top-level baseline, is
# stamped 4 for the same list.) And by a
# distributional regression model whose coefficients carry SurPyval's sign
# convention (``"coefficient_signs"``): a v0.26 reader would read a scale's
# coefficients with the opposite sign and predict the opposite effect.
# And by every model fitted with weights (``"weighted": true``): its
# ``"hess_inv"`` is the inverse Hessian, as the attribute is, and its
# robust covariance is under ``"covariance"``, where v0.26 wrote the
# robust block as ``"hess_inv"`` and its bounds read it there; a v0.26
# reader would bound the model with the (smaller) inverse Hessian.
# And by a ParametricCompetingRisks model fitted jointly (left- or
# interval-censored rows): its ``"joint"`` entry holds the covariance over
# every cause's parameters and the joint likelihood, which a v0.26 reader
# would silently drop, bounding the incidences without the terms between
# causes.
# And by data with states (a ``SurpyvalData`` with ``"s"``): a v0.26
# reader would drop the states and take the stays in every state as one
# sample; and data with terminal flags (``"a"``), whose units' several
# rows it would take as units of their own.
#
# Schema 5 is the layout of v0.29, which a v0.28 reader (schema 4)
# refuses. It is needed by a joint model with the accelerated survival
# part (``"survival": "AFT"``): a v0.28 reader would ignore the entry
# and predict from the parameters as if the marker multiplied the
# hazard. And by a two-stage joint model (``"how": "two-stage"``): a
# v0.28 reader would ignore the entry and present the approximate
# estimate as the joint likelihood's. And by a joint model with a lag
# (``"lag"`` above 0): a v0.28 reader would ignore the entry and predict
# as if the hazard followed the marker with no delay. And by a joint
# model with a weight on its accumulated exposure (``"weight"``): a
# v0.28 reader would ignore the entry and predict as if all the exposure
# counted equally. And by a joint
# model with more than three varying path parameters: a v0.28 reader has
# no prediction grid for four or five, and would fail with a KeyError at
# its first prediction rather than refuse at the load. And by a joint
# model whose varying path parameters are not all correlated
# (``"random_effects"`` other than ``"full"``): a v0.28 reader would
# ignore the entry and read the parameters after the sds as a
# correlation of every pair, misplacing every one after them.
#
# Schema 6 is the layout of v0.30, which a v0.29 reader (schema 5)
# refuses. It is needed by a joint or degradation model whose path is a
# spline (``"path_model"`` a dictionary of its knots, not a name): a
# v0.29 reader has no such path, and would fail on the dictionary with a
# ``TypeError`` or an unhelpful message rather than ask for an upgrade.
# Every other document keeps the schema it had.
#
# Schema 7 is the layout of v0.33, which a v0.32 reader (schema 6)
# refuses. It is needed by a panel multi-state model with misclassified
# states (a ``"misclassification"`` entry): a v0.32 reader would ignore
# the entry, take the fitted vector's extra entries (the probabilities'
# logits) for nothing it knows, and fail at its first prediction with a
# shape error rather than ask for an upgrade. Every other document keeps
# the schema it had.
#
# Schema 8 is the layout of v0.36, which a v0.35 reader (schema 7)
# refuses. It is needed by a Bayesian Cox fit with Efron's ties on data
# with tied failures (its target's ``"efron_steps": true``): a v0.35
# reader would ignore the entry and draw the baseline, and any new
# likelihood, with Breslow's ties.
# And by a discrete-time hazard regression fitted by
# ``fit_tvc`` (``"tvc_subject_ids"``): a v0.35 reader would ignore the
# entry and resample the rows of one unit as units of their own, too
# narrow or too wide a bootstrap bound.
# It is needed too by a ParametricCompetingRisksRegression fitted jointly
# (left- or interval-censored rows): its ``"joint"`` entry holds the
# covariance over every cause's parameters and the joint likelihood, which
# a reader of schema 7 would silently drop, bounding the incidences
# without the terms between causes.
# And by a FrailtyModel fitted with delayed entry (``"entry_selects"``):
# its estimates assume how the units were sampled, which a reader of
# schema 7 would drop, and print the model as one of units followed from
# the start.
# And by a panel multi-state model with covariates on its
# misclassification or initial probabilities (a
# ``"misclassification_covariates"`` or ``"initial_covariates"`` entry): a
# schema-7 reader would ignore the entry and read the coefficients in the
# fitted vector as initial probabilities' logits.
# And by a regression fitted with a group penalty (a ``"penalty"`` with
# ``"groups"``): a reader of schema 7 would drop the groups and report the
# penalty as an elastic net's on each column.
# And by a parametric regression on a discrete baseline, fitted by the
# probability of each count (``"counts_likelihood"``, #2236): SurPyval 0.34
# and before saved one fitted by a continuous life's density, wrong, under
# an older schema, which is refused at the load.
# And by a binomial regression fitted by Firth's penalised likelihood
# (``"firth"``): a reader of schema 7 would take its estimates for the
# maximum-likelihood ones and bound them by the unpenalised profile.
# And by a Cox-Aalen model whose multiplicative covariates are so far from 0
# that no float holds its curves there (``"middle_only"``): a reader of
# schema 7 would take them for 0, and predict that nothing ever fails.
# Every other document keeps the schema it had.
SCHEMA_VERSION = 8

# The schema of a document that needs more than schema 1 but is not
# weighted.
_SCHEMA_NON_FINITE = 2

# The schema of weighted data.
_SCHEMA_WEIGHTED = 3

# The schema of a weighted model: v0.27's schema 4, its "hess_inv" the
# inverse Hessian (a v0.26 weighted model's "hess_inv" is the robust
# covariance).
WEIGHTED_MODEL_SCHEMA = 4

# The schema of a stratified Cox model, and of a model whose coefficients
# carry their signs: both are v0.27's schema 4.
_SCHEMA_STRATIFIED = 4
_SCHEMA_SIGNED = 4

# The schema of a jointly fitted ParametricCompetingRisks model (its
# ``"joint"`` entry): v0.27's schema 4.
_SCHEMA_JOINT = 4

# The schema of a jointly fitted ParametricCompetingRisksRegression.
_SCHEMA_JOINT_REGRESSION = 8

# The schema of a frailty model fitted with delayed entry.
_SCHEMA_ENTRY_FRAILTY = 8

# The schema of data with states (``"s"``): v0.27's schema 4.
_SCHEMA_STATES = 4

# The schema of data with named measurements (``"m"``; the old unnamed
# ``"markers"`` keep their layout): v0.27's schema 4, which a v0.26
# reader refuses rather than silently drop the readings.
_SCHEMA_MEASUREMENTS = 4

# The schema of a joint model with the accelerated survival part
# (``"survival": "AFT"``), fitted in two stages (``"how":
# "two-stage"``), with a lag (``"lag"`` above 0), with a weight on its
# accumulated exposure (``"weight"``), with more than three varying path
# parameters or with some of them uncorrelated (``"random_effects"``
# other than ``"full"``): v0.29's schema 5. Also a parametric model with
# a hazard ratio other than 1 (``"hr"``), which a v0.28 reader would load
# without it.
_SCHEMA_ACCELERATED_JOINT = 5
# A joint or degradation model on a spline path (schema 6).
_SCHEMA_SPLINE_PATH = 6
# A panel multi-state model with misclassified states (schema 7).
_SCHEMA_HIDDEN_PANEL = 7
# A Bayesian Cox fit with Efron's ties on tied failures (schema 8).
_SCHEMA_EFRON_BAYES = 8
# A discrete-time hazard regression fitted by ``fit_tvc`` (schema 8).
SCHEMA_UNIT_ROWS = 8
# A binomial regression fitted by Firth's penalised likelihood (schema 8).
SCHEMA_FIRTH_TRIALS = 8
# The same with covariates on the misclassification or initial
# probabilities (schema 8).
_SCHEMA_HIDDEN_COVARIATES = 8
# A parametric regression on a discrete baseline (schema 8).
SCHEMA_COUNTS_LIKELIHOOD = 8

# A Cox-Aalen model with no curves at covariates of 0 (schema 8).
SCHEMA_CURVES_AT_THE_MIDDLE = 8

# The most path parameters a v0.28 joint model may vary between items.
_MAX_VARYING_V028 = 3

# The oldest version whose readers restore a document with neither of
# those exactly as this SurPyval does.
_SCHEMA_WITHOUT_NON_FINITE = 1

# The key under which a serialised dictionary records the meaning of the
# ``null`` values that stand in for its non-finite floats.
NON_FINITE_KEY = "non_finite"

# ``"non_finite"`` kind -> the float it stands for, in the order the
# kinds are written.
_NON_FINITE_KINDS: dict[str, float] = {
    "inf": math.inf,
    "-inf": -math.inf,
    "nan": math.nan,
}


def require_model_tag(model_dict: dict, tag: str, human: str) -> None:
    """Reject a ``from_dict`` dictionary whose ``model`` tag is not ``tag``.

    Every serialisable model's ``from_dict`` starts with this check;
    each used to write out the three-line guard itself. ``human`` is the
    phrase for the thing being built ("a renewal model", "an MCF
    estimate", ...); the raised message always contains ``tag`` so a
    caller can match on the model name.
    """
    if model_dict.get("model") != tag:
        article = "an" if tag[0] in "AEIOU" else "a"
        raise ValueError(f"Must create {human} from {article} {tag} dict")


def _pointer_token(key: Any) -> str:
    # RFC 6901 escaping: "~" first, so the "~1" written for "/" is not
    # itself re-escaped.
    return str(key).replace("~", "~0").replace("/", "~1")


def _non_finite_kind(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return "inf" if value > 0 else "-inf"


#: Below this length a list is walked item by item: the one-pass paths
#: have the fixed cost of an array round trip.
_FAST_LIST_MIN = 8

#: Scalar types ``_encode`` returns as they are.
_PLAIN_SCALARS = frozenset((int, bool, str, type(None)))
_FLOAT = frozenset((float,))
_LIST = frozenset((list,))


def _all_of_types(values: Any, types: frozenset) -> bool:
    """Whether every item's type is exactly one of ``types`` (a subclass,
    such as ``bool`` for ``int``, does not count unless listed)."""
    return types.issuperset(map(type, values))


def _float_rows(value: list) -> bool:
    """Whether ``value`` is a list of float lists of one common length,
    as ``tolist`` gives for a two-column float array (a model's interval
    or truncation data)."""
    return (
        _all_of_types(value, _LIST)
        and len(set(map(len, value))) == 1
        and len(value[0]) > 0
        and _all_of_types(itertools.chain.from_iterable(value), _FLOAT)
    )


def _encode_floats(
    array: np.ndarray,
    pointer: str,
    found: dict[str, list[str]],
    out: "list | None" = None,
) -> list:
    """``_encode`` of a float array of one or more dimensions in one pass:
    ``tolist`` (or ``out``, a fresh list already holding it) with the
    non-finite entries set to ``None``, and pointers built for those
    entries only, in the order the item-by-item walk visits them
    (row-major, as ``argwhere`` lists them)."""
    if out is None:
        out = array.tolist()
    bad = ~np.isfinite(array)
    if not bad.any():
        return out
    values = array[bad]
    kinds = np.where(
        np.isnan(values), "nan", np.where(values > 0, "inf", "-inf")
    )
    kinds = kinds.tolist()
    if array.ndim == 1:
        for j, kind in zip(np.flatnonzero(bad).tolist(), kinds):
            found[kind].append(f"{pointer}/{j}")
            out[j] = None
        return out
    if array.ndim == 2:
        for (i, j), kind in zip(np.argwhere(bad).tolist(), kinds):
            found[kind].append(f"{pointer}/{i}/{j}")
            out[i][j] = None
        return out
    for index, kind in zip(np.argwhere(bad).tolist(), kinds):
        found[kind].append(pointer + "".join(f"/{j}" for j in index))
        row = out
        for j in index[:-1]:
            row = row[j]
        row[index[-1]] = None
    return out


def _encode(
    value: Any,
    pointer: str,
    found: dict[str, list[str]],
    stamped: bool = False,
) -> Any:
    """``value`` with native types and its non-finite floats as ``None``,
    recording each replaced float's pointer in ``found``. With
    ``stamped``, a nested dictionary that carries a ``"schema"`` (a model
    dictionary ``to_dict`` has already finished) is taken as it is."""
    if isinstance(value, np.ndarray):
        # Numeric arrays -- a fitted model's curves and data -- in one
        # pass, not one recursive call per item (#515).
        if value.ndim and value.dtype.kind == "f":
            return _encode_floats(value, pointer, found)
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if type(value) is list and len(value) >= _FAST_LIST_MIN:
        # Likewise the lists ``tolist`` gives.
        if _all_of_types(value, _FLOAT):
            array = np.array(value, dtype=float)
            return _encode_floats(array, pointer, found, list(value))
        if _float_rows(value):
            array = np.array(value, dtype=float)
            return _encode_floats(array, pointer, found)
        if _all_of_types(value, _PLAIN_SCALARS):
            return list(value)
    if isinstance(value, dict):
        if stamped and "schema" in value:
            return value
        return {
            k: _encode(v, f"{pointer}/{_pointer_token(k)}", found, stamped)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = [
            _encode(v, f"{pointer}/{j}", found, stamped)
            for j, v in enumerate(value)
        ]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, float) and not math.isfinite(value):
        found[_non_finite_kind(value)].append(pointer)
        return None
    return value


def encode_non_finite(model_dict: dict, stamped: bool = False) -> dict:
    """Make a serialised dictionary strict JSON, in place.

    ``json.dumps`` writes ``inf``, ``-inf`` and ``nan`` as the literals
    ``Infinity``, ``-Infinity`` and ``NaN``, which are not JSON: strict
    parsers (JavaScript's ``JSON.parse``, many databases) refuse the
    whole document. Yet the values are meaningful in a fitted model --
    an untruncated bound, the cumulative hazard after the last death, an
    undefined variance -- so they cannot simply be dropped.

    The convention: each non-finite float is written as ``null``, and
    the dictionary records what every such ``null`` stood for under
    ``"non_finite"``, as lists of RFC 6901 JSON Pointers relative to the
    dictionary, grouped by kind::

        {"H": [0.1, 0.4, null], "greenwood": [0.01, 0.05, null],
         "non_finite": {"inf": ["/H/2"], "nan": ["/greenwood/2"]}}

    A ``null`` that no pointer names is an ordinary ``None``. Readers put
    the floats back with :func:`decode_non_finite`, which every
    ``from_dict`` does; a consumer in another language sees ``null``
    where no number applies and can use the record to recover the exact
    values. The kinds with no values are omitted, as is the record
    itself when the dictionary holds no non-finite float.

    Numpy arrays and scalars are converted to native Python types on the
    way, so the dictionary is also BSON-native. A record the dictionary
    already carries (``to_dict`` output re-encoded) is extended, and the
    records of nested model dictionaries are left in place.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.serialisation import encode_non_finite
    >>> encode_non_finite({"H": [0.5, np.inf], "var": np.nan})
    {'H': [0.5, None], 'var': None, 'non_finite': {'inf': ['/H/1'], 'nan': ['/var']}}

    With ``stamped``, the nested model dictionaries that ``to_dict`` has
    already finished (each carries its ``"schema"``) are not walked again:
    they are strict JSON already, with records of their own.
    """  # noqa: E501
    found: dict[str, list[str]] = {kind: [] for kind in _NON_FINITE_KINDS}
    for key in list(model_dict):
        if key != NON_FINITE_KEY:
            model_dict[key] = _encode(
                model_dict[key], "/" + _pointer_token(key), found, stamped
            )
    if any(found.values()):
        record = dict(model_dict.get(NON_FINITE_KEY) or {})
        for kind, pointers in found.items():
            if pointers:
                record[kind] = list(record.get(kind, [])) + pointers
        model_dict[NON_FINITE_KEY] = record
    return model_dict


def _corrupt_record(detail: str) -> ValueError:
    return ValueError(
        f"The serialised model's {NON_FINITE_KEY!r} record is corrupt:"
        f" {detail}."
    )


def _parse_record(record: Any) -> dict[str, Any]:
    """A ``"non_finite"`` record as a trie: path token -> sub-trie, with
    the restored float at each leaf."""
    if not isinstance(record, dict):
        raise _corrupt_record("it is not a dictionary")
    trie: dict[str, Any] = {}
    for kind, pointers in record.items():
        if kind not in _NON_FINITE_KINDS:
            raise _corrupt_record(
                f"unknown kind {kind!r}, expected one of"
                f" {list(_NON_FINITE_KINDS)}"
            )
        if not isinstance(pointers, list):
            raise _corrupt_record(f"the {kind!r} entry is not a list")
        for pointer in pointers:
            if not isinstance(pointer, str) or not pointer.startswith("/"):
                raise _corrupt_record(f"{pointer!r} is not a JSON Pointer")
            tokens = pointer[1:].split("/")
            if "~" in pointer:
                tokens = [
                    t.replace("~1", "/").replace("~0", "~") for t in tokens
                ]
            node = trie
            for token in tokens[:-1]:
                node = node.setdefault(token, {})
                if not isinstance(node, dict):
                    raise _corrupt_record(f"{pointer!r} overlaps a value")
            if tokens[-1] in node:
                raise _corrupt_record(f"{pointer!r} is listed twice")
            node[tokens[-1]] = _NON_FINITE_KINDS[kind]
    return trie


def _merge_tries(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    for token, sub in b.items():
        if token not in out:
            out[token] = sub
        elif isinstance(out[token], dict) and isinstance(sub, dict):
            out[token] = _merge_tries(out[token], sub)
        else:
            raise _corrupt_record("two records name the same value")
    return out


_CONTAINERS = (dict, list, tuple)

# The types ``json.loads`` gives a scalar, for a quick check that a list
# holds nothing to recurse into.
_JSON_SCALARS = frozenset((int, float, str, bool, type(None)))


def _is_flat(value: Any) -> bool:
    """Whether the list or tuple ``value`` holds no dict, list or tuple."""
    return _JSON_SCALARS.issuperset(map(type, value)) or not any(
        isinstance(v, _CONTAINERS) for v in value
    )


def _path(where: str, key: Any) -> str:
    return where if key is None else f"{where}/{key}"


def _decode_leaf(value: Any, trie: Any, where: str, key: Any) -> Any:
    """``_decode`` of the entry ``key`` of the container at ``where``. A
    scalar entry, or a list of them, is settled here without building its
    path, which is only needed for an error message."""
    if isinstance(value, _CONTAINERS):
        if isinstance(value, dict) or isinstance(trie, float):
            return _decode(value, trie, f"{where}/{key}")
        if not _is_flat(value):
            return _decode(value, trie, f"{where}/{key}")
        if trie is None:
            return value
        return _decode_flat(value, trie, where, key)
    if trie is None:
        return value
    if isinstance(trie, float):
        if value is not None:
            raise _corrupt_record(
                f"it names {where}/{key}, which holds {value!r}, not null"
            )
        return trie
    # A record naming values inside a null is let through: the whole
    # array was nulled (a hand edit, or a legacy layout rebuilt from a
    # newer dict), so there is nothing left to restore.
    if value is not None:
        raise _corrupt_record(
            f"it names a path inside the value at {where}/{key}"
        )
    return value


def _decode(value: Any, trie: Any, where: str) -> Any:
    """``value`` with the ``null`` values ``trie`` names restored; the
    same object when nothing inside it changes."""
    if isinstance(trie, float):
        if value is not None:
            raise _corrupt_record(
                f"it names {where}, which holds {value!r}, not null"
            )
        return trie
    if isinstance(value, dict):
        if NON_FINITE_KEY in value:
            own = _parse_record(value[NON_FINITE_KEY])
            trie = own if trie is None else _merge_tries(trie, own)
        if trie is None:
            children = {
                k: _decode_leaf(v, None, where, k) for k, v in value.items()
            }
        else:
            children = {}
            for k, v in value.items():
                if k != NON_FINITE_KEY:
                    children[k] = _decode_leaf(v, trie.get(str(k)), where, k)
            missing = set(trie) - {str(k) for k in value}
            if missing:
                raise _corrupt_record(
                    f"it names {where}/{sorted(missing)[0]}, which does"
                    " not exist"
                )
        if children.keys() == value.keys() and all(
            children[k] is value[k] for k in value
        ):
            return value
        return children
    if isinstance(value, (list, tuple)):
        if _is_flat(value):
            # A list of numbers -- a model's data or curves -- is only
            # visited where the record names an item (#515).
            if trie is None:
                return value
            return _decode_flat(value, trie, where, None)
        if trie is None:
            items = [_decode(v, None, where) for v in value]
        else:
            items = [
                _decode_leaf(v, trie.get(str(j)), where, j)
                for j, v in enumerate(value)
            ]
            _check_indices(trie, len(value), where)
        if all(a is b for a, b in zip(items, value)):
            return value
        return tuple(items) if isinstance(value, tuple) else items
    # A record naming values inside a null is let through: the whole
    # array was nulled (a hand edit, or a legacy layout rebuilt from a
    # newer dict), so there is nothing left to restore.
    if trie is not None and value is not None:
        raise _corrupt_record(f"it names a path inside the value at {where}")
    return value


def _decode_flat(value: Any, trie: dict, where: str, key: Any) -> Any:
    """``_decode`` of the list or tuple of scalars at ``where``/``key``
    with a record naming some of its items. Only the named items are
    visited, in index order, so the first error is the one the item by
    item walk raises."""
    named = [(int(t), t) for t in trie if _is_index(t, len(value))]
    if len(named) > 1:
        named.sort()
    items = None
    for j, token in named:
        sub = trie[token]
        item = value[j]
        if isinstance(sub, float):
            if item is not None:
                raise _corrupt_record(
                    f"it names {_path(where, key)}/{j}, which holds"
                    f" {item!r}, not null"
                )
            if items is None:
                items = list(value)
            items[j] = sub
        elif item is not None:
            # See ``_decode_leaf``: a path inside a null is let through.
            raise _corrupt_record(
                "it names a path inside the value at"
                f" {_path(where, key)}/{j}"
            )
    if len(named) != len(trie):
        _check_indices(trie, len(value), _path(where, key))
    if items is None:
        return value
    return tuple(items) if isinstance(value, tuple) else items


def _check_indices(trie: dict, length: int, where: str) -> None:
    """Refuse a record naming an item past the end of a list (or not an
    index at all)."""
    if len(trie) > length or not all(
        _is_index(token, length) for token in trie
    ):
        missing = set(trie) - {str(j) for j in range(length)}
        raise _corrupt_record(
            f"it names {where}/{sorted(missing)[0]}, which does not exist"
        )


def _is_index(token: str, length: int) -> bool:
    """Whether ``token`` is ``str(j)`` for an index ``j`` below
    ``length``."""
    return (
        token.isdecimal()
        and str(int(token)) == token
        and (int(token) < length)
    )


def decode_non_finite(model_dict: dict) -> dict:
    """Undo :func:`encode_non_finite`: the dictionary with every ``null``
    its ``"non_finite"`` records name put back to ``inf``, ``-inf`` or
    ``nan``, and the records removed.

    The records of nested model dictionaries are applied too. The input
    is not modified; a dictionary without records (including those
    written before schema 2, whose non-finite values were stored as
    floats) is returned unchanged. A record naming a missing entry or a
    value that is not ``null`` raises a ``ValueError``.

    Examples
    --------
    >>> from surpyval.serialisation import decode_non_finite
    >>> decode_non_finite(
    ...     {"H": [0.5, None], "non_finite": {"inf": ["/H/1"]}}
    ... )
    {'H': [0.5, inf]}
    """
    return _decode(model_dict, None, "")


def required_schema(model_dict: dict, stamped: bool = False) -> int:
    """The oldest schema version that reads ``model_dict`` correctly.

    2 if the dictionary, or a model dictionary nested in it, records
    non-finite values as ``null`` (a ``"non_finite"`` record, see
    :func:`encode_non_finite`), which a schema-1 reader would take for
    missing entries, holds a regression formula that only a schema-2
    reader can rebuild (wrapped categoricals such as ``C(g)``, integer
    levels, or fitted transforms such as ``scale(z)``), or holds the
    ``"support"`` of a non-parametric estimate's ``set_support``, the
    ``"band_n"`` of its ``band`` or the ``"algorithm"`` of a Turnbull fit
    by the EM-ICM, or the nonzero covariate ``"center"`` of
    a regression model fitted with ``center=True``, which a schema-1
    reader would silently ignore; 1
    otherwise, the layout SurPyval v0.20 reads. This is the version
    :func:`stamp_schema` writes. With ``stamped``, a nested model
    dictionary that carries its ``"schema"`` counts by that version
    rather than being searched again (it is 2 exactly when something in
    it needs schema 2).

    Examples
    --------
    >>> from surpyval.serialisation import required_schema
    >>> required_schema({"params": [10.0, 2.0]})
    1
    >>> required_schema({"H": [0.1, None], "non_finite": {"inf": ["/H/1"]}})
    2
    >>> required_schema({"x": [1.0, 2.0], "support": [0.0, 5.0]})
    2
    >>> required_schema({"beta": [0.5], "center": [0.0]})
    1
    >>> required_schema({"beta": [0.5], "center": [2000.0]})
    2
    """
    stamped_versions: list = []
    dicts = _nested_dicts(model_dict, stamped_versions if stamped else None)
    if _SCHEMA_EFRON_BAYES in stamped_versions or any(
        _is_efron_bayes(d) for d in dicts
    ):
        return _SCHEMA_EFRON_BAYES
    if _SCHEMA_JOINT_REGRESSION in stamped_versions or any(
        _is_joint_regression(d)
        or _has_grouped_penalty(d)
        or d.get("counts_likelihood") is True
        for d in dicts
    ):
        return _SCHEMA_JOINT_REGRESSION
    if any(_is_entry_frailty(d) for d in dicts):
        return _SCHEMA_ENTRY_FRAILTY
    if _SCHEMA_HIDDEN_COVARIATES in stamped_versions or any(
        _is_hidden_panel(d)
        and any(
            d.get(key) is not None
            for key in ("misclassification_covariates", "initial_covariates")
        )
        for d in dicts
    ):
        return _SCHEMA_HIDDEN_COVARIATES
    if _SCHEMA_HIDDEN_PANEL in stamped_versions or any(
        _is_hidden_panel(d) for d in dicts
    ):
        return _SCHEMA_HIDDEN_PANEL
    if _SCHEMA_SPLINE_PATH in stamped_versions or any(
        _is_spline_path(d) for d in dicts
    ):
        return _SCHEMA_SPLINE_PATH
    if _SCHEMA_ACCELERATED_JOINT in stamped_versions or any(
        _is_schema_5_joint(d) or _has_hazard_ratio(d) for d in dicts
    ):
        return _SCHEMA_ACCELERATED_JOINT
    if _SCHEMA_STRATIFIED in stamped_versions or any(
        _is_stratified(d) for d in dicts
    ):
        return _SCHEMA_STRATIFIED
    if _SCHEMA_SIGNED in stamped_versions or any(
        "coefficient_signs" in d for d in dicts
    ):
        return _SCHEMA_SIGNED
    if any(_is_joint(d) for d in dicts):
        return _SCHEMA_JOINT
    if any(_has_states(d) for d in dicts):
        return _SCHEMA_STATES
    if any(_has_measurements(d) for d in dicts):
        return _SCHEMA_MEASUREMENTS
    if any(d.get("weighted") is True for d in dicts):
        return WEIGHTED_MODEL_SCHEMA
    if _SCHEMA_WEIGHTED in stamped_versions or any(
        _is_weighted(d) for d in dicts
    ):
        return _SCHEMA_WEIGHTED
    return (
        _SCHEMA_NON_FINITE
        if _SCHEMA_NON_FINITE in stamped_versions
        or any(
            _has_non_finite(d)
            or _formula_without_levels(d)
            or _has_support(d)
            or _center_nonzero(d)
            for d in dicts
        )
        else _SCHEMA_WITHOUT_NON_FINITE
    )


def _is_efron_bayes(d: dict) -> bool:
    """Whether ``d`` is the target of a Bayesian Cox fit whose tied
    failures have Efron's steps (``"efron_steps"``), which a v0.35 reader
    would read with Breslow's ties: schema 8."""
    return d.get("target") == "cox" and d.get("efron_steps") is True


def _has_grouped_penalty(d: dict) -> bool:
    """Whether ``d`` is a regression fitted with ``penalty_groups`` (which a
    v0.35 reader would drop, reading a penalty on each column): schema 8."""
    penalty = d.get("penalty")
    return isinstance(penalty, dict) and "groups" in penalty


def _is_hidden_panel(d: dict) -> bool:
    """Whether ``d`` is a panel multi-state model with misclassified
    states (a ``"misclassification"`` entry, which a v0.32 reader has no
    place for): schema 7."""
    return d.get("misclassification") is not None and d.get("model") in (
        "PanelMultiState",
        "PanelMultiStateRegression",
    )


def _is_spline_path(d: dict) -> bool:
    """Whether ``d`` is a joint or degradation model on a spline path
    (its ``"path_model"`` a dictionary, where a v0.29 reader takes a
    name and fails on anything else): schema 6."""
    return isinstance(d.get("path_model"), dict) and d.get("model") in (
        "JointModel",
        "DegradationModel",
    )


def _is_schema_5_joint(d: dict) -> bool:
    """Whether ``d`` is a joint model a v0.28 reader would get wrong: one
    with the accelerated survival part, fitted in two stages, with a
    lag, with a weight on its accumulated exposure, with more than three
    varying path parameters, with a covariance structure other than the
    full one (some correlations held at 0, so fewer parameters than a
    v0.28 reader takes) or with failure modes (``"causes"``: a baseline
    and effects for each, where a v0.28 reader takes one). Each needs
    schema 5."""
    if d.get("model") != "JointModel":
        return False
    return (
        d.get("survival") == "AFT"
        or d.get("how") == "two-stage"
        or (
            any(v > 0 for v in d["lag"].values())
            if isinstance(d.get("lag"), dict)
            else (d.get("lag") or 0) > 0
        )
        or d.get("weight") is not None
        or len(d.get("varying") or ()) > _MAX_VARYING_V028
        or (d.get("random_effects") or "full") != "full"
        or d.get("causes") is not None
    )


def _has_hazard_ratio(d: dict) -> bool:
    """Whether ``d`` is a parametric model with a hazard ratio other than
    1 (``"hr"``), which a v0.28 reader would ignore, loading the model
    without it: schema 5."""
    return (
        d.get("parameterization") == "parametric"
        and d.get("hr") is not None
        and d.get("hr") != 1
    )


def _is_stratified(d: dict) -> bool:
    """Whether ``d`` is a stratified Cox or Fine-Gray model (its
    baselines under ``"strata"``)."""
    return (
        d.get("model") in ("SemiParametricRegressionModel", "FineGrayModel")
        and d.get("strata") is not None
    )


def _is_joint(d: dict) -> bool:
    """Whether ``d`` is a ParametricCompetingRisks model fitted jointly
    (its ``"joint"`` entry)."""
    return (
        d.get("model") == "ParametricCompetingRisks"
        and d.get("joint") is not None
    )


def _is_joint_regression(d: dict) -> bool:
    """Whether ``d`` is a ParametricCompetingRisksRegression fitted
    jointly (its ``"joint"`` entry): schema 8."""
    return (
        d.get("model") == "ParametricCompetingRisksRegression"
        and d.get("joint") is not None
    )


def _is_entry_frailty(d: dict) -> bool:
    """Whether ``d`` is a frailty model fitted with delayed entry (its
    ``"entry_selects"``): schema 8."""
    return (
        d.get("model") == "FrailtyModel" and d.get("entry_selects") is not None
    )


def _has_states(d: dict) -> bool:
    """Whether ``d`` is data with states or terminal flags (a
    ``SurpyvalData`` with ``"s"`` or ``"a"``): an older reader would take
    a unit's several rows as units of their own."""
    return d.get("class") == "SurpyvalData" and (
        d.get("s") is not None or d.get("a") is not None
    )


def _has_measurements(d: dict) -> bool:
    """Whether ``d`` is data with named measurements (a ``SurpyvalData``
    with ``"m"``)."""
    return d.get("class") == "SurpyvalData" and d.get("m") is not None


def _is_weighted(d: dict) -> bool:
    """Whether ``d`` is a model fitted with weights, or data holding
    them."""
    return d.get("weighted") is True or (
        d.get("class") == "SurpyvalData" and d.get("w") is not None
    )


def _nested_dicts(value: Any, stamped: "list | None" = None) -> list:
    """Every dictionary in ``value``, itself included. A list of scalars
    (a model's data) is not walked item by item: walking each of a
    Kaplan-Meier model's 700,000 values, once for each of the four
    checks of ``required_schema``, was 80% of saving it. Given a list
    ``stamped``, a nested dictionary with a ``"schema"`` is not walked:
    its version is appended to ``stamped`` instead."""
    found = []
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if stamped is not None and item is not value and "schema" in item:
                stamped.append(item["schema"])
                continue
            found.append(item)
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)) and not _is_flat(item):
            stack.extend(item)
    return found


def _center_nonzero(d: dict) -> bool:
    """Whether ``d`` has a ``"center"`` with a nonzero entry: the
    covariate means where a model fitted with ``center=True`` has its
    baseline (#459, #463). A schema-1 reader would drop it and read the
    baseline as at 0; a zero centre reads the same either way."""
    center = d.get("center")
    return isinstance(center, (list, tuple)) and any(v != 0 for v in center)


def _has_support(d: dict) -> bool:
    """Whether ``d`` (a cause-specific MCF's per-cause estimates are
    nested) has a ``"support"``, a ``"band_n"`` or an ``"algorithm"``,
    which only the non-parametric estimates' ``to_dict`` writes (from
    ``set_support``, for ``band`` on left truncated data, and for a
    Turnbull fit by the EM-ICM, #620)."""
    return any(
        d.get(key) is not None for key in ("support", "band_n", "algorithm")
    )


def _formula_without_levels(d: dict) -> bool:
    """Whether ``d`` has a ``"formula_meta"`` without the
    ``"factor_levels"`` pair that the v0.17 - v0.20 readers rebuild a
    formula from. That pair is written only when those readers rebuild
    the same design matrix; without it v0.20 fails with a formula error
    rather than a request to upgrade."""
    meta = d.get("formula_meta")
    return isinstance(meta, dict) and "factor_levels" not in meta


def _has_non_finite(d: dict) -> bool:
    """Whether ``d`` (a copula's margins and a forest's trees are
    nested) has a ``"non_finite"`` record."""
    return NON_FINITE_KEY in d


def stamp_schema(model_dict: dict, stamped: bool = False) -> dict:
    """Finish a ``to_dict`` output: make it strict JSON (non-finite floats
    as ``null``, see :func:`encode_non_finite`) and stamp the
    serialisation schema version. Every ``to_dict`` ends with it.

    The version stamped is the oldest that reads the document correctly
    (see :func:`required_schema`): 2 if it (or a model nested in it)
    records non-finite values as ``null``, which a schema-1 reader would
    misread, or carries something only a schema-2 reader restores, and 1
    otherwise, so that SurPyval releases reading schema 1 can still load
    it.

    ``stamped=True`` is for a document made of model dictionaries that
    are finished already (a forest's trees, a tree's leaves): those are
    taken as they are rather than walked again, for the same document
    (#549). Every ``to_dict`` that nests finished dictionaries may pass
    it.
    """
    if stamped:
        encode_non_finite(model_dict, stamped=True)
        model_dict["schema"] = required_schema(model_dict, stamped=True)
    else:
        encode_non_finite(model_dict)
        model_dict["schema"] = required_schema(model_dict)
    return model_dict


def check_schema(model_dict: dict) -> int:
    """Return the ``"schema"`` version of a serialised dictionary, refusing
    one this SurPyval cannot read.

    The version is an integer (``to_dict`` always writes one). Anything
    else is refused rather than guessed at: ``"2"`` and ``2.0`` used to
    slip past the version check, which only looked at ``int`` values, and
    were then read as if they were the current layout. A dictionary with
    no ``"schema"`` key predates versioning and reads as schema 0.
    """
    schema = model_dict.get("schema", 0)
    # ``bool`` is an ``int`` subclass, but ``True`` is not a version.
    if isinstance(schema, bool) or not isinstance(schema, numbers.Integral):
        raise ValueError(
            "The serialised model's 'schema' must be an integer version"
            f" number, got {schema!r}."
        )
    schema = int(schema)
    if schema < 0:
        raise ValueError(
            f"The serialised model's 'schema' version {schema} is invalid:"
            " versions are non-negative."
        )
    if schema > SCHEMA_VERSION:
        raise ValueError(
            f"This serialised model uses schema version {schema}, but "
            f"this version of SurPyval reads schema versions up to "
            f"{SCHEMA_VERSION}. Upgrade surpyval to load it."
        )
    return schema


def check_parameters(dist: Any, params: Any) -> None:
    """Refuse parameters a distribution cannot take, naming the culprit.

    A serialised dictionary is plain data, so a hand-edited or corrupted
    one could restore a model with, say, a negative Weibull scale, which
    then answered every query with NaN or nonsense. ``from_params`` has
    always refused such values; this applies the same bounds (the
    distribution's ``bounds``, ``None`` meaning unbounded) to restored
    parameters. A value *at* a bound is let through, since a fit may
    legitimately end there; NaN is always refused. Distributions without
    ``bounds`` are not checked.
    """
    values = np.atleast_1d(np.asarray(params, dtype=float))
    names = list(getattr(dist, "parameter_names", []) or [])
    if np.isnan(values).any():
        raise ValueError(
            f"The serialised parameters of '{getattr(dist, 'name', dist)}'"
            " contain NaN."
        )
    bounds = getattr(dist, "bounds", None)
    if bounds is None or values.ndim != 1 or len(bounds) != values.size:
        return
    for idx, ((low, high), value) in enumerate(zip(bounds, values)):
        if (low is not None and value < low) or (
            high is not None and value > high
        ):
            name = names[idx] if idx < len(names) else f"#{idx}"
            raise ValueError(
                f"The serialised parameter {name}={float(value)!r} of"
                f" '{getattr(dist, 'name', dist)}' is outside its bounds"
                f" {(low, high)}."
            )


def dict_numbers(model_dict: dict, key: str, matrix: bool = False) -> Any:
    """
    The dictionary's entry ``key`` as a float array: a vector, or with
    ``matrix=True`` a square matrix (a covariance). Strings of numbers are
    read as the numbers (as ``fit`` reads them); anything else -- a word,
    a ragged matrix -- raises a ``ValueError`` naming the entry and what
    it must be, where numpy's "ufunc 'divide' not supported" or
    "inhomogeneous shape" came later (#663). ``None`` stays ``None``.

    Examples
    --------
    >>> from surpyval.serialisation import dict_numbers
    >>> dict_numbers({"params": ["10", 2]}, "params")
    array([10.,  2.])
    >>> dict_numbers({"covariance": [[1, 0], [0]]}, "covariance", True)
    Traceback (most recent call last):
    ...
    ValueError: The serialised 'covariance' must be a square matrix of numbers, one row and column per parameter; got [[1, 0], [0]].
    """  # noqa: E501
    value = model_dict[key]
    if value is None:
        return None
    what = (
        "a square matrix of numbers, one row and column per parameter"
        if matrix
        else "numbers"
    )
    try:
        out = np.asarray(value)
        if out.dtype.kind not in "biuf":
            # (numbers keep their type, as a dict of ints did)
            out = out.astype(float)
    except (TypeError, ValueError):
        out = None
    square = out is not None and out.ndim == 2
    if out is None or (
        matrix and not (square and out.shape[0] == out.shape[1])
    ):
        shown = repr(value)
        if len(shown) > 80:
            shown = shown[:77] + "..."
        raise ValueError(
            f"The serialised {key!r} must be {what}; got {shown}."
        )
    return out


def _check_restored_parametric(model: Any) -> None:
    """Bounds-check a restored univariate parametric model, including the
    limited-failure-population ``p`` and zero-inflation ``f0`` fractions,
    which are probabilities."""
    params = np.atleast_1d(np.asarray(model.params, dtype=float))
    trials = getattr(model, "_n_trials", None)
    if trials is not None:
        # A Binomial fitted to rows of different numbers of trials has no
        # single n (#608): its n is NaN, and the trials of each row are
        # checked instead, the largest standing in for n.
        trials = np.asarray(trials, dtype=float)
        whole = np.isfinite(trials) & (trials == np.round(trials))
        if (
            trials.ndim != 1
            or trials.size == 0
            or not (whole.all() and (trials >= 1).all())
        ):
            raise ValueError(
                "The serialised 'n_trials' must be whole numbers of "
                "trials, each at least 1."
            )
        params = np.r_[trials.max(), params[1:]]
    check_parameters(model.dist, params)
    # The dict's "p" is the limited-failure proportion, ``lfp_p`` (#608).
    for flag, attr, key in (("lfp", "lfp_p", "p"), ("zi", "f0", "f0")):
        if getattr(model, flag, False):
            value = float(getattr(model, attr))
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"The serialised '{key}'={value!r} is a proportion and"
                    " must be in [0, 1]."
                )
    if getattr(model, "offset", False) and not np.isfinite(
        float(getattr(model, "gamma", 0.0))
    ):
        raise ValueError("The serialised offset 'gamma' must be finite.")


# Marks a ``from_dict`` function already wrapped by ``checked_from_dict``.
_CHECKED_ATTR = "_surpyval_checked_reader"

_Reader = TypeVar("_Reader", bound=Callable[..., Any])


def _read_checked(
    reader: Any, raw: Callable[[Any, dict], Any], model_dict: Any
) -> Any:
    """``raw(reader, model_dict)`` with the checks every reader needs."""
    if not isinstance(model_dict, dict):
        raise ValueError(
            "Expected a serialised model dict, got "
            f"{type(model_dict).__name__}"
        )
    check_schema(model_dict)
    model_dict = decode_non_finite(model_dict)
    # The class readers index the dictionary directly, so a truncated or
    # hand-edited one surfaced as a bare ``KeyError: 'distribution'``
    # from deep inside a reader. Name the missing entry instead.
    try:
        model = raw(reader, model_dict)
    except KeyError as err:
        key = err.args[0] if err.args else None
        name = getattr(reader, "__name__", type(reader).__name__)
        raise ValueError(
            "The serialised model dictionary is incomplete or corrupt: it"
            f" has no {key!r} entry, which {name}.from_dict needs."
        ) from err
    # The unit of the data (#845), restored whichever class reads it.
    unit = model_dict.get("unit")
    if unit is not None:
        if not isinstance(unit, str):
            raise ValueError(
                "The serialised 'unit' must be text naming the unit of the"
                f" data; got {type(unit).__name__}."
            )
        try:
            model.unit = unit
        except AttributeError:
            pass
    from surpyval.utils.maximum_check import restore_existence

    restore_existence(model, model_dict)
    # Only the core univariate parametric dictionary carries no "model"
    # tag; tagged models that also say "parametric" (mixtures, ...) keep
    # their parameters in other shapes.
    if (
        model_dict.get("parameterization") == "parametric"
        and "model" not in model_dict
    ):
        _check_restored_parametric(model)
    return model


def checked_from_dict(raw: _Reader) -> _Reader:
    """Give a class's ``from_dict`` the checks every reader applies.

    The wrapped reader refuses a non-dictionary and a ``"schema"`` it
    cannot read (:func:`check_schema`), restores the non-finite floats
    (:func:`decode_non_finite`), turns a ``KeyError`` for a missing entry
    into a ``ValueError`` naming it, and bounds-checks the parameters of
    a restored univariate parametric model -- exactly what
    ``surpyval.from_dict`` and ``from_json`` do. Classes using
    :class:`SerialisableMixin` get it automatically; others apply it
    under ``@classmethod``. Applying it twice is harmless.
    """
    if getattr(raw, _CHECKED_ATTR, False):
        return raw

    @functools.wraps(raw)
    def from_dict(cls: Any, model_dict: dict) -> Any:
        return _read_checked(cls, raw, model_dict)

    setattr(from_dict, _CHECKED_ATTR, True)
    return cast(_Reader, from_dict)


def read_model_dict(reader: Any, model_dict: dict) -> Any:
    """``reader.from_dict(model_dict)`` with the checks every reader needs.

    Shared by the package-level :func:`from_dict` and every class's
    ``from_json``, so a model read either way gets the same schema check,
    the same error for a missing entry and the same parameter check as a
    class's own ``from_dict`` (see :func:`checked_from_dict`).
    """
    from_dict_method = reader.from_dict
    # A bound method forwards attribute reads to its function.
    if getattr(from_dict_method, _CHECKED_ATTR, False):
        return from_dict_method(model_dict)
    return _read_checked(
        reader, lambda _reader, d: from_dict_method(d), model_dict
    )


def _resolve(module_name: str, class_name: str) -> Any:
    return getattr(import_module(module_name), class_name)


def to_native(value: Any) -> Any:
    """
    Convert numpy scalars and arrays (recursively, through lists and
    tuples) to native Python types.

    ``to_dict`` implementations use this so their dictionaries contain
    only native types: BSON encoders (e.g. MongoDB's) reject numpy
    scalars such as ``np.int64`` outright, unlike ``json.dumps``.
    """
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [to_native(v) for v in value]
    return value


def label_to_native(label: Any) -> Any:
    """
    A group's label as it is saved: a number or a flag as itself, so that
    it is read back as one, and anything else as its text. A label whose
    native form reads differently (a 32-bit float's, say) is saved as its
    text too, since a group's entry is found by the text of its label.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval.serialisation import label_to_native
    >>> [label_to_native(v) for v in (np.int64(3), "a", np.float32(0.1))]
    [3, 'a', '0.1']
    """
    value = to_native(label)
    if isinstance(value, (bool, int, float)) and str(value) == str(label):
        return value
    return str(label)


# Marks a to_dict or __repr__ already wrapped to carry the model's unit.
_UNIT_ATTR = "_surpyval_unit"


def _writes_unit(to_dict: Callable[..., Any]) -> Callable[..., Any]:
    """``to_dict`` with the model's ``unit`` added where it has one, so a
    dictionary without a unit is what it always was; and its
    ``maximum_exists`` in the same way, where that is known and not said by
    its ``maximum`` already."""

    @functools.wraps(to_dict)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = to_dict(self, *args, **kwargs)
        unit = getattr(self, "unit", None)
        if isinstance(unit, str) and isinstance(out, dict):
            out["unit"] = unit
        if isinstance(out, dict):
            # Whether what it maximises has a highest point, of every model
            from surpyval.utils.maximum_check import (
                changed,
                existence_entry,
                only_own_laws,
            )

            out.update(existence_entry(self))
            if changed(self) or not only_own_laws(self):
                # (what was proven is not of the parameters, or of the
                # distribution, that it is saved with)
                out.pop("maximum_gap", None)
                if out.get("maximum") == "verified":
                    out["maximum"] = "not proven"
        return out

    setattr(wrapper, _UNIT_ATTR, True)
    return wrapper


def _shows_unit(repr_: Callable[[Any], str]) -> Callable[[Any], str]:
    """``__repr__`` with a ``Unit`` line where the model has a unit."""

    @functools.wraps(repr_)
    def wrapper(self: Any) -> str:
        text = repr_(self)
        unit = getattr(self, "unit", None)
        if not isinstance(unit, str) or not isinstance(text, str):
            return text
        return with_unit_line(text, unit)

    setattr(wrapper, _UNIT_ATTR, True)
    return wrapper


def with_unit_line(text: str, unit: str) -> str:
    """A model's ``repr`` ``text`` with ``Unit : <unit>`` as its second
    field, aligned with the first (the fields follow the title's ``===``
    underline); at the end where the text has no such layout, and as it
    is where it already shows a unit."""
    lines = text.split("\n")
    if any(line.lstrip().startswith("Unit ") for line in lines):
        return text
    for i, line in enumerate(lines[:-1]):
        if line and set(line.strip()) == {"="}:
            first = lines[i + 1]
            colon = first.find(":")
            if colon > 0 and first[:colon].strip():
                field = "Unit".ljust(colon) + ": " + unit
                return "\n".join(lines[: i + 2] + [field] + lines[i + 2 :])
            break
    return text + "\nUnit : " + unit


# -- Declared dictionaries ---------------------------------------------------
#
# Most of a model's dictionary is a list of its attributes, each written as
# plain JSON and read back as the type the model holds. A class using
# :class:`SerialisableMixin` declares that list once, in ``_fields``, with
# its ``_model_tag``, and gets its ``to_dict`` and ``from_dict`` from it
# (:func:`declared_to_dict`, :func:`declared_from_dict`). What is not an
# attribute -- a nested model, a block of keys written together -- is an
# :class:`Entry` of its own, in the same list.


class Codec:
    """How a :class:`Field`'s value is written to a dictionary (``dump``)
    and read back (``load``). ``None`` is written as it is, and a
    ``null`` read as ``null`` (``nan`` say) where it is given."""

    def __init__(
        self,
        dump: Callable[[Any], Any],
        load: Callable[[Any], Any],
        null: Any = None,
        entry: Callable[[dict, str], Any] | None = None,
    ) -> None:
        self.dump = dump
        self.load = load
        self.null = null
        # Reads the entry from the dictionary and its key, where reading
        # needs the key (to name it in a refusal).
        self.entry = entry

    def reading(self, load: Callable[[Any], Any]) -> "Codec":
        """This codec, reading with ``load``: ``RAW.reading(float)``
        writes a number as it is and reads it as a float."""
        return Codec(self.dump, load, self.null)

    def numbers(self, matrix: bool = False) -> "Codec":
        """This codec, reading the entry with :func:`dict_numbers`: a
        float array (a square one with ``matrix``), refusing anything
        else with an error that names the entry."""
        return Codec(
            self.dump,
            self.load,
            self.null,
            lambda model_dict, key: dict_numbers(model_dict, key, matrix),
        )


def _float_list(value: Any) -> Any:
    return np.asarray(value, dtype=float).tolist()


def _float_array(value: Any) -> np.ndarray:
    return np.array(value, dtype=float)


def _square(value: Any) -> np.ndarray:
    # (reshaped, so that an empty covariance is 0 x 0)
    return np.array(value, dtype=float).reshape(len(value), len(value))


def _same(value: Any) -> Any:
    return value


def _nan_as_null(value: Any) -> float | None:
    return None if np.isnan(value) else float(value)


def _int_array(value: Any) -> np.ndarray:
    return np.array(value, dtype=int)


def _float_or_none_list(value: Any) -> list:
    return [float(v) for v in value]


#: The value as it is: text, a flag, or plain lists and numbers already.
RAW = Codec(_same, _same)
#: A number, written and read as a float.
FLOAT = Codec(float, float)
#: A count, written and read as an int.
INT = Codec(int, int)
#: A flag, written and read as a bool.
BOOL = Codec(bool, bool)
#: Text, written and read as a str.
STR = Codec(str, str)
#: An array of floats, written as (nested) lists, read as a float array.
ARRAY = Codec(_float_list, _float_array)
#: A square matrix of floats (a covariance), read as a 2-D float array
#: even where it is empty.
SQUARE = Codec(_float_list, _square)
#: Floats, written as a list of floats and read as a list.
FLOATS = Codec(_float_or_none_list, list)
#: Numpy scalars and arrays as native types (:func:`to_native`), read as
#: they were written.
NATIVE = Codec(lambda value: to_native(value), _same)
#: A sequence, written and read as a list.
LIST = Codec(list, list)
#: An array written in its own type (``array.tolist()``), read as floats.
TOLIST = Codec(lambda value: np.asarray(value).tolist(), _float_array)
#: An array of whole numbers (indices), read as an int array.
INTS = Codec(lambda value: np.asarray(value).tolist(), _int_array)
#: A float that may be ``nan`` (a time not reached), written as ``null``
#: and read back as ``nan``.
NAN = Codec(_nan_as_null, float, null=math.nan)


def rows_codec(*names: str) -> Codec:
    """A tuple of float arrays (a model's data, say ``(Y, delta, Z, w)``),
    written as a dictionary of lists under ``names``, in order."""

    def dump(value: Any) -> dict:
        return {name: _float_list(v) for name, v in zip(names, value)}

    def load(value: dict) -> tuple:
        return tuple(_float_array(value[name]) for name in names)

    return Codec(dump, load)


# A field with no default: a dictionary without it is refused.
_REQUIRED: Any = object()
# An optional field's default: where a dictionary has no entry, the
# attribute is left as the class builds it.
_UNSET: Any = object()


class Entry:
    """One part of a model's dictionary, declared in its class's
    ``_fields``: :meth:`write` adds it to the dictionary ``to_dict``
    builds, in the order the parts are declared (the order of the keys).
    Reading is in two steps: :meth:`read` collects what the model is built
    from, by attribute, and :meth:`restore` sets the rest on the built
    model."""

    #: The keys the entry writes, for the documentation of ``to_dict``.
    keys: tuple[str, ...] = ()

    def write(self, model: Any, out: dict) -> None:
        raise NotImplementedError

    def read(self, model_dict: dict, values: dict[str, Any]) -> None:
        """Put what the model is built from into ``values``."""

    def restore(self, model: Any, model_dict: dict) -> None:
        """Set what is read onto the built ``model``."""

    def schema(self, model_dict: dict) -> int:
        """The oldest schema version that reads this entry as written in
        ``model_dict``."""
        return _SCHEMA_WITHOUT_NON_FINITE


class Field(Entry):
    """An attribute of the model, stored under one key.

    Parameters
    ----------
    key : str
        The key in the dictionary.
    codec : Codec, optional
        How the value is written and read; :data:`RAW` by default.
    attr : str, optional
        The attribute, where it is not named as the key.
    optional : bool, optional
        Leave the key out where the attribute is ``None`` (or missing),
        and the attribute as the class builds it where a dictionary has no
        entry, or ``null`` (unless ``default`` is given). Without it,
        ``None`` is written as ``null``.
    null_unset : bool, optional
        Read a ``null`` as the attribute left as the class builds it (or
        ``default``), for a model that tells a missing value by the
        attribute's absence; implied by ``optional``.
    default : optional
        The value read where a dictionary has no entry (one written before
        the field was stored). Without it, and not ``optional``, such a
        dictionary is refused, naming the key.
    old_keys : tuple of str, optional
        Keys older versions wrote the value under, read where ``key`` is
        missing.
    get : callable, optional
        The value to write, from the model, where it is not the attribute
        as it is (a covariance computed on demand, say).
    restore : callable, optional
        ``restore(model, model_dict)`` reads the entry back onto the
        built model, where it is not set as the attribute (one whose
        reading depends on other entries); the field then adds nothing to
        what the model is built from.
    since : int, optional
        The schema version that introduced the field: a dictionary that
        holds it is stamped at least this version, so an older release
        refuses it rather than ignore it.
    read : bool, optional
        ``False`` for a key written for other readers only (a value the
        class holds already, or one derived from the others): nothing is
        read back from it.
    """

    def __init__(
        self,
        key: str,
        codec: Codec = RAW,
        *,
        attr: str | None = None,
        optional: bool = False,
        default: Any = _REQUIRED,
        null_unset: bool = False,
        old_keys: tuple[str, ...] = (),
        get: Callable[[Any], Any] | None = None,
        restore: Callable[[Any, dict], None] | None = None,
        since: int = _SCHEMA_WITHOUT_NON_FINITE,
        read: bool = True,
    ) -> None:
        self.key = key
        self.reads = read
        self.keys = (key,)
        self.codec = codec
        self.attr = key if attr is None else attr
        self.optional = optional
        if default is _REQUIRED and optional:
            default = _UNSET
        self.default = default
        self.null_unset = null_unset or optional
        self.old_keys = old_keys
        self.get = get
        self._restore = restore
        self.since = since

    def __repr__(self) -> str:
        return f"Field({self.key!r})"

    def write(self, model: Any, out: dict) -> None:
        if self.get is not None:
            value = self.get(model)
        elif self.optional:
            value = getattr(model, self.attr, None)
        else:
            value = getattr(model, self.attr)
        if value is not None:
            out[self.key] = self.codec.dump(value)
        elif not self.optional:
            out[self.key] = None

    def read(self, model_dict: dict, values: dict[str, Any]) -> None:
        if self._restore is not None or not self.reads:
            return
        for key in (self.key, *self.old_keys):
            if key in model_dict:
                value = model_dict[key]
                if value is not None and self.codec.entry is not None:
                    values[self.attr] = self.codec.entry(model_dict, key)
                elif value is not None:
                    values[self.attr] = self.codec.load(value)
                elif not self.null_unset:
                    values[self.attr] = self.codec.null
                elif self.default is not _UNSET and (
                    self.default is not _REQUIRED
                ):
                    values[self.attr] = self.default
                return
        if self.default is _REQUIRED:
            raise KeyError(self.key)
        if self.default is not _UNSET:
            values[self.attr] = self.default

    def restore(self, model: Any, model_dict: dict) -> None:
        if self._restore is not None:
            self._restore(model, model_dict)

    def schema(self, model_dict: dict) -> int:
        if model_dict.get(self.key) is None:
            return _SCHEMA_WITHOUT_NON_FINITE
        return self.since


class Maximum(Entry):
    """The ``"maximum"`` a likelihood fit reached
    (:func:`~surpyval.utils.no_maximum.maximum_entry`): left out where it
    is ``"unknown"``, and read as ``default`` from a dictionary saved
    before it was stored; with the most that the log-likelihood can be
    below its maximum, ``"maximum_gap"``, where that is proven."""

    keys = ("maximum", "maximum_gap")

    def __init__(self, default: str = "unknown") -> None:
        self.default = default

    def write(self, model: Any, out: dict) -> None:
        from surpyval.utils.no_maximum import maximum_entry

        gap = getattr(model, "maximum_gap", None)
        out.update(maximum_entry(model.maximum, gap))

    def read(self, model_dict: dict, values: dict[str, Any]) -> None:
        from surpyval.utils.no_maximum import restored_gap, restored_maximum

        values["maximum"] = restored_maximum(model_dict, self.default)
        gap = restored_gap(model_dict)
        if gap is not None:
            values["maximum_gap"] = gap


class Weighted(Entry):
    """A fit with sampling weights: ``"weighted": true`` and its
    ``"effective_n"``, which an older reader that does not know weights
    refuses (see :func:`required_schema`); nothing for an unweighted
    fit, whose ``weighted`` is left as the class builds it."""

    keys = ("weighted", "effective_n")

    def write(self, model: Any, out: dict) -> None:
        if model.weighted:
            out["weighted"] = True
            out["effective_n"] = model.effective_n

    def read(self, model_dict: dict, values: dict[str, Any]) -> None:
        if model_dict.get("weighted") is True:
            values["weighted"] = True
            values["effective_n"] = model_dict.get("effective_n")


class Constant(Entry):
    """A key every dictionary of the class holds with the same value (a
    tag for readers that dispatch on it); nothing is read back."""

    def __init__(self, key: str, value: Any) -> None:
        self.keys = (key,)
        self.value = value

    def write(self, model: Any, out: dict) -> None:
        out[self.keys[0]] = self.value


class Hooks(Entry):
    """Keys a model writes and reads with methods of its own: ``write``
    names the method that returns them (a dictionary, merged into the
    model's), ``restore`` the one that reads them back from the
    dictionary onto the built model. For a block several classes share
    (a penalty's settings, say)."""

    def __init__(
        self, write: str, restore: str, keys: tuple[str, ...] = ()
    ) -> None:
        self._write = write
        self._restore = restore
        self.keys = keys

    def write(self, model: Any, out: dict) -> None:
        out.update(getattr(model, self._write)())

    def restore(self, model: Any, model_dict: dict) -> None:
        getattr(model, self._restore)(model_dict)


def declared_to_dict(model: Any) -> dict:
    """The dictionary of ``model``, from its class's declaration: its
    ``"model"`` tag, then each entry of ``_fields`` in order, finished by
    :func:`stamp_schema` and stamped at least the class's
    ``_schema_version`` and each entry's (a field's ``since``)."""
    cls = type(model)
    out: dict[str, Any] = {"model": cls._model_tag}
    for entry in cls._fields:
        entry.write(model, out)
    stamp_schema(out)
    least = max(
        [cls._schema_version] + [entry.schema(out) for entry in cls._fields]
    )
    if least > out["schema"]:
        out["schema"] = least
    return out


def declared_from_dict(cls: Any, model_dict: dict) -> Any:
    """The model a dictionary written by :func:`declared_to_dict` holds:
    its tag checked, the values of ``_fields`` read (by attribute), the
    model built by ``cls._from_fields(values)``, which takes from
    ``values`` what it builds the model from, each value left set as an
    attribute, then each entry's :meth:`Entry.restore` applied in order.
    A missing entry without a default raises a ``KeyError``, which the
    checked readers turn into a ``ValueError`` naming it."""
    require_model_tag(model_dict, cls._model_tag, cls._model_kind)
    values: dict[str, Any] = {}
    for entry in cls._fields:
        entry.read(model_dict, values)
    model = cls._from_fields(values)
    for name, value in values.items():
        setattr(model, name, value)
    for entry in cls._fields:
        entry.restore(model, model_dict)
    return model


def _declared_methods(owner: Any) -> None:
    """Give ``owner``, a class which declares its ``_fields``, the
    ``to_dict`` and ``from_dict`` made from them, where it does not write
    its own; their documentation lists the keys."""
    keys = ", ".join(
        f"``{key}``" for entry in owner._fields for key in entry.keys
    )
    notes = owner.__dict__.get("_dict_notes")
    notes = "" if not notes else inspect.cleandoc(notes) + "\n\n"

    def to_dict(self: Any) -> dict:
        return declared_to_dict(self)

    def from_dict(cls: Any, model_dict: dict) -> Any:
        return declared_from_dict(cls, model_dict)

    to_dict.__doc__ = (
        "Serialise the model to a plain, JSON-serialisable dictionary,\n"
        "which :meth:`from_dict` reads back.\n\n"
        + notes
        + f"Its entries: ``model`` (``{owner._model_tag!r}``), {keys}, and\n"
        "the ``schema`` version that reads it.\n\n"
        "See Also\n--------\nfrom_dict, to_json, from_json\n"
    )
    from_dict.__doc__ = (
        f"Rebuild {owner._model_kind} from a :meth:`to_dict` dictionary.\n\n"
        "See Also\n--------\nto_dict, to_json, from_json\n"
    )
    # (signed as a hand-written pair would be)
    to_dict.__annotations__ = {"return": "dict"}
    from_dict.__annotations__ = {
        "model_dict": "dict",
        "return": owner.__name__,
    }
    for method in (to_dict, from_dict):
        method.__qualname__ = f"{owner.__qualname__}.{method.__name__}"
        method.__module__ = owner.__module__
    if "to_dict" not in owner.__dict__:
        setattr(owner, "to_dict", _writes_unit(to_dict))
    if "from_dict" not in owner.__dict__:
        setattr(owner, "from_dict", classmethod(checked_from_dict(from_dict)))


#: What a proof of a fit is kept as, and the attributes that hold what a
#: model was fitted to be: its parameters, wherever a class keeps them.
_PROOFS = ("maximum_gap", "_proof")
PARAMETER_ATTRIBUTES = (
    "params",
    "coeffs",
    "coefficients",
    "beta",
    "dist_params",
    "phi_params",
    "lfp_p",
    "f0",
    "gamma",
    "hr",
    "q",
    "restoration",
)


def _without_our_proofs(cls: type) -> None:
    """Take the word of a proof back from a class of the user's own whose
    ``maximum`` is made up of its parts': it can have another formula."""
    for name, said in (("maximum", "not proven"), ("maximum_gap", None)):
        made = inspect.getattr_static(cls, name, None)
        if isinstance(made, property) and made.fget is not None:

            def read(
                self: Any, ours: Any = made.fget, said: Any = said
            ) -> Any:
                value = ours(self)
                proof = value == "verified" or said is None
                return said if proof else value

            setattr(cls, name, property(read, doc=made.__doc__))


class SerialisableMixin:
    """Shared ``to_json`` / ``from_json`` plumbing for serialisable
    models: every class keeps only its ``to_dict`` / ``from_dict``
    pair (this used to be copy-pasted into ~20 classes).

    A ``from_dict`` a subclass defines is wrapped by
    :func:`checked_from_dict` when the class is created, so calling it
    directly checks the dictionary exactly as ``surpyval.from_dict``
    does; it used to skip the schema check and let a missing entry
    escape as a bare ``KeyError``.

    A class that declares its dictionary -- its ``_model_tag``, its
    ``_model_kind`` (how a refusal names it) and its ``_fields``, the
    :class:`Entry` objects in the order of their keys -- writes no
    ``to_dict`` or ``from_dict``: both are made from the declaration
    (:func:`declared_to_dict`, :func:`declared_from_dict`). It builds
    the model it reads with ``_from_fields`` (by default the class
    called with no arguments, each value then set as an attribute), and
    ``_schema_version`` is the oldest schema that reads its dictionary
    (1, the default, for a layout every release since schema 1 reads).
    ``_dict_notes`` adds to the documentation of the ``to_dict`` made
    for it."""

    _model_tag: ClassVar[str]
    _model_kind: ClassVar[str]
    _fields: ClassVar[tuple[Entry, ...]] = ()
    _schema_version: ClassVar[int] = _SCHEMA_WITHOUT_NON_FINITE
    _dict_notes: ClassVar[str] = ""

    #: The unit of the data the model describes (#845): a label, set by
    #: ``unit=`` on ``fit``, ``fit_from_df`` and ``from_params``, shown
    #: in the ``repr`` and on plots and saved by ``to_dict``. None is
    #: unknown. See :mod:`surpyval.utils.units`. (Not ``units``, which
    #: names the items measured: a degradation model's unit ids.)
    unit: str | None = None

    #: What the fit optimises, one of ``utils.maximum_check.MEASURES``,
    #: where that is not a likelihood or the model's ``method``.
    _optimises: ClassVar[str | None] = None
    #: Whether the model was read from a dictionary, and what that said of
    #: ``maximum_exists``, with the reason.
    _read_back: bool = False
    _saved_existence: tuple[bool, str] | None = None
    #: Of a fit that ended at a limit of its family though a best answer is
    #: shown to exist, a key of ``utils.no_maximum.STOPPED_SHORT``: it is
    #: "unverified", and its Wald bounds are ``nan`` as those of a fit with
    #: no finite maximum are (``utils.wald_maximum``).
    _stopped_short: str = ""
    #: What was proven when the model was fitted by another measure than a
    #: likelihood, of which ``maximum`` does not speak.
    _proof: "MaximumCheck | None" = None
    #: The parameters that a proof is about, by attribute, as they were when
    #: both were first there; see :meth:`__setattr__`.
    _proven_params: dict[str, Any] | None = None

    def __setattr__(self, name: str, value: Any) -> None:
        """Set an attribute, and keep a copy of the parameters
        (``PARAMETER_ATTRIBUTES``) that a proof (``maximum_gap``,
        ``_proof``) is about: ``maximum_check`` does not repeat it of
        parameters that were changed since. A proof is not about a
        distribution of the user's own, whatever its name: a fit of one is
        never ``"verified"``."""
        if (name == "maximum" and value == "verified") or (
            name == "maximum_gap" and value is not None
        ):
            from surpyval.utils.maximum_check import only_own_laws

            if not only_own_laws(self):
                value = "not proven" if name == "maximum" else None
        super().__setattr__(name, value)
        if name in _PROOFS:
            self._keep_proven()
        elif name in PARAMETER_ATTRIBUTES:
            self._keep_proven(name)

    def _keep_proven(self, *names: str, anew: bool = False) -> None:
        """Copy the parameters ``names`` (all, by default) that have no copy
        yet, where something is proven of them; ``anew``, all of them, for a
        model that is the same fit put another way (in another unit)."""
        own = self.__dict__
        if all(own.get(proof) is None for proof in _PROOFS):
            return
        from surpyval.utils.maximum_check import same_parameters

        kept = {} if anew else dict(own.get("_proven_params") or {})
        for name in names or PARAMETER_ATTRIBUTES:
            if own.get(name) is None:
                continue
            # (a coefficient that the data cannot tell is written as nan
            # later, by the same fit, and is nan from then on)
            if name not in kept or same_parameters(kept[name], own[name]):
                kept[name] = copy.deepcopy(own[name])
        own["_proven_params"] = kept

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "_fields" in cls.__dict__:
            _declared_methods(cls)
        if not f"{cls.__module__}.".startswith("surpyval."):
            _without_our_proofs(cls)
        own = cls.__dict__.get("from_dict")
        if isinstance(own, classmethod):
            setattr(
                cls, "from_dict", classmethod(checked_from_dict(own.__func__))
            )
        # The unit, written by every to_dict and shown by every repr,
        # whichever class defines them.
        writer = cls.__dict__.get("to_dict")
        if callable(writer) and not getattr(writer, _UNIT_ATTR, False):
            setattr(cls, "to_dict", _writes_unit(writer))
        shown = cls.__dict__.get("__repr__")
        if callable(shown) and not getattr(shown, _UNIT_ATTR, False):
            setattr(cls, "__repr__", _shows_unit(shown))

    @property
    def solution(self) -> "Solution":
        """The answer that the fit found, as one object: its ``status``,
        whether a best answer ``exists``, how many optima are known
        (``n_optima``), and ``compare()``, which sets them side by side. See
        :class:`~surpyval.utils.solution.Solution`.

        Examples
        --------
        >>> import surpyval as surv
        >>> print(surv.Weibull.fit([4, 7, 9, 12, 15]).solution)
        Solution of a fit by likelihood
          Status             : verified
          Best answer exists : yes, proven
          Within             : 1e-06 of the best log-likelihood
          Optima             : 1, and no more by a theorem
        """
        from surpyval.utils.solution import Solution

        return Solution(self)

    @property
    def maximum_exists(self) -> bool | None:
        """Whether what the fit optimises (the likelihood, most often) has
        a best value at all: ``True`` where it is shown that some
        parameter values are the best, whether or not the fit is at them;
        ``False`` where it is shown that none are, as others are always
        better; ``None`` where neither is known, or where the parameters do
        not come from such a fit.

        ``maximum`` says what the fit reached. For one that is
        ``"verified"`` the most that any others can be better by was worked
        out, so there is one; one that is ``"not proven"`` can have ``True``
        here all the same. :meth:`maximum_check` gives the reason, and the
        written theorem where there is one.

        Examples
        --------
        >>> import surpyval as surv
        >>> surv.Weibull.fit([4, 7, 9, 12, 15]).maximum_exists
        True

        With an offset, the Weibull's likelihood rises without limit as the
        offset closes on the first failure:

        >>> x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0]
        >>> surv.Weibull.fit(x, offset=True).maximum_exists
        False
        """
        from surpyval.utils.maximum_check import existence

        return existence(self).exists

    def maximum_check(self) -> "MaximumCheck":
        """Try to prove that the fit is the best there is, by an argument
        that is too slow to make at every fit, and say what came of it.

        The answer is one of: the best, within how much; at a peak, though it
        is not known to be the highest or there is no highest; that there is a
        best one, but not that the fit is it; beaten, with the better
        parameters where they can be named; that there is none; or not known,
        and why. Of a fit that solves equations it is whether the fit is a root
        of them. Printed, it says *proven* only with the written theorem that
        it rests on (``theorem``), and *argued* where there is none yet. A fit
        that is ``"verified"`` was checked when it was made, and is not again.
        The model is not changed: to use better parameters, fit again from
        them.

        For a distribution fitted to truncated data it takes about 0.1 s for
        tens of units, and seconds for a thousand. A Gamma or a Beta with few
        failures among many units still running, entered late, can take half
        a minute, and end in not known.

        The proofs are about SurPyval's own formulas. A distribution, or a
        class of fitter, of your own derived from one of ours gets none of
        them; a class that writes its own ``fit`` answers for what that
        returns.

        Returns
        -------
        MaximumCheck
            The answer (``status``), with ``maximum_exists``, ``gap``,
            ``by``, ``params``, ``distance``, ``region``, ``theorem`` and
            ``why``.

        Raises
        ------
        ValueError
            If the parameters do not come from a fit that looks for a best
            value (given parameters, a posterior, a curve by a formula).

        Examples
        --------
        >>> import surpyval as surv
        >>> check = surv.Weibull.fit([4, 7, 9, 12, 15]).maximum_check()
        >>> check.status, check.why
        ('proven', 'worked out when the model was fitted')
        """
        from surpyval.utils.maximum_check import maximum_check

        return maximum_check(self)

    if TYPE_CHECKING:
        # The contract every user of this mixin fulfils, declared for
        # the type checker but deliberately *not* defined. A stub
        # raising NotImplementedError would read better, but it would
        # also be inherited -- and ``copula_model`` decides whether a
        # margin is serialisable with ``hasattr(m, "to_dict")``, which
        # an inherited stub would answer True for every time.
        def to_dict(self) -> dict: ...

        @classmethod
        def from_dict(cls, model_dict: dict) -> Any: ...

    @classmethod
    def _from_fields(cls, values: dict[str, Any]) -> Any:
        """The model :func:`declared_from_dict` builds from the values it
        read (by attribute), before it sets those left in ``values`` as
        its attributes: the class called with no arguments. A class built
        otherwise (by a constructor that needs some of them, or
        ``from_params``) overrides it, taking (``values.pop``) what
        it builds the model from."""
        return cls()

    def to_json(
        self, fp: str | os.PathLike | None = None, with_data: bool = False
    ) -> str | None:
        """Write :meth:`to_dict` to ``fp`` as strict JSON, or return it.

        Parameters
        ----------
        fp : str or os.PathLike, optional
            The file to write. Without it the JSON is returned as a
            string (as ``pandas.DataFrame.to_json`` does), which
            ``from_json`` also reads.
        with_data : bool, optional
            Write ``to_dict(with_data=True)``, which also stores the fitted
            data, for the models whose ``to_dict`` takes ``with_data``
            (the univariate ``Parametric`` and ``NonParametric``); a
            ``TypeError`` for any other model. Defaults to :code:`False`.
        """
        # Typed loosely: most models' ``to_dict`` takes no arguments.
        to_dict: Any = self.to_dict
        if with_data:
            if "with_data" not in inspect.signature(to_dict).parameters:
                raise TypeError(
                    f"{type(self).__name__}.to_dict does not store the"
                    " fitted data, so to_json(with_data=True) is not"
                    " available for it."
                )
            model_dict = to_dict(with_data=True)
        else:
            model_dict = to_dict()
        return write_json(model_dict, fp)

    @classmethod
    def from_json(cls, fp: str | os.PathLike) -> Any:
        """Load a model from a JSON file written by :meth:`to_json`, or
        from the JSON text it returned (a string starting with ``{``)."""
        model_dict = read_json(fp)
        if not isinstance(model_dict, dict):
            raise ValueError(
                "Expected a serialised model dict, got "
                f"{type(model_dict).__name__}"
            )
        return read_model_dict(cls, model_dict)


def write_json(model_dict: dict, fp: str | os.PathLike | None) -> str | None:
    """Write a model dict to the file ``fp`` as strict JSON, or return the
    JSON text when ``fp`` is ``None`` (#485)."""
    # ``to_dict`` already wrote non-finite floats as null;
    # ``allow_nan=False`` guarantees the output is strict JSON.
    if fp is None:
        return json.dumps(model_dict, allow_nan=False)
    with open(fp, "w+") as f:
        json.dump(model_dict, f, allow_nan=False)
    return None


def read_json(fp: str | os.PathLike) -> Any:
    """Read JSON from the file ``fp``, or parse ``fp`` itself when it is
    JSON text: a string starting with ``{``, which no model file path does
    (#485)."""
    if isinstance(fp, str) and fp.lstrip().startswith("{"):
        return json.loads(fp)
    try:
        with open(fp) as f:
            return json.load(f)
    except FileNotFoundError:
        # A string is read as JSON text only when it starts with ``{``;
        # anything else is taken for a path, so say so rather than leave a
        # garbled JSON string looking like a missing file.
        raise FileNotFoundError(
            f"No such file: {str(fp)!r}. from_json reads its argument as a "
            "file path unless it is JSON text, which starts with '{' (as "
            "the text to_json() returns does)."
        ) from None


def from_dict(model_dict: dict) -> Any:
    """
    Restore any serialised SurPyval model from its dictionary.

    Reads the dictionary written by any fitted model's ``to_dict`` and
    dispatches to the right class's ``from_dict``, so the caller does
    not need to know which class wrote it.

    Parameters
    ----------
    model_dict : dict
        A dictionary produced by a SurPyval model's ``to_dict``.

    Returns
    -------
    The restored model, of whichever class serialised the dictionary.

    Raises
    ------
    ValueError
        If the dictionary is not recognisable as a serialised SurPyval
        model, lacks an entry its reader needs (the message names it), has
        a ``"schema"`` that is not a non-negative integer or was written
        by a newer SurPyval (a higher ``"schema"`` version), holds
        parameters outside the distribution's bounds (for a univariate
        parametric model), or names a distribution the reader does not
        know -- which includes a ``CustomDistribution`` that has not been
        constructed again in this session (a dictionary stores only its
        name, since its cumulative hazard is a Python function). Also if
        its ``"non_finite"`` record (see :func:`encode_non_finite`) is
        corrupt. Each class's own ``from_dict`` raises the same errors.

    Notes
    -----
    What a restored model keeps differs by family: in general the
    parameters and whatever predictions need, but not the fitted data,
    so methods that need the data (``plot``, bootstrap and
    likelihood-ratio bounds, residuals) raise on the restored model --
    except a univariate parametric model's ``plot``, which draws the
    model's CDF without data points.
    A fitted univariate parametric, regression or copula model keeps
    the likelihood and sample size of its information criteria, so
    ``aic`` and ``bic`` (and ``aic_c``, where the model has one) work on
    its restored copy.
    See "Saving and Loading Models" in the Conventions page.

    Examples
    --------
    >>> import surpyval
    >>> from surpyval import Weibull
    >>> model = Weibull.fit([3.0, 4.0, 5.0, 6.0, 7.0])
    >>> restored = surpyval.from_dict(model.to_dict())
    >>> restored.dist.name
    'Weibull'
    """
    if not isinstance(model_dict, dict):
        raise ValueError(
            "Expected a serialised model dict, got "
            f"{type(model_dict).__name__}"
        )

    # Data (a SurpyvalData, a record) is tagged by its "class", and read
    # by that class (#935). A saved EventHistoryData (no longer public
    # from v0.31) is read as the SurpyvalData it converts to; one holding
    # changes of state, which those rows cannot, as it was saved.
    from surpyval.utils.data_json import reader_of

    data_reader = reader_of(model_dict)
    if data_reader is not None:
        read = data_reader.from_dict(model_dict)
        if data_reader.__name__ == "EventHistoryData" and not read.states:
            return read.to_surpyval_data()
        return read

    # Before dispatch too: a model class added by a newer SurPyval is
    # unknown here, and "upgrade" is the useful answer for it.
    check_schema(model_dict)

    tag = model_dict.get("model")
    parameterization = model_dict.get("parameterization")
    if isinstance(tag, str) and tag in _TAGGED_MODELS:
        reader = _resolve(_TAGGED_MODELS[tag], tag)
    elif parameterization in _PARAMETERIZATIONS:
        reader = _resolve(*_PARAMETERIZATIONS[parameterization])
    else:
        reader = None

    if reader is not None:
        return read_model_dict(reader, model_dict)

    described = ", ".join(
        f"{k}={model_dict[k]!r}"
        for k in ("model", "parameterization")
        if k in model_dict
    )
    raise ValueError(
        "Not a recognisable serialised SurPyval model"
        + (f" ({described})" if described else "")
        + ": expected a 'model' class tag or a known 'parameterization' "
        "(a dataset or record is tagged by its 'class': SurpyvalData, "
        "EventHistoryData, ItemLifetime or ItemHistory)."
    )


def from_json(fp: str | Path) -> Any:
    """
    Restore any serialised SurPyval model from a JSON file or string.

    Reads a file written by any fitted model's ``to_json`` (or the JSON
    text ``to_json()`` returns without a path) and dispatches to the
    right class's reader; see :func:`from_dict`.

    Parameters
    ----------
    fp : str | Path
        Path to a JSON file written by a SurPyval model's ``to_json``, or
        the JSON text itself (a string starting with ``{``).

    Returns
    -------
    The restored model, of whichever class serialised the file.

    Examples
    --------
    >>> import os, tempfile
    >>> import surpyval
    >>> from surpyval import Weibull
    >>> model = Weibull.fit([3.0, 4.0, 5.0, 6.0, 7.0])
    >>> path = os.path.join(tempfile.mkdtemp(), "weibull.json")
    >>> model.to_json(path)
    >>> restored = surpyval.from_json(path)
    >>> restored.params
    array([5.53092634, 4.04187535])
    >>> surpyval.from_json(model.to_json()).params
    array([5.53092634, 4.04187535])
    """
    return from_dict(read_json(fp))
