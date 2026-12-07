"""The families the Bayesian engines do not carry refuse ``fit_bayes``
by name: a ``ValueError`` that says why and names something that
exists, in place of an ``AttributeError`` (principle 2)."""

import re

import pytest

import surpyval as sp
import surpyval.degradation as degradation
import surpyval.multivariate as multivariate
from surpyval.utils.no_bayes import _Refusal

REFUSING = {
    "IntervalCoxPH": sp.IntervalCoxPH,
    "ProportionalOdds": sp.ProportionalOdds,
    "AdditiveHazards": sp.AdditiveHazards,
    "AalenAdditive": sp.AalenAdditive,
    "CoxAalen": sp.CoxAalen,
    "BuckleyJames": sp.BuckleyJames,
    "RankAFT": sp.RankAFT,
    "QuantileRegression": sp.QuantileRegression,
    "CoxFrailty": sp.CoxFrailty,
    "CoxMixedEffects": sp.CoxMixedEffects,
    "AndersenGill": sp.AndersenGill,
    "PrenticeWilliamsPeterson": sp.PrenticeWilliamsPeterson,
    "WeiLinWeissfeld": sp.WeiLinWeissfeld,
    "CauseSpecificAndersenGill": sp.CauseSpecificAndersenGill,
    "CompetingRisksProportionalHazards": sp.CompetingRisksProportionalHazards,
    "MultiStateProportionalHazards": sp.MultiStateProportionalHazards,
    "FineGray": sp.FineGray,
    "A copula": multivariate.Clayton,
    "A copula ": multivariate.Gaussian,
    "Vine": multivariate.Vine,
    "A joint model": sp.WeibullJointPH,
    "A joint model ": sp.WeibullJointAFT,
    "JointFrailty": sp.JointFrailty,
    "DiscreteTimeRegression": sp.DiscreteTimeRegression,
    "A degradation path model": degradation.LinearPath,
    "A degradation path model ": degradation.SplinePath,
    "DegradationAnalysis": sp.DegradationAnalysis,
    "DestructiveDegradation": sp.DestructiveDegradation,
}


def _carried(name):
    """Whether ``name`` is something with a Bayesian fit of its own."""
    obj = getattr(sp, name, None)
    if obj is None:
        return False
    owner = obj if isinstance(obj, type) else type(obj)
    for cls in owner.__mro__:
        if "fit_bayes" in vars(cls):
            return not isinstance(vars(cls)["fit_bayes"], _Refusal)
    return False


@pytest.mark.parametrize("method", ["fit_bayes", "fit_bayes_from_df"])
@pytest.mark.parametrize("name", list(REFUSING))
def test_it_refuses_by_name_and_names_what_exists(name, method):
    fitter = REFUSING[name]
    with pytest.raises(ValueError) as err:
        getattr(fitter, method)([1.0, 2.0, 3.0])
    said = str(err.value)
    assert said.startswith(f"{name.strip()} has no {method}: ")
    # every Bayesian fit it points to exists, and is not itself a refusal
    named = re.findall(r"\b([A-Z]\w+)\.fit_bayes", said)
    for other in named:
        assert _carried(other), (name, other)
    # it names a Bayesian fit, or the maximum-likelihood fit's bounds
    assert named or "fit and its bounds" in said
    # and nothing that does not exist for these models
    assert "from_draws" not in said and "pymc" not in said


def test_the_class_refuses_as_its_instances_do():
    with pytest.raises(ValueError, match="AndersenGill has no fit_bayes"):
        sp.AndersenGill.fit_bayes()
    with pytest.raises(ValueError, match="IntervalCoxPH has no fit_bayes"):
        type(sp.IntervalCoxPH)().fit_bayes()
    assert sp.IntervalCoxPH.fit_bayes.__doc__.startswith("Refuses: ")


def test_cox_keeps_its_own_refusal():
    with pytest.raises(ValueError, match="CoxPH has no fit_bayes"):
        sp.CoxPH.fit_bayes([1.0], [[0.0]])
