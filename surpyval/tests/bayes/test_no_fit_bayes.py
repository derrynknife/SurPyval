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
    "CompetingRisksFrailty": sp.CompetingRisksFrailty,
    "CoxFrailty": sp.CoxFrailty,
    "CoxMixedEffects": sp.CoxMixedEffects,
    "AndersenGill": sp.AndersenGill,
    "PrenticeWilliamsPeterson": sp.PrenticeWilliamsPeterson,
    "WeiLinWeissfeld": sp.WeiLinWeissfeld,
    "RecurrentCoxFrailty": sp.RecurrentCoxFrailty,
    "CauseSpecificAndersenGill": sp.CauseSpecificAndersenGill,
    "CauseSpecificFrailty": sp.CauseSpecificFrailty,
    "CompetingRisksProportionalHazards": sp.CompetingRisksProportionalHazards,
    "MultiStateProportionalHazards": sp.MultiStateProportionalHazards,
    "FineGray": sp.FineGray,
    "A copula": multivariate.Clayton,
    "A copula ": multivariate.Gaussian,
    "CopulaRegression": multivariate.CopulaRegression,
    "Vine": multivariate.Vine,
    "A joint model": sp.WeibullJointPH,
    "A joint model ": sp.WeibullJointAFT,
    "GhoshLin": sp.GhoshLin,
    "JointFrailty": sp.JointFrailty,
    "DiscreteTimeCompetingRisks": sp.DiscreteTimeCompetingRisks,
    "DiscreteTimeMultiState": sp.DiscreteTimeMultiState,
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


def test_cox_has_a_bayesian_fit_now():
    """CoxPH.fit_bayes is built (#1609): it fits, and refuses what it
    does not take with the reason, not as a family with no fit_bayes."""
    import numpy as np

    rng = np.random.default_rng(3)
    Z = rng.normal(size=(40, 1))
    x = rng.exponential(10.0 * np.exp(-0.5 * Z[:, 0]))
    model = sp.CoxPH.fit_bayes(x, Z)
    assert type(model).__name__ == "BayesianCox"
    with pytest.raises(ValueError, match="does not take tie_method"):
        sp.CoxPH.fit_bayes(x, Z, tie_method="efron")


def _resolves(dotted):
    """Whether a dotted ``surpyval`` name in a message is something."""
    import importlib

    obj = sp
    path = "surpyval"
    for part in dotted.split(".")[1:]:
        path = f"{path}.{part}"
        if hasattr(obj, part):
            obj = getattr(obj, part)
            continue
        try:  # a subpackage that is imported on demand (surpyval.pymc)
            obj = importlib.import_module(path)
        except ImportError:
            return False
    return True


def _is(answer, mle):
    return answer


def _new_refusals():
    """The refusals of the Bayesian fits of the distributional,
    Royston-Parmar and frailty families, as their code words them."""
    from functools import partial
    from types import SimpleNamespace

    import surpyval.bayes.regression as regression
    from surpyval.bayes.frailty import without_frailty
    from surpyval.bayes.spline import edge_refusal, unweighted_refusal

    out = []
    for kind in ("mixture", "promotion", "zero", "plain"):
        mle = SimpleNamespace()
        original = (
            regression._is_mixture_cure,
            regression._is_promotion_time,
            regression._is_zero_inflated,
        )
        try:
            for name, which in (
                ("_is_mixture_cure", "mixture"),
                ("_is_promotion_time", "promotion"),
                ("_is_zero_inflated", "zero"),
            ):
                setattr(regression, name, partial(_is, kind == which))
            out.append(" ".join(regression._distributional_words(mle)))
        finally:
            (
                regression._is_mixture_cure,
                regression._is_promotion_time,
                regression._is_zero_inflated,
            ) = original
    for smaller, plain in (
        ("RoystonParmar.fit_bayes(..., df=...)", "Weibull.fit_bayes"),
        ("RoystonParmarRegression(df=...).fit_bayes", "WeibullPH.fit_bayes"),
        ("RoystonParmarRegression(df=...).fit_bayes", "WeibullPO.fit_bayes"),
    ):
        out.append(str(edge_refusal("fit", smaller, plain)))
        for df, outside in ((1, 0), (3, 0), (3, 12)):
            out.append(
                str(
                    unweighted_refusal(
                        "fit", smaller, plain, 0.9, df, outside, 1024
                    )
                )
            )
    for baseline in ("Weibull", "Exponential", "Gamma", "LogNormal"):
        for n_beta in (0, 1):
            target = SimpleNamespace(baseline=baseline, n_beta=n_beta)
            out.append(without_frailty(target))
    return out


def test_the_new_bayesian_fits_refusals_name_what_exists():
    """Every dotted ``surpyval`` name, and every ``Name.fit_bayes``, in
    the refusals of the distributional, Royston-Parmar and frailty
    Bayesian fits is something that exists; none names ``from_draws``
    (there is none for a regression) or, but for the mixture-cure
    regression's older message, ``surpyval.pymc`` (which has no
    likelihood for these models)."""
    for said in _new_refusals():
        for dotted in re.findall(r"\bsurpyval(?:\.[A-Za-z_]\w*)+", said):
            assert _resolves(dotted), (dotted, said)
        for name in re.findall(r"\b([A-Z]\w+)\.fit_bayes", said):
            assert _carried(name), (name, said)
        for name in re.findall(r"\bPH\(([A-Z]\w+)\)", said):
            assert hasattr(sp, name), (name, said)
        assert "from_draws" not in said


def test_a_refused_fit_bayes_does_not_stop_a_model_pickling():
    """What a refused ``fit_bayes`` gives is picklable, so a model that
    holds a reference to its fitter's (a copula does, after some calls)
    still round-trips. (It was a local function, which is not: found by
    the conformance suite's pickle cases, 7 Dec 2026.)"""
    import pickle

    refused = multivariate.Clayton.fit_bayes
    again = pickle.loads(pickle.dumps(refused))
    with pytest.raises(ValueError, match="has no fit_bayes"):
        again([1.0, 2.0])
    assert refused.__name__ == "fit_bayes"
    assert refused.__doc__.startswith("Refuses: ")
