"""The likelihood-ratio bounds on the parameters, checked by code that is
not the search's (#2004).

``bound_check`` holds a parameter at its bound with the ordinary
``fit(fixed=...)``; twice the fall of the log-likelihood there is the
chi-squared critical value where the bound is right. Every registered
parametric model and parametric regression whose ``param_cb`` offers
``"lr"`` and whose fit takes ``fixed=`` must agree on every parameter at
0.05. The cases that take longest are left to a run by hand
(``BY_HAND``), as the property over every case adds about half an hour.
A side the check cannot judge (open, or a held refit at no verified
maximum) is no disagreement; one that is short of its region, past it or
on the wrong side is, unless the bound warned.
"""

import warnings

import pytest

from surpyval.tests.conformance.registry import CASES, cases_for, fitted

#: The models with ``bound_check``.
MODELS = {
    "Parametric",
    "ParametricRegressionModel",
    "DistributionalRegressionModel",
    "MixtureCureModel",
    "PromotionTimeCureModel",
    "ZeroInflatedModel",
}
#: The cases ``bound_check`` refuses on their fixture, and what it says:
#: ``param_cb`` has no ``"lr"`` there, the fit takes no ``fixed=``, or it
#: is not by maximum likelihood.
REFUSED = {
    "Weibull[MPP]": "fitted by 'MPP'",
    "LogNormal[MPP]": "fitted by 'MPP'",
    "Bernoulli": "takes no fixed=",
    "Binomial": "takes no fixed=",
    "FixedEventProbability": "takes no fixed=",
    "ExactEventTime": "takes no fixed=",
    "Beta4": "has no bound on this fit",
    "WeibullAH": "no likelihood-ratio bound",
    "NormalAH": "no likelihood-ratio bound",
    "GumbelAH": "no likelihood-ratio bound",
    "LogNormalAH": "no likelihood-ratio bound",
    "LogisticAH": "no likelihood-ratio bound",
    "GammaAH": "no likelihood-ratio bound",
}
#: The cases over ten seconds each when all were run (3.11 and 3.13, at
#: 0.2, 0.05 and 0.01, 22 Dec 2026): every bound the check could judge
#: agreed. Their families are kept by a quicker member.
BY_HAND = {
    "ExpoWeibull",
    "GammaAFT",
    "GammaDistributional",
    "GammaMixtureCure",
    "GammaPH",
    "GammaPO",
    "GammaPromotionTimeCure",
    "GammaZeroInflated",
    "Gamma[offset]",
    "GeneralizedF",
    "GeneralizedGamma",
    "GumbelDistributional",
    "LogLogisticDistributional",
    "LogLogisticMixtureCure",
    "LogLogisticPromotionTimeCure",
    "LogLogisticZeroInflated",
    "LogNormalDistributional",
    "LogNormalMixtureCure",
    "LogNormalPH",
    "LogNormalPromotionTimeCure",
    "LogNormalZeroInflated",
    "LogisticDistributional",
    "NormalDistributional",
    "NormalPH",
    "RoystonParmarPH",
    "RoystonParmarPO",
    "WeibullAL[PowerExponential]",
    "WeibullMixtureCure",
    "WeibullZeroInflated",
}
#: What the check finds against a bound, or that it could not run.
WRONG = {
    "short",
    "past",
    "wrong side",
    "missing",
    "better fit",
    "refit failed",
}


def has_check(case):
    return case.model_class.split(".")[-1] in MODELS


def checked(case):
    return (
        has_check(case)
        and case.name not in REFUSED
        and case.name not in BY_HAND
    )


def names(model):
    """The estimated parameters of ``model``."""
    if hasattr(model, "param_map"):
        return sorted(model.param_map, key=model.param_map.__getitem__)
    return [n for n in model.parameter_names if n not in model._held()]


@pytest.mark.parametrize("case", cases_for("bound_check", where=checked))
def test_lr_parameter_bounds_agree_with_the_ordinary_fit(case):
    model = fitted(case)
    agreed = 0
    for name in names(model):
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            check = model.bound_check(name)
        found = WRONG & set(check.status)
        assert not found or said, (name, check)
        agreed += check.status.count("agrees")
    assert agreed, f"{case.name}: no bound could be confirmed"


@pytest.mark.parametrize(
    "case", cases_for("bound_check", where=lambda c: c.name in REFUSED)
)
def test_a_case_without_the_check_is_refused_saying_why(case):
    model = fitted(case)
    with pytest.raises(ValueError, match=REFUSED[case.name]):
        model.bound_check(names(model)[0])


def test_the_lists_name_registered_cases():
    known = {case.name for case in CASES if has_check(case)}
    assert not (set(REFUSED) | BY_HAND) - known
