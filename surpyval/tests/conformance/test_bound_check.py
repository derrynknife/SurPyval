"""The likelihood-ratio bounds on the parameters, and on functions of
them, checked by code that is not the search's (#2004).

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

A bound on a function (``on=``) is checked on the same cases, at the
median of the times: the survival there and the 10% quantile. Every function
and the mean, at 0.2, 0.05 and 0.01, were run by hand over every case (22
Dec 2026) but the mean of ``RoystonParmarPO``, whose bound did not return
within an hour.
"""

import warnings

import numpy as np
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
    "Uniform[censored]": "has no bound on this fit",
    "NormalAH": "no likelihood-ratio bound",
    "GumbelAH": "no likelihood-ratio bound",
    "LogNormalAH": "no likelihood-ratio bound",
    "LogisticAH": "no likelihood-ratio bound",
    "GammaAH": "no likelihood-ratio bound",
}
#: The cases over ten seconds each when all were run (3.11 and 3.13, at
#: 0.2, 0.05 and 0.01, 22 Dec 2026): every bound the check could judge
#: agreed. Their families are kept by a quicker member. (``Beta4[interior]``,
#: 100 s at 0.05, 23 Dec 2026: every finite end is at the critical value, and
#: the check calls each "not confirmed", as it says it can miss a part of a
#: Beta4's region.)
BY_HAND = {
    "Beta4[interior]",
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


@pytest.mark.parametrize("case", cases_for("bound_check", where=checked))
def test_lr_function_bounds_agree_with_a_refit(case):
    model = fitted(case)
    if hasattr(model, "param_map"):
        at, discrete, x = {}, model.dist.discrete, model.data["x"]
    else:
        rows = np.asarray(model.data.Z, dtype=float)
        at = {"Z": rows.reshape(rows.shape[0], -1)[0]}
        baseline = getattr(model, "distribution", None)
        discrete, x = getattr(baseline, "discrete", False), model.data.x
    x = np.asarray(x, dtype=float)
    time = float(np.median(x[np.isfinite(x)]))
    time = np.floor(time) if discrete else time
    asked = [("sf", time)] + ([] if discrete else [("quantile", 0.1)])
    agreed = 0
    for on, x in asked:
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            check = model.bound_check(x, on=on, **at)
        found = WRONG & set(check.status)
        assert not found or said, (on, check)
        agreed += check.status.count("agrees")
    assert agreed or said, f"{case.name}: no bound could be confirmed"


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
