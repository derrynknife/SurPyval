"""The likelihood-ratio bounds on the parameters, checked by code that is
not the search's (#2004).

``bound_check`` holds a parameter at its bound with the ordinary
``fit(fixed=...)``; twice the fall of the log-likelihood there is the
chi-squared critical value where the bound is right. Every registered
parametric model and parametric regression whose ``param_cb`` offers
``"lr"`` and whose fit takes ``fixed=`` must agree on every parameter at
0.05. A side the check cannot judge (open, or a held refit at no verified
maximum) is no disagreement; one that is short of its region, past it or
on the wrong side is, unless the bound warned.
"""

import warnings

import pytest

from surpyval.tests.conformance.registry import cases_for, fitted

#: The models with ``bound_check``.
MODELS = {
    "Parametric",
    "ParametricRegressionModel",
    "DistributionalRegressionModel",
    "MixtureCureModel",
    "PromotionTimeCureModel",
    "ZeroInflatedModel",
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


def checked(case):
    return case.model_class.split(".")[-1] in MODELS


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
