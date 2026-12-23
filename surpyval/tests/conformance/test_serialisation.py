"""Serialisation round trip (Conventions, "Saving and Loading Models").

``to_dict`` gives strict JSON (``json.dumps(..., allow_nan=False)``
succeeds: a non-finite value is written as ``null`` and recorded under
``"non_finite"``), stamped with the oldest ``"schema"`` that reads it;
``surpyval.from_dict`` restores a model of the same class that predicts
exactly what the fitted one did, for every function the registry calls.
It has the fitted model's public attributes too, but for those listed
here with the reason each is not saved.
"""

import numpy as np
import pytest

from surpyval.tests.conformance.checks import check_round_trip
from surpyval.tests.conformance.registry import cases_for, fitted

_DATA = "the data fitted, which a dictionary leaves out by default"
_SEARCH = "the optimiser's result or the function it searched"
_MLE = "the maximum-likelihood fit to the same data"
_TURNBULL = "Turnbull's fitting diagnostic (to_dict's documentation)"

# The public attributes a restored model lacks, or has as None, by class
# and why. A class met only as a base of another's is not looked up: each
# names its own.
NOT_SAVED = {
    "BayesianCauseSpecific": {"mle": _MLE},
    "BayesianCompetingRisks": {"mle": _MLE},
    "BayesianCompetingRisksRegression": {"mle": _MLE},
    "CauseSpecificMCF": {"x": _DATA, "r": _DATA},
    "CompetingRisksProportionalHazards": {
        "models": "the Cox fit of each cause, of its data",
        "results": _SEARCH,
    },
    "CopulaModel": {"data": _DATA},
    "DistributionalRegressionModel": {"data": _DATA, "res": _SEARCH},
    "EquivalenceModel": {"data": _DATA},
    "FineGrayModel": {"res": _SEARCH},
    "JelinskiMorandaModel": {"x": _DATA},
    "JointFrailtyModel": {"data": _DATA},
    "LittlewoodVerrallModel": {"x": _DATA},
    "MixtureCureModel": {"data": _DATA, "res": _SEARCH},
    "MixtureModel": {"data": _DATA},
    "MultivariateCopulaModel": {"data": _DATA},
    "NonParametric": {
        "data": _DATA,
        "R_lower": "Turnbull's plotting arrays (to_dict's documentation)",
        "R_upper": "Turnbull's plotting arrays (to_dict's documentation)",
        "bounds": "the intervals Turnbull's data were cut into",
        "converged": _TURNBULL,
        "degenerate": _TURNBULL,
        "exploitable_mass": _TURNBULL,
        "iters": _TURNBULL,
        "npmle": _TURNBULL,
        "turnbull_algorithm": 'saved, and read back as data["algorithm"]',
        "turnbull_estimator": 'saved, and read back as data["estimator"]',
    },
    "NonParametricCounting": {"d": _DATA, "r": _DATA},
    "Parametric": {
        "data": _DATA,
        "surv_data": _DATA,
        "res": _SEARCH,
        "optimizer": "the name of the optimiser that found the fit",
        "fitting_info": "the options of the fit (kept for plotting positions)",
    },
    "ParametricRecurrenceModel": {
        "mcf_hat": _DATA + " (their Nelson-Aalen estimate)",
        "res": _SEARCH,
    },
    "ParametricRegressionModel": {
        "data": _DATA,
        "res": _SEARCH,
        "fun": _SEARCH,
    },
    "PromotionTimeCureModel": {"data": _DATA, "res": _SEARCH},
    "ProportionalIntensityModel": {"res": _SEARCH},
    "RandomSurvivalForest": {
        "data": _DATA,
        "Z": _DATA,
        "bootstrap_indices": _DATA + " (the rows each tree drew)",
    },
    "RenewalModel": {"res": _SEARCH},
    "SemiParametricRegressionModel": {
        "tl": _DATA,
        "neg_ll_of": _SEARCH,
        "jac": _SEARCH,
        "res": _SEARCH,
    },
    "SurvivalTree": {"data": _DATA, "Z": _DATA},
    "ZeroInflatedModel": {"data": _DATA, "res": _SEARCH},
}

# Lost or altered with nothing in the documentation to say so: faults or
# decisions still to be made, not a place for a new attribute.
LOST = {
    "BayesianCompetingRisks": {
        "result": "the joint fit (its diagnostics, waic and loo); its "
        "posterior is read back, as the model's own"
    },
    "FrailtyModel": {"group_labels": "a label that is a number becomes text"},
    "CoxFrailtyModel": {
        "group_labels": "a label that is a number becomes text"
    },
    "ParametricRecurrenceModel": dict.fromkeys(
        ("name", "bounds", "support"), "set by HPP's fit alone"
    ),
    "ProportionalIntensityModel": {"name": "set by fit alone"},
    "ZeroInflatedModel": {"fit_route": "None on a restored model"},
}

# Lost by some fits of the class, and read back by the others.
SOME_FITS = {
    **{
        f"Bayesian{name}": {
            "diagnostics": "a log_evidence that is nan becomes None"
        }
        for name in (
            "CauseSpecific",
            "Parametric",
            "ProportionalIntensity",
            "Recurrence",
            "Renewal",
        )
    },
    "Parametric": {
        "bounds": "an offset's upper bound (the first time) becomes None",
        "hess_inv": "a Uniform's None is not set on the restored model",
    },
    "ParametricRegressionModel": {
        "center": "an accelerated life model's zeros become None",
    },
}


def not_saved(model):
    """The public attributes of ``model`` its round trip loses."""
    name = type(model).__name__
    out = {**NOT_SAVED.get(name, {}), **LOST.get(name, {})}
    if name == "Parametric":
        # ``model.alpha``: the entries of ``params`` by name, which a fit
        # sets and neither from_dict nor from_params does.
        out |= dict.fromkeys(model.parameter_names, "in params")
    return out


def _same(a, b):
    """Whether an attribute was read back as it was: plain values and
    arrays by value (a numpy scalar as its Python number), containers
    item by item, and an object by its class, which has its own case or
    is a part of one."""
    if isinstance(a, np.ndarray) and a.dtype != object:
        return isinstance(b, np.ndarray) and np.array_equal(
            a, b, equal_nan=a.dtype.kind == "f"
        )
    if isinstance(a, (list, tuple, np.ndarray)):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(_same(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and list(a) == list(b)
            and all(_same(a[k], b[k]) for k in a)
        )
    if a is None or isinstance(a, (str, bool, np.bool_)):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float, np.number)):
        number = isinstance(b, (int, float, np.number))
        return number and bool(a == b or (a != a and b != b))
    return type(a) is type(b)


def check_attributes(model, restored):
    """Every public attribute of a fitted model is on its round trip, with
    the same value, or is listed above with why (#1877). The lists are
    held to as well: an attribute ``NOT_SAVED`` or ``LOST`` names that is
    read back leaves it."""
    gone = object()
    public = {k: v for k, v in vars(model).items() if not k.startswith("_")}
    lost = {
        name
        for name, value in public.items()
        if not _same(value, getattr(restored, name, gone))
    }
    listed = not_saved(model)
    some = SOME_FITS.get(type(model).__name__, {})
    unlisted = sorted(lost - set(listed) - set(some))
    assert not unlisted, (
        f"{unlisted} not read back by {type(model).__name__}.from_dict: "
        "declare them in its _fields, or list them in NOT_SAVED with why"
    )
    kept = sorted(
        name
        for name in set(listed) & set(public) - lost
        if public[name] is not None
    )
    assert not kept, f"{kept} are read back: take them out of the lists"


@pytest.mark.parametrize("case", cases_for("serialise"))
def test_strict_json_round_trip(case):
    model = fitted(case)
    restored = check_round_trip(case, model)
    # (NeverOccurs and InstantlyOccurs are classes, with nothing fitted)
    if not isinstance(model, type):
        check_attributes(model, restored)
