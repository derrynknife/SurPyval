"""Every bound method with a Wald kind keeps the rule for a fit with no
finite maximum (``utils.wald_maximum``): its Wald bounds are ``nan`` with one
warning, unless they do not depend on what ran off.

The rule is a decorator, so a method has it or not whatever the data: this
asks each registered model's class. ``test_wald_without_maximum.py`` in the
univariate and regression folders, and ``tests/test_wald_without_maximum.py``,
fit such data.
"""

import copy
import importlib
import inspect
import pkgutil
import re
import warnings

import numpy as np
import pytest

from surpyval.tests.conformance.registry import CASES, fitted
from surpyval.tests.conformance.test_options import _call, _functions

_NO_LIKELIHOOD = "is not fitted by maximum likelihood"

#: The classes whose methods are without it, and why.
WITHOUT = {
    "AalenAdditiveModel": _NO_LIKELIHOOD,
    "AMPMProjection": _NO_LIKELIHOOD,
    "BuckleyJamesModel": _NO_LIKELIHOOD,
    "QuantileRegressionModel": _NO_LIKELIHOOD,
    "PseudoRegressionResult": _NO_LIKELIHOOD,
    "RankAFTModel": _NO_LIKELIHOOD,
    "RelativeSurvival": _NO_LIKELIHOOD,
    "DynamicPrediction": "asks its JointModel, which has it",
    "DegradationModel": "bounds lives fitted to each path's failure time",
    "DestructiveDegradationModel": "refuses, in its own words",
    "MixtureCureModel": "refuses, in its own words",
    "IntervalCoxPHModel.cb": "has the bootstrap alone",
    "JelinskiMorandaModel": "has bounds of its own where N is unbounded",
    "LittlewoodVerrallModel": "never says it has no finite maximum",
    "DiscreteGrowthModel": "never says it has no finite maximum",
}


#: The methods that give an estimate and its Wald interval.
INTERVALS = {"rmst", "rmst_diff", "rmtl", "sf_diff"}


PACKAGES = [
    "univariate",
    "recurrent",
    "multivariate",
    "multistate",
    "degradation",
]


def _classes():
    """The classes defined in the packages, whatever was imported before."""
    for package in PACKAGES:
        root = importlib.import_module(f"surpyval.{package}")
        for found in pkgutil.walk_packages(root.__path__, f"{root.__name__}."):
            if "nonparametric" in found.name or "bayes" in found.name:
                continue
            module = importlib.import_module(found.name)
            for value in vars(module).values():
                if inspect.isclass(value) and value.__module__ == found.name:
                    yield value


def _wald_methods():
    found = {}
    for cls in _classes():
        for name, method in vars(cls).items():
            if not re.search(r"^(?!_)(\w*_)?cb(_|$)", name) and (
                name not in INTERVALS
            ):
                continue
            if not inspect.isfunction(method):
                continue
            asks = inspect.signature(method).parameters
            if "alpha_ci" not in asks:
                # (another's bound, by its name: one of its private methods
                # does not have the rule)
                handed = any(p.kind is p.VAR_KEYWORD for p in asks.values())
                calls = inspect.getsource(method)
                if handed and re.search(r"\._\w*cb\(", calls):
                    found[f"{cls.__name__}.{name}"] = (cls, method)
                continue
            kind = asks.get("method")
            told = "wald" in (method.__doc__ or "").lower()
            if (
                told
                or name in INTERVALS
                or (kind is not None and kind.default == "wald")
            ):
                found[f"{cls.__name__}.{name}"] = (cls, method)
    return found


METHODS = _wald_methods()


def _marked(method):
    while method is not None:
        if getattr(method, "_needs_a_maximum", False):
            return True
        method = getattr(method, "__wrapped__", None)
    return False


@pytest.mark.parametrize("name", sorted(METHODS))
def test_a_wald_bound_asks_for_a_maximum(name):
    cls, method = METHODS[name]
    if name in WITHOUT or cls.__name__ in WITHOUT:
        assert not _marked(method), "take it out of WITHOUT"
        return
    assert _marked(method), (
        f"{name} has Wald bounds: decorate it with wald_needs_a_maximum "
        "(surpyval.utils.wald_maximum), or say in WITHOUT why not"
    )


def test_there_are_methods_to_ask():
    assert len(METHODS) > 60
    classes = {name.split(".")[0] for name in METHODS}
    assert {name.split(".")[0] for name in WITHOUT} <= classes


#: Bounds that stay on a registered fit said to have no maximum, and why.
STAYS = {
    "StudentTCopula": "its nu ran off, and is held: the rest are the "
    "Gaussian copula's",
    "StudentTCopula[D=3]": "as StudentTCopula",
    "IndependenceCopula": "it has no parameter to run off",
    "KaplanMeier": "Greenwood's variance is of the shares that failed at "
    "each time, which are what they are whatever happens later",
    **dict.fromkeys(
        (
            "CompetingRisks[Nelson-Aalen]",
            "CompetingRisks[Kaplan-Meier]",
            "CompetingRisks[tl]",
            "MultiState",
        ),
        "as KaplanMeier",
    ),
}


def _mark_a_part(model):
    """Say it of the first part alone of a model fitted in parts (a cause,
    an event type), whose ``maximum`` is the worst of its parts'."""
    parts = getattr(model, "models", None)
    if not isinstance(parts, dict) or not parts:
        return False
    model.models = dict(parts)
    first = next(iter(parts))
    model.models[first] = copy.copy(parts[first])
    try:
        model.models[first].maximum = "no finite maximum"
    except AttributeError:
        return False
    return model.maximum == "no finite maximum"


def _asked():
    """The registry's Wald bounds, a case and a bound each."""
    for case in CASES:
        for spec in case.bounds:
            kind = spec.kwargs.get("method", "wald")
            if spec.wald and kind == "wald" and spec.kind != "rul":
                yield pytest.param(case, spec, id=f"{case.name}-{spec.name}")


@pytest.mark.parametrize("case, spec", _asked())
def test_a_registered_fit_said_to_have_none_gives_no_wald_bound(case, spec):
    """Each registered fit, its ``maximum`` replaced: the bound refuses, or
    is nan and says why. (What ran off is not on record, so none stays but
    of a parameter held at the fit.)"""
    model = copy.copy(fitted(case))
    if getattr(model, "maximum", "not applicable") == "not applicable":
        pytest.skip("not fitted by maximum likelihood")
    try:
        model.maximum = "no finite maximum"
    except AttributeError:
        if not _mark_a_part(model):
            pytest.skip("its parts are not to be reached by name")
    if case.name in STAYS or type(model).__name__ in WITHOUT:
        return
    fname, event = _functions(case, spec)[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            found = _call(
                case, spec, model, "two-sided", 0.05, fname, event, None
            )
        except ValueError:
            return
    said = [str(w.message) for w in caught]
    assert np.isnan(found).any(), found
    if spec.kind != "param":
        assert np.isnan(found).all(), found
    assert any(
        re.search("no finite maximum|nan is returned", s) for s in said
    ), said


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, id=case.name)
        for case in CASES
        if any("rmst" in s.name for s in case.bounds)
    ],
)
def test_nor_has_its_restricted_mean_an_interval(case):
    """``rmst`` at one horizon: the estimate as ever, and what comes from the
    curvature nan, with the one warning."""
    model = copy.copy(fitted(case))
    if getattr(model, "maximum", "not applicable") == "not applicable":
        pytest.skip("not fitted by maximum likelihood")
    if case.name in STAYS:
        pytest.skip(STAYS[case.name])
    if (
        "alpha_ci"
        not in inspect.signature(getattr(model, "rmst", len)).parameters
        or "Z" in inspect.signature(model.rmst).parameters
    ):
        pytest.skip("no rmst of a horizon alone")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            before = model.rmst(3.0)
        except ValueError:
            pytest.skip("no interval on this fit")
    model.maximum = "no finite maximum"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        after = model.rmst(3.0)
    assert after["rmst"] == before["rmst"] and after["tau"] == before["tau"]
    assert np.isnan([after[k] for k in ("se", "lower", "upper")]).all()
    said = [str(w.message) for w in caught]
    assert sum("no finite maximum" in s for s in said) == 1, said
