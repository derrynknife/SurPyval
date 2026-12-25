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
    "RankAFTModel": _NO_LIKELIHOOD,
    "RelativeSurvival": _NO_LIKELIHOOD,
    "DegradationModel": "bounds lives fitted to each path's failure time",
    "DestructiveDegradationModel": "refuses, in its own words",
    "MixtureCureModel": "refuses, in its own words",
    "IntervalCoxPHModel.cb": "has the bootstrap alone",
    "JelinskiMorandaModel": "has bounds of its own where N is unbounded",
    "LittlewoodVerrallModel": "never says it has no finite maximum",
    "DiscreteGrowthModel": "never says it has no finite maximum",
}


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
            if not re.search(r"^(?!_)(\w*_)?cb(_|$)", name):
                continue
            if not inspect.isfunction(method):
                continue
            kind = inspect.signature(method).parameters.get("method")
            if kind is not None and "wald" in (method.__doc__ or "").lower():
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
}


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
        pytest.skip("its parts have the maximum (their own tests)")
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
