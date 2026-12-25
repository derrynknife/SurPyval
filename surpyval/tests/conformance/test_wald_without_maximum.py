"""Every bound method with a Wald kind keeps the rule for a fit with no
finite maximum (``utils.wald_maximum``): its Wald bounds are ``nan`` with one
warning, unless they do not depend on what ran off.

The rule is a decorator, so a method has it or not whatever the data: this
asks each registered model's class. ``test_wald_without_maximum.py`` in the
univariate and regression folders, and ``tests/test_wald_without_maximum.py``,
fit such data.
"""

import importlib
import inspect
import pkgutil

import pytest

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
            if name.startswith("_") or not name.endswith("cb"):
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
