"""A bound that a model does not have is refused by name (principle 2).

The bounds have one name each across the package (``cb``, ``param_cb``,
``quantile_cb``, ``mean_cb``, ``cif_cb``, ...). No model has all of them.
Asked for one it lacks, a model says that it is not available, why, and what
to use instead, as a ``ValueError`` (``surpyval.utils.ways_out``);
Python's own ``AttributeError`` says none of it.

What a model lacks is worked out here from the models of the registry, not
read from the package's list: the four bounds that every model may be asked
for (:data:`GENERAL`), and any that another model has, of a quantity that
this one has too. So a new model that lacks one, and does not say so, fails.

What each refusal says to use is followed, for every case. Each call it
quotes is read as code: the method has to be there (on the model, on its
parts, or on the model of the registered fitter it names) and take the
arguments given, each by its own name. Those that need no argument, and the
bounds of a model's parts, are called; the model's own bounds are swept by
``test_options.py``.
"""

import ast
import inspect
import re
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.conformance.registry import CASES
from surpyval.tests.conformance.shared import shared_fit
from surpyval.tests.conformance.test_completeness import _resolve
from surpyval.utils.removed_names import RemovedName
from surpyval.utils.ways_out import (
    MISSING,
    MissingBound,
    _Missing,
    names_its_missing_bounds,
)

#: The bounds that any fitted model may be asked for.
GENERAL = ("cb", "param_cb", "quantile_cb", "mean_cb")

#: The quantity a bound is of, where its name does not say so.
QUANTITY = {"quantile_cb": "qf"}

#: Names of a bound that one family has beside a general one, and which
#: that is: a model without them has nothing to say of them.
OTHER_NAMES = {"sf_cb": "cb", "beta_cb": "param_cb"}


def _class(case):
    found = _resolve(case.model_class)
    return found if isinstance(found, type) else type(found)


def _offers(cls, name):
    """Whether the class ``cls`` has the bound method ``name``."""
    found = inspect.getattr_static(cls, name, None)
    return found is not None and not isinstance(found, (_Missing, RemovedName))


def _bounds_of_the_package():
    """Every bound that some registered model has, by name."""
    return {
        name
        for case in CASES
        for name in dir(_class(case))
        if (name == "cb" or name.endswith("_cb"))
        and not name.startswith("_")
        and _offers(_class(case), name)
    }


EVERY_BOUND = sorted(_bounds_of_the_package() - OTHER_NAMES.keys())


def _missing(model):
    """The bounds that ``model`` lacks and may be asked for."""
    out = [name for name in GENERAL if not _offers(type(model), name)]
    for name in EVERY_BOUND:
        quantity = QUANTITY.get(name, name.removesuffix("_cb"))
        if name in out or _offers(type(model), name):
            continue
        if getattr(model, quantity, None) is not None:
            out.append(name)
    # (and what the package's list says of it, of a bound that no model has)
    listed = {
        name
        for cls in type(model).__mro__
        for name in MISSING.get(cls.__name__, ())
    }
    return out + sorted(
        name for name in listed - set(out) if not _offers(type(model), name)
    )


class _Unregistered(NamedTuple):
    """A public model whose data are not of the registry's kind, fitted
    here."""

    name: str
    model_class: str
    fit: Callable


UNREGISTERED = [
    _Unregistered(
        "BinomialRegression",
        "surpyval.BinomialRegressionModel",
        lambda: sp.BinomialRegression.fit(
            [1, 4, 3, 9], [50, 50, 50, 50], [[1.0], [2.0], [1.5], [3.0]]
        ),
    ),
    _Unregistered(
        "LloydLipow",
        "surpyval.recurrent.DiscreteGrowthModel",
        lambda: sp.recurrent.LloydLipow.fit([5, 3, 2, 1], [10, 10, 10, 10]),
    ),
]


#: Every public model: the registry's cases and those above.
MODELS: list[Any] = [*CASES, *UNREGISTERED]


def _fitted(case):
    return case.fit() if case in UNREGISTERED else shared_fit(case)


def _one_of_each_class():
    chosen: dict = {}
    for case in MODELS:
        chosen.setdefault(_class(case), pytest.param(case, id=case.name))
    return list(chosen.values())


#: The cases of a model class fitted in other ways, whose alternatives are
#: followed too.
EVERY_CASE = [pytest.param(case, id=case.name) for case in MODELS]


def _refusal(model, name):
    with pytest.raises(ValueError) as caught:
        getattr(model, name)()
    assert isinstance(
        caught.value, MissingBound
    ), f"{name}: {type(caught.value).__name__}"
    return str(caught.value)


@pytest.mark.parametrize("case", _one_of_each_class())
def test_a_missing_bound_is_refused_by_name(case):
    model = _fitted(case)
    for name in _missing(model):
        try:
            said = _refusal(model, name)
        except AttributeError as error:
            pytest.fail(
                f"{type(model).__name__} has no {name}, and says only "
                f"{str(error)!r}: list it in MISSING of "
                "surpyval/utils/ways_out.py"
            )
        form = rf"\w+\.{name} is not available: \S.* Use \S.*\."
        assert re.fullmatch(form, said), said
        # (and it is not there, for code that asks)
        assert not hasattr(model, name)
        assert getattr(model, name, None) is None
        # (NeverOccurs and InstantlyOccurs are classes, not instances:
        # Python lists every name that a class has)
        if not isinstance(model, type):
            assert name not in dir(model)


def _first_parameter(part):
    for attribute in ("parameter_names", "param_names"):
        names = getattr(part, attribute, None)
        if names is not None and len(names):
            return names[0]
    return part.dist.param_names[0]


#: A call as a refusal writes it: ``cb(x, Z)``, ``models[event].param_cb(
#: name)``, ``WeibullPH.fit(x, Z).mean_cb(Z)``.
_CALL = re.compile(
    r"(?<![\w.])(?:[A-Za-z_]\w*(?:\[\w+\])?(?:\([^()]*\))?\.)*"
    r"[a-z_]\w*\((?:[^()]|\([^()]*\))*\)"
)


def _takes(method, node):
    """What is wrong with the call ``node`` of ``method``, or ``None``: the
    arguments given have to be all it needs, each one named as given."""
    signature = inspect.signature(method)
    given = [ast.unparse(arg) for arg in node.args]
    named = {k.arg: ast.unparse(k.value) for k in node.keywords}
    try:
        bound = signature.bind(*given, **named).arguments
    except TypeError as error:
        return f"{ast.unparse(node)}: {error}"
    for parameter, value in bound.items():
        # (a number, or an expression, has no name to compare)
        if value.isidentifier() and value != parameter:
            return f"{ast.unparse(node)} gives {value} as {parameter}"
    return None


def _model_of(fitter, how):
    """The class of the model that ``fitter.how`` gives, by the registry."""
    name = f"{fitter}[bayes]" if how == "fit_bayes" else fitter
    return next((_class(case) for case in CASES if case.name == name), None)


def _problem(model, node):
    """What is wrong with one call that a refusal quotes, or ``None``."""
    assert isinstance(node, ast.Call), ast.unparse(node)
    if isinstance(node.func, ast.Name):
        method = getattr(model, node.func.id, None)
        if not callable(method):
            return f"the model has no {node.func.id}"
        wrong = _takes(method, node)
        if wrong is None and node.func.id in CALLED:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert np.size(method()) > 0
        return wrong
    name, owner = node.func.attr, node.func.value
    if isinstance(owner, ast.Subscript):
        for part in model.models.values():
            method = getattr(part, name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                method(_first_parameter(part))
        return _takes(method, node)
    # A fitter, and the method of its model
    fitter, how = owner.func.value.id, owner.func.attr
    fit = getattr(getattr(sp, fitter, None), how, None)
    found = _model_of(fitter, how)
    if fit is None or not callable(getattr(found, name, None)):
        return f"{ast.unparse(node)}: there is no such fit, or no such method"
    unbound = getattr(found, name).__get__(object(), found)
    return _takes(fit, owner) or _takes(unbound, node)


#: The methods a refusal names that are called, as they need no argument.
CALLED = ("summary", "standard_errors", "mean", "draw_models")


def _follow(model, use):
    """What is wrong with the alternative ``use`` of a refusal, or
    ``None``."""
    calls = _CALL.findall(use)
    if not calls:
        return "it names no method"
    if "that DegradationModel" in use:
        model = _model_of("DegradationAnalysis", "fit") or _class_named(
            "DegradationModel"
        )
        model = object.__new__(model)
    for call in calls:
        wrong = _problem(model, ast.parse(call, mode="eval").body)
        if wrong is not None:
            return wrong
    return None


def _class_named(name):
    return next(
        _class(case) for case in CASES if _class(case).__name__ == name
    )


@pytest.mark.parametrize("case", EVERY_CASE)
def test_what_it_says_to_use_is_there(case):
    model = _fitted(case)
    for name in _missing(model):
        said = _refusal(model, name)
        problem = _follow(model, said.split(" Use ", 1)[1])
        assert problem is None, f"{said}\n{problem}"


def test_the_list_has_only_what_is_missing():
    classes = {cls for case in MODELS for cls in _class(case).__mro__}
    known = {cls.__name__: cls for cls in classes}
    assert set(MISSING) <= known.keys()
    built = [
        f"{name}.{bound}"
        for name, bounds in MISSING.items()
        for bound in bounds
        if _offers(known[name], bound)
    ]
    assert not built, f"built since: take them from MISSING: {built}"


@pytest.mark.parametrize(
    "use, wrong",
    [
        ("mean_cb(tau=tau)", None),
        ("cb(x), or WeibullPH.fit(x, Z).mean_cb(Z)", None),
        ("rmst_cb(tau)", "has no rmst_cb"),
        ("cs_cb(x)", "missing a required argument"),
        ("cs_cb(given, x)", "gives given as x"),
        ("WeibullPH.fit(x, Z).cb(x)", "missing a required argument"),
        ("FineGray.fit(x, Z, e, event).cb(x, Z)", "gives event as c"),
        ("NoSuch.fit(x).cb(x)", "no such fit"),
        ("another model", "names no method"),
    ],
)
def test_an_alternative_that_is_not_there_is_found(use, wrong):
    found = _follow(sp.KaplanMeier.fit([1.0, 2.0, 3.0]), use)
    assert (found is None) if wrong is None else (wrong in found)


def test_a_model_without_its_entries_is_found():
    class Unlisted:
        def sf(self, x):
            return x

        def cif(self, x):
            return x

        def cif_cb(self, x):
            return x

    assert _missing(Unlisted()) == ["cb", "param_cb", "quantile_cb", "mean_cb"]
    with pytest.raises(AttributeError) as caught:
        Unlisted().cb()
    assert not isinstance(caught.value, MissingBound)


def test_a_bound_that_a_mixin_gives_is_kept(monkeypatch):
    class Mixin:
        def mean_cb(self):
            return "the mixin's"

    class Host(Mixin):
        pass

    entry = ("it is not built", "cb(x)")
    monkeypatch.setitem(MISSING, "Host", {"mean_cb": entry, "cb": entry})
    model = names_its_missing_bounds(Host)()
    assert model.mean_cb() == "the mixin's"
    with pytest.raises(MissingBound, match="Host.cb is not available"):
        model.cb()
