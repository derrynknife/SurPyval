"""What a message says to use is there.

A refusal says what to do instead (principle 2): a fit, a method, an
argument. The Cox models' ``at(Z).mean()`` said "or the restricted mean,
rmst(tau)", which they did not have, and ``CoxMixedEffects`` sent a user who
wanted draws to a ``random`` that no frailty model has. Every string of the
library's code that is not a docstring is read here, and each name in it
that is written as code is looked up:

- a fit, and the method of its model: ``WeibullPH.fit(x, Z).rmst(tau, Z)``;
- a public name of the package, in words: ``KaplanMeier``;
- a path, ``surpyval.metrics.concordance_index``;
- a method of ``model`` or ``data``, ``data.without(...)``;
- a function called by its name alone, ``rmst(tau)``, which some public
  object has to have (which one, a string does not say: the conformance
  suite follows those of the bounds, on each model);
- the arguments given to each of them by name.
"""

import ast
import builtins
import functools
import importlib
import inspect
import re
import sys
import warnings
from pathlib import Path

import pytest

import surpyval as sp
from surpyval import (
    bayes,
    degradation,
    metrics,
    ml,
    multistate,
    multivariate,
    recurrent,
    test_planning,
)
from surpyval.pymc import priors
from surpyval.tests.conformance.registry import CASES
from surpyval.tests.conformance.test_completeness import _resolve
from surpyval.univariate import (
    competing_risks,
    joint,
    nonparametric,
    parametric,
    regression,
)
from surpyval.utils.removed_names import RemovedName

PACKAGE = Path(sp.__file__).resolve().parent
TESTS = PACKAGE / "tests"
HOMES = (
    sp,
    bayes,
    nonparametric,
    parametric,
    regression,
    joint,
    competing_risks,
    recurrent,
    multistate,
    multivariate,
    degradation,
    ml,
    metrics,
    priors,
    test_planning,
)

#: What gives a fitter of a distribution, and a fitter that it is like.
FACTORIES = {
    "AFT": "WeibullAFT",
    "Frailty": "WeibullFrailty",
    "JointAFT": "WeibullJointAFT",
    "JointPH": "WeibullJointPH",
    "MixtureCure": "WeibullMixtureCure",
    "PH": "WeibullPH",
    "PO": "WeibullPO",
}

#: Names that are not ours: other packages', people's, a formula's.
OTHERS = {
    *dir(builtins),
    *("SurPyval", "PyMC", "PyTorch", "PyArrow", "DataFrame", "InferenceData"),
    *("MultiTrace", "DeMets", "DeCani", "McKeague", "McCullagh"),
    *("tt", "strata", "to_pandas", "date"),
    *("b", "b_0", "bigl", "const", "dLambda", "exp", "g", "h", "h_0", "ln"),
    *("logit", "sqrt", "square"),
    "corr",  # (a row of a table)
    "EventHistoryData",  # (what the recurrent fits read their data into)
}

#: What a message says of a name that was there once.
WAS = re.compile(r"until v0\.|removed in v|has no attribute")

ARGUMENTS = r"\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\)"
#: ``WeibullPH.fit(x, Z).rmst(tau, Z)``, ``CoxPH.fit``, ``model.sf(x)``.
CHAIN = re.compile(
    rf"(?<![\w.}}])([A-Za-z_]\w*)((?:{ARGUMENTS})?)"
    rf"((?:\.[A-Za-z_]\w*(?:{ARGUMENTS})?)+)"
)
LINK = re.compile(rf"\.([A-Za-z_]\w*)((?:{ARGUMENTS})?)")
#: A name in words: ``WeibullPH``, ``KaplanMeier``, ``MixtureModel``.
WORD = re.compile(
    r"(?<![\w.}])((?:[A-Z]+[a-z0-9]+){2,}[A-Z]*|[A-Z][a-z]+[A-Z]{2,})"
    r"(?![\w(.{])"
)
#: A function by its name alone: ``rmst(tau)``.
BARE = re.compile(rf"(?<![\w.}}])([a-z_]\w*)({ARGUMENTS})")


@functools.cache
def _public():
    """Every public name of the package, and what it is."""
    out = {}
    for home in reversed(HOMES):
        for name in dir(home):
            found = getattr(home, name)
            if not (name.startswith("_") or inspect.ismodule(found)):
                out[name] = found
    return out


@functools.cache
def _models():
    """The class of the model that each registered fitter's fit gives."""
    out = {}
    for case in CASES:
        found = _resolve(case.model_class)
        cls = found if isinstance(found, type) else type(found)
        if "[" not in case.name:
            out[case.name, "fit"] = cls
        elif case.name.endswith("[bayes]"):
            out[case.name.removesuffix("[bayes]"), "fit_bayes"] = cls
    return out


@functools.cache
def _classes():
    """Every class of the package."""
    # (the modules of the registry's models, and one that a fit loads)
    _models()
    importlib.import_module(
        "surpyval.univariate.regression.proportional_hazards.time_interaction"
    )
    return {
        cls
        for name, module in list(sys.modules.items())
        if name.startswith("surpyval.") and ".tests" not in name
        for cls in vars(module).values()
        if isinstance(cls, type) and cls.__module__.startswith("surpyval.")
    }


@functools.cache
def _methods():
    """The names of the methods of the public objects and models."""
    owners = [*_public().values(), *_classes()]
    return {
        name
        for owner in owners
        for name in dir(owner)
        if not isinstance(
            inspect.getattr_static(owner, name, None), RemovedName
        )
    } | {name for name in _public() if name.islower()}


@functools.cache
def _removed():
    """The names that were removed from every public object that had them."""
    return {
        name
        for owner in _classes()
        for cls in owner.__mro__
        for name, value in vars(cls).items()
        if isinstance(value, RemovedName)
    } - _methods()


def _text(node):
    """The words of a string expression, ``{}`` for what is worked out."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(_text(part) or "{}" for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        if left is not None or right is not None:
            return (left or "{}") + (right or "{}")
    return None


def _is_code(text):
    """Whether the whole of a string is Python: an annotation, a formula."""
    try:
        ast.parse(text, mode="eval")
    except (SyntaxError, ValueError):
        return False
    return True


def _strings(path):
    """The strings of a module but its docstrings: each whole, with the
    line it starts on."""
    tree = ast.parse(path.read_text("utf-8"))
    skip = set()
    kinds = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, kinds) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr):
                skip.add(id(first.value))
        if id(node) in skip:
            continue
        text = _text(node)
        if text is not None:
            skip.update(id(part) for part in ast.walk(node))
            yield node.lineno, text


def _arguments_wrong(function, given):
    """An argument given by a name that ``function`` does not take."""
    try:
        params = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    names = {p.name for p in params}
    if "firth" in names:
        names |= {"alpha_ci", "profile"}  # (taken beside firth=True)
    for name in re.findall(r"[(,]\s*([A-Za-z_]\w*)=(?!=)", _outer(given)):
        if name not in names:
            return f"takes no {name}="
    return None


def _outer(given):
    """``given`` without what is in parentheses or brackets inside it."""
    inner = given[1:-1]
    while True:
        less = re.sub(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}", "", inner)
        if less == inner:
            return f"({inner})"
        inner = less


def _member(owner, name):
    found = inspect.getattr_static(owner, name, None)
    if isinstance(found, RemovedName) or not hasattr(owner, name):
        return None
    return getattr(owner, name)


def _wrong_chain(root, given, links):
    """What is wrong with ``root`` and the attributes ``links`` of it."""
    owner, path = _public()[root], root
    if given:
        # What ``Frailty(Weibull)`` gives is a fitter as WeibullFrailty is
        if root not in FACTORIES:
            return _arguments_wrong(owner, given)
        root = FACTORIES[root]
        owner = _public()[root]
    elif not hasattr(owner, links[0][0]) and not links[0][1]:
        # ("Turnbull.cs_cb", of the model that Turnbull's fit gives)
        owner = _models().get((root, "fit"), owner)
    for name, given in links:
        found = _member(owner, name)
        if found is None:
            return f"{path} has no {name}"
        if given:
            wrong = _arguments_wrong(found, given)
            if wrong:
                return f"{path}.{name} {wrong}"
            owner = _models().get((root, name))
            path = f"the model of {path}.{name}"
            if owner is None:
                return None
        else:
            owner, path = found, f"{path}.{name}"
    return None


def _wrong(text):
    """The names in ``text`` that are not there, and why."""
    public = _public()
    for match in CHAIN.finditer(text):
        root, given, rest = match.groups()
        links = LINK.findall(rest)
        if root in public:
            wrong = _wrong_chain(root, given, links)
            if wrong:
                yield wrong
        elif root == "surpyval":
            wrong = _wrong_path(links)
            if wrong:
                yield wrong
        elif root in ("model", "data"):
            for name, called in links:
                if called and name not in _methods():
                    yield f"nothing public has a {name}()"
    for word in WORD.findall(text):
        classes = {cls.__name__ for cls in _classes()}
        if not {word, word.removesuffix("s")} & {*public, *classes, *OTHERS}:
            yield f"{word} is no public name"
    for name, given in BARE.findall(text):
        if given in ("(s)", "(es)") or name in OTHERS:
            continue
        if name not in _methods():
            yield f"nothing public has a {name}()"
    for name in re.findall(r"[a-z]\w*_\w+", text):
        if name in _removed():
            yield f"{name} was removed"


def _wrong_path(links):
    owner, path = sp, "surpyval"
    for name, given in links:
        if not hasattr(owner, name):
            try:
                importlib.import_module(f"{path}.{name}")
            except ImportError:
                return f"{path} has no {name}"
        owner, path = getattr(owner, name), f"{path}.{name}"
        if given:
            wrong = _arguments_wrong(owner, given)
            return f"{path} {wrong}" if wrong else None
    return None


def _found():
    for path in sorted(PACKAGE.rglob("*.py")):
        if TESTS in path.parents:
            continue
        for line, text in _strings(path):
            if " " not in text or _is_code(text) or WAS.search(text):
                continue  # (an option's value, a key, an annotation)
            for wrong in dict.fromkeys(_wrong(text)):
                yield f"{path.relative_to(PACKAGE)}:{line}: {wrong}"


def test_what_a_message_names_is_there():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (of a path that has moved)
        found = list(_found())
    assert not found, "\n".join(found)


@pytest.mark.parametrize(
    "text, wrong",
    [
        ("Use WeibullPH.fit(x, Z).rmst(tau, Z).", None),
        ("Use CoxPH.fit(..., penalizer=0.1), or data.without('w').", None),
        ("Turnbull.cs_cb has no Wald bound for this model.", None),
        ("coxph's tt(x), exp(beta) and KaplanMeier's curve(s).", None),
        (
            "Draw from Frailty(Weibull, family='lognormal').fit(...)"
            ".random(...).",
            "the model of Frailty.fit has no random",
        ),
        ("Use CoxPH.fit_firth.", "CoxPH has no fit_firth"),
        ("Use WeibullPH.fit(x, Z).rmts(tau).", "has no rmts"),
        ("Use WeibullAH.fit(x, Z, penalizer=1).", "takes no penalizer="),
        ("Use Weibull.fit(x, c=f(a=1), sigma=2).", "takes no sigma="),
        ("Use fit_penalised instead.", "fit_penalised was removed"),
        ("It tends to LogLogisticPO, say.", "LogLogisticPO is no public"),
        ("Use surpyval.metrics.concordence(x).", "has no concordence"),
        ("Use data.without_weights().", "has a without_weights()"),
        ("or the restricted mean, rmts(tau).", "has a rmts()"),
    ],
)
def test_a_name_that_is_not_there_is_found(text, wrong):
    found = "; ".join(_wrong(text))
    assert (not found) if wrong is None else (wrong in found), found
