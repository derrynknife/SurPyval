"""A fitter with no Bayesian fit says so (principle 2).

Every public fitter, and every fitter of the registry, has a ``fit_bayes``;
one that has a ``fit_from_df`` has a ``fit_bayes_from_df`` too. Where there
is no such fit, the call raises a ``ValueError`` that names the fitter, says
why, and names something that exists to use instead
(``surpyval.utils.no_bayes``). So a new fitter that has neither fails here.
"""

import inspect
import re

import pytest

import surpyval as sp
from surpyval.tests.conformance.registry import CASES
from surpyval.tests.conformance.test_completeness import (
    NAMESPACES,
    _public,
    _resolve,
)
from surpyval.tests.conformance.test_missing_bounds import _class, _offers

#: Public classes with a ``fit`` that are not a fitter, and why.
NOT_A_FITTER = {
    "surpyval.univariate.parametric.OptimisedFitMixin": (
        "the base of a distribution of one's own"
    ),
}


def _fitters():
    """Every public or registered object with a ``fit``, once, by its
    dotted name."""
    found = {}
    for namespace in NAMESPACES:
        for dotted, obj in _public(namespace):
            if hasattr(obj, "fit"):
                found.setdefault(id(obj), (dotted, obj))
    for case in CASES:
        for dotted in case.fitters:
            obj = _resolve(dotted)
            if hasattr(obj, "fit"):
                found.setdefault(id(obj), (dotted, obj))
    return dict(found.values())


FITTERS = _fitters()
EVERY_FITTER = sorted(FITTERS.keys() - NOT_A_FITTER.keys())


def _refusal(method):
    """What ``method`` says where it only refuses, or ``None`` for one that
    fits: that has data to be given."""
    parameters = inspect.signature(method).parameters.values()
    if any(
        p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters
    ):
        return None
    with pytest.raises(ValueError) as caught:
        method()
    return str(caught.value)


def _wrong(fitter, method):
    """What is wrong with the ``method`` of ``fitter``, or ``None``."""
    found = getattr(fitter, method, None)
    if found is None:
        return (
            f"it has no {method}, and does not say so: decorate its class "
            "with surpyval.utils.no_bayes.refuses_fit_bayes"
        )
    said = _refusal(found)
    if said is None:
        return None
    if not re.match(rf"\S.* has no {method}: \S.*\. \S.*\.$", said):
        return f"it does not say what it lacks, why, or what to use: {said}"
    named = re.findall(r"\b([A-Z]\w+)\.fit_bayes", said)
    for other in named:
        there = getattr(getattr(sp, other, None), "fit_bayes", None)
        if there is None or _refusal(there) is not None:
            return f"{other} has no fit_bayes itself: {said}"
    if "fit and its bounds" in said:
        models = {
            _class(case)
            for case in CASES
            if any(_resolve(dotted) is fitter for dotted in case.fitters)
        }
        # (a fitter with no case, a base or a building block, is not checked)
        if models and not any(
            _offers(model, name)
            for model in models
            for name in dir(model)
            if name == "cb" or name.endswith("_cb")
        ):
            return f"its models have no bounds: {said}"
    elif not named and not re.search(r"\bfit\b", said):
        return f"it names nothing to use: {said}"
    return None


def test_the_fitters_are_found():
    # (the test below is empty without them)
    assert len(EVERY_FITTER) > 150
    for name in ("Weibull", "KaplanMeier", "CoxPH", "CrowAMSAA"):
        assert f"surpyval.{name}" in EVERY_FITTER
    assert NOT_A_FITTER.keys() <= FITTERS.keys()


@pytest.mark.parametrize("name", EVERY_FITTER)
def test_a_fitter_has_a_bayesian_fit_or_refuses_it_by_name(name):
    fitter = FITTERS[name]
    methods = ["fit_bayes"]
    if hasattr(fitter, "fit_from_df"):
        methods.append("fit_bayes_from_df")
    for method in methods:
        problem = _wrong(fitter, method)
        assert problem is None, f"{name}: {problem}"


def test_a_fitter_that_says_nothing_is_found():
    class Silent:
        def fit(self, x):
            return x

    assert "does not say so" in _wrong(Silent(), "fit_bayes")
