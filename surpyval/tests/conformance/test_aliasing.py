"""A coefficient the data cannot determine is reported, not invented
(principle 12; #476).

A covariate column that adds nothing to the others leaves the likelihood
(or the estimating equations) flat along some combination of the
coefficients, so a fit that returns a value for it returns wherever its
search stopped. As R's ``coxph`` and ``lm`` do, such a coefficient is
*aliased*: the fit runs without the column, reports its coefficient as
``nan``, lists the column in ``model.aliased``, predicts as though the
coefficient were 0 and warns once, naming it. For every registered model
with covariates and coefficients (``Case.coefficients``):

- **aliasing**: the fixture refitted with a copy of its last covariate
  column appended gives exactly one warning naming the new column, a
  ``nan`` coefficient for it (in every cause's fit) and ``aliased`` equal
  to it, and the other coefficients and every function of the model --
  queried with the new column set to arbitrary values -- equal to the fit
  without it;
- **aliasing_constant**: the same with a constant column, for the models
  with an intercept that absorbs it (``Case.intercept``).

The fit without the column is the fixture's fit, so the tolerance is
tight: the aliased fit solves the same problem from the same start.
"""

import importlib
import itertools

import numpy as np
import pytest

from surpyval._bootstrap import Resampling
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
from surpyval.tests.conformance.leaks import deliberate, quiet
from surpyval.tests.conformance.registry import (
    CASES,
    cases_for,
    fitted,
    predictions,
)
from surpyval.utils.no_maximum import fit_anyway

RTOL = 1e-6


def _values(size):
    # Arbitrary values for the aliased column in a query: its coefficient
    # is taken as 0, so they must not matter.
    return np.linspace(-3.0, 5.0, size)


def _check(case, extra):
    assert case.coefficients is not None, (
        "a model with covariates declares its coefficients "
        "(Case.coefficients), or excludes 'aliasing' with the reason"
    )
    ref = fitted(case)
    data = case.data()
    Z = np.asarray(data[case.covariates], dtype=float)
    p = Z.shape[1]
    # (A raw numerical warning is passed on to the leak check.)
    with deliberate() as caught:
        model = case.fit({**data, case.covariates: np.c_[Z, extra(Z)]})
    found = [text for _, text in caught if "cannot be estimated" in text]
    assert len(found) == 1, found
    assert found[0].startswith(
        f"Covariate column(s) {p} of Z cannot be estimated"
    ), found[0]

    coef = np.atleast_2d(np.asarray(case.coefficients(model), dtype=float))
    want = np.atleast_2d(np.asarray(case.coefficients(ref), dtype=float))
    assert coef.shape[-1] == p + 1
    assert np.isnan(coef[:, p]).all(), coef
    np.testing.assert_allclose(coef[:, :p], want, rtol=RTOL)
    np.testing.assert_array_equal(model.aliased, [p])

    Zq = np.asarray(case.Z, dtype=float)
    with quiet():
        got = predictions(case, model, Z=np.c_[Zq, _values(Zq.shape[0])])
        expected = predictions(case, ref)
    assert got.keys() == expected.keys()
    for key in expected:
        np.testing.assert_allclose(
            got[key], expected[key], rtol=RTOL, atol=1e-12, err_msg=key
        )


@pytest.mark.parametrize("case", cases_for("aliasing"))
def test_repeated_column_is_aliased(case):
    _check(case, lambda Z: Z[:, -1])


@pytest.mark.parametrize("case", cases_for("aliasing_constant"))
def test_constant_column_is_aliased(case):
    _check(case, lambda Z: np.ones(Z.shape[0]))


# The models with coefficients whose ``param_cb`` does not bound a
# coefficient by name from ``parameter_names`` and ``params``, with why.
# The quantile and proportional intensity models keep the rule below,
# checked in their own test modules (``test_quantile_regression.py``,
# ``test_proportional_intensity_aliasing.py``). The panel multi-state
# model leaves an aliased column's coefficients out of
# ``parameter_names`` and ``params``; a bound on one is refused by name,
# saying the column was aliased and what to do
# (``multistate/test_panel.py``).
PARAM_CB_NOT_COVERED = {
    "QuantileRegression": "param_cb takes the quantile level",
    "QuantileRegression[portnoy]": "param_cb takes the quantile level",
    "ProportionalIntensityHPP": "params holds the base rate only",
    "ProportionalIntensityNHPP": "params holds the base rate only",
    "PanelMultiStateRegression": (
        "an aliased coefficient is not a parameter; its bound is refused, "
        "saying the column was aliased"
    ),
    "PanelMultiStateRegression[misclassification]": (
        "an aliased coefficient is not a parameter; its bound is refused, "
        "saying the column was aliased"
    ),
    "PanelMultiStateRegression[misclassification_covariates]": (
        "an aliased coefficient is not a parameter; its bound is refused, "
        "saying the column was aliased"
    ),
}


def _has_param_cb(case):
    module, name = case.model_class.rsplit(".", 1)
    cls = getattr(importlib.import_module(module), name)
    return hasattr(cls, "param_cb") and case.name not in PARAM_CB_NOT_COVERED


METHODS = ("wald", "lr", "bootstrap", "bca")


def _call(model, name, method, bound="two-sided"):
    """``param_cb(name, method=method, bound=bound)``: ``("refused",
    message)`` for a method the model refuses by name (the parameter's
    name taken out of the message), else ``("ok", answer, deliberate
    warnings)``."""
    kwargs = {}
    if method in ("bootstrap", "bca"):
        kwargs = {"n_boot": 20, "random_state": 0}
    with deliberate() as caught:
        try:
            got = model.param_cb(name, method=method, bound=bound, **kwargs)
        except ValueError as error:
            assert "method" in str(error), str(error)
            return ("refused", str(error).replace(repr(name), "<name>"))
    return ("ok", got, caught)


def _aliased_bounds(model, name):
    """``param_cb(name)`` by every method the model offers: ``{method:
    (bounds, deliberate warnings)}``; a method it refuses by name is left
    out."""
    out = {}
    for method in METHODS:
        found = _call(model, name, method)
        if found[0] == "ok":
            out[method] = (np.asarray(found[1], dtype=float), found[2])
    return out


def _says_aliased(name, found):
    assert set(found) and all(np.isnan(v).all() for v, _ in found.values())
    for method, (bounds, caught) in found.items():
        assert bounds.shape == (2,), (method, bounds)
        texts = [text for _, text in caught]
        assert len(texts) == 1, (method, texts)
        assert texts[0].startswith(
            f"The coefficient {name!r} was not estimated: its covariate "
            "column is aliased"
        ), (method, texts[0])
        assert "Remove the column from Z" in texts[0], texts[0]


def _refit(case, columns):
    """The case refitted with covariates ``columns(Z)``, and the names of
    its ``nan`` and its estimated parameters."""
    data = case.data()
    Z = np.asarray(data[case.covariates], dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    with quiet():
        model = case.fit({**data, case.covariates: columns(Z)})
    names = list(model.parameter_names)
    params = np.ravel(np.asarray(model.params, dtype=float))
    assert params.size == len(names)
    nan = [n for n, v in zip(names, params) if np.isnan(v)]
    estimated = [n for n, v in zip(names, params) if not np.isnan(v)]
    assert nan, "no aliased coefficient in params"
    return model, nan, estimated


def _last_repeated(Z):
    return np.c_[Z, Z[:, -1]]


@pytest.mark.parametrize("case", cases_for("aliasing", where=_has_param_cb))
def test_bound_on_an_aliased_coefficient_says_so(case):
    """Principles 13 and 22: a bound asked on a coefficient the fit
    aliased is nan by every method, with one warning, the same for every
    method, that says the coefficient was not estimated and what to do;
    no method answers with its own nan (silent from the likelihood-ratio
    search, which holds the coefficient; a Wald variance; bootstrap refits
    with no value)."""
    model, nan, estimated = _refit(case, _last_repeated)
    _says_aliased(nan[-1], _aliased_bounds(model, nan[-1]))
    # The other coefficients' bounds are the method's own (no warning of
    # aliasing): the helper answers for the aliased one only.
    # (nor is it that of a parameter at an end of its range, a frailty's
    # theta of 0, which has no Wald bound)
    ends = getattr(model, "_at_edge", None) or {}
    other = [name for name in estimated if name not in ends][-1]
    with deliberate() as caught:
        got = model.param_cb(other)
    assert not any("was not estimated" in t for _, t in caught)
    assert np.isfinite(got).any()
    # A bound or a method that is not one the model takes is refused by
    # name on the aliased coefficient as on an estimated one.
    with pytest.raises(ValueError, match="bound"):
        model.param_cb(nan[-1], bound="both")
    assert _call(model, nan[-1], "nonsense") == _call(model, other, "nonsense")


def _slow_lr(case):
    """The joint models' likelihood-ratio bound (and the joint frailty
    model's) takes one to three minutes a side, and a parametric
    multi-state regression's bounds of every kind one to two: their cases
    of the check below run with the slow tests."""
    marks = list(case.marks)
    if case.values[0].model_class.endswith(
        (
            "JointModel",
            "JointFrailtyModel",
            "ParametricMultiStateRegression",
            "ParametricPanelMultiStateRegression",
        )
    ):
        marks.append(pytest.mark.slow)
    return pytest.param(*case.values, id=case.id, marks=marks)


# The model classes whose cases run the check below on their first
# registered case only. What the check compares (a refusal's words, a
# one-sided bound's type and shape) comes from the class's ``param_cb``,
# the same on each of its cases, while an estimated coefficient's bound by
# every method costs minutes a case: the joint model's twelve cases took
# about two test-hours an interpreter on the CI runners, from a minute and
# a half to past the 40-minute per-test limit (the weighted link's). As
# the registry sweeps a costly kind of bound on one case of a family
# (``registry_bound_methods.py``), the other cases are left to
# ``test_bound_on_an_aliased_coefficient_says_so``, which still asks for
# their aliased coefficient's bound by every method.
ONE_CASE_A_CLASS = {
    "surpyval.univariate.joint.JointModel": (
        "its likelihood-ratio and bootstrap bounds take minutes a case"
    ),
}


def _one_case_a_class(params):
    """``params`` with, of each class in :data:`ONE_CASE_A_CLASS`, its
    first case only."""
    seen = set()
    out = []
    for param in params:
        model_class = param.values[0].model_class
        if model_class in ONE_CASE_A_CLASS:
            if model_class in seen:
                continue
            seen.add(model_class)
        out.append(param)
    return out


#: The cases of the check below.
EACH_METHOD_CASES = _one_case_a_class(
    cases_for("aliasing", where=_has_param_cb)
)


def test_one_case_a_class_keeps_one_case_of_each_class():
    """The check below runs on exactly one case, the first registered, of
    each class in :data:`ONE_CASE_A_CLASS`. A filter that kept none of a
    class's cases, or a key that names no registered class, would drop
    the check on that class with nothing failing. Collection only: no
    model is fitted."""
    every = cases_for("aliasing", where=_has_param_cb)
    for model_class in ONE_CASE_A_CLASS:
        registered = [
            c.id for c in every if c.values[0].model_class == model_class
        ]
        kept = [
            c.id
            for c in EACH_METHOD_CASES
            if c.values[0].model_class == model_class
        ]
        assert registered, f"{model_class} has no case with param_cb"
        assert kept == registered[:1], (model_class, kept)
    # every other class keeps every case
    others = [
        c.id for c in every if c.values[0].model_class not in ONE_CASE_A_CLASS
    ]
    assert [
        c.id
        for c in EACH_METHOD_CASES
        if c.values[0].model_class not in ONE_CASE_A_CLASS
    ] == others


@pytest.fixture
def few_refits(monkeypatch):
    """A case bootstrap, and its jackknife, that makes three refits and takes
    them in turn for the others: for a test that reads of a bound whether it
    is given, its type and its shape, and none of its numbers."""
    start = Resampling.__init__

    def with_few(self, counts, refit, *args, **kwargs):
        made = []
        asked = itertools.count()

        def one_of_few(resample):
            if len(made) < 3:
                made.append(refit(resample))
                return made[-1]
            return made[next(asked) % 3]

        start(self, counts, one_of_few, *args, **kwargs)

    monkeypatch.setattr(Resampling, "__init__", with_few)


@pytest.fixture
def near_ends(monkeypatch):
    """A likelihood-ratio side that ends next to the estimate, not searched
    for: for the same test as :func:`few_refits`. All that is before the
    search (the refusals, the region) and after it is the model's own. (So a
    search that fails on a fit with an aliased column does not show there.)"""

    def next_to(self, idx, crit, direction):
        at = float(self.params[idx])
        return at + float(np.sign(direction)) * 1e-6 * (abs(at) or 1.0)

    monkeypatch.setattr(LikelihoodRatioSearches, "_lr_param_side", next_to)


@pytest.mark.parametrize("case", [_slow_lr(c) for c in EACH_METHOD_CASES])
def test_each_method_answers_an_aliased_coefficient_as_an_estimated_one(
    case, few_refits, near_ends
):
    """Each method answers a coefficient the fit aliased as it answers an
    estimated one, except for the value and its warning: a method the
    model refuses by name is refused, in the same words, on both (the
    helper runs after the method check, not ahead of it); and a one-sided
    bound has the type and shape the method gives an estimated
    coefficient (a scalar on some models, a length-1 or a 0-d array on
    others, which can differ from one method to another)."""
    model, nan, estimated = _refit(case, _last_repeated)
    other = estimated[-1]
    for method in METHODS:
        want = _call(model, other, method, bound="lower")
        if want[0] == "refused":
            assert _call(model, nan[-1], method) == want, method
            continue
        for side in ("lower", "upper"):
            got = _call(model, nan[-1], method, bound=side)
            assert got[0] == "ok", (method, side, got)
            assert np.isnan(got[1]).all(), (method, side, got[1])
            assert type(got[1]) is type(want[1]), (method, side, got, want)
            assert np.shape(got[1]) == np.shape(want[1]), (
                method,
                side,
                got[1],
                want[1],
            )


def _refusal(model, name, **kwargs):
    """The type and message of ``param_cb(name, **kwargs)``'s refusal,
    with the parameter's name taken out, or ``None`` for an answer."""
    with quiet():
        try:
            model.param_cb(name, **kwargs)
        except (TypeError, ValueError) as error:
            return type(error), str(error).replace(repr(name), "<name>")
    return None


@pytest.mark.parametrize("case", EACH_METHOD_CASES)
def test_an_aliased_coefficient_refuses_what_an_estimated_one_does(case):
    """The answer on an aliased coefficient comes after the asked method's
    own checks (#1985): an ``n_boot`` that is not a number of refits, and a
    seed that is not one, are refused in the words an estimated
    coefficient's bound gives, by each method that draws refits (one the
    model does not offer is refused by name, on both). It was answered
    with ``nan``."""
    model, nan, estimated = _refit(case, _last_repeated)
    bad = [{"n_boot": n} for n in (0, -3, 2.5)]
    bad += [{"n_boot": 4, "random_state": seed} for seed in (-1, "one")]
    for method in ("bootstrap", "bca"):
        for kwargs in bad:
            want = _refusal(model, estimated[-1], method=method, **kwargs)
            assert want is not None, (method, kwargs)
            got = _refusal(model, nan[-1], method=method, **kwargs)
            assert got == want, (method, kwargs, got, want)


def _middle_repeated(data):
    """The covariates with the first column repeated after them and one
    more column after that, so the aliased column is neither the first
    nor the last: ``[Z, Z[:, 0], cos(k)]``, with ``k`` the row (or, on a
    recurrent model whose covariates describe a unit, the unit). The last
    column is deterministic and not a combination of the others."""

    def columns(Z):
        k = np.asarray(data.get("i", np.arange(Z.shape[0])), dtype=float)
        return np.c_[Z, Z[:, :1], np.cos(k)]

    return columns


@pytest.mark.parametrize("case", cases_for("aliasing", where=_has_param_cb))
def test_bound_on_a_middle_aliased_column_lands_on_its_coefficient(case):
    """A column in the middle aliased, after the baseline parameters and
    with a coefficient after it: the Wald bound of every parameter (the
    first method offered, on a model without one) is asked, and only the
    aliased column's coefficients (``nan`` in ``params``, one a block)
    answer with the aliasing warning; every
    other parameter is bounded as usual."""
    data = case.data()
    p = np.atleast_2d(np.asarray(data[case.covariates]).T).shape[0]
    # (three items are separated by any two covariates within an event
    # number: which coefficient a bound is of does not depend on that)
    with fit_anyway():
        model, nan, estimated = _refit(case, _middle_repeated(data))
    np.testing.assert_array_equal(model.aliased, [p])
    assert not np.isnan(np.ravel(model.params)[-1])
    for name in nan:
        # (the Wald bound, or the first method a model without one offers)
        found = _aliased_bounds(model, name)
        first = next(iter(found))
        _says_aliased(name, {first: found[first]})
    for name in estimated:
        with deliberate() as caught:
            model.param_cb(name)
        assert not any("was not estimated" in t for _, t in caught), name


def test_bound_on_the_right_truncated_cox_fixture_coefficient():
    """The case of the report: ``CoxPH`` on right-truncated data with
    one covariate, a column of zeros, aliased by design. ``param_cb`` by
    the likelihood-ratio method was nan with no warning, the Wald and
    bootstrap ones nan with warnings that did not say why."""
    (case,) = [c for c in CASES if c.name == "CoxPH[right-truncated]"]
    model = fitted(case)
    np.testing.assert_array_equal(model.aliased, [0])
    _says_aliased("coef_0", _aliased_bounds(model, "coef_0"))
    # One-sided, each method's own shape (the model has no estimated
    # coefficient to compare with): (1,) by Wald and likelihood ratio, a
    # 0-d array by the bootstrap, as before #1936.
    shapes = {"wald": (1,), "lr": (1,), "bootstrap": ()}
    for method, shape in shapes.items():
        for bound in ("lower", "upper"):
            found = _call(model, "coef_0", method, bound=bound)
            assert found[0] == "ok", (method, bound, found)
            got, caught = found[1], found[2]
            assert isinstance(got, np.ndarray), (method, bound, got)
            assert got.shape == shape and np.isnan(got).all(), (method, got)
            assert len(caught) == 1 and "was not estimated" in caught[0][1]


def test_a_nan_that_is_not_an_aliased_coefficient_is_left_to_the_method():
    """The joint frailty model reports ``alpha`` as ``nan`` when ``theta``
    is estimated at 0 (alpha is then not identified), which is not
    aliasing: on a fit with an aliased column too, a bound on ``alpha``
    is not answered as an aliased coefficient's, and the aliased
    columns' coefficients still are (the model names them by column)."""
    import copy

    from surpyval.univariate.regression._aliasing import aliased_bound

    (case,) = [c for c in CASES if c.name == "JointFrailty"]
    model, nan, _ = _refit(case, _last_repeated)
    assert nan == ["recurrent: coef_1", "terminal: coef_1"]
    boundary = copy.copy(model)
    boundary.params = model.params.copy()
    boundary.params[boundary.parameter_names.index("alpha")] = np.nan
    with deliberate() as caught:
        assert aliased_bound(boundary, "alpha", "two-sided") is None
    assert not caught
    for name in nan:
        with deliberate() as caught:
            got = aliased_bound(boundary, name, "two-sided")
        assert got.shape == (2,) and np.isnan(got).all()
        assert len(caught) == 1 and "was not estimated" in caught[0][1]
