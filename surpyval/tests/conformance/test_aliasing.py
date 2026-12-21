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

import numpy as np
import pytest

from surpyval.tests.conformance.leaks import deliberate, quiet
from surpyval.tests.conformance.registry import (
    CASES,
    cases_for,
    fitted,
    predictions,
)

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
# Each is still to be brought under the rule below.
PARAM_CB_NOT_COVERED = {
    "QuantileRegression": "param_cb takes the quantile level; no names",
    "QuantileRegression[portnoy]": "param_cb takes the quantile level",
    "ProportionalIntensityHPP": "params holds the base rate only",
    "ProportionalIntensityNHPP": "params holds the base rate only",
    "PanelMultiStateRegression": "an aliased coefficient is not nan",
    "PanelMultiStateRegression[misclassification]": (
        "an aliased coefficient is not nan"
    ),
    "PanelCountRegression": "its coefficients are not in params",
}


def _has_param_cb(case):
    module, name = case.model_class.rsplit(".", 1)
    cls = getattr(importlib.import_module(module), name)
    return hasattr(cls, "param_cb") and case.name not in PARAM_CB_NOT_COVERED


def _aliased_bounds(model, name):
    """``param_cb(name)`` by every method the model offers: ``{method:
    (bounds, deliberate warnings)}``; a method it refuses by name is left
    out."""
    out = {}
    for method in ("wald", "lr", "bootstrap", "bca"):
        kwargs = {}
        if method in ("bootstrap", "bca"):
            kwargs = {"n_boot": 20, "random_state": 0}
        with deliberate() as caught:
            try:
                got = model.param_cb(name, method=method, **kwargs)
            except ValueError as error:
                assert "'method'" in str(error), str(error)
                continue
        out[method] = (np.asarray(got, dtype=float), caught)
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


@pytest.mark.parametrize("case", cases_for("aliasing", where=_has_param_cb))
def test_bound_on_an_aliased_coefficient_says_so(case):
    """Principles 13 and 22: a bound asked on a coefficient the fit
    aliased is nan by every method, with one warning, the same for every
    method, that says the coefficient was not estimated and what to do;
    no method answers with its own nan (silent from the likelihood-ratio
    search, which holds the coefficient; a Wald variance; bootstrap refits
    with no value)."""
    data = case.data()
    Z = np.asarray(data[case.covariates], dtype=float)
    with quiet():
        model = case.fit({**data, case.covariates: np.c_[Z, Z[:, -1]]})
    names = list(model.parameter_names)
    params = np.ravel(np.asarray(model.params, dtype=float))
    assert params.size == len(names)
    nan = [n for n, v in zip(names, params) if np.isnan(v)]
    assert nan, "no aliased coefficient in params"
    _says_aliased(nan[-1], _aliased_bounds(model, nan[-1]))
    # The other coefficients' bounds are the method's own (no warning of
    # aliasing): the helper answers for the aliased one only.
    other = [n for n, v in zip(names, params) if not np.isnan(v)][-1]
    with deliberate() as caught:
        got = model.param_cb(other)
    assert not any("was not estimated" in t for _, t in caught)
    assert np.isfinite(got).any()
    # A one-sided bound on the aliased coefficient has the type and shape
    # of one on an estimated coefficient (a scalar on some models, a
    # length-1 array on others), and a bound that is not one of the three
    # is still refused by name.
    for side in ("lower", "upper"):
        with deliberate():
            want = model.param_cb(other, bound=side)
            got = model.param_cb(nan[-1], bound=side)
        assert type(got) is type(want), (side, got, want)
        assert np.shape(got) == np.shape(want), (side, got, want)
        assert np.isnan(got).all()
    with pytest.raises(ValueError, match="bound"):
        model.param_cb(nan[-1], bound="both")


def test_bound_on_the_right_truncated_cox_fixture_coefficient():
    """The case of the report: ``CoxPH`` on right-truncated data with
    one covariate, a column of zeros, aliased by design. ``param_cb`` by
    the likelihood-ratio method was nan with no warning, the Wald and
    bootstrap ones nan with warnings that did not say why."""
    (case,) = [c for c in CASES if c.name == "CoxPH[right-truncated]"]
    model = fitted(case)
    np.testing.assert_array_equal(model.aliased, [0])
    _says_aliased("coef_0", _aliased_bounds(model, "coef_0"))
    for bound in ("lower", "upper"):
        with deliberate() as caught:
            got = model.param_cb("coef_0", bound=bound, method="lr")
        assert got.shape == (1,) and np.isnan(got).all()
        assert len(caught) == 1 and "was not estimated" in caught[0][1]
