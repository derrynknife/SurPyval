"""A Wald bound of a Markov panel model (``PanelMultiState`` and
``PanelMultiStateRegression``, with and without ``misclassification``)
on a fit whose information matrix is not positive definite: every
standard error is ``nan``, so the bound is ``nan``, and each call says
why in one warning, at the call (principles 13 and 22).

Whether a given fit's information matrix is positive definite can depend
on the numpy build (the misclassification fit below has none on one
build and has one on another), so the tests check the rule on whatever
the fit gives, and check the warning itself on the same fits with their
covariance taken away, as a model saved from such a fit is restored.
"""

import warnings

import numpy as np
import pytest

from surpyval.multistate import PanelMultiState
from surpyval.tests.conformance.registry import CASES

CASE_NAMES = (
    "PanelMultiStateRegression",
    "PanelMultiStateRegression[misclassification]",
)
WHY = "information matrix of the panel multi-state fit is not positive"


def _run_off(name):
    """The registry fixture with a column ``cos(unit)`` added, which
    leaves the likelihood with no finite maximum."""
    case = next(c for c in CASES if c.name == name)
    data = case.data()
    Z = np.asarray(data["Z"], dtype=float)
    cos = np.cos(np.asarray(data["i"], dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = case.fit({**data, "Z": np.c_[Z, cos]})
    assert model.maximum == "no finite maximum"
    return model


def _fixture(name):
    case = next(c for c in CASES if c.name == name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


def _without_covariance(model):
    """``model`` as restored from a save of a fit with no covariance."""
    saved = model.to_dict()
    saved["cov_theta"] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return type(model).from_dict(saved)


def _wald_calls(model):
    """Every kind of Wald bound the model has, as (label, call)."""
    regression = hasattr(model, "betas")
    z = [[0.0] * len(model.covariate_names)] if regression else []
    calls = []
    for name in model.parameter_names:
        for bound in ("two-sided", "lower", "upper"):
            calls.append(
                (f"param_cb {name} {bound}", lambda n=name, b=bound: (
                    model.param_cb(n, bound=b)
                ))
            )  # fmt: skip
    state = model.states[0]
    calls.append(("cb", lambda: model.cb([1.0, 2.0, 4.0], *z, state=state)))
    calls.append(("sojourn_cb", lambda: model.sojourn_cb(state, *z)))
    return calls


def _caught(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(call(), dtype=float)
    return out, [w for w in caught if WHY in str(w.message)], caught


@pytest.mark.parametrize("name", CASE_NAMES)
def test_1960_a_nan_wald_bound_says_why_whatever_the_build(name):
    # On some numpy builds this fit's information matrix is positive
    # definite, on others not: either way a bound is nan with the one
    # warning exactly when the fit has no covariance.
    model = _run_off(name)
    none = model._cov_theta is None
    for label, call in _wald_calls(model):
        out, why, _ = _caught(call)
        if none:
            assert np.all(np.isnan(out)), label
            assert len(why) == 1, label
        else:
            assert why == [], label


@pytest.mark.parametrize("name", CASE_NAMES)
def test_1960_each_wald_bound_with_no_covariance_warns_once(name):
    model = _without_covariance(_run_off(name))
    assert model._cov_theta is None
    for label, call in _wald_calls(model):
        out, why, caught = _caught(call)
        assert np.all(np.isnan(out)), label
        assert len(caught) == 1, (label, [str(w.message) for w in caught])
        assert len(why) == 1, label
        message = str(why[0].message)
        assert message.startswith("The Wald confidence bound on "), label
        # the fit's remedy, and no alternative that has not been shown to
        # work on the fit (on these fits the likelihood-ratio bound is
        # finite on some parameters and nan on others)
        assert "the fit has no finite maximum" in message, label
        assert "leave the transition, covariate or period" in message
        assert "likelihood-ratio" not in message, label
        assert "bootstrap" not in message, label
        # the warning points at the call, not into the library
        assert why[0].filename == __file__, label
    # the summary warns once, not once a parameter
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = model.summary()
    assert len(caught) == 1
    assert "every parameter in the summary" in str(caught[0].message)
    assert table[["lower", "upper"]].isna().all().all()


@pytest.mark.parametrize("name", CASE_NAMES)
def test_1960_a_fit_with_a_maximum_names_simplifying_only(name):
    fit = _fixture(name)
    assert fit.maximum == "verified"
    model = _without_covariance(fit)
    for label, call in _wald_calls(model)[:3]:
        out, why, caught = _caught(call)
        assert np.all(np.isnan(out)), label
        assert len(caught) == 1
        message = str(why[0].message)
        assert "simplify the model and refit" in message
        # no alternative is named that has not been checked on the fit
        assert "likelihood-ratio" not in message
        assert "bootstrap" not in message


@pytest.mark.parametrize("name", CASE_NAMES)
def test_1960_a_fit_with_a_covariance_is_silent(name):
    model = _fixture(name)
    assert model._cov_theta is not None
    for label, call in _wald_calls(model):
        out, _, caught = _caught(call)
        assert np.all(np.isfinite(out)), label
        assert caught == [], (label, [str(w.message) for w in caught])


def test_1960_panel_multistate_without_covariates_warns_too():
    model = PanelMultiState.fit(
        x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
        s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
           "ok", "worn", "failed", "ok", "ok", "worn"],
        i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
        transitions=[("ok", "worn"), ("worn", "failed")],
    )  # fmt: skip
    for label, call in _wald_calls(model):
        assert _caught(call)[2] == [], label
    restored = _without_covariance(model)
    for label, call in _wald_calls(restored):
        out, why, caught = _caught(call)
        assert np.all(np.isnan(out)), label
        assert len(caught) == len(why) == 1, label


_DOCTEST_DATA = dict(
    x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3],
    s=["ok", "ok", "worn", "failed", "ok", "worn", "worn",
       "ok", "worn", "failed", "ok", "ok", "worn"],
    i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4],
    transitions=[("ok", "worn"), ("worn", "failed")],
)  # fmt: skip
NOT_FINITE = "could not be evaluated at the estimate (it has infinite or nan"


def _nan_hessian_at(monkeypatch, theta_hat):
    """The likelihood's Hessian made ``nan`` at ``theta_hat`` only, as
    where its curvature overflows at the estimate."""
    from surpyval.multistate import panel

    hess = panel._Likelihood.hess

    def patched(self, theta):
        out = hess(self, theta)
        if np.array_equal(theta, theta_hat):
            return np.full_like(out, np.nan)
        return out

    monkeypatch.setattr(panel._Likelihood, "hess", patched)


def _check_not_finite(model):
    assert model._cov_theta is None
    assert not model._information_finite
    for label, call in _wald_calls(model):
        out, _, caught = _caught(call)
        assert np.all(np.isnan(out)), label
        assert len(caught) == 1, (label, [str(w.message) for w in caught])
        message = str(caught[0].message)
        # what happened, in words of its own (the fit gave no warning),
        # not the positive-definite reason, and what to do
        assert NOT_FINITE in message, label
        assert "positive definite" not in message, label
        assert "no standard errors" in message, label
        assert "simplify the model and refit" in message, label
        assert caught[0].filename == __file__, label


def test_1960_an_information_matrix_that_is_not_finite_is_named(
    monkeypatch,
):
    fit = PanelMultiState.fit(**_DOCTEST_DATA)
    assert fit._information_finite
    _nan_hessian_at(monkeypatch, fit._theta)
    # the fit itself says nothing of it, so the bound's warning must
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = PanelMultiState.fit(**_DOCTEST_DATA)
    assert caught == []
    np.testing.assert_array_equal(model._theta, fit._theta)
    _check_not_finite(model)


def test_1960_a_restored_fit_names_the_same_reason(monkeypatch):
    fit = PanelMultiState.fit(**_DOCTEST_DATA)
    saved = fit.to_dict()
    saved["cov_theta"] = None
    # a saved fit with no covariance: the reason is found again
    assert PanelMultiState.from_dict(saved)._information_finite
    _nan_hessian_at(monkeypatch, fit._theta)
    _check_not_finite(PanelMultiState.from_dict(saved))
