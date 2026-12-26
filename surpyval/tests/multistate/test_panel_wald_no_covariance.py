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
    assert fit.maximum == "not proven"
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
    # a save written before the reason was stored (#1982): the reason is
    # found again from the information matrix
    assert "information_finite" not in saved
    assert PanelMultiState.from_dict(saved)._information_finite
    _nan_hessian_at(monkeypatch, fit._theta)
    _check_not_finite(PanelMultiState.from_dict(saved))


# -- #1982 and #1983 --------------------------------------------------------
#
# A fit with no covariance, for each reason it can have none: no finite
# maximum (the run-off fixture); a maximum whose information matrix is
# not positive definite; an information matrix that is not finite. The
# last two are made by patching the Hessian at the estimate, as above,
# and the restores below run without the patch, so a restore that
# worked the reason out again would give other words than the fit.


def _hessian_at(monkeypatch, theta_hat, value):
    """The likelihood's Hessian made ``value(H)`` at ``theta_hat`` only."""
    from surpyval.multistate import panel

    hess = panel._Likelihood.hess

    def patched(self, theta):
        out = hess(self, theta)
        return value(out) if np.array_equal(theta, theta_hat) else out

    monkeypatch.setattr(panel._Likelihood, "hess", patched)


def _patched_fit(monkeypatch, value):
    """The docstring fit with its Hessian at the estimate made
    ``value(H)`` (or, with ``value`` None, a finite Hessian that is
    taken as not positive definite); the patch is undone before it
    returns."""
    from surpyval.multistate import panel

    theta_hat = PanelMultiState.fit(**_DOCTEST_DATA)._theta
    with monkeypatch.context() as m:
        if value is None:
            m.setattr(panel, "_inverse_information", lambda H: None)
        else:
            _hessian_at(m, theta_hat, value)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = PanelMultiState.fit(**_DOCTEST_DATA)
    np.testing.assert_array_equal(fit._theta, theta_hat)
    assert fit.maximum == "not proven"
    assert fit._cov_theta is None
    return fit


def _misclassified_without_covariance():
    """The misclassification fixture restored with no covariance: whether
    :func:`_run_off`'s own has one depends on the build, and only a fit
    with misclassification has ``misclassification_matrix_se``."""
    fit = _fixture("PanelMultiState[misclassification]")
    saved = fit.to_dict()
    saved["cov_theta"] = None
    saved["information_finite"] = True
    return type(fit).from_dict(saved)


def _no_covariance_fits(monkeypatch):
    """(reason, fit) for each reason a fit can have no covariance."""
    fits = []
    for name in CASE_NAMES:
        fit = _run_off(name)
        if fit._cov_theta is None:  # (on every build for the first)
            assert fit._information_finite
            fits.append((f"no finite maximum {name}", fit))
    fits.append(("not positive definite", _patched_fit(monkeypatch, None)))
    fits.append(
        ("not finite", _patched_fit(monkeypatch, lambda H: np.nan * H))
    )
    assert not fits[-1][1]._information_finite
    assert fits[-2][1]._information_finite
    fits.append(("misclassification", _misclassified_without_covariance()))
    assert fits[-1][1]._cov_theta is None
    return fits


def _covariance_calls(model):
    """The four calls of #1983, as (label, call)."""
    regression = hasattr(model, "betas")
    z = [[0.0] * len(model.covariate_names)] if regression else []
    state = model.states[0]
    calls = [
        ("covariance", model.covariance),
        ("standard_errors", model.standard_errors),
        (
            "occupancy_se",
            lambda: model.occupancy_se([1.0, 2.0, 4.0], *z, state=state),
        ),
    ]
    if model._hidden is not None:
        calls.append(
            ("misclassification_matrix_se", model.misclassification_matrix_se)
        )
    return calls


def _messages(model):
    """Every warning's words, call by call, over the Wald bounds, the
    summary and the four calls of #1983."""
    calls = _wald_calls(model) + _covariance_calls(model)
    calls.append(("summary", model.summary))
    out = []
    for label, call in calls:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        out.append((label, [str(w.message) for w in caught]))
    return out


def _count_hessians(monkeypatch):
    """A list that grows by one at each evaluation of the likelihood's
    Hessian."""
    from surpyval.multistate import panel

    calls = []
    hess = panel._Likelihood.hess

    def counted(self, theta):
        calls.append(1)
        return hess(self, theta)

    monkeypatch.setattr(panel._Likelihood, "hess", counted)
    return calls


def test_1982_a_restore_does_not_evaluate_the_information(monkeypatch):
    for reason, fit in _no_covariance_fits(monkeypatch):
        saved = fit.to_dict()
        assert saved["cov_theta"] is None
        assert saved["information_finite"] is fit._information_finite
        with monkeypatch.context() as m:
            hessians = _count_hessians(m)
            restored = type(fit).from_dict(saved)
            assert hessians == [], reason
        assert restored._information_finite is fit._information_finite
        # the restored model gives the fit's words, call by call
        assert _messages(restored) == _messages(fit), reason


def test_1982_an_older_save_works_the_reason_out_again(monkeypatch):
    # a save without the reason (written before #1982): its restore
    # evaluates the information matrix once, and warns as the fit does
    for reason, fit in _no_covariance_fits(monkeypatch):
        saved = fit.to_dict()
        del saved["information_finite"]
        with monkeypatch.context() as m:
            if not fit._information_finite:
                _hessian_at(m, fit._theta, lambda H: np.nan * H)
            hessians = _count_hessians(m)
            restored = type(fit).from_dict(saved)
            assert len(hessians) == 1, reason
        assert restored._information_finite is fit._information_finite
        assert _messages(restored) == _messages(fit), reason


def test_1982_a_save_with_a_covariance_is_as_before(monkeypatch):
    for name in CASE_NAMES:
        fit = _fixture(name)
        saved = fit.to_dict()
        assert "information_finite" not in saved
        with monkeypatch.context() as m:
            hessians = _count_hessians(m)
            restored = type(fit).from_dict(saved)
            assert hessians == []
        np.testing.assert_array_equal(restored._cov_theta, fit._cov_theta)
        assert restored._information_finite


def test_1982_copies_keep_the_reason(monkeypatch):
    import copy
    import pickle

    from surpyval.multistate import _panel_bounds

    for reason, fit in _no_covariance_fits(monkeypatch):
        words = _messages(fit)
        copies = {
            "with_params": fit.with_params(fit.params),
            "copy": copy.copy(fit),
            "deepcopy": copy.deepcopy(fit),
            "pickle": pickle.loads(pickle.dumps(fit)),
            "at_theta": _panel_bounds.at_theta(fit, fit._theta),
        }
        for how, other in copies.items():
            assert other._information_finite is fit._information_finite
            assert _messages(other) == words, (reason, how)
        # a copy at other parameters keeps the fit's reason: it is not
        # worked out again where the matrix differs
        moved = fit.with_params(fit.params * 1.5)
        assert moved._information_finite is fit._information_finite


def _why(model):
    """The reason and the advice ``param_cb`` gives on ``model``."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.param_cb(model.parameter_names[0])
    (message,) = [str(w.message) for w in caught]
    reason, rest = message.split(" is undefined: ", 1)[1].split(". nan ")
    return reason, rest.split("; ", 1)[1]


def test_1983_each_call_with_no_covariance_warns_once(monkeypatch):
    for reason, fit in _no_covariance_fits(monkeypatch):
        reason_words, advice = _why(fit)
        for label, call in _covariance_calls(fit):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = np.asarray(call(), dtype=float)
            assert len(caught) == 1, (reason, label)
            (w,) = caught
            message = str(w.message)
            assert w.category is RuntimeWarning
            # at the caller's line, in the words of the Wald bounds
            assert w.filename == __file__, (reason, label)
            assert f" undefined: {reason_words}. nan is returned" in message
            assert message.endswith(f"; {advice}"), (reason, label, message)
            assert "the optimum may be at a parameter boundary" not in message
            # the values are as they were: nan where a variance is needed
            if label == "misclassification_matrix_se":
                assert "for each estimated probability" in message
                assert np.any(np.isnan(out)), (reason, label)
                assert np.all(np.isnan(out) | (out == 0)), (reason, label)
            else:
                assert np.all(np.isnan(out)), (reason, label)


def test_1983_each_call_with_a_covariance_is_silent():
    for name in CASE_NAMES:
        model = _fixture(name)
        assert model._cov_theta is not None
        for label, call in _covariance_calls(model):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = np.asarray(call(), dtype=float)
            assert caught == [], (name, label)
            assert not np.all(np.isnan(out)), (name, label)


def test_1983_cb_and_summary_still_warn_once(monkeypatch):
    for reason, fit in _no_covariance_fits(monkeypatch):
        for label, words in _messages(fit):
            assert len(words) == 1, (reason, label, words)
            if label in ("cb", "summary"):
                assert words[0].startswith("The Wald confidence bound on ")


def test_1983_misclassification_se_without_misclassification_is_as_was():
    model = _without_covariance(PanelMultiState.fit(**_DOCTEST_DATA))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(
            ValueError, match="fitted with 'misclassification'"
        ):
            model.misclassification_matrix_se()
    assert caught == []
