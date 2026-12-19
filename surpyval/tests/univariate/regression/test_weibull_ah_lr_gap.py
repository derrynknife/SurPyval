"""WeibullAH refuses its likelihood-ratio bounds, a documented gap.

An additive hazards model on a Weibull baseline has a likelihood-ratio
region that can hold a second optimum at a large shape; the search can
stop at the first, short of the region's extreme with no warning (on the
conformance fixture a 95% upper bound on the hazard at x = 2, Z = [0, 1.8]
was 0.144041 where a point inside the region gives 0.156251, 7.8% short).
Until the search reaches it, ``method='lr'`` on every bound of such a fit
is refused (maintainer, 19 Dec 2026), naming the argument, the reason and
the bounds to use instead, which are checked to run on the same fit. The
models built on such fits (a competing-risks regression's causes, a
multi-state model's transitions) refuse it with the same reason.
"""

import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit

ROW = np.array([[0.0, 1.8]])


@pytest.fixture(scope="module")
def model():
    return fresh_conformance_fit("WeibullAH")


def _cb(on):
    def call(m, k):
        return m.cb(2.0, ROW, on=on, **k)

    return call


def _param_cb(name):
    def call(m, k):
        return m.param_cb(name, **k)

    return call


CALLS = {
    **{f"cb[{on}]": ("cb", _cb(on)) for on in ("sf", "ff", "Hf", "hf", "df")},
    **{
        f"param_cb[{name}]": ("param_cb", _param_cb(name))
        for name in ("alpha", "beta", "coef_0", "coef_1")
    },
    "quantile_cb": ("quantile_cb", lambda m, k: m.quantile_cb(0.5, ROW, **k)),
    "mean_cb": ("mean_cb", lambda m, k: m.mean_cb(ROW, **k)),
    "rmst_cb": ("rmst_cb", lambda m, k: m.rmst_cb(8.0, ROW, **k)),
    "cs_cb": ("cs_cb", lambda m, k: m.cs_cb(2.0, 4.0, ROW, **k)),
    "cb_tvc": (
        "cb_tvc",
        lambda m, k: m.cb_tvc([2.0, 4.0], [[0.0, 1.8], [0.0, 1.0]], **k),
    ),
}


def _check_refusal(message, name, given="lr"):
    # the argument and what it was given
    assert message.startswith("'method' must be one of 'wald', 'bootstrap'")
    assert f"got {given!r}" in message
    # why
    assert f"WeibullAH.{name} has no likelihood-ratio bound" in message
    assert "a second optimum, at a large Weibull shape" in message
    assert "the search can stop at the first" in message
    assert "7.8% short" in message
    # what to use instead: the bootstrap (Wald is approximate in small
    # samples on an additive hazards model, and not named)
    use = message.split("Use ", 1)[1]
    for method in ("bootstrap", "bca"):
        assert f"method='{method}'" in use
    assert "wald" not in use
    assert not re.search(r"#\d", message), message


@pytest.mark.parametrize("call", sorted(CALLS))
def test_every_likelihood_ratio_bound_is_refused(model, call):
    name, bound = CALLS[call]
    with pytest.raises(ValueError) as refusal:
        bound(model, {"method": "lr"})
    _check_refusal(str(refusal.value), name)


@pytest.mark.parametrize(
    "alias", ["profile", "likelihood", "Likelihood-Ratio"]
)
def test_the_aliases_of_lr_are_refused_the_same_way(model, alias):
    with pytest.raises(ValueError) as refusal:
        model.cb(2.0, ROW, method=alias)
    _check_refusal(str(refusal.value), "cb", alias)


def test_a_weibull_baseline_given_to_AH_is_refused_too():
    case_data = fresh_conformance_fit("WeibullAH").data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AH(sp.Weibull).fit(
            case_data.x, case_data.Z, c=case_data.c, n=case_data.n
        )
    with pytest.raises(ValueError, match="second optimum"):
        model.param_cb("coef_0", method="lr")


def _tvc_fit():
    # the fixture's units, one row each from 0, through fit_tvc
    data = fresh_conformance_fit("WeibullAH").data
    x = np.ravel(data.x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.WeibullAH.fit_tvc(
            np.arange(x.size),
            np.zeros(x.size),
            x,
            np.ravel(data.c),
            np.asarray(data.Z, float),
        )


def test_a_fit_to_time_varying_covariates_names_only_what_runs():
    # Such a fit has no bootstrap either: the likelihood-ratio refusal,
    # and the bootstrap's, name the Wald bound alone, with its caveat.
    model = _tvc_fit()
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError) as refusal:
            model.cb(2.0, ROW, method=method)
        message = str(refusal.value)
        assert message.startswith("'method' must be 'wald'"), message
        use = message.split("Use ", 1)[1]
        assert "method='wald'" in use and "small samples" in use, message
        assert "method='lr'" not in use and "bootstrap'" not in use
    with pytest.raises(ValueError, match="second optimum"):
        model.cb(2.0, ROW, method="lr")
    lo, hi = np.ravel(model.cb(2.0, ROW))
    assert lo <= np.ravel(model.sf(2.0, ROW))[0] <= hi


def test_the_bootstraps_warning_does_not_send_the_user_to_lr(model):
    # The bootstrap is the alternative the refusal names: its warning
    # about refits that did not reach a maximum must not point back to
    # the refused method='lr'.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(
            2.0, ROW, on="hf", method="bootstrap", n_boot=20, random_state=1
        )
    messages = [str(w.message) for w in caught]
    assert any("treat the bounds as rough" in m for m in messages), messages
    assert not any("method='lr'" in m for m in messages), messages


def _competing_risks(models):
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 1))
    t1 = rng.weibull(1.5, 60) * 10 / (1 + Z[:, 0])
    t2 = rng.weibull(1.5, 60) * 12
    e = np.where(t1 < t2, "a", "b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.ParametricCompetingRisksRegression.fit(
            np.minimum(t1, t2), Z, e, model=models
        )


def test_a_competing_risks_regression_on_weibull_ah_refuses():
    # Its cumulative incidence and all-cause bounds search the joint
    # likelihood of the causes' models: a WeibullAH cause refuses it,
    # with that model's reason, naming the cause.
    model = _competing_risks({"a": sp.WeibullPH, "b": sp.WeibullAH})
    for event, on in (("a", "cif"), (None, "sf")):
        with pytest.raises(ValueError) as refusal:
            model.cb(4.0, [[0.5]], event, on=on, method="lr")
        message = str(refusal.value)
        assert "ParametricCompetingRisksRegression.cb has no " in message
        assert "the model of cause 'b' is a WeibullAH" in message
        assert "second optimum" in message
        assert "method='bootstrap'" in message.split("Use ", 1)[1]
    # (without a WeibullAH cause the likelihood-ratio bound is offered)
    plain = _competing_risks(sp.WeibullPH)
    assert plain._bound_method("cb", "lr") == "lr"


def test_a_multi_state_regression_on_weibull_ah_refuses():
    from surpyval.datasets import load_mgus2
    from surpyval.multistate import (
        ParametricMultiStateRegression,
        TransitionMatrix,
    )

    df = load_mgus2(spells=True)
    tm = TransitionMatrix.illness_death(("mgus", "pcm", "death"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricMultiStateRegression.fit(
            df["x"],
            df[["male"]],
            df["e"],
            df["state"],
            tl=df["tl"],
            i=df["id"],
            transitions=tm,
            model={
                ("mgus", "pcm"): sp.WeibullAH,
                ("mgus", "death"): sp.WeibullPH,
                ("pcm", "death"): sp.WeibullPH,
            },
        )
    for name, call in (
        ("cb", lambda: model.cb(120, [1], "pcm", method="lr")),
        (
            "length_of_stay_cb",
            lambda: model.length_of_stay_cb(120, [1], "pcm", method="lr"),
        ),
    ):
        with pytest.raises(ValueError) as refusal:
            call()
        message = str(refusal.value)
        assert f"ParametricMultiStateRegression.{name} has no" in message
        assert "the model of the move mgus -> pcm is a WeibullAH" in message
        assert "mgus -> death" not in message
        assert "method='bootstrap'" in message.split("Use ", 1)[1]


def test_the_alternatives_named_run_on_the_same_fit(model):
    est = float(np.ravel(model.hf(2.0, ROW))[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kwargs in (
            {},
            {"method": "wald"},
            {"method": "bootstrap", "n_boot": 20, "random_state": 1},
            {"method": "bca", "n_boot": 20, "random_state": 1},
        ):
            lo, hi = np.asarray(model.cb(2.0, ROW, on="hf", **kwargs)).ravel()
            assert np.isfinite([lo, hi]).all() and lo <= est <= hi, kwargs


def test_other_additive_hazards_baselines_keep_their_bounds():
    # The refusal is WeibullAH's alone: an Exponential baseline has no
    # shape, and its likelihood-ratio bound is offered as before.
    model = fresh_conformance_fit("ExponentialAH")
    name = model.parameter_names[0]
    lo, hi = model.param_cb(name, method="lr")
    assert lo < model.params[0] < hi
