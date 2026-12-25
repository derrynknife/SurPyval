"""Where WeibullAH still refuses its likelihood-ratio bounds.

An additive hazards model on a Weibull baseline has a likelihood-ratio
region that can hold a second optimum at a large shape; the search it had
could stop at the first, short of the region's extreme with no warning (on
the conformance fixture a 95% upper bound on the hazard at x = 2, Z = [0,
1.8] was 0.144041 where a point inside the region gives 0.156251, 7.8%
short). A fit's own bounds are now found in the region itself
(``test_shape_ah_region.py``), but not where some lives could only be seen
if they ended before some time (``tr``): there ``method='lr'`` is refused,
naming the argument, the reason and the bounds to use instead, which are
checked to run on the same fit. The models built on WeibullAH fits (a
competing-risks regression's causes, a multi-state model's transitions)
have the old search and refuse it with its reason.
"""

import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit, quietly

ROW = np.array([[0.0, 1.8]])


def _truncated(fitter):
    # the fixture's units, each only seen because it ended by 60
    data = fresh_conformance_fit("WeibullAH").data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(
            np.ravel(data.x)[np.ravel(data.c) == 0],
            np.asarray(data.Z, float)[np.ravel(data.c) == 0],
            tr=60.0,
        )


@pytest.fixture(scope="module")
def model():
    return _truncated(sp.WeibullAH)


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
    assert "only be seen if they ended before some time (tr)" in message
    assert "with no warning" in message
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
    model = _truncated(sp.AH(sp.Weibull))
    with pytest.raises(ValueError, match="if they ended before"):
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


def test_a_fit_to_time_varying_covariates_has_them():
    # Such a fit has no bootstrap, which its refusal says: the other bounds
    # run. A unit of one row from 0 is a unit of fit(): so are its bounds.
    model = _tvc_fit()
    for method in ("bootstrap", "bca"):
        with pytest.raises(ValueError) as refusal:
            model.cb(2.0, ROW, method=method)
        assert "Use method='wald' or method='lr'." in str(refusal.value)
    data = model.data
    plain = quietly(
        sp.WeibullAH.fit, np.ravel(data.x), data.Z, c=np.ravel(data.c)
    )
    for on in ("sf", "hf"):
        got, want = (
            quietly(m.cb, 2.0, ROW, on=on, method="lr") for m in (model, plain)
        )
        np.testing.assert_allclose(got, want, rtol=1e-4)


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
    # The net function of cause 'a' is its own WeibullPH model's: offered.
    lo, hi = np.ravel(model.cb(4.0, [[0.5]], "a", on="sf", method="lr"))
    assert 0 < lo < hi < 1
    # And that of cause 'b' is its WeibullAH's own.
    lo, hi = np.ravel(
        quietly(model.cb, 4.0, [[0.5]], "b", on="sf", method="lr")
    )
    assert 0 < lo < hi <= 1
    # (without a WeibullAH cause the likelihood-ratio bound is offered)
    plain = _competing_risks(sp.WeibullPH)
    assert plain._bound_method("cb", "lr") == "lr"


def test_several_weibull_ah_causes_are_named_together():
    model = _competing_risks(sp.WeibullAH)
    with pytest.raises(ValueError) as refusal:
        model.cb(4.0, [[0.5]], "a", on="cif", method="lr")
    message = str(refusal.value)
    assert (
        "the models of cause 'a' and cause 'b' are each a WeibullAH, and "
        "each one's likelihood-ratio region can hold a second optimum"
    ) in message, message


def test_a_restored_competing_risks_regression_refuses_for_its_data():
    # Restored, it keeps no data: its refusal says so and names Wald,
    # which runs, not the bootstrap, which then refuses for the same want.
    model = _competing_risks({"a": sp.WeibullPH, "b": sp.WeibullAH})
    restored = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError) as refusal:
        restored.cb(4.0, [[0.5]], "a", on="cif", method="lr")
    message = str(refusal.value)
    assert "from_dict" in message and "method='wald'" in message, message
    assert "bootstrap" not in message and "second optimum" not in message
    assert np.isfinite(restored.cb(4.0, [[0.5]], "a", on="cif")).all()


def test_the_competing_risks_bootstrap_does_not_send_the_user_to_lr():
    # The refits' warning of a competing-risks regression with a WeibullAH
    # cause names no bound that needs no refits: not the likelihood ratio,
    # which it refuses, nor the Wald bound, which that refusal does not
    # name (#1949).
    model = _competing_risks(sp.WeibullAH)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(
            4.0,
            [[0.5]],
            None,
            on="sf",
            method="bootstrap",
            n_boot=10,
            random_state=3,
        )
    messages = [str(w.message) for w in caught]
    assert any(
        m.endswith("treat the bounds as rough.") for m in messages
    ), messages
    assert not any("method='lr'" in m for m in messages), messages
    assert not any("method='wald'" in m for m in messages), messages


def test_a_restored_weibull_ah_refuses_for_its_data(model):
    # Restored, it keeps no data: the likelihood-ratio bound is refused for
    # that first, naming Wald, which runs, not for the gap, whose reason
    # names the bootstrap, which does not run there either.
    restored = sp.from_dict(model.to_dict())
    for call in (
        lambda: restored.cb(2.0, ROW, method="lr"),
        lambda: restored.param_cb("beta", method="lr"),
    ):
        with pytest.raises(ValueError) as refusal:
            call()
        message = str(refusal.value)
        assert "a model restored from a dict does not keep" in message
        assert "second optimum" not in message, message
        assert "bootstrap" not in message, message


def test_a_weighted_fit_keeps_the_weights_refusal():
    # The weights refusal is the more fundamental one, and names the
    # Wald bound on the robust covariance, which runs: given as before.
    from surpyval.utils.weights import WeightedRefusal

    data = fresh_conformance_fit("WeibullAH").data
    x = np.ravel(data.x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(
            x,
            np.asarray(data.Z, float),
            c=np.ravel(data.c),
            n=np.ravel(data.n),
            w=np.linspace(0.5, 1.5, x.size),
        )
    for call in (
        lambda: model.param_cb("beta", method="lr"),
        lambda: model.cb(2.0, ROW, method="lr"),
    ):
        with pytest.raises(WeightedRefusal, match="weights") as refusal:
            call()
        assert "second optimum" not in str(refusal.value)


def _mgus2_multi_state(first):
    from surpyval.datasets import load_mgus2
    from surpyval.multistate import (
        ParametricMultiStateRegression,
        TransitionMatrix,
    )

    df = load_mgus2(spells=True)
    tm = TransitionMatrix.illness_death(("mgus", "pcm", "death"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ParametricMultiStateRegression.fit(
            df["x"],
            df[["male"]],
            df["e"],
            df["state"],
            tl=df["tl"],
            i=df["id"],
            transitions=tm,
            model={
                ("mgus", "pcm"): first,
                ("mgus", "death"): sp.WeibullPH,
                ("pcm", "death"): sp.WeibullPH,
            },
        )


def test_a_multi_state_regression_on_weibull_ah_refuses():
    model = _mgus2_multi_state(sp.WeibullAH)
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
    # Restored, it keeps no fit: refused for want of its data instead.
    restored = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError) as refusal:
        restored.cb(120, [1], "pcm", method="lr")
    assert "second optimum" not in str(refusal.value)
    assert "bootstrap" not in str(refusal.value).split("Use", 1)[-1]


def test_a_panel_multi_state_regression_on_weibull_ah_refuses():
    import pandas as pd

    from surpyval.multistate import (
        ParametricPanelMultiStateRegression,
        TransitionMatrix,
    )
    from surpyval.tests.multistate._inspected import (
        NAMES,
        TRANSITIONS,
        visits_covariates,
    )

    pars = {
        ("healthy", "ill"): (6.0, 1.5),
        ("healthy", "dead"): (25.0, 1.2),
        ("ill", "dead"): (8.0, 2.0),
    }
    betas = {
        ("healthy", "ill"): (0.5, 0.6),
        ("healthy", "dead"): (0.3, 0.0),
        ("ill", "dead"): (-0.4, 0.0),
    }
    ids, times, states, Z = visits_covariates(100, 7072, pars, betas, "reset")
    s = np.array([NAMES[int(v)] for v in states], dtype=object)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ParametricPanelMultiStateRegression.fit(
            np.array(times),
            pd.DataFrame(Z, columns=["male", "w"]),
            s,
            np.array(ids),
            obstype=np.where(s == "dead", "exact_entry", "panel"),
            transitions=TransitionMatrix(TRANSITIONS),
            clock="reset",
            model={
                ("healthy", "ill"): sp.WeibullAH,
                ("healthy", "dead"): sp.WeibullPH,
                ("ill", "dead"): sp.WeibullPH,
            },
        )
    # (its warning of a transition with few moves names the bootstrap
    # alone, not the refused method='lr')
    few = [str(w.message) for w in caught if "observed moves" in str(w)]
    assert few and all("method='lr'" not in m for m in few), few
    assert "Use method='bootstrap' for cb" in few[0]
    z = pd.DataFrame({"male": [0.0], "w": [0.0]})
    # Restored, it keeps its visits (from_dict rebuilds them), so its
    # likelihood-ratio bound would search the WeibullAH's likelihood: it
    # refuses too, naming Wald, as a restored model has no bootstrap.
    restored = type(model).from_dict(model.to_dict())
    for m, use in ((model, "method='bootstrap'"), (restored, "method='wald'")):
        for name, call in (
            ("cb", lambda: m.cb(4.0, z, "ill", method="lr")),
            (
                "length_of_stay_cb",
                lambda: m.length_of_stay_cb(4.0, z, "ill", method="lr"),
            ),
        ):
            with pytest.raises(ValueError) as refusal:
                call()
            message = str(refusal.value)
            assert f"MultiStateRegression.{name} has no" in message, message
            assert "the model of the move healthy -> ill is a WeibullAH" in (
                message
            )
            assert use in message.split("Use ", 1)[1], message
    assert "bootstrap" not in str(refusal.value).split("Use ", 1)[1]


def test_a_restored_interval_censored_multi_state_regression_refuses():
    # A joint fit to interval-censored moves keeps its likelihood when
    # restored (from_dict rebuilds the data and the joint fit), so its
    # likelihood-ratio bound would search the WeibullAH's likelihood: it
    # refuses, naming Wald (a restored model has no bootstrap).
    from surpyval.multistate import ParametricMultiStateRegression
    from surpyval.tests.multistate.test_interval import TM, _simulate

    x, e, state, tl, i = _simulate(200, 9)
    rng = np.random.default_rng(1)
    z = rng.integers(0, 2, size=np.unique(i).size)[i]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ParametricMultiStateRegression.fit(
            x,
            z[:, None],
            e,
            state,
            tl=tl,
            i=i,
            transitions=TM,
            model=sp.WeibullAH,
        )
    restored = ParametricMultiStateRegression.from_dict(model.to_dict())
    assert restored._joint is not None
    for m, use in ((model, "method='bootstrap'"), (restored, "method='wald'")):
        with pytest.raises(ValueError) as refusal:
            m.cb(4.0, [[0.0]], "ill", method="lr")
        message = str(refusal.value)
        assert "ParametricMultiStateRegression.cb has no" in message
        assert "are each a WeibullAH" in message, message
        assert use in message.split("Use ", 1)[1], message


def test_the_multi_state_bootstrap_advice_does_not_send_the_user_to_lr():
    # The refits' warning of a multi-state model (refit_advice) names no
    # bound that needs no refits where a transition is a WeibullAH: not
    # the likelihood ratio, which it refuses, nor the Wald bound, which
    # that refusal does not name (#1949).
    from surpyval.multistate._bounds import refit_advice

    model = _mgus2_multi_state(sp.WeibullAH)
    assert refit_advice(model) == "treat the bounds as rough"
    plain = _mgus2_multi_state(sp.WeibullPH)
    assert "method='lr'" in refit_advice(plain)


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
    # An Exponential baseline has no shape, and its likelihood-ratio bound
    # is offered as before (the other refused baselines:
    # test_additive_lr_gap.py).
    model = fresh_conformance_fit("ExponentialAH")
    name = model.parameter_names[0]
    lo, hi = model.param_cb(name, method="lr")
    assert lo < model.params[0] < hi
