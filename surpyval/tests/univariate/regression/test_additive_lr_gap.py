"""NormalAH, LogisticAH and GammaAH refuse their likelihood-ratio bounds.

As ``WeibullAH`` does (``test_weibull_ah_lr_gap.py``), a documented gap
(maintainer, 19 Dec 2026): on each baseline's conformance fixture the
search stopped short of a point inside the region, in the estimate's own
piece of it, with no warning.

- NormalAH: the 95% upper bound on ``hf(2)`` at ``Z = [0, 1.8]`` was
  0.154974 where a point of the region gives 0.195191 (21% short).
- LogisticAH: the 95% upper bound on ``Hf(8)`` at ``Z = [0, 1]`` was
  0.898781 where a point of the region gives 0.969931 (7.3% short).
- GammaAH: a second piece of the region, at a large Gamma shape, joins
  the estimate's between the 95% and 99% levels; at 99% the upper bounds
  on ``Hf``, ``hf`` and ``df`` at ``t = 2``, ``Z = [0, 1.8]`` were 11 to
  19% short. At 95% that fixture shows no shortfall.

The check after the search does not see these cases (the more extreme
point lies in a far basin), so the refusal is the models' own rule. Each
refusal names the argument, its baseline's reason and the bounds to use
instead, which are checked to run on the same fit. The models built on
such fits (a competing-risks regression's causes, a multi-state model's
transitions, panel included) refuse it with the same reason.
LogNormalAH, GumbelAH and ExponentialAH keep their bounds.
"""

import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import fresh_conformance_fit

ROW = np.array([[0.0, 1.8]])

#: Each refused baseline: its distribution and what its reason says.
REFUSED = {
    "NormalAH": (
        "Normal",
        "a 95% upper bound on the hazard was found 21% short",
    ),
    "LogisticAH": (
        "Logistic",
        "a 95% upper bound on the cumulative hazard was found 7.3% short",
    ),
    "GammaAH": (
        "Gamma",
        "a second piece, at a large Gamma shape, which at high levels "
        "joins the estimate's",
    ),
}
#: A whole-line baseline's mean has no likelihood-ratio bound at all: its
#: own refusal, which names the Wald bound, comes first.
WHOLE_LINE = {"NormalAH", "LogisticAH"}


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


@pytest.fixture(scope="module", params=sorted(REFUSED))
def fitted(request):
    return request.param, fresh_conformance_fit(request.param)


def _calls(model):
    out = {
        f"cb[{on}]": ("cb", lambda m, k, on=on: m.cb(2.0, ROW, on=on, **k))
        for on in ("sf", "ff", "Hf", "hf", "df")
    }
    for p in model.parameter_names:
        out[f"param_cb[{p}]"] = (
            "param_cb",
            lambda m, k, p=p: m.param_cb(p, **k),
        )
    out.update(
        {
            "quantile_cb": (
                "quantile_cb",
                lambda m, k: m.quantile_cb(0.5, ROW, **k),
            ),
            "mean_cb": ("mean_cb", lambda m, k: m.mean_cb(ROW, **k)),
            "rmst_cb": ("rmst_cb", lambda m, k: m.rmst_cb(8.0, ROW, **k)),
            "cs_cb": ("cs_cb", lambda m, k: m.cs_cb(2.0, 4.0, ROW, **k)),
        }
    )
    return out


def _check_refusal(message, owner, name, given="lr"):
    # the argument and what it was given
    assert message.startswith("'method' must be one of 'wald', 'bootstrap'")
    assert f"got {given!r}" in message
    # why: this baseline's own reason
    assert f"{owner}.{name} has no likelihood-ratio bound" in message
    assert REFUSED[owner][1] in message, message
    assert "with no warning" in message
    assert "inside the region" in message
    # what to use instead: the bootstrap, not Wald
    use = message.split("Use ", 1)[1]
    for method in ("bootstrap", "bca"):
        assert f"method='{method}'" in use
    assert "wald" not in use
    assert not re.search(r"#\d", message), message


def test_every_likelihood_ratio_bound_is_refused(fitted):
    owner, model = fitted
    for label, (name, call) in _calls(model).items():
        if name == "mean_cb" and owner in WHOLE_LINE:
            continue
        with pytest.raises(ValueError) as refusal:
            call(model, {"method": "lr"})
        _check_refusal(str(refusal.value), owner, name)
    with pytest.raises(ValueError) as refusal:
        model.cb_tvc([2.0, 4.0], [[0.0, 1.8], [0.0, 1.0]], method="lr")
    _check_refusal(str(refusal.value), owner, "cb_tvc")


@pytest.mark.parametrize(
    "alias", ["profile", "likelihood", "Likelihood-Ratio"]
)
def test_the_aliases_of_lr_are_refused_the_same_way(fitted, alias):
    owner, model = fitted
    with pytest.raises(ValueError) as refusal:
        model.cb(2.0, ROW, method=alias)
    _check_refusal(str(refusal.value), owner, "cb", alias)


def test_a_whole_line_mean_keeps_its_own_refusal():
    # The mean of a baseline on the whole line has no likelihood-ratio
    # bound in any case: that refusal, which names the Wald bound, is
    # given as before, not the gap's.
    for owner in sorted(WHOLE_LINE):
        model = fresh_conformance_fit(owner)
        with pytest.raises(ValueError) as refusal:
            model.mean_cb(ROW, method="lr")
        message = str(refusal.value)
        assert "baseline on the whole line" in message, message
        assert "method='wald'" in message
        assert "inside the region" not in message


@pytest.mark.parametrize("owner", sorted(REFUSED))
def test_the_baseline_given_to_AH_is_refused_too(owner):
    data = fresh_conformance_fit(owner).data
    dist = getattr(sp, REFUSED[owner][0])
    model = _quiet(lambda: sp.AH(dist).fit(data.x, data.Z, c=data.c, n=data.n))
    with pytest.raises(ValueError) as refusal:
        model.param_cb("coef_0", method="lr")
    assert REFUSED[owner][1] in str(refusal.value)


@pytest.mark.parametrize("owner", sorted(REFUSED))
def test_a_fit_to_time_varying_covariates_names_only_what_runs(owner):
    # Such a fit has no bootstrap either: the likelihood-ratio refusal,
    # and the bootstrap's, name the Wald bound alone, with its caveat.
    data = fresh_conformance_fit(owner).data
    x = np.ravel(data.x)
    model = _quiet(
        lambda: getattr(sp, owner).fit_tvc(
            np.arange(x.size),
            np.zeros(x.size),
            x,
            np.ravel(data.c),
            np.asarray(data.Z, float),
        )
    )
    for method in ("lr", "bootstrap", "bca"):
        with pytest.raises(ValueError) as refusal:
            model.cb(2.0, ROW, method=method)
        message = str(refusal.value)
        assert message.startswith("'method' must be 'wald'"), message
        use = message.split("Use ", 1)[1]
        assert "method='wald'" in use and "small samples" in use, message
        assert "method='lr'" not in use and "bootstrap'" not in use
    with pytest.raises(ValueError) as refusal:
        model.cb(2.0, ROW, method="lr")
    assert REFUSED[owner][1] in str(refusal.value)
    lo, hi = np.ravel(model.cb(2.0, ROW))
    assert lo <= np.ravel(model.sf(2.0, ROW))[0] <= hi


def test_a_restored_model_refuses_for_its_data(fitted):
    # Restored, it keeps no data: the likelihood-ratio bound is refused for
    # that first, naming Wald, which runs, not for the gap, whose reason
    # names the bootstrap, which does not run there either.
    owner, model = fitted
    restored = sp.from_dict(model.to_dict())
    for call in (
        lambda: restored.cb(2.0, ROW, method="lr"),
        lambda: restored.param_cb("coef_0", method="lr"),
    ):
        with pytest.raises(ValueError) as refusal:
            call()
        message = str(refusal.value)
        assert "a model restored from a dict does not keep" in message
        assert REFUSED[owner][1] not in message, message
        assert "bootstrap" not in message, message


@pytest.mark.parametrize("owner", sorted(REFUSED))
def test_a_weighted_fit_keeps_the_weights_refusal(owner):
    # The weights refusal is the more fundamental one, and names the
    # Wald bound on the robust covariance, which runs: given as before.
    from surpyval.utils.weights import WeightedRefusal

    data = fresh_conformance_fit(owner).data
    x = np.ravel(data.x)
    model = _quiet(
        lambda: getattr(sp, owner).fit(
            x,
            np.asarray(data.Z, float),
            c=np.ravel(data.c),
            n=np.ravel(data.n),
            w=np.linspace(0.5, 1.5, x.size),
        )
    )
    for call in (
        lambda: model.param_cb("coef_0", method="lr"),
        lambda: model.cb(2.0, ROW, method="lr"),
    ):
        with pytest.raises(WeightedRefusal, match="weights") as refusal:
            call()
        assert REFUSED[owner][1] not in str(refusal.value)


def test_the_alternatives_named_run_on_the_same_fit(fitted):
    # Every bound method by the bootstrap and BCa. (The mean of a
    # baseline on the whole line is nan by the bootstrap for now: the
    # refusal of its likelihood-ratio bound names the Wald bound.)
    owner, model = fitted
    for label, (name, call) in _calls(model).items():
        if name == "mean_cb" and owner in WHOLE_LINE:
            continue
        for method in ("bootstrap", "bca"):
            kwargs = {"method": method, "n_boot": 20, "random_state": 1}
            lo, hi = _quiet(lambda: np.ravel(call(model, kwargs)))
            assert np.isfinite([lo, hi]).all() and lo <= hi, (label, method)
    est = float(np.ravel(model.hf(2.0, ROW))[0])
    lo, hi = np.ravel(model.cb(2.0, ROW, on="hf"))
    assert lo <= est <= hi


def test_the_bootstraps_warning_does_not_send_the_user_to_lr(fitted):
    owner, model = fitted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(
            2.0, ROW, on="hf", method="bootstrap", n_boot=20, random_state=1
        )
    messages = [str(w.message) for w in caught]
    assert any("treat the bounds as rough" in m for m in messages), messages
    assert not any("method='lr'" in m for m in messages), messages


def _competing_risks(models):
    from surpyval.tests.univariate.regression.test_weibull_ah_lr_gap import (
        _competing_risks as fit,
    )

    return fit(models)


@pytest.mark.parametrize("owner", sorted(REFUSED))
def test_a_competing_risks_regression_refuses(owner):
    model = _competing_risks({"a": sp.WeibullPH, "b": getattr(sp, owner)})
    for event, on in (("a", "cif"), (None, "sf")):
        with pytest.raises(ValueError) as refusal:
            model.cb(4.0, [[0.5]], event, on=on, method="lr")
        message = str(refusal.value)
        assert "ParametricCompetingRisksRegression.cb has no " in message
        assert f"the model of cause 'b' is a {owner}" in message
        assert REFUSED[owner][1] in message
        assert "method='bootstrap'" in message.split("Use ", 1)[1]
    # The net function of cause 'a' is its own WeibullPH model's: offered.
    lo, hi = np.ravel(model.cb(4.0, [[0.5]], "a", on="sf", method="lr"))
    assert 0 < lo < hi < 1
    # That of cause 'b' is its own model's, which refuses for itself.
    with pytest.raises(ValueError, match=f"cause 'b': .*{owner}.cb has no"):
        model.cb(4.0, [[0.5]], "b", on="sf", method="lr")


def test_causes_on_different_refused_baselines_each_give_their_reason():
    model = _competing_risks({"a": sp.NormalAH, "b": sp.GammaAH})
    with pytest.raises(ValueError) as refusal:
        model.cb(4.0, [[0.5]], "a", on="cif", method="lr")
    message = str(refusal.value)
    assert "the model of cause 'a' is a NormalAH" in message, message
    assert "the model of cause 'b' is a GammaAH" in message, message
    assert REFUSED["NormalAH"][1] in message
    assert REFUSED["GammaAH"][1] in message


def test_a_restored_competing_risks_regression_refuses_for_its_data():
    model = _competing_risks({"a": sp.WeibullPH, "b": sp.GammaAH})
    restored = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError) as refusal:
        restored.cb(4.0, [[0.5]], "a", on="cif", method="lr")
    message = str(refusal.value)
    assert "from_dict" in message and "method='wald'" in message, message
    assert "bootstrap" not in message
    assert REFUSED["GammaAH"][1] not in message


@pytest.mark.parametrize("owner", sorted(REFUSED))
def test_a_multi_state_regression_refuses(owner):
    from surpyval.tests.univariate.regression.test_weibull_ah_lr_gap import (
        _mgus2_multi_state,
    )

    model = _mgus2_multi_state(getattr(sp, owner))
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
        assert f"the model of the move mgus -> pcm is a {owner}" in message
        assert REFUSED[owner][1] in message
        assert "method='bootstrap'" in message.split("Use ", 1)[1]
    restored = type(model).from_dict(model.to_dict())
    with pytest.raises(ValueError) as refusal:
        restored.cb(120, [1], "pcm", method="lr")
    assert REFUSED[owner][1] not in str(refusal.value)


def _run_off_panel(owner):
    """A panel multi-state regression whose healthy -> dead hazard (an
    ExponentialPH) runs to 0, so its likelihood has no finite maximum,
    and whose healthy -> ill move is on ``owner``, a refused baseline."""
    from surpyval.multistate import ParametricPanelMultiStateRegression
    from surpyval.tests.multistate.test_parametric_panel_cycles import (
        TM,
        _markov_visits,
    )

    visits = _markov_visits(20, 7)
    Z = (visits["i"] % 2).astype(float)
    model = {t: sp.ExponentialPH for t in TM.transitions}
    if owner is not None:
        model[("healthy", "ill")] = getattr(sp, owner)
    return _quiet(
        lambda: ParametricPanelMultiStateRegression.fit(
            visits["x"],
            Z,
            visits["s"],
            visits["i"],
            transitions=TM,
            model=model,
        )
    )


@pytest.mark.parametrize("owner", sorted(WHOLE_LINE))
def test_a_panel_multi_state_regression_refuses(owner):
    model = _run_off_panel(owner)
    for name, call in (
        ("cb", lambda: model.cb([4.0], [1.0], "dead", s=0, method="lr")),
        (
            "length_of_stay_cb",
            lambda: model.length_of_stay_cb(
                [4.0], [1.0], "dead", s=0, method="lr"
            ),
        ),
    ):
        with pytest.raises(ValueError) as refusal:
            call()
        message = str(refusal.value)
        assert f"MultiStateRegression.{name} has no" in message, message
        assert f"the move healthy -> ill is a {owner}" in message, message
        assert REFUSED[owner][1] in message


@pytest.mark.parametrize("owner", sorted(WHOLE_LINE))
def test_no_finite_maximum_advice_does_not_send_the_user_to_lr(owner):
    # The refits' advice of a multi-state model whose likelihood has no
    # finite maximum, where what ran off is an Exponential rate (an edge
    # the likelihood-ratio search reaches), names method='lr' unless a
    # transition refuses it as a documented gap: here healthy -> ill does.
    from surpyval.multistate._bounds import (
        lr_gap,
        no_lr_at_limit,
        refit_advice,
        run_off,
    )

    model = _run_off_panel(owner)
    assert model.maximum == "no finite maximum"
    assert run_off(model) and no_lr_at_limit(model) is None
    assert lr_gap(model) is not None
    advice = refit_advice(model)
    assert "method='lr'" not in advice, advice
    assert "change the model as its fit's warning says" in advice
    # (with no refused transition, the same fit is sent to method='lr')
    plain = _run_off_panel(None)
    assert plain.maximum == "no finite maximum"
    assert "use method='lr'" in refit_advice(plain)


@pytest.mark.parametrize("owner", ["LogNormalAH", "GumbelAH", "ExponentialAH"])
def test_the_other_additive_hazards_baselines_keep_their_bounds(owner):
    # LogNormalAH's far piece of the region does not join the estimate's
    # at 95% or 99% (its 99% margin is 0.52); GumbelAH's one shortfall
    # found is warned by the check after the search.
    model = fresh_conformance_fit(owner)
    assert model._lr_gap() is None
    name = model.parameter_names[0]
    lo, hi = model.param_cb(name, method="lr")
    assert lo < model.params[0] < hi
