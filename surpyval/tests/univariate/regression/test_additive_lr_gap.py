"""Additive hazards baselines that refuse their likelihood-ratio bounds.

As ``WeibullAH`` does (``test_weibull_ah_lr_gap.py``), a documented gap
(maintainer, 19 Dec 2026): on each baseline's conformance fixture the
search stopped short of a point inside the region, in the estimate's own
piece of it, with no warning.

- NormalAH: the 95% upper bound on ``hf(2)`` at ``Z = [0, 1.8]`` was
  0.154974 where a point of the region gives 0.195191 (21% short).
- LogisticAH: the 95% upper bound on ``Hf(8)`` at ``Z = [0, 1]`` was
  0.898781 where a point of the region gives 0.969931 (7.3% short).
- GammaAH: a second piece of the region, at a large Gamma shape, joins
  the estimate's between the 95% and 99% levels. At ``t = 2``, ``Z = [0,
  1.8]`` the 95% upper bounds on ``Hf`` and ``df`` were 23% and 15% short
  with no warning (0.270403 and 0.104961, where points of the region give
  0.350958 and 0.123556), and that on ``hf`` 22% short with one (0.137311
  for 0.175594). At 99% the three were 11 to 19% short, each with a
  warning that it is not confirmed.
- LogNormalAH, and ``AH`` of a BirnbaumSaunders, InverseGaussian,
  GumbelLEV or LogLogistic: the region has a second piece, apart from the
  estimate's, whose values of the bounded function overlap the estimate's
  piece's and pass them. A bound is the first crossing of the function's
  profile (``Trusting a Bound.rst``), so it should reach them; the 95%
  upper bounds on ``hf(3)`` at ``Z = [0, 1.8]`` were 16 to 20% short
  (``test_the_bound_was_short_of_the_region``).
- GumbelAH: the 99% lower bound on ``hf(14)`` at ``Z = [1, 0.7]`` was
  0.183511 where a point of the region gives 0.175535.
- ``AH(Rayleigh)`` fitted with ``center=True``: the 95% upper bound on
  ``hf(3)`` at ``Z = [0, 1.8]`` was the estimate, 0.070009, where a point
  of the region gives 0.148670 (53% short; 59% before #2190 moved the
  fit).
- ``AH(Gompertz)``: the 95% lower bound on ``hf(11)`` at ``Z = [0, 1.8]``
  was 0.109282 where a point of the region gives 0.0904 (22 Dec 2026).

The baseline is read by its class: ``AH(Gauss)`` is NormalAH.

The check after the search does not see these cases (the more extreme
point lies in a far basin), so the refusal is the models' own rule. Each
refusal names the argument, its baseline's reason and the bounds to use
instead, which are checked to run on the same fit. The models built on
such fits (a competing-risks regression's causes, a multi-state model's
transitions, panel included) refuse it with the same reason.
ExponentialAH keeps its bounds, and ``AH(Rayleigh)``, ``AH(Gompertz)`` and
WeibullAH have their own back, each found in the region itself
(``test_rayleigh_ah_linear_region.py``, ``test_shape_ah_region.py``); a model
built on one refuses as before.
"""

import re
import warnings

import numpy as np
import pytest
from scipy import stats

import surpyval as sp
from surpyval.tests._helpers import (
    fresh_conformance_fit,
)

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
    "LogNormalAH": ("LogNormal", "a second piece, at a small sigma,"),
    "BirnbaumSaundersAH": (
        "BirnbaumSaunders",
        "a second piece, at a small alpha,",
    ),
    "InverseGaussianAH": (
        "InverseGaussian",
        "a second piece, at a large lam,",
    ),
    "GumbelLEVAH": (
        "GumbelLEV",
        "a second piece, at a late location with a small sigma,",
    ),
    "LogLogisticAH": (
        "LogLogistic",
        "a second piece, at a large LogLogistic shape,",
    ),
    "GumbelAH": (
        "Gumbel",
        "a 99% lower bound on the hazard was found 4.5% above its value",
    ),
    "RayleighAH": (
        "Rayleigh",
        "a 95% upper bound on the hazard was found 53% short",
    ),
    "GompertzAH": (
        "Gompertz",
        "a 95% lower bound on the hazard was found 21% above its value",
    ),
}
#: Those that refuse their own bounds. (A Rayleigh's are found in its convex
#: region, and a Gompertz's in the slices of its; the search they had, which
#: a model built on one still has, could stop short.)
OWN = sorted(set(REFUSED) - {"RayleighAH", "GompertzAH"})
#: What such a refusal ends with.
HAVING = "region: on the Exponential, Rayleigh, Weibull and Gompertz baselines"
#: A whole-line baseline's mean has no likelihood-ratio bound at all: its
#: own refusal, which names the Wald bound, comes first.
WHOLE_LINE = {"NormalAH", "LogisticAH", "GumbelLEVAH", "GumbelAH"}


def _fitter(owner):
    """The fitter of ``owner``: ``sp.NormalAH``, or ``AH`` of the baseline
    where SurPyval has no model by that name (``GumbelLEVAH``)."""
    return getattr(sp, owner, None) or sp.AH(getattr(sp, owner[:-2]))


def _fresh(owner):
    """``owner`` fitted to the additive hazards conformance fixture."""
    if hasattr(sp, owner):
        return fresh_conformance_fit(owner)
    d = fresh_conformance_fit("ExponentialAH").data
    return _quiet(lambda: _fitter(owner).fit(d.x, d.Z, c=d.c, n=d.n))


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


@pytest.fixture(scope="module", params=OWN)
def fitted(request):
    return request.param, _fresh(request.param)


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
    assert "only where they were checked against an independent" in message
    assert HAVING in message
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
        model = _fresh(owner)
        with pytest.raises(ValueError) as refusal:
            model.mean_cb(ROW, method="lr")
        message = str(refusal.value)
        assert "baseline on the whole line" in message, message
        assert "method='wald'" in message
        assert "inside the region" not in message


@pytest.mark.parametrize("owner", OWN)
def test_the_baseline_given_to_AH_is_refused_too(owner):
    data = _fresh(owner).data
    dist = getattr(sp, REFUSED[owner][0])
    model = _quiet(lambda: sp.AH(dist).fit(data.x, data.Z, c=data.c, n=data.n))
    with pytest.raises(ValueError) as refusal:
        model.param_cb("coef_0", method="lr")
    assert REFUSED[owner][1] in str(refusal.value)


@pytest.mark.parametrize("owner", OWN)
def test_a_fit_to_time_varying_covariates_names_only_what_runs(owner):
    # Such a fit has no bootstrap either: the likelihood-ratio refusal,
    # and the bootstrap's, name the Wald bound alone, with its caveat.
    data = _fresh(owner).data
    x = np.ravel(data.x)
    model = _quiet(
        lambda: _fitter(owner).fit_tvc(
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


@pytest.mark.parametrize("owner", OWN)
def test_a_weighted_fit_keeps_the_weights_refusal(owner):
    # The weights refusal is the more fundamental one, and names the
    # Wald bound on the robust covariance, which runs: given as before.
    from surpyval.utils.weights import WeightedRefusal

    data = _fresh(owner).data
    x = np.ravel(data.x)
    model = _quiet(
        lambda: _fitter(owner).fit(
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


#: Baselines whose hazard dies away after its peak: a refit with
#: ``beta'Z < 0`` has a survival that does not fall to 0, whose mean reads
#: as infinite, and the mean's upper bound with it.
DYING_HAZARD = {"LogNormalAH", "LogLogisticAH"}


def test_the_alternatives_named_run_on_the_same_fit(fitted):
    # Every bound method by the bootstrap and BCa, the mean of a baseline
    # on the whole line included (whose likelihood-ratio refusal is its
    # own, and names the Wald bound and the bootstrap).
    owner, model = fitted
    for label, (name, call) in _calls(model).items():
        for method in ("bootstrap", "bca"):
            kwargs = {"method": method, "n_boot": 20, "random_state": 1}
            lo, hi = _quiet(lambda: np.ravel(call(model, kwargs)))
            if name == "mean_cb" and owner in DYING_HAZARD:
                assert np.isfinite(lo) and lo <= hi, (label, method)
                continue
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
    # (every one of GumbelAH's refits reached a verified maximum)
    if owner != "GumbelAH":
        assert any("treat the bounds as rough" in m for m in messages)
    assert not any("method='lr'" in m for m in messages), messages


def _competing_risks(models):
    from surpyval.tests.univariate.regression.test_weibull_ah_lr_gap import (
        _competing_risks as fit,
    )

    return fit(models)


@pytest.mark.parametrize("owner", sorted(REFUSED))
def test_a_competing_risks_regression_refuses(owner):
    model = _competing_risks({"a": sp.WeibullPH, "b": _fitter(owner)})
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
    # That of cause 'b' is its own model's, which refuses for itself, or not.
    if owner not in OWN:
        lo, hi = np.ravel(model.cb(4.0, [[0.5]], "b", on="sf", method="lr"))
        assert 0 < lo < hi <= 1
        return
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

    model = _mgus2_multi_state(_fitter(owner))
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
        model[("healthy", "ill")] = _fitter(owner)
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


def test_the_exponential_baseline_keeps_its_bounds():
    model = _fresh("ExponentialAH")
    assert model._lr_gap() is None
    name = model.parameter_names[-1]
    lo, hi = model.param_cb(name, method="lr")
    assert lo < model.params[-1] < hi
    est = float(np.ravel(model.sf(3.0, ROW))[0])
    lo, hi = np.ravel(model.cb(3.0, ROW, method="lr"))
    assert lo < est < hi


@pytest.mark.parametrize(
    "alias, family", [("Gauss", "NormalAH"), ("Galton", "LogNormalAH")]
)
def test_a_baseline_under_another_name_refuses_as_its_family(alias, family):
    model = _fresh(alias + "AH")
    np.testing.assert_array_equal(model.params, _fresh(family).params)
    for label, (name, call) in _calls(model).items():
        if name == "mean_cb" and family in WHOLE_LINE:
            continue
        with pytest.raises(ValueError) as refusal:
            call(model, {"method": "lr"})
        message = str(refusal.value)
        assert f"{alias}AH.{name} has no likelihood-ratio bound" in message
        assert REFUSED[family][1] in message
        for method in ("bootstrap", "bca"):
            assert f"method='{method}'" in message.split("Use ", 1)[1]


def test_the_baselines_surpyval_names_twice_are_tested():
    # Every name of a distribution in the namespace whose class is another
    # name's: a new alias of a refused baseline is refused with it.
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    names = {}
    for name in dir(sp):
        dist = getattr(sp, name)
        if isinstance(dist, ParametricFitter):
            names.setdefault(type(dist), []).append(name)
    twice = sorted(sorted(v) for v in names.values() if len(v) > 1)
    assert twice == [["Galton", "LogNormal"], ["Gauss", "Normal"]]


def test_composites_refuse_on_a_baseline_under_another_name():
    model = _competing_risks({"a": sp.WeibullPH, "b": sp.AH(sp.Gauss)})
    with pytest.raises(ValueError) as refusal:
        model.cb(4.0, [[0.5]], "a", on="cif", method="lr")
    assert "the model of cause 'b' is a GaussAH" in str(refusal.value)
    assert REFUSED["NormalAH"][1] in str(refusal.value)


#: What the search returned, with no warning but where said, and a path of
#: straight segments inside the region from a point where the function is
#: between the estimate and that bound to one where it is past it:
#: ``(center, level, x, row, {on: (side, bound)}, path, baseline)``.
#: (LogLogistic's ``sf`` bound warned.)
_AT_3 = (False, 0.95, 3.0, [0.0, 1.8])
SHORT = {
    # (the upper bound on Hf, 0.27040264)
    "GammaAH at 95%": (
        False,
        0.95,
        2.0,
        [0.0, 1.8],
        {"sf": (-1, 0.76307219)},
        [[86.2, 5.942, 0.116, 0.034], [64.44, 4.422, 0.0646, 0.094]],
        lambda p: stats.gamma(p[0], scale=1 / p[1]),
    ),
    "LogNormalAH": (
        *_AT_3,
        {"sf": (-1, 0.66724882), "hf": (1, 0.14235874)},
        [[2.6771, 0.1506, 0.072, 0.0728], [2.6853, 0.0927, 0.0713, 0.0952]],
        lambda p: stats.lognorm(p[1], scale=np.exp(p[0])),
    ),
    "BirnbaumSaundersAH": (
        *_AT_3,
        {"sf": (-1, 0.66864245), "hf": (1, 0.13918448)},
        [
            [0.0837, 14.0806, 0.1023, 0.0707],
            [0.1107, 14.3019, 0.0747, 0.0931],
        ],
        lambda p: stats.fatiguelife(p[0], scale=p[1]),
    ),
    "InverseGaussianAH": (
        *_AT_3,
        {"sf": (-1, 0.66911843), "hf": (1, 0.13853455)},
        [
            [14.1448, 1547.0498, 0.0724, 0.0675],
            [14.5186, 1299.4449, 0.0675, 0.0917],
        ],
        lambda p: stats.invgauss(p[0] / p[1], scale=p[1]),
    ),
    "GumbelLEVAH": (
        *_AT_3,
        {"sf": (-1, 0.66482852), "hf": (1, 0.14625597)},
        [[14.7596, 1.799, 0.1295, 0.059], [13.6356, 1.2632, 0.0465, 0.102]],
        lambda p: stats.gumbel_r(p[0], p[1]),
    ),
    "LogLogisticAH": (
        *_AT_3,
        {"sf": (-1, 0.6585144), "hf": (1, 0.15306698)},
        [
            [14.7633, 14.3443, 0.126, 0.0419],
            [14.6549, 16.4176, 0.0535, 0.1033],
        ],
        lambda p: stats.fisk(p[1], scale=p[0]),
    ),
    "GumbelAH": (
        False,
        0.99,
        14.0,
        [1.0, 0.7],
        {"hf": (-1, 0.18351138)},
        [
            [14.8066, 3.1502, 0.1703, 0.0214],
            [16.5527, 0.9114, 0.0626, 0.0661],
        ],
        lambda p: stats.gumbel_l(p[0], p[1]),
    ),
    "RayleighAH": (
        True,
        0.95,
        3.0,
        [0.0, 1.8],
        {"hf": (1, 0.07000895)},
        # (from the estimate itself)
        [None, [6.5075, 0.0524, 0.0205], [5.2816, 0.0538, 0.0908]],
        lambda p: stats.rayleigh(scale=p[0]),
    ),
    "GompertzAH": (
        False,
        0.95,
        11.0,
        [0.0, 1.8],
        {"hf": (-1, 0.10928196)},
        [
            [0.3, 0.002953, 0.12, 0.01791],
            [0.42, 0.0006038, 0.118, 0.02798],
            [0.54, 0.000117, 0.1164, 0.03391],
            [0.66, 2.215e-05, 0.1161, 0.03678],
            [0.78, 4.089e-06, 0.1151, 0.03976],
        ],
        lambda p: stats.gompertz(p[1] / p[0], scale=1 / p[0]),
    ),
}


@pytest.mark.parametrize("owner", sorted(SHORT))
def test_the_bound_was_short_of_the_region(owner):
    # The likelihood is written out here from scipy's baseline. A bound is
    # the first crossing of the function's profile, going out from the
    # estimate. The search's own path takes every value from the estimate
    # to its bound, and the path here, inside the region throughout, every
    # value from inside that bound to past it: so the first crossing is
    # not at the bound.
    center, level, t, row, bounds, path, base = SHORT[owner]
    owner = owner.split()[0]
    data = _fresh("ExponentialAH").data
    x, c, n = (np.ravel(v).astype(float) for v in (data.x, data.c, data.n))
    Z = np.asarray(data.Z, float)
    model = _quiet(lambda: _fitter(owner).fit(x, Z, c=c, n=n, center=center))
    mid = np.asarray(model.center, float) if center else np.zeros(2)
    k = model.k_dist

    def parts(p, at, z):
        dist, b = base(p), (z - mid) @ np.asarray(p[k:])
        logsf = dist.logsf(at)
        return np.exp(dist.logpdf(at) - logsf) + b, at * b - logsf

    def nll(p):
        h, H = parts(p, x, Z)
        if np.any(h < -1e-12) or np.any(H < -1e-12):
            return np.inf
        return float(n @ H - np.sum(n[c == 0] * np.log(h[c == 0])))

    best = nll(model.params)
    assert best == pytest.approx(model.neg_ll(), abs=1e-7)
    corners = [np.asarray(model.params if p is None else p) for p in path]
    deviance = 2 * (
        np.array(
            [
                nll(a + s * (b - a))
                for a, b in zip(corners[:-1], corners[1:])
                for s in np.linspace(0, 1, 401)
            ]
        )
        - best
    )
    # Inside the region, and not on the ridge where the likelihood is
    # unbounded
    assert deviance.max() <= stats.chi2.ppf(level, 1)
    assert deviance.min() > -1e-6

    def value(p, on):
        h, H = parts(p, t, np.asarray(row))
        return float(h if on == "hf" else np.exp(-H))

    for on, (side, bound) in bounds.items():
        est = value(model.params, on)
        start, end = value(corners[0], on), value(corners[-1], on)
        assert side * (bound - start) > -1e-6
        assert side * (start - est) >= 0
        assert side * (end - bound) > 0.04 * bound


# -- every other baseline ----------------------------------------------------

CHECKED = {"Exponential"}
#: Those whose own bounds are found in the region itself.
LINEAR = {"Rayleigh", "Weibull", "Gompertz"}


def _refuses_unless_checked(dist, name):
    """Whether an additive hazards model on ``dist`` refuses the
    likelihood-ratio bounds, read without fitting it."""
    from types import SimpleNamespace

    from surpyval.univariate.regression.parametric_regression_model import (
        ParametricRegressionModel,
    )

    model = SimpleNamespace(
        distribution=dist, is_tvc=False, _is_additive=lambda: True, data=None
    )
    return ParametricRegressionModel._lr_gap(model, name)


def test_every_baseline_is_on_the_list_or_refuses():
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    seen = set()
    for name in dir(sp):
        dist = getattr(sp, name)
        if not isinstance(dist, ParametricFitter):
            continue
        family = type(dist).__name__.rstrip("_")
        seen.add(family)
        # A model built on such a fit, and the fit's own bounds
        gap = _refuses_unless_checked(dist, None)
        assert (gap is None) == (family in CHECKED), name
        if gap is not None:
            assert " A model built on an additive hazards model " in gap[0]
            assert gap[0].endswith("region: on the Exponential baseline")
        gap = _refuses_unless_checked(dist, "cb")
        assert (gap is None) == (family in CHECKED | LINEAR), name
        if gap is not None:
            assert " An additive hazards model " in gap[0]
            assert gap[0].endswith(HAVING)
    assert CHECKED < seen and len(seen) > 25


def test_a_users_own_baseline_refuses_and_its_alternatives_run():
    # A Weibull hazard under a user's name: nobody has checked its bounds,
    # and the refusal says that alone.
    dist = sp.CustomDistribution(
        "Exponential",
        lambda x, a, b: (b / a) * (x / a) ** (b - 1),
        ["a", "b"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    d = _fresh("ExponentialAH").data
    model = _quiet(lambda: sp.AH(dist).fit(d.x, d.Z, c=d.c, n=d.n))
    with pytest.raises(ValueError) as refusal:
        model.cb(3.0, ROW, method="lr")
    message = str(refusal.value)
    assert "they have not been checked on this baseline" in message
    assert HAVING in message
    assert "inside the region" not in message
    for method in ("bootstrap", "bca"):
        assert f"method='{method}'" in message.split("Use ", 1)[1]
        got = _quiet(
            lambda: model.cb(3.0, ROW, method=method, n_boot=8, random_state=1)
        )
        assert np.all(np.isfinite(got))
