"""Competing failure modes in the joint model of several markers:
``JointPH(Weibull, {name: path, ...}).fit(..., e=, shared=)``.

The fleet is ``_multi_fleet.simulate_causes``'s: items read with a
vibration and a temperature, failing by the first of a bearing failure
whose hazard follows the vibration (0.8 per unit) and a seal failure
whose hazard follows the temperature (0.08 per unit). The checks:

- one mode is the several-marker model without modes, exactly;
- one marker given as a dict, with modes, is the one-marker model of
  modes (``WeibullJointPH.fit(..., e=)``) to round-off;
- the likelihood equals simpler models' where it must: two modes with
  one hazard are the pooled model at twice the hazard, and a mode that
  follows no marker factors out as a plain Weibull, leaving the
  several-marker model of the other mode with its failures censored;
- a fit recovers each mode's effect of each marker, a shared effect is
  nested and tested, and the model summarises, predicts, saves, loads,
  takes a lag and a weight by marker and compares one marker's links
  with its modes.

With every mode following some marker, the likelihood does not factor by
mode: an item's path is integrated over once, with every mode's hazard
in the integrand, so a mode's fit with the others censored is not this
fit's answer (the docs say so).
"""

import functools
import json
import pickle

import numpy as np
import pandas as pd
import pytest

import surpyval
from surpyval import (
    JointAFT,
    JointPH,
    Measurements,
    Weibull,
    WeibullJointPH,
)
from surpyval.degradation import LinearPath
from surpyval.tests.univariate.joint._fleet import (
    CENTRE,
)
from surpyval.tests.univariate.joint._fleet import (
    simulate_causes as one_marker_causes,
)
from surpyval.tests.univariate.joint._multi_fleet import (
    CAUSES,
    CENTRES,
    TRUTH,
    simulate,
    simulate_causes,
)
from surpyval.univariate.joint import JointModel, _markers, joint_ph
from surpyval.univariate.joint.joint_ph import search_space

PATHS = {"vibration": LinearPath, "temperature": LinearPath}
REFERENCE = {"vibration": CENTRES[0], "temperature": CENTRES[1]}


def _fitter(**kwargs):
    """Both markers in the hazard, the vibration's start and rate and
    the temperature's start varying, each marker's correlated with its
    own only (three dimensions an item, for speed)."""
    return JointPH(
        Weibull,
        PATHS,
        varying=kwargs.pop(
            "varying", {"vibration": ["a", "b"], "temperature": ["a"]}
        ),
        random_effects="by_marker",
        **kwargs,
    )


def _data(n=150, seed=3):
    x, c, e, m, _ = simulate_causes(n, seed=seed)
    return dict(
        x=np.asarray(x), c=np.asarray(c), e=np.array(e, object), markers=m
    )


@functools.cache
def _model():
    return _fitter().fit(**_data(), marker_reference=REFERENCE)


def _with_params(model, **values):
    d = model.to_dict()
    for name, value in values.items():
        d["params"][model.parameter_names.index(name)] = value
    d.pop("covariance", None)
    return JointModel.from_dict(d)


def _one_mode(model, alpha, beta, effects):
    """The several-marker model of one kind of failure with the same
    marker part, the survival part ``alpha``, ``beta`` and ``effects``
    (by marker)."""
    d = model.to_dict()
    names = model.parameter_names
    marker = names.index("temperature.sd_noise") + 1
    d["parameter_names"] = names[:marker] + [
        "alpha",
        "beta",
        "vibration.marker_effect",
        "temperature.marker_effect",
    ]
    d["params"] = d["params"][:marker] + [
        alpha,
        beta,
        effects["vibration"],
        effects["temperature"],
    ]
    for key in ("causes", "shared", "n_events_by_cause", "covariance"):
        d.pop(key, None)
    return JointModel.from_dict(d)


# -- the reductions -----------------------------------------------------------


def test_one_mode_is_the_several_marker_model_without_modes_exactly():
    x, c, m, _ = simulate(n=60, seed=4)
    fitter = _fitter(varying={"vibration": ["a"], "temperature": ["a"]})
    e = np.array([None if k == 1 else "wear" for k in c], dtype=object)
    one = fitter.fit(x, c=c, markers=m, e=e)
    none = fitter.fit(x, c=c, markers=m)
    assert one.causes is None and one.shared == ()
    assert one.parameter_names == none.parameter_names
    np.testing.assert_array_equal(one.params, none.params)
    np.testing.assert_array_equal(one.covariance(), none.covariance())
    assert one.neg_ll() == none.neg_ll()
    assert "causes" not in one.to_dict()


#: The one-marker model's names in a dict model of the one marker.
ONE_NAMES = {
    "a": "vibration.a",
    "b": "vibration.b",
    "sd_a": "sd_vibration.a",
    "sd_b": "sd_vibration.b",
    "corr_a_b": "corr_vibration.a_vibration.b",
    "sd_noise": "vibration.sd_noise",
}


def _as_one_marker(name):
    if ": " in name:
        cause, own = name.split(": ")
        if own == "marker_effect":
            return f"{cause}: vibration.marker_effect"
        return name
    return ONE_NAMES.get(name, name)


def test_one_marker_as_a_dict_is_the_one_marker_model_of_modes():
    items, _ = one_marker_causes(150, seed=3)
    data = surpyval.SurpyvalData.from_items(items)
    single = WeibullJointPH.fit(data, marker_reference=CENTRE)
    several = JointPH(Weibull, {"vibration": LinearPath}).fit(
        data.x,
        c=data.c,
        n=data.n,
        e=data.e,
        markers=[{"vibration": r} for r in data._markers_by_row()],
        marker_reference={"vibration": CENTRE},
    )
    assert several.causes == single.causes == ["bearing", "seal"]
    assert several.parameter_names == [
        _as_one_marker(n) for n in single.parameter_names
    ]
    assert several.maximum == single.maximum == "not proven"
    np.testing.assert_allclose(several.params, single.params, rtol=1e-9)
    np.testing.assert_allclose(
        several.standard_errors(), single.standard_errors(), rtol=1e-6
    )
    assert several.neg_ll() == pytest.approx(single.neg_ll(), rel=1e-12)
    readings = {0.0: 3.0, 60.0: 3.4, 120.0: 3.9}
    np.testing.assert_allclose(
        several.sf([150, 300], markers={"vibration": readings}, given=120),
        single.sf([150, 300], markers=readings, given=120),
        rtol=1e-9,
    )


# -- the likelihood, where simpler models give it ----------------------------


def test_modes_with_equal_hazards_are_the_pooled_model():
    # Two modes with one hazard each: the failure hazard is twice it, and
    # each failure's mode a fair coin, so the likelihood is the pooled
    # model's at twice the hazard, less log 2 a failure.
    model = _model()
    data = _data()
    alpha, beta = 1500.0, 1.7
    effects = {"vibration": 0.5, "temperature": 0.05}
    values = {}
    for cause in model.causes:
        values[f"{cause}: alpha"] = alpha
        values[f"{cause}: beta"] = beta
        for marker, effect in effects.items():
            values[f"{cause}: {marker}.marker_effect"] = effect
    f, u, _ = search_space(_with_params(model, **values), **data)
    pooled = _one_mode(model, alpha * 2 ** (-1 / beta), beta, effects)
    plain = {k: v for k, v in data.items() if k != "e"}
    g, v, _ = search_space(pooled, **plain)
    failures = float(np.sum(data["c"] == 0))
    assert float(f(u)) == pytest.approx(
        float(g(v)) + failures * np.log(2.0), rel=1e-10
    )


def test_a_mode_no_marker_follows_factors_out():
    # With both its effects 0 the seal's hazard is the same on every
    # path: its failures and everyone's survival of it are a plain
    # Weibull's likelihood, and what is left is the several-marker model
    # of the bearing's failures, the seal's censored.
    model = _model()
    data = _data()
    values = {
        "bearing: alpha": 1200.0,
        "bearing: beta": 2.1,
        "bearing: vibration.marker_effect": 0.7,
        "bearing: temperature.marker_effect": 0.02,
        "seal: alpha": 1600.0,
        "seal: beta": 1.4,
        "seal: vibration.marker_effect": 0.0,
        "seal: temperature.marker_effect": 0.0,
    }
    f, u, _ = search_space(_with_params(model, **values), **data)
    seal = np.array([label == "seal" for label in data["e"]])
    bearing = _one_mode(
        model, 1200.0, 2.1, {"vibration": 0.7, "temperature": 0.02}
    )
    censored = dict(
        x=data["x"], c=np.where(seal, 1, data["c"]), markers=data["markers"]
    )
    g, v, _ = search_space(bearing, **censored)
    weibull = Weibull.from_params([1600.0, 1.4])
    seal_ll = np.sum(
        np.where(seal, np.log(weibull.hf(data["x"])), 0.0)
        - weibull.Hf(data["x"])
    )
    assert float(f(u)) == pytest.approx(float(g(v)) - seal_ll, rel=1e-10)


# -- right truncation ---------------------------------------------------------


def _late(n=80, seed=6):
    """Items every second failure of which is known of only because it
    failed by half as long again as it lasted."""
    data = _data(n, seed)
    failed = np.flatnonzero(data["c"] == 0)[::2]
    data["tr"] = np.full(n, np.inf)
    data["tr"][failed] = 1.5 * data["x"][failed]
    return data


def _by_grid(model, data, points=161):
    """The negative log-likelihood of right-truncated ``data`` by a dense
    grid over the two starts that vary, 8 standard deviations each way, and
    Gauss and Legendre's rule in age, from the model's parameters alone."""
    p = dict(zip(model.parameter_names, model.params))
    z, dz = np.linspace(-8.0, 8.0, points, retstep=True)
    z0, z1 = (v.ravel() for v in np.meshgrid(z, z, indexing="ij"))
    level = {
        "vibration": p["vibration.a"] + p["sd_vibration.a"] * z0,
        "temperature": p["temperature.a"] + p["sd_temperature.a"] * z1,
    }
    log_prior = -(z0**2 + z1**2) / 2 + np.log(dz**2 / (2 * np.pi))
    v, dv = np.polynomial.legendre.leggauss(60)
    v, dv = (v + 1) / 2, dv / 2

    def hazard(cause, t):
        alpha, beta = p[f"{cause}: alpha"], p[f"{cause}: beta"]
        log_h = np.log(beta / alpha * (t / alpha) ** (beta - 1))
        for marker, start in level.items():
            m = start + p[f"{marker}.b"] * t - REFERENCE[marker]
            log_h = log_h + p[f"{cause}: {marker}.marker_effect"] * m
        return np.exp(log_h)

    def cumulative(t):
        # (points close together at age 0, where a hazard may be steep)
        return sum(
            w * 4 * t * u**3 * hazard(cause, t * u**4)
            for u, w in zip(v, dv)
            for cause in model.causes
        )

    out = 0.0
    for k, readings in enumerate(data["markers"]):
        log_w = log_prior - cumulative(data["x"][k])
        if data["c"][k] == 0:
            log_w = log_w + np.log(hazard(data["e"][k], data["x"][k]))
        for marker, its in readings.items():
            sd = p[f"{marker}.sd_noise"]
            for age, y in its.items():
                m = level[marker] + p[f"{marker}.b"] * age
                log_w = log_w - ((y - m) / sd) ** 2 / 2
                log_w = log_w - np.log(sd * np.sqrt(2 * np.pi))
        out -= np.log(np.sum(np.exp(log_w - log_w.max()))) + log_w.max()
        if np.isfinite(data["tr"][k]):
            failed = -np.expm1(-cumulative(data["tr"][k]))
            out += np.log(np.sum(np.exp(log_prior) * failed))
    return out


def test_failures_seen_only_by_an_age_are_fitted():
    # A mode's own start took another mode's failure for an item still
    # running that is there because it fails: the less this mode's hazard
    # the likelier that is, and the start ran off: to an effect of 5,040
    # and a log-likelihood 6,500 below this fit's
    data = _late()
    fitter = _fitter(varying={"vibration": ["a"], "temperature": ["a"]})
    model = fitter.fit(**data, marker_reference=REFERENCE)
    assert model.maximum == "not proven"
    assert model.neg_ll() == pytest.approx(_by_grid(model, data), abs=1e-3)
    lik, arrays, _ = joint_ph.likelihood_parts(model, **data)
    late = np.isfinite(data["tr"])
    assert late.sum() > 10
    for k, (_, own) in enumerate(_markers.each_mode(lik, arrays)):
        mine = data["e"] == model.causes[k]
        np.testing.assert_array_equal(np.isfinite(own.Rt), late & mine)


@pytest.mark.parametrize("modes", [False, True], ids=["one", "modes"])
@pytest.mark.parametrize("markers", [1, 2])
@pytest.mark.parametrize("family", [JointPH, JointAFT])
def test_the_second_start_leads_to_the_same_fit(
    monkeypatch, family, markers, modes
):
    # Where the first start has no likelihood the marker's part is taken
    # again, more robustly: with several markers, or several modes, that
    # asked for the effect of a marker, or of a mode, it had none of
    data = _data(60, 5)
    if not modes:
        del data["e"]
    names = ["vibration", "temperature"][:markers]
    data["markers"] = [{k: m[k] for k in names} for m in data["markers"]]
    paths, varying = {k: LinearPath for k in names}, {k: ["a"] for k in names}
    reference = {k: REFERENCE[k] for k in names}
    if markers == 1:
        data["markers"] = [m["vibration"] for m in data["markers"]]
        paths, varying = LinearPath, ["a"]
        reference = REFERENCE["vibration"]
    fitter = family(Weibull, paths, varying=varying)
    model = fitter.fit(**data, marker_reference=reference)
    first, tries = joint_ph._from_the_lifetimes, []

    def fails_once(*args):
        tries.append(args)
        if len(tries) == 1:
            raise joint_ph._NoStart
        return first(*args)

    monkeypatch.setattr(joint_ph, "_from_the_lifetimes", fails_once)
    again = fitter.fit(**data, marker_reference=reference)
    assert len(tries) == 2
    assert again.neg_ll() == pytest.approx(model.neg_ll(), abs=1e-6)
    away = (again.params - model.params) / model.standard_errors()
    assert np.max(np.abs(away)) < 0.01


# -- the fit -----------------------------------------------------------------


def _truth(names):
    out = dict(TRUTH)
    for cause, values in CAUSES.items():
        out.update({f"{cause}: {k}": v for k, v in values.items()})
    return np.array([out[n] for n in names])


def test_recovers_each_modes_effect_of_each_marker():
    # A fleet of 300 (about 95 bearing and 75 seal failures), every path
    # parameter varying and correlated across the markers, alpha at the
    # truth's centres: every parameter within 3.5 standard errors (the
    # cross-correlations are not compared: the truth's matrix is the
    # fleet's, the model's names its own).
    x, c, e, m, _ = simulate_causes(300, seed=0)
    model = JointPH(Weibull, PATHS).fit(
        x, c=c, e=np.array(e, object), markers=m, marker_reference=REFERENCE
    )
    assert model.maximum == "not proven"
    assert model.causes == ["bearing", "seal"]
    names = [n for n in model.parameter_names if not n.startswith("corr_")]
    where = [model.parameter_names.index(n) for n in names]
    z = (model.params[where] - _truth(names)) / (
        model.standard_errors()[where]
    )
    assert np.all(np.abs(z) < 3.5), dict(zip(names, z))
    table = model.summary().droplevel("part")
    # each marker speaks to its own mode
    assert table.loc["bearing: vibration.marker_effect", "p"] < 0.001
    assert table.loc["seal: temperature.marker_effect", "p"] < 0.001


def test_a_shared_effect_is_nested_and_tested():
    data = _data()
    each = _model()
    one = _fitter().fit(
        **data,
        marker_reference=REFERENCE,
        shared=["beta", "vibration.marker_effect"],
    )
    assert one.maximum == "not proven"
    assert one.shared == ("beta", "vibration.marker_effect")
    assert one.parameter_names[-6:] == [
        "bearing: alpha",
        "bearing: temperature.marker_effect",
        "seal: alpha",
        "seal: temperature.marker_effect",
        "beta",
        "vibration.marker_effect",
    ]
    assert one.k == each.k - 2
    assert one.neg_ll() >= each.neg_ll() - 1e-6
    test = each.likelihood_ratio_test(one)
    assert test["df"] == 2
    assert test["statistic"] == pytest.approx(
        2 * (one.neg_ll() - each.neg_ll())
    )
    # the shared fit is the modes' own fit held equal: its likelihood by
    # the modes' own layout at the shared estimates
    p = dict(zip(one.parameter_names, one.params))
    held = _with_params(
        each,
        **{k: p[k] for k in one.parameter_names[:-6]},
        **{
            f"{c}: {name}": p[k]
            for c in each.causes
            for name, k in (
                ("alpha", f"{c}: alpha"),
                (
                    "temperature.marker_effect",
                    f"{c}: temperature.marker_effect",
                ),
                ("beta", "beta"),
                ("vibration.marker_effect", "vibration.marker_effect"),
            )
        },
    )
    f, u, _ = search_space(held, **data)
    g, v, _ = search_space(one, **data)
    assert float(f(u)) == pytest.approx(float(g(v)), rel=1e-12)
    assert float(g(v)) == pytest.approx(one.neg_ll(), rel=1e-9)
    restored = surpyval.from_dict(json.loads(json.dumps(one.to_dict())))
    assert restored.shared == one.shared
    question = dict(markers={"vibration": {0.0: 3.0, 60.0: 3.4}}, given=60)
    np.testing.assert_array_equal(
        restored.sf([200.0, 500.0], **question),
        one.sf([200.0, 500.0], **question),
    )


def test_what_cannot_be_shared_is_refused():
    data = _data(80, seed=5)
    fitter = _fitter()
    with pytest.raises(ValueError, match="cannot hold 'alpha'"):
        fitter.fit(**data, shared=["alpha"])
    # an effect is a marker's: the plain name is not one
    with pytest.raises(ValueError, match="vibration.marker_effect"):
        fitter.fit(**data, shared=["marker_effect"])
    with pytest.raises(ValueError, match="fewer than two modes"):
        no_modes = {k: v for k, v in data.items() if k != "e"}
        fitter.fit(**no_modes, shared=["vibration.marker_effect"])


# -- the model ---------------------------------------------------------------


def test_summary_and_printout_are_grouped_by_mode():
    model = _model()
    table = model.summary()
    parts = list(dict.fromkeys(table.index.get_level_values("part")))
    at = "alpha at vibration = 4, temperature = 65"
    links = "vibration's current value, temperature's current value"
    assert parts[3:] == [
        f"survival, bearing: Weibull PH, {at}",
        f"link, bearing: {links}",
        f"survival, seal: Weibull PH, {at}",
        f"link, seal: {links}",
    ]
    assert list(table.index.get_level_values("name")) == (
        model.parameter_names
    )
    plain = table.droplevel("part")
    for name in ("bearing: alpha", "seal: beta"):
        assert plain.loc[name, "coef lower 95%"] > 0
        assert np.isnan(plain.loc[name, "z"])
    assert np.isfinite(plain.loc["seal: vibration.marker_effect", "z"])
    text = repr(model)
    counts = model.n_events_by_cause
    assert (
        "Failure modes       : bearing ({:g} failures), seal ({:g} "
        "failures)".format(counts["bearing"], counts["seal"]) in text
    )
    assert "Survival, seal: Weibull PH" in text
    assert sum(counts.values()) == model.n_events
    # 4 path, 3 spreads and 1 correlation, 2 noise, 4 a mode
    assert model.k == len(model.params) == 10 + 2 * 4


def test_survival_is_of_every_mode_together():
    model = _model()
    question = dict(
        markers={
            "vibration": {0.0: 3.2, 60.0: 3.5, 120.0: 3.9},
            "temperature": {0.0: 61.0, 120.0: 63.0},
        },
        given=120.0,
    )
    x = np.array([200.0, 400.0, 700.0])
    sf = model.sf(x, **question)
    assert np.all(np.diff(sf) < 0) and np.all((sf > 0) & (sf < 1))
    # a mode made far less likely leaves more survival
    safer = _with_params(model, **{"seal: alpha": 1e6})
    assert np.all(safer.sf(x, **question) > sf)
    pred = model.predict(**question)
    np.testing.assert_array_equal(pred.sf(x), sf)
    step = 1e-3
    slope = (np.log(pred.sf(x + step)) - np.log(pred.sf(x - step))) / (
        2 * step
    )
    # the survival's cumulative hazards are by the 15-point rule, whose
    # error is about 1e-5 of itself (the docs); the hazard is exact, so
    # the two agree to that error (1.1e-5 at 700 days here)
    np.testing.assert_allclose(pred.hf(x), -slope, rtol=2e-5)
    np.testing.assert_allclose(pred.sf(pred.qf([0.2, 0.6])), [0.8, 0.4])
    band = model.cb(x, **question)
    assert np.all((band[:, 0] < sf) & (sf < band[:, 1]))


def test_round_trips_through_json_and_pickle():
    model = _model()
    d = json.loads(json.dumps(model.to_dict(), allow_nan=False))
    assert d["schema"] == 5
    assert d["causes"] == ["bearing", "seal"] and d["shared"] == []
    question = dict(markers={"vibration": {0.0: 3.2, 60.0: 3.9}}, given=60)
    x = [100.0, 300.0, 900.0]
    for restored in (surpyval.from_dict(d), pickle.loads(pickle.dumps(model))):
        assert restored.causes == model.causes
        assert restored.markers == model.markers
        assert restored.parameter_names == model.parameter_names
        assert restored.n_events_by_cause == model.n_events_by_cause
        np.testing.assert_array_equal(restored.params, model.params)
        np.testing.assert_array_equal(
            restored.sf(x, **question), model.sf(x, **question)
        )
        np.testing.assert_array_equal(
            restored.cb(x, **question), model.cb(x, **question)
        )
        assert repr(restored) == repr(model)


def test_the_measurements_data_and_frame_forms_agree():
    data = _data(80, seed=5)
    fitter = _fitter(varying={"vibration": ["a"], "temperature": ["a"]})
    arrays = fitter.fit(**data)
    ids = [f"u{k}" for k in range(len(data["x"]))]
    m = Measurements(
        {
            name: {i: dict(r[name]) for i, r in zip(ids, data["markers"])}
            for name in PATHS
        }
    )
    sdata = surpyval.SurpyvalData(
        data["x"], c=data["c"], e=data["e"], i=ids, m=m
    )
    np.testing.assert_array_equal(fitter.fit(sdata).params, arrays.params)
    frame = pd.DataFrame(
        {
            "x": data["x"],
            "c": data["c"],
            "markers": data["markers"],
            "mode": data["e"],
        }
    )
    from_frame = fitter.fit_from_df(
        frame, x_col="x", markers_col="markers", c_col="c", e_col="mode"
    )
    np.testing.assert_array_equal(from_frame.params, arrays.params)
    assert from_frame.causes == arrays.causes == ["bearing", "seal"]


def test_a_lag_and_a_weight_by_marker_take_modes():
    data = _data(100, seed=6)
    fitter = _fitter(
        varying={"vibration": ["a"], "temperature": ["a"]},
        link={"vibration": "value", "temperature": "cumulative"},
        lag={"vibration": 30.0},
        weight={"temperature": ("window", 180.0)},
    )
    model = fitter.fit(**data)
    assert model.maximum == "not proven"
    assert model.causes == ["bearing", "seal"]
    assert "seal: temperature.cumulative_effect" in model.parameter_names
    parts = list(dict.fromkeys(model.summary().index.get_level_values(0)))
    assert parts[4] == (
        "link, bearing: vibration's current value, temperature's "
        "cumulative area, lags vibration 30, weights: temperature the "
        "area over the last 180 only (window)"
    )
    restored = surpyval.from_dict(json.loads(json.dumps(model.to_dict())))
    assert restored.lag == {"vibration": 30.0, "temperature": 0.0}
    question = dict(markers={"vibration": {0.0: 3.0, 60.0: 3.4}}, given=60)
    np.testing.assert_array_equal(
        restored.sf([100.0, 300.0], **question),
        model.sf([100.0, 300.0], **question),
    )


def test_compare_links_of_one_marker_takes_modes():
    data = _data(100, seed=6)
    fitter = _fitter(varying={"vibration": ["a"], "temperature": ["a"]})
    comparison = fitter.compare_links(
        **data, links=["value", "slope"], marker="vibration"
    )
    assert sorted(comparison.models) == ["slope", "value"]
    value = comparison.models["value"]
    assert value.causes == ["bearing", "seal"]
    np.testing.assert_allclose(
        value.params, fitter.fit(**data).params, rtol=1e-6
    )
    slope = comparison.models["slope"]
    assert "bearing: vibration.slope_effect" in slope.parameter_names
    assert "seal: temperature.marker_effect" in slope.parameter_names


def test_two_stages_fit_each_mode_by_itself():
    # the second stage of a mode is that of the model without modes to the
    # same items, the other mode's failures as items still running
    data = _data(150, seed=5)
    both = _fitter().fit(**data, how="two-stage")
    names = both.parameter_names
    got = dict(zip(names, zip(both.params, both.standard_errors())))
    for mode in ("bearing", "seal"):
        own = dict(data, c=np.where(data["e"] == mode, 0, 1))
        del own["e"]
        alone = _fitter().fit(**own, how="two-stage")
        se = alone.standard_errors()
        for k, name in enumerate(alone.parameter_names):
            if name in names:
                want = (alone.params[k], se[k])
                np.testing.assert_allclose(got[name], want, rtol=1e-12)
            else:
                want = (alone.params[k], se[k])
                np.testing.assert_allclose(
                    got[f"{mode}: {name}"], want, rtol=1e-9
                )


def test_an_unknown_mode_is_the_sum_of_the_known_ones():
    # several markers: an item's likelihood with its failure's mode
    # unknown is the sum of its likelihoods with each mode
    model = _model()
    data = _data()
    row = int(np.flatnonzero(data["c"] == 0)[0])
    each = []
    for label in (None, "bearing", "seal"):
        e = data["e"].copy()
        e[row] = label
        f, u, _ = search_space(model, **dict(data, e=e))
        each.append(float(f(u)))
    unknown, bearing, seal = each
    assert np.exp(bearing - unknown) == pytest.approx(
        1.0 + np.exp(bearing - seal), rel=1e-9
    )
