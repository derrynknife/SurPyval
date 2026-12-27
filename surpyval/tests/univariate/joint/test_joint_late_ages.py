"""A joint model's survival at finite ages far past every life.

Only the items whose marker carries them away from failure still run there,
and the points along the hazard's slope were too few for so sharp an edge:
the survival was up to 13% out at 1e6 times ``alpha``, rose and fell with
age, and said nothing. Past a thousand times ``alpha`` it is taken from an
earlier age where nearly every item still running runs for ever, with the
hazard from there integrated in the log of age."""

from __future__ import annotations

import dataclasses
import tracemalloc

import numpy as np
import pytest
from scipy import special

from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.univariate.joint.test_joint_infinity import (
    LINE,
    Z,
    _fit,
    _model,
    _never_fails,
    _slope_only,
)
from surpyval.tests.univariate.joint.test_joint_laplace import knots_at
from surpyval.univariate.joint import _predict_nodes, joint_model

FAR = np.array([1e6, 1e8, 1e12])
KINDS = [
    "WeibullJointPH",
    "WeibullJointAFT",
    "WeibullJointPH[spline]",
    "WeibullJointPH[slope]",
    "WeibullJointPH[lag]",
    "WeibullJointPH[causes]",
]


def _ages(model, multiples, now=0.0):
    return now + model._scale() * np.asarray(multiples, dtype=float)


@pytest.mark.parametrize(
    "effect, change",
    [
        (1.1, {}),
        (3.0, {}),
        (1.1, dict(b=0.0)),
        (1.1, dict(beta=0.7, sd_a=2.5)),
    ],
)
def test_ages_far_past_every_life(effect, change):
    # by then the survival is the chance of never failing, in closed form
    v = {**LINE, **change}
    model = _model("WeibullJointPH", marker_effect=effect, **v)

    def cumhaz(a, slope):
        fall = -slope * effect * v["alpha"]
        gone = special.gamma(v["beta"] + 1.0) * fall ** -v["beta"]
        return gone * np.exp(effect * a)

    never = _never_fails(cumhaz, v["b"], v["sd_b"], v["sd_a"])
    ages = _ages(model, FAR)
    for f in (model.predict(Z).sf, lambda x: model.sf(x, Z)):
        np.testing.assert_allclose(no_warnings(f, ages), never, rtol=1e-4)


@pytest.mark.parametrize("name", KINDS)
def test_the_change_of_rule_does_not_show(name):
    model = _fit(name)
    prediction = model.predict([1.0], given=200.0)
    before, after = (
        np.array([float(prediction.sf(x)) for x in _ages(model, m, 200.0)])
        for m in ([900.0, 1000.0], [1000.0 + 1e-6, 1100.0, 1e4, 1e6, 1e12])
    )
    np.testing.assert_allclose(after[0], before[1], rtol=1e-4)
    # falling from there to the chance of never failing
    assert np.all(np.diff(after) <= 0.0)
    assert after[-1] >= float(prediction.sf(np.inf))
    np.testing.assert_allclose(after[-1], prediction.sf(np.inf), rtol=1e-9)


@pytest.mark.parametrize("name", KINDS)
def test_the_ages_up_to_there_are_as_they_were(name, monkeypatch):
    model = _fit(name)
    ages = _ages(model, [0.3, 2.0, 40.0, 999.0, 1000.0], 200.0)
    kw = dict(given=200.0)
    prediction = model.predict([1.0], **kw)
    new = [f(ages) for f in (prediction.sf, prediction.hf, prediction.cb)]
    late = np.concatenate([ages, _ages(model, FAR, 200.0)])
    both = prediction.sf(late)
    some_run_for_ever = prediction.sf(np.inf) > 0.0
    monkeypatch.setattr(joint_model, "FROM", np.inf)
    prediction = model.predict([1.0], **kw)
    old = [f(ages) for f in (prediction.sf, prediction.hf, prediction.cb)]
    for one, other in zip(new, old):
        np.testing.assert_array_equal(one, other)
    # asked with late ages, they are as without them; where everyone fails in
    # the end every age is by the ordinary rule, which the call shares
    if some_run_for_ever:
        np.testing.assert_array_equal(both[: len(ages)], old[0])
    else:
        np.testing.assert_array_equal(both, prediction.sf(late))


def test_where_everyone_fails_the_ordinary_rule_stays(monkeypatch):
    # (no paths run for ever there, and it is accurate)
    prediction = _slope_only(3.0).predict(Z)
    ages = 1000.0 * np.array([2e3, 1e6, 1e9])
    new = no_warnings(prediction.sf, ages)
    nodes, step = np.linspace(-14.0, 14.0, 200001, retstep=True)
    normal = np.exp(-(nodes**2) / 2) / np.sqrt(2 * np.pi) * step
    exact = [np.exp(-t / 1000.0 * np.exp(3.0 * nodes)) @ normal for t in ages]
    np.testing.assert_allclose(new, exact, rtol=1e-4)
    monkeypatch.setattr(joint_model, "FROM", np.inf)
    np.testing.assert_array_equal(new, _slope_only(3.0).predict(Z).sf(ages))


@pytest.mark.parametrize("name", ["WeibullJointPH", "WeibullJointAFT"])
def test_the_hazard_is_the_slope_of_the_survival(name):
    # slopes so small that some still fail at late ages
    v = {**LINE, "b": 0.0, "sd_b": 3e-6, "sd_a": 4.0}
    model = _model(name, marker_effect=0.8, **v)
    prediction = model.predict(Z)
    for x in _ages(model, [1.01e4, 2e4, 5e4]):
        assert prediction._forever.covers(x)
        near = x * np.array([1 - 1e-3, 1 + 1e-3])
        fall = -np.diff(np.log(prediction.sf(near)))[0] / np.diff(near)[0]
        assert fall > 1e-13
        np.testing.assert_allclose(prediction.hf(x), fall, rtol=1e-4)
        np.testing.assert_allclose(
            prediction.df(x), prediction.hf(x) * prediction.sf(x), rtol=1e-12
        )


def test_bounds_at_a_late_age_are_those_of_an_earlier_one():
    model = _fit("WeibullJointPH")
    prediction = model.predict([1.0], given=200.0)
    ages = _ages(model, [500.0, 1e6, 1e12], 200.0)
    bounds = no_warnings(prediction.cb, ages)
    np.testing.assert_array_equal(bounds[1], bounds[2])
    np.testing.assert_allclose(bounds[1], bounds[0], rtol=1e-3)
    np.testing.assert_array_equal(bounds[2], prediction.cb(np.inf))
    value = prediction.sf(ages)
    assert np.all((bounds[:, 0] < value) & (value < bounds[:, 1]))


def test_the_modes_add_to_the_chance_of_failing_at_late_ages():
    fit = _fit("WeibullJointPH[causes]")
    at = dict(zip(fit.parameter_names, fit.params))
    # both modes follow the marker, so that some items never fail
    for mode in fit.causes:
        at[f"{mode}: marker_effect"] = 1.2
    model = fit.with_params([at[n] for n in fit.parameter_names])
    prediction = model.predict([1.0], given=200.0)
    ages = np.append(_ages(model, [0.5, 900.0, 1e4, 1e9], 200.0), np.inf)
    by_mode = [prediction.cif(ages, mode) for mode in model.causes]
    assert prediction.sf(np.inf) > 1e-4
    np.testing.assert_allclose(sum(by_mode), prediction.ff(ages), rtol=1e-12)
    for chance in by_mode:
        np.testing.assert_allclose(chance[1:-1], chance[-1], rtol=1e-5)


def test_a_late_survival_that_is_not_told_well_says_so():
    # (as sf(inf): test_joint_infinity.py)
    v = dict(sd_a=7.0, b=4e-7, sd_b=1e-7, alpha=1000.0, beta=2.0)
    prediction = _model("WeibullJointPH", marker_effect=1.0, **v).predict(Z)
    with pytest.warns(UserWarning, match="survival of this item past"):
        rough = prediction.sf([1e12, 1e15])
    never = quietly(prediction.sf, np.inf)
    np.testing.assert_allclose(rough, never, rtol=1e-3)
    no_warnings(prediction.sf, 1e8)


def test_an_integral_that_does_not_settle_is_told_of_each_time(monkeypatch):
    # once a call: the late age that a prediction keeps was worked out in
    # the first of them only
    for name, value in dict(SETTLED=-1.0, ROUGH=-1.0, HALVINGS=1).items():
        monkeypatch.setattr(_predict_nodes, name, value)
    model = _model("WeibullJointPH", marker_effect=1.1, **LINE)
    prediction = model.predict(Z)
    for x in (np.inf, np.inf, _ages(model, 1e6), _ages(model, FAR)):
        with pytest.warns(UserWarning, match="did not settle") as caught:
            prediction.sf(x)
        assert len(caught) == 1


def test_memory_does_not_grow_with_the_late_ages():
    model = _model("WeibullJointPH", marker_effect=1.1, **LINE)

    def peak(n):
        ages = _ages(model, np.geomspace(2e3, 1e9, n))
        prediction = model.predict(Z)
        tracemalloc.start()
        prediction.sf(ages)
        most = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return most

    assert peak(20_000) < 3 * peak(500) + 5e6


def test_laplaces_approximation_at_an_age_past_its_reach():
    # More than five varying parameters. (It was numpy's error that a
    # curvature is not positive definite, for every age of the call.)
    prediction = knots_at().predict(
        markers={0.0: 3.6, 0.5: 4.2, 1.0: 4.6}, given=1.0
    )
    late = 1e6 * prediction.model._scale()
    # known from an earlier age to have failed by then
    ages = np.array([2.0, late, 5.0])
    np.testing.assert_allclose(
        prediction.sf(ages),
        [prediction.sf(2.0), 0.0, prediction.sf(5.0)],
        rtol=1e-8,
    )
    assert prediction.ff(late) == 1.0 and prediction.Hf(late) == np.inf
    # and where it is not known, what to do
    prediction._forever = dataclasses.replace(prediction._forever, gone=np.inf)
    with pytest.raises(ValueError, match="fewer varying parameters"):
        prediction.sf(late)
    with pytest.raises(ValueError, match="fewer varying parameters"):
        prediction.model._log_sf_function(
            np.array([late]), None, {0.0: 3.6}, 1.0
        )
